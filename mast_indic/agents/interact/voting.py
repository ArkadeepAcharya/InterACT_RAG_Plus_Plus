"""Self-consistency: run k independent episodes for a query and vote.

Pooling many same-config runs showed ~44% of this benchmark's queries flip
between right and wrong purely on which fork an episode happened to take
(temperature sampling isn't fully pinned by `seed` on batched serving).
Running k episodes and voting turns "hope this run got lucky" into "only
one of k needs to" -- self-consistency decoding, applied to a whole
multi-turn episode. `MAST_SELF_CONSISTENCY_K` (default 1 = off); staged
early-stop with `MAST_SELF_CONSISTENCY_INITIAL_K`.
"""
from __future__ import annotations

import os
import re
from concurrent.futures import ThreadPoolExecutor

from ...config import config
from ...search import EntityGraph, PPRGraph, SearchIndex
from ..common import AgentResult, extract_exact_answer
from .agent import InteractAgent

_ABSTAIN_RE = re.compile(
    r"\bnot found\b|\bno (specific |such )?(person|answer|information|evidence|match)"
    r"\s*(was |were )?(found|identified|available)\b|\bunable to (determine|identify|find)\b|"
    r"\binsufficient (information|evidence)\b|\bcould not (be )?(determine|identif|find)|"
    r"\bnone (identified|found)\b|\bnot available\b|\bno such\b",
    re.IGNORECASE,
)


def _is_abstain(text: str) -> bool:
    """Blunt heuristic (same spirit as the rest of this module) for telling
    a "gave up" answer -- "Not found"/"unable to determine"/etc. -- apart
    from an actual claimed answer. Matters for voting: a majority of
    threads abstaining carries ~no positive evidence the answer doesn't
    exist (it just means most threads didn't get there), so it must never
    be allowed to outvote even one thread that found something concrete."""
    return bool(_ABSTAIN_RE.search(text or ""))


def _final_output_text(agent_result: AgentResult) -> str:
    for step in reversed(agent_result.result):
        if step.get("type") == "output_text":
            return step.get("output") or ""
    return ""


def _normalize_answer(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())


def _answers_match(a: str, b: str) -> bool:
    """Same substring-containment matching used throughout this project's
    own eval/diagnostic scripts this session -- treats e.g. "Lady Shri Ram
    College" and "Lady Shri Ram College (LSR)" as the same answer."""
    na, nb = _normalize_answer(a), _normalize_answer(b)
    if not na or not nb:
        return False
    return na in nb or nb in na


def _cluster_answers(answers: list[str]) -> list[list[int]]:
    """Greedy clustering of `answers` (by index) using `_answers_match` --
    blunt, not real semantic clustering, same "good enough" spirit as the
    rest of this project's matching heuristics."""
    clusters: list[list[int]] = []
    for i, a in enumerate(answers):
        for cluster in clusters:
            if _answers_match(a, answers[cluster[0]]):
                cluster.append(i)
                break
        else:
            clusters.append([i])
    return clusters


def _count_turns(agent_result: AgentResult) -> int:
    return sum(1 for step in agent_result.result if step.get("role") == "reasoner")


def _select_winner(attempts: list[AgentResult]) -> tuple[int, str]:
    """Picks which of `attempts` (k independent episodes for the same
    query) to report as the final answer. Rule, in order:

    1. If every attempt abstained ("Not found" etc.), there's nothing to
       vote on -- report whichever abstained fastest (fewest turns), just
       to keep the reported trace short rather than arbitrary.
    2. If exactly one attempt gave a concrete answer and the rest
       abstained, it wins outright -- an abstaining majority is not
       evidence against the one thread that actually found something.
    3. If multiple attempts gave concrete answers, cluster them (see
       `_cluster_answers`) and take the largest cluster if it's a clear
       (strict) plurality; within that cluster, report whichever member
       used the fewest turns (a cleaner/more direct trace).
    4. If there's a genuine tie (multiple equally-sized clusters, or every
       concrete answer stands alone), tie-break by fewest turns across all
       concrete-answer attempts -- justified by this project's own tuning
       history (`MAST_MAX_TURNS` section of README.md): queries that
       resolve in fewer turns succeed far more often than ones that grind
       on, so "fewest turns among the candidates" is a real signal here,
       not an arbitrary tie-break.
    """
    exact = [extract_exact_answer(_final_output_text(a)) for a in attempts]
    abstained = [_is_abstain(e) or _is_abstain(_final_output_text(a)) for e, a in zip(exact, attempts)]
    turns = [_count_turns(a) for a in attempts]

    specific = [i for i, ab in enumerate(abstained) if not ab]
    if not specific:
        return min(range(len(attempts)), key=lambda i: turns[i]), "all_abstained"
    if len(specific) == 1:
        return specific[0], "lone_specific_answer"

    clusters = _cluster_answers([exact[i] for i in specific])
    clusters.sort(key=len, reverse=True)
    top, runner_up_size = clusters[0], (len(clusters[1]) if len(clusters) > 1 else 0)
    if len(top) > runner_up_size:
        winning_idxs = [specific[j] for j in top]
        return min(winning_idxs, key=lambda i: turns[i]), f"majority_cluster_of_{len(top)}_of_{len(specific)}"

    return min(specific, key=lambda i: turns[i]), "tie_broken_by_fewest_turns"


def _is_decisive(reason: str) -> bool:
    """Which of _select_winner's reasons reflect real agreement, safe to
    stop on early, vs. which are exactly the ambiguous cases more episodes
    are meant to resolve. "lone_specific_answer" and any strict-plurality
    "majority_cluster_of_X_of_Y" are real signal even from a small first
    wave. "all_abstained" (nobody found anything yet) and
    "tie_broken_by_fewest_turns" (genuine disagreement) are not -- those
    are precisely when more independent tries help most.

    Deliberately makes no judgment about any single episode's internal
    behavior (unlike the reverted stuck-chunk guard) -- it only asks
    whether completed, independent episodes already agree, using the same
    voting rule already validated on real 80%-Accuracy runs."""
    return reason == "lone_specific_answer" or reason.startswith("majority_cluster_of_")


def answer_self_consistent(
    search_index: SearchIndex, query_id: str, query_text: str, language: str,
    k: int, entity_graph: EntityGraph | None = None, ppr_graph: PPRGraph | None = None,
    checkpoint_dir: str | None = None,
) -> dict:
    """Runs up to `k` independent InteractAgent episodes for the same query
    and returns a record shaped like a single episode's own output (so
    callers/eval.py don't need to change), plus a `self_consistency` field
    carrying every attempt's full trace.

    Each attempt gets its own InteractAgent/CorpusInteractionEngine (and
    so its own InteractionState) -- the engine's per-query state lives on
    `self` and gets mutated all through `answer()`, so k threads sharing
    one engine would corrupt each other's state. What *is* shared across
    all k: `search_index` (the embeddings matrix, expensive to reload),
    `entity_graph` (parsed once here rather than k times), and `ppr_graph`
    (the LinearRAG entity/sentence embeddings, tens of GB -- constructing a
    fresh `PPRGraph()` per attempt, per query would reload them k times over,
    same class of cost as the other two) -- all three are read-only during a
    query, so sharing them across threads is safe.

    Staged mode (config.self_consistency_initial_k, 0 = off): run only the
    first `initial_k` episodes, and stop there if they already agree
    (_is_decisive on _select_winner's reason) instead of always spending
    the full k budget -- cost-report data on real k=5 runs showed the true
    cost was ~8x a single episode, well above the naive "5x". Only the
    remaining k - initial_k episodes get spawned when the first wave
    disagrees or abstains entirely.
    """
    shared_graph = entity_graph if entity_graph is not None else EntityGraph()
    shared_ppr_graph = ppr_graph if ppr_graph is not None else PPRGraph(search_index=search_index)
    agents = [
        InteractAgent(search_index=search_index, entity_graph=shared_graph, ppr_graph=shared_ppr_graph)
        for _ in range(k)
    ]

    def run_wave(indices: list[int]) -> list[AgentResult]:
        def run_one(i: int) -> AgentResult:
            checkpoint_path = (
                os.path.join(checkpoint_dir, f"{query_id}__attempt{i}.json") if checkpoint_dir else None
            )
            return agents[i].answer(query_id, query_text, language=language, checkpoint_path=checkpoint_path)

        with ThreadPoolExecutor(max_workers=len(indices)) as pool:
            return list(pool.map(run_one, indices))

    initial_k = config.self_consistency_initial_k
    staged = 0 < initial_k < k

    if not staged:
        attempts = run_wave(list(range(k)))
        winner_idx, reason = _select_winner(attempts)
        escalated = False
    else:
        wave1 = run_wave(list(range(initial_k)))
        wave1_winner_idx, wave1_reason = _select_winner(wave1)
        if _is_decisive(wave1_reason):
            attempts, winner_idx, reason, escalated = wave1, wave1_winner_idx, wave1_reason, False
        else:
            wave2 = run_wave(list(range(initial_k, k)))
            attempts = wave1 + wave2
            winner_idx, reason = _select_winner(attempts)
            escalated = True

    winner = attempts[winner_idx]

    return {
        "query_id": winner.query_id,
        "language": winner.language,
        "tool_call_counts": winner.tool_call_counts,
        "retrieved_docids": winner.retrieved_docids,
        "result": winner.result,
        "error": winner.error,
        "self_consistency": {
            "k": k,
            "initial_k": initial_k if staged else k,
            "escalated": escalated,
            "winner_index": winner_idx,
            "selection_reason": reason,
            "attempts": [
                {
                    "final_answer": extract_exact_answer(_final_output_text(a)),
                    "abstained": _is_abstain(extract_exact_answer(_final_output_text(a))),
                    "turns": _count_turns(a),
                    "error": a.error,
                    "tool_call_counts": a.tool_call_counts,
                    "retrieved_docids": a.retrieved_docids,
                    "result": a.result,
                }
                for a in attempts
            ],
        },
    }
