"""Episode-level guard for the Interact agent.

`RepeatQuestionGuard` blocks the Nth rewording of the same sub-question, and
produces the "already tried" digest and graph_search hints the
Reasoner/Executor prompts include. (Per-call argument guards live with the
tools: `mast_indic/search/guards.py`.)
"""
from __future__ import annotations

import re

# Complements `overcompound_query_error` (mast_indic/search/guards.py) for a related but distinct
# failure mode: instead of one query cramming several facts together, the
# model re-issues essentially the *same* sub-question turn after turn --
# paraphrased, or bounced between semantic_search/linear_rag_search/exact_search/
# boolean_search/weighted_fusion/graph_search/ripgrep_search -- without converging (observed on real
# traces: a single query burning 80+ retrieval calls, nearly all
# restatements of one unresolved sub-task). The Reasoner prompt already says
# "if a sub-task remains unresolved after 3 attempts, consider moving on"
# (see REASONER_SYSTEM_PROMPT above), but that's advisory text the model is
# free to ignore. This enforces it in code instead.
#
# Each retrieval call is matched (word-overlap Jaccard) against every prior
# call this episode, joining whichever prior call's cluster it's closest to
# (nearest-neighbor, not a fixed per-cluster representative) so paraphrases
# that drift turn-by-turn still chain into one cluster even when two
# non-adjacent calls in it don't directly overlap much. Once a cluster's
# count passes `_REPEAT_MAX_ATTEMPTS`, further calls into it are blocked
# before reaching the engine -- the model sees a message telling it to
# change tack instead of real search results. Deliberately blunt (lexical
# overlap, not embeddings) to stay fast and dependency-free, same spirit as
# `overcompound_query_error` above.
#
# Threshold tuned up from an initial 0.35 after a live eval on
# `runs/interact_hi_v2.jsonl` vs `runs/interact_hi_v3.jsonl` showed 0.35 was
# too aggressive: 6 queries flipped from correct to "Not found" and 0
# improved. The mechanism (see `hi-10`'s trace): several hard multi-hop
# questions were only ever solved by sweeping many differently-worded/
# differently-languaged attempts at the same sub-question until one
# happened to surface a bridging entity name to pivot on -- that sweep is
# exactly what a low threshold clusters together and shuts down early.
#
# 0.65 (+ dropping "conclude" from the block message, see below) recovered
# some but not all of the gap: v2 62.00%/54.00%/61.40% (Accuracy/EM/F1,
# unguarded) vs v3 44.00%/38.00%/43.33% (0.35, "conclude" allowed) vs v4
# 50.00%/34.00%/46.57% (0.65, no "conclude") -- still ~12pts of Accuracy
# short of baseline with 117 blocks still firing across the v4 run. Loosened
# further to 0.8/5 to see whether the remaining gap keeps closing as the
# guard gets more permissive (real signal it's still the main lever) or
# plateaus (pointing at something else, e.g. run-to-run noise from
# `temperature=1.0` with no fixed seed). Re-tune based on the next eval.
_REPEAT_SIMILARITY_THRESHOLD = 0.8
_REPEAT_MAX_ATTEMPTS = 5
_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")
_REPEAT_STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "and", "or", "with",
    "who", "what", "when", "where", "which", "that", "this", "was", "is",
    "were", "are", "be", "been", "by", "from", "as", "their", "its", "his",
    "her", "did", "does",
}


def _query_text_for_repeat_check(name: str, args: dict) -> str:
    """Extracts the part of each retrieval action's arguments that carries
    its actual sub-question, so calls across different tools can still be
    compared (e.g. a semantic_search and an exact_search both circling the
    same unresolved fact)."""
    if name in ("semantic_search", "linear_rag_search", "weighted_fusion"):
        return args.get("query", "")
    if name == "exact_search":
        return args.get("keywords", "")
    if name == "boolean_search":
        return " ".join((args.get("and_terms") or []) + (args.get("or_terms") or []))
    if name == "graph_search":
        return args.get("entity", "")
    if name == "ripgrep_search":
        return args.get("pattern", "") + " " + " ".join(args.get("prefilter_terms") or [])
    return ""


def _query_tokens(text: str) -> set[str]:
    words = (w.lower() for w in _TOKEN_RE.findall(text or ""))
    return {w for w in words if w not in _REPEAT_STOPWORDS and len(w) > 2}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    union = len(a | b)
    return len(a & b) / union if union else 0.0


# Code-level nudge for a real observed pattern (see README's "graph_search
# underuse" section): the Executor keeps re-querying semantic_search/
# exact_search/boolean_search for more facts about an entity it has
# already confirmed, without ever trying graph_search on that same entity
# -- even though "hop onto a second fact about an entity you've already
# found" is exactly what graph_search's own tool description says it's
# for. Unlike the per-cluster "not yet tried: X, Y" extension to
# tried_summary() above (tried and reverted -- see that method's
# docstring), this doesn't nudge toward diversifying broadly across *any*
# untried tool for *any* sub-question; it only fires for graph_search
# specifically, and only once a candidate entity has clearly recurred --
# i.e. it reinforces "you have a lead, hop from it" rather than competing
# with that behavior the way the reverted extension did.
#
# Entity extraction is a blunt heuristic (consecutive Title-Case words),
# not real NER -- same "blunt, not a real parser" spirit as
# `overcompound_query_error`/`RepeatQuestionGuard` above. It will catch
# some non-entity capitalized phrases too; since this is purely
# informational (see `graph_search_hint()`), a false positive just means
# the model tries graph_search on something and gets an empty result, not
# a blocked call or a wrong answer.
_ENTITY_PHRASE_RE = re.compile(r"\b(?:[A-Z][a-zA-Z'-]*\s+){1,4}[A-Z][a-zA-Z'-]*\b")
_ENTITY_MIN_MENTIONS = 2
_ENTITY_MIN_CHARS = 5


def _extract_candidate_entities(text: str) -> list[str]:
    return [p for p in _ENTITY_PHRASE_RE.findall(text or "") if len(p) >= _ENTITY_MIN_CHARS]


class RepeatQuestionGuard:
    """Per-episode state tracking whether the Executor keeps circling the
    same sub-question via retrieval calls -- see the module comment above.

    Beyond blocking, this doubles as the source for `tried_summary()`: a
    running "already tried" digest surfaced to the Reasoner/Executor so they
    have explicit memory of exact past query strings, not just the
    scratchpad's synthesized outcomes -- prevention (don't regenerate a
    duplicate) on top of the blocking above (reject it if they do anyway).
    """

    def __init__(self) -> None:
        self._entries: list[tuple[set[str], int]] = []  # (tokens, cluster_id)
        self._cluster_counts: dict[int, int] = {}
        self._cluster_repr: dict[int, tuple[str, str]] = {}  # cluster_id -> (tool_name, raw_query_text)
        self._cluster_order: list[int] = []
        self._next_cluster_id = 0
        self._entity_mention_counts: dict[str, int] = {}  # normalized entity -> count
        self._entity_display: dict[str, str] = {}  # normalized entity -> display form (first seen)
        self._entity_mention_order: list[str] = []
        self._graph_searched: set[str] = set()  # normalized entities already passed to graph_search

    def check(self, name: str, args: dict) -> str | None:
        """Returns a blocking message if this call's sub-question cluster
        has already been attempted `_REPEAT_MAX_ATTEMPTS` times, else None.
        Records the call either way so the cluster keeps growing. Also
        feeds `graph_search_hint()`'s entity tracking -- see that method
        and the module comment above it."""
        if name == "graph_search":
            entity = (args.get("entity") or "").strip().lower()
            if entity:
                self._graph_searched.add(entity)
        else:
            for phrase in _extract_candidate_entities(_query_text_for_repeat_check(name, args)):
                norm = phrase.strip().lower()
                if norm not in self._entity_mention_counts:
                    self._entity_mention_order.append(norm)
                    self._entity_display[norm] = phrase.strip()
                self._entity_mention_counts[norm] = self._entity_mention_counts.get(norm, 0) + 1

        raw_text = _query_text_for_repeat_check(name, args)
        tokens = _query_tokens(raw_text)
        best_cluster, best_sim = None, 0.0
        for prev_tokens, cluster_id in self._entries:
            sim = _jaccard(tokens, prev_tokens)
            if sim > best_sim:
                best_sim, best_cluster = sim, cluster_id
        if best_cluster is not None and best_sim >= _REPEAT_SIMILARITY_THRESHOLD:
            cluster_id = best_cluster
        else:
            cluster_id = self._next_cluster_id
            self._next_cluster_id += 1
            self._cluster_repr[cluster_id] = (name, raw_text)
            self._cluster_order.append(cluster_id)
        self._cluster_counts[cluster_id] = self._cluster_counts.get(cluster_id, 0) + 1
        self._entries.append((tokens, cluster_id))
        count = self._cluster_counts[cluster_id]
        if count > _REPEAT_MAX_ATTEMPTS:
            return (
                f"blocked: this is attempt #{count} at essentially the same "
                "sub-question via search -- semantic_search/linear_rag_search/exact_search/"
                "boolean_search/weighted_fusion/graph_search/ripgrep_search calls "
                "restating the same facts all count against each other. This means "
                "this exact phrasing/angle is exhausted -- it is NOT a signal to "
                "give up on the question or answer 'Not found': try a "
                "genuinely different angle you haven't used on this sub-task "
                "yet (graph_search on a specific entity you've already found, "
                "boolean_search or ripgrep_search for strict AND/OR/NOT or regex "
                "narrowing, or a search in a different language than you've tried "
                "so far), or set this sub-task aside and make progress on a "
                "different one first, then come back to this one with a fresh "
                "angle. This call was not executed."
            )
        return None

    def tried_summary(self) -> str:
        """Renders one line per distinct sub-question cluster seen so far
        -- its first (representative) query string plus how many times
        that same sub-question has been attempted -- so the Reasoner/
        Executor can see at a glance what's already been searched instead
        of re-deriving it from the scratchpad's synthesized notes.

        A per-cluster "which retrieval modes have/haven't been tried"
        extension was tried and reverted (v10 eval: Accuracy 62%->50%,
        well past the ~4pt noise floor). Mechanism, confirmed on 2 of 3
        regressions checked (hi-1184, hi-1182): in the unextended version,
        the model would spot a strong candidate and immediately pivot to
        `graph_search` on that specific entity to verify it (both queries
        solved in 5-8 turns this way). With "not yet tried: ..." in the
        prompt, it instead kept broadly reformulating the whole compound
        question through untried tools and never called `graph_search` on
        the candidate at all, grinding 23-29 turns to a wrong "not found."
        The framing competed with the more important behavior -- once you
        have a specific lead, stop diversifying broadly and verify it --
        by making "you haven't tried X yet" look actionable regardless of
        whether there's actually a lead worth verifying yet."""
        if not self._cluster_order:
            return "(no searches performed yet)"
        lines = []
        for cluster_id in self._cluster_order:
            name, raw_text = self._cluster_repr[cluster_id]
            count = self._cluster_counts[cluster_id]
            attempts = f"{count}x" if count > 1 else "1x"
            lines.append(f'- {name}("{raw_text}") -- tried {attempts}')
        return "\n".join(lines)

    def graph_search_hint(self) -> str:
        """Renders one line per candidate entity (see the module comment
        above `_ENTITY_PHRASE_RE`) that's shown up in `_ENTITY_MIN_MENTIONS`+
        non-graph_search retrieval calls but has never itself been passed
        to graph_search -- or "" if there's nothing to suggest. Purely
        informational, same as `tried_summary()`; never blocks a call."""
        lines = []
        for norm in self._entity_mention_order:
            count = self._entity_mention_counts[norm]
            if count < _ENTITY_MIN_MENTIONS or norm in self._graph_searched:
                continue
            display = self._entity_display[norm]
            lines.append(
                f'- "{display}" appeared in {count} search(es) but graph_search has '
                f'never been tried on it -- consider graph_search(entity="{display}") '
                "to find additional connected facts about it in one call."
            )
        return "\n".join(lines)
