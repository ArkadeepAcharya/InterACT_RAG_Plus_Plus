"""Question's Gambit (arXiv:2609.14412) -- opt-in first-move retrieval.

Runs once, after the planner and before turn 1 (`MAST_GAMBIT_ENABLED`):

    1. decompose  question -> atomic English clues    skills/gambit-decompose
    2. per clue (in parallel): cheap retrieval -> expand the clue in the
       corpus's own terms (MUGI-style)               skills/gambit-expand
       -> retrieve again on clue + expansion
    3. rerank     pooled candidates vs the question   skills/gambit-rerank

The top results become a synthetic "Turn 0" scratchpad note, so the
Reasoner's first turn already sees them. Retrieval calls the engine's
`weighted_fusion` directly rather than going through the Executor's
`dispatch`: those guards police the Executor's own queries and would reject
this module's deliberately multi-part clue+expansion queries.

Per-clue work is read-only against one shared engine, so running it on a
thread pool is safe (the OpenAI client and list.append are thread-safe).
"""
from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI

from ...config import config
from ...search import CorpusInteractionEngine, SearchHit
from ..skills import load_skill

# Caps the pooled candidates sent to the single reranker call.
MAX_RERANK_CANDIDATES = 40
_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def safe_json(text: str) -> dict | list | None:
    """Parses strict-JSON output that may still arrive in a markdown fence;
    None if it doesn't parse."""
    if not text:
        return None
    try:
        return json.loads(_JSON_FENCE_RE.sub("", text).strip())
    except json.JSONDecodeError:
        return None


class QuestionsGambit:
    def __init__(self, client: OpenAI, engine: CorpusInteractionEngine) -> None:
        self.client = client
        self.engine = engine

    def _chat(self, transcript: list[dict], role_call: str, skill: str, user_content: str):
        messages = [{"role": "system", "content": load_skill(skill)}, {"role": "user", "content": user_content}]
        text = (self.client.chat.completions.create(
            model=config.gambit_model, messages=messages, temperature=config.temperature, seed=1234,
            max_tokens=config.max_output_tokens,
        ).choices[0].message.content or "").strip()
        record = {"role_call": role_call, "turn": 0, "model": config.gambit_model, "messages": messages}
        return text, record

    def decompose(self, question: str, transcript: list[dict]) -> list[str]:
        text, record = self._chat(transcript, "gambit_decompose", "gambit-decompose", f"Question: {question}")
        parsed = safe_json(text)
        clues = [str(c).strip() for c in (parsed.get("clues") or []) if str(c).strip()] if isinstance(parsed, dict) else []
        transcript.append({**record, "response": clues})
        return clues[:config.gambit_max_clues]

    def expand(self, clue: str, feedback: list[SearchHit], transcript: list[dict]) -> str:
        """Clue rewritten in terms the corpus actually uses, grounded in
        `feedback` hits rather than the model's guesses; the raw clue if
        there's no feedback or no usable output."""
        if not feedback:
            return clue
        passages = "\n\n".join(f"[{h.docid}] {h.snippet}" for h in feedback)
        expansion, record = self._chat(transcript, "gambit_expand", "gambit-expand",
                                       f"Clue: {clue}\n\nCorpus passages:\n{passages}")
        transcript.append({**record, "response": expansion})
        return expansion or clue

    def rerank(self, question: str, candidates: list[SearchHit], transcript: list[dict]) -> list[str]:
        """Listwise LLM rerank against the full question (stands in for the
        paper's cross-encoder). Returns a docid ranking."""
        listing = "\n\n".join(f"{i + 1}. [{h.docid}] {h.snippet[:600]}" for i, h in enumerate(candidates))
        text, record = self._chat(transcript, "gambit_rerank", "gambit-rerank",
                                  f"Question: {question}\n\nCandidates:\n{listing}")
        parsed = safe_json(text)
        ranked = ([str(d).strip() for d in (parsed.get("ranked_docids") or []) if str(d).strip()]
                  if isinstance(parsed, dict) else [])
        transcript.append({**record, "response": ranked})
        return ranked

    def run(self, question: str, transcript: list[dict]) -> tuple[str | None, list[str]]:
        """Returns (opening-context note, its docids), or (None, []) if
        nothing was found -- the caller then just skips seeding."""
        clues = self.decompose(question, transcript)
        if not clues:
            return None, []

        def process(clue: str) -> list[SearchHit]:
            feedback = self.engine.weighted_fusion(clue, 0.5, 0.5, top_k=config.gambit_feedback_k)
            # No `+ question` anchor (unlike the paper's ci + ĉi + q): the
            # question may be non-English and would dilute an English query.
            combined = f"{clue} {self.expand(clue, feedback, transcript)}".strip()
            return self.engine.weighted_fusion(combined, 0.5, 0.5, top_k=config.gambit_per_clue_top_k)

        with ThreadPoolExecutor(max_workers=min(len(clues), 8)) as pool:
            per_clue = list(pool.map(process, clues))

        pool_by_docid: dict[str, SearchHit] = {}
        for hits in per_clue:
            for h in hits:
                pool_by_docid.setdefault(h.docid, h)
        if not pool_by_docid:
            return None, []

        candidates = list(pool_by_docid.values())[:MAX_RERANK_CANDIDATES]
        ordered = [pool_by_docid[d] for d in self.rerank(question, candidates, transcript) if d in pool_by_docid]
        # Anything the reranker left out is kept (in retrieval order) rather than dropped.
        seen = {h.docid for h in ordered}
        ordered += [h for h in candidates if h.docid not in seen]
        opening = ordered[:config.gambit_opening_k]
        if not opening:
            return None, []

        lines = [f"[{h.docid}] (score {h.score:.4f}) {h.snippet}" for h in opening]
        note = (
            f"Opening context from Question's Gambit (arXiv:2609.14412): the question was "
            f"decomposed into {len(clues)} clue(s), each retrieved independently, and the "
            "merged candidates reranked against the full question. Read/verify these before "
            "searching further -- they're previews, not confirmed evidence:\n\n"
            + "\n\n".join(lines)
        )
        return note, [h.docid for h in opening]
