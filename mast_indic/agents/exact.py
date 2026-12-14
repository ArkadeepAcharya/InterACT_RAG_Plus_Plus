"""Sparse-only baseline: one `search` tool backed by BM25 (`exact_search`).

Same loop as the dense baseline, plus a planning call before it that
decomposes the question into atomic keyword sub-queries (literal matching
needs something already shaped like a keyword query). The plan is injected
as context, not enforced. Makes no embedding calls at query time.
Prompts: `skills/exact-search/SKILL.md`, `skills/exact-planner/SKILL.md`.
"""
from __future__ import annotations

import json

from ..config import config
from ..search import EXACT_SEARCH_TOOL, CorpusInteractionEngine, SearchHit, SearchIndex
from .common import SingleToolAgent, debug, step
from .skills import load_skill

PLAN_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_plan",
        "description": "Report the atomic sub-queries this question decomposes into.",
        "parameters": {
            "type": "object",
            "properties": {
                "subqueries": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Short, keyword-style phrases, one per distinguishing fact, "
                        "in the order they're likely needed."
                    ),
                },
            },
            "required": ["subqueries"],
        },
    },
}


class ExactSearchAgent(SingleToolAgent):
    skill = "exact-search"
    tool = EXACT_SEARCH_TOOL
    arg_name = "keywords"

    def __init__(self, search_index: SearchIndex | None = None) -> None:
        super().__init__()
        self.index = search_index or SearchIndex()
        self.engine = CorpusInteractionEngine(self.index)
        self.engine.state.scale = config.top_k

    def search(self, argument: str) -> list[SearchHit]:
        return self.engine.exact_search(argument)

    def _plan(self, question: str) -> list[str]:
        message = self.client.chat.completions.create(
            model=config.planner_model,
            messages=[
                {"role": "system", "content": load_skill("exact-planner")},
                {"role": "user", "content": question},
            ],
            tools=[PLAN_TOOL],
            tool_choice={"type": "function", "function": {"name": "submit_plan"}},
            temperature=config.temperature,
            max_tokens=config.max_output_tokens,
        ).choices[0].message
        if not message.tool_calls:
            return []
        try:
            args = json.loads(message.tool_calls[0].function.arguments or "{}")
        except json.JSONDecodeError:
            return []
        return [str(q).strip() for q in (args.get("subqueries") or []) if str(q).strip()]

    def prepare(self, query_text: str, messages: list[dict], result: list[dict]) -> None:
        subqueries = self._plan(query_text)
        debug(f"planner subqueries: {subqueries}")
        if not subqueries:
            return
        plan_text = "\n".join(f"{i + 1}. {q}" for i, q in enumerate(subqueries))
        result.append(step("reasoning", plan_text, role="planner", model=config.planner_model))
        messages.append({"role": "user", "content": (
            "A planning step decomposed this question into the following atomic "
            "sub-queries. Use them as your starting `search` calls, one atomic fact "
            "per call -- you aren't required to follow this exact order, and can skip "
            "one you resolve incidentally along the way:\n" + plan_text
        )})

    def answer(self, query_id: str, query_text: str, language: str = ""):
        self.engine.reset()
        self.engine.state.scale = config.top_k
        return super().answer(query_id, query_text, language)
