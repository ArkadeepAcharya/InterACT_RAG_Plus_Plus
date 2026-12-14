"""The Interact-RAG roles, one LLM call each (arXiv:2510.27566).

Each role is a separate call with its own system prompt (a skill under
`mast_indic/agents/skills/`) and only the context it needs -- no shared chat
thread:

    plan()            Global-Planner        skills/interact-planner     once per query
    reason()          Adaptive-Reasoner     skills/interact-reasoner    every turn (advisory)
    execute()         Executor              skills/interact-executor    every turn (decides)
    summarize_turn()  Scratchpad writer     skills/interact-scratchpad  after each turn's tools

Every call appends `{role_call, turn, model, messages, response}` to the
episode transcript, so `--save-transcripts` shows exactly what each role saw.
Each role can run on its own model (`MAST_PLANNER_MODEL`, ...), all
defaulting to `MAST_CHAT_MODEL`.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from openai import OpenAI

from ...config import config
from ...search import CorpusInteractionEngine, available_tools
from ..common import debug
from ..skills import load_skill

# The paper's Executor makes "up to 2 separate calls"; tool_choice can't
# enforce that, so extra calls are dropped here.
MAX_PARALLEL_CALLS = 2

# Which path the Reasoner narrated, recovered by keyword -- for the trace
# only, it never gates control flow (the Executor decides every turn).
_CONCLUDE_SIGNAL_RE = re.compile(r"\bconclude\b|\bresearch is complete\b|\bsufficient information\b", re.IGNORECASE)
_REFLECT_SIGNAL_RE = re.compile(r"\breflect\b|\brefine\b", re.IGNORECASE)
_DEFAULT_DECISION = {
    "decision": "reflect_refine",
    "analysis": "(reasoner returned no usable response -- broadening the search on the original question.)",
}
_EMPTY_NOTE = (
    "Goal: (unspecified)\n"
    "Observations: (scratchpad writer returned no usable response -- "
    "see the raw tool output in the trace)\n"
    "Achieved: no -- scratchpad synthesis failed\n"
    "Next Steps: retry this sub-task or move to the next one"
)


def parse_reasoner_response(text: str) -> dict:
    text = (text or "").strip()
    if not text:
        return dict(_DEFAULT_DECISION)
    if _CONCLUDE_SIGNAL_RE.search(text):
        return {"decision": "conclude", "analysis": text}
    if _REFLECT_SIGNAL_RE.search(text):
        return {"decision": "reflect_refine", "analysis": text}
    return {"decision": "proceed", "analysis": text}


def format_scratchpad(scratchpad_log: list[dict]) -> str:
    """The per-turn notes, as the Reasoner reads them. Each note is already
    a few condensed lines, so there's no truncation as turns accumulate."""
    if not scratchpad_log:
        return "(no searches performed yet)"
    return "\n\n".join(f"--- Turn {e['turn']} ---\n{e['note']}" for e in scratchpad_log)


@dataclass
class ExecutorTurn:
    """Exactly one of the two is populated."""
    tool_calls: list[tuple[str, dict]] = field(default_factory=list)
    final_text: str | None = None


class Roles:
    def __init__(self, client: OpenAI, engine: CorpusInteractionEngine) -> None:
        self.client = client
        self.engine = engine

    def _chat(self, transcript: list[dict], role_call: str, turn: int, model: str, skill: str,
              user_content: str, **kwargs):
        messages = [{"role": "system", "content": load_skill(skill)}, {"role": "user", "content": user_content}]
        message = self.client.chat.completions.create(
            model=model, messages=messages, temperature=config.temperature,
            max_tokens=config.max_output_tokens, **kwargs,
        ).choices[0].message
        record = {"role_call": role_call, "turn": turn, "model": model, "messages": messages, "response": None}
        transcript.append(record)
        return message, record

    # -- Global-Planner -------------------------------------------------------

    def plan(self, question: str, transcript: list[dict]) -> str:
        message, record = self._chat(
            transcript, "planner", 0, config.planner_model, "interact-planner", question,
            top_p=config.top_p, extra_body={"top_k": config.top_k, "seed": 1234},
        )
        record["response"] = plan = (message.content or "").strip()
        return plan

    # -- Adaptive-Reasoner ----------------------------------------------------

    def reason(self, question: str, plan: str, scratchpad_log: list[dict], tried_summary: str,
               graph_hint: str, force_answer: bool, turn: int, transcript: list[dict]) -> dict:
        user_content = (
            f"Original question (in the source language): {question}\n\n"
            f"Global-Planner's plan:\n{plan}\n\n"
            f"Scratchpad Log:\n{format_scratchpad(scratchpad_log)}\n\n"
            "Already-tried search queries this episode (grouped by "
            "similarity -- do not propose another rewording of one of "
            "these; if one sub-task's queries are piling up here, propose a "
            "genuinely different retrieval mode or move to a different "
            "sub-task instead. This list piling up is NOT by itself a "
            "reason to conclude the whole research -- only propose "
            "concluding once the original question is actually answered or "
            f"every sub-task has been thoroughly exhausted):\n{tried_summary}\n"
        )
        if not self.engine.entity_graph.is_built:
            user_content += (
                "\n(No entity relationship graph is available for this corpus -- "
                "do not propose graph_search; use exact_search for "
                "entity-relationship questions instead.)\n"
            )
        elif graph_hint:
            user_content += (
                "\nEntities that have come up repeatedly in searches but haven't "
                "been looked up via graph_search yet -- if the next sub-task needs "
                f"another fact about one of these, propose graph_search on it:\n{graph_hint}\n"
            )
        if force_answer:
            user_content += (
                "\nThis is the final allowed turn -- you MUST choose path B) Conclude "
                "now, using only the evidence already gathered."
            )
        message, record = self._chat(
            transcript, "reasoner", turn, config.reasoner_model, "interact-reasoner", user_content, seed=1234,
        )
        record["response"] = decision = parse_reasoner_response(message.content or "")
        return decision

    # -- Executor -------------------------------------------------------------

    def execute(self, question: str, analysis: str, tried_summary: str, graph_hint: str,
                force_answer: bool, turn: int, transcript: list[dict]) -> ExecutorTurn:
        """Search (up to 2 calls) or answer. On the last turn tool_choice is
        "none", so an answer is guaranteed."""
        user_content = (
            f"Original question (in the source language): {question}\n\n"
            f"Adaptive-Reasoner's analysis of prior search results:\n{analysis}\n\n"
            "Already-tried search queries this episode (do not restate one "
            f"of these with cosmetic rewording):\n{tried_summary}\n\n"
        )
        if not self.engine.entity_graph.is_built:
            user_content += (
                "\n\n(No entity relationship graph is available for this corpus -- "
                "graph_search is not offered as an option this run.)"
            )
        elif graph_hint:
            user_content += (
                "\nEntities that have come up repeatedly in searches but haven't "
                "been looked up via graph_search yet -- if you need another fact "
                f"about one of these, call graph_search on it:\n{graph_hint}\n"
            )
        if force_answer:
            user_content += (
                "\n\nThis is the final allowed turn -- you cannot search anymore. "
                "Formulate the final answer now, using only the evidence already gathered."
            )
        # On the forced final turn, send no tools at all: some servers (vLLM
        # with Gemma) answer tool_choice="none" by writing a pseudo tool call
        # into `content` instead of an answer.
        tool_kwargs = {} if force_answer else {"tools": available_tools(self.engine), "tool_choice": "auto"}
        message, record = self._chat(
            transcript, "executor", turn, config.executor_model, "interact-executor", user_content,
            seed=1234, **tool_kwargs,
        )
        result = ExecutorTurn()
        if message.tool_calls:
            if len(message.tool_calls) > MAX_PARALLEL_CALLS:
                debug(f"executor proposed {len(message.tool_calls)} calls, capping at {MAX_PARALLEL_CALLS}")
            for call in message.tool_calls[:MAX_PARALLEL_CALLS]:
                result.tool_calls.append((call.function.name, json.loads(call.function.arguments or "{}")))
        else:
            result.final_text = (message.content or "").strip()
        record["response"] = {
            "tool_calls": [{"name": n, "arguments": a} for n, a in result.tool_calls],
            "final_text": result.final_text,
        }
        return result

    # -- Scratchpad writer ----------------------------------------------------

    def summarize_turn(self, question: str, goal: str, tool_results: list[tuple[str, dict, str]],
                       turn: int, transcript: list[dict]) -> str:
        """This turn's calls + raw output -> a short note the Reasoner reads
        next turn instead of the raw output (not one of the paper's roles: a
        bounded-memory fix so long episodes don't overflow the context)."""
        calls_text = "\n\n".join(f"{name}({args}):\n{output}" for name, args, output in tool_results)
        user_content = (
            f"Original question (in the source language): {question}\n\n"
            f"This turn's goal (from the Adaptive-Reasoner's analysis):\n{goal}\n\n"
            f"Tool call(s) and their results:\n{calls_text}"
        )
        message, record = self._chat(
            transcript, "scratchpad", turn, config.scratchpad_model, "interact-scratchpad", user_content, seed=1234,
        )
        record["response"] = note = (message.content or "").strip() or _EMPTY_NOTE
        return note
