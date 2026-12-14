"""Pieces every agent shares: the result record, the LLM client, hit
serialisation, final-answer parsing, and the single-tool search loop the two
baseline agents (dense, exact) are both instances of."""
from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field

from openai import OpenAI

from ..config import config, llm_headers
from ..search import SearchHit
from .skills import load_skill

FINAL_ANSWER_FORMAT = (
    "Explanation: <one or two sentences citing what you found>\n"
    "Exact Answer: <the short factual answer alone>"
)
_EXACT_ANSWER_RE = re.compile(r"Exact Answer:\s*(.*)", re.IGNORECASE | re.DOTALL)


def debug(msg: str) -> None:
    if config.debug:
        print(f"[debug] {msg}", file=sys.stderr, flush=True)


def make_client() -> OpenAI:
    return OpenAI(
        base_url=config.openai_base_url,
        api_key=config.openai_api_key,
        timeout=config.request_timeout,
        max_retries=config.request_max_retries,
        default_headers=llm_headers() or None,
    )


@dataclass
class AgentResult:
    """One query's run, in the BrowseComp-Plus record shape (`result` is a
    list of reasoning / tool_call / output_text / error steps)."""
    query_id: str
    language: str
    retrieved_docids: list[list[str]]
    tool_call_counts: dict[str, int]
    result: list[dict]
    transcript: list[dict] = field(default_factory=list)
    error: str | None = None


def step(kind: str, output: str, tool_name: str | None = None, arguments: str | None = None, **extra) -> dict:
    """One `result` trace entry."""
    return {"type": kind, "tool_name": tool_name, "arguments": arguments, "output": output, **extra}


def error_step(exc: Exception) -> tuple[str, dict]:
    error = repr(exc)
    debug(f"answer() failed mid-run: {error}")
    return error, step("error", f"Agent failed mid-run: {error}")


def hits_to_json(hits: list[SearchHit]) -> tuple[str, list[str]]:
    """Tool output text for a list of hits, plus their docids."""
    payload = [{"docid": h.docid, "url": h.url, "score": round(h.score, 4), "snippet": h.snippet} for h in hits]
    return json.dumps(payload, ensure_ascii=False), [h.docid for h in hits]


def ensure_final_answer_format(text: str) -> str:
    """Wraps a final answer that doesn't end in `Exact Answer:` so eval.py
    always has something to parse."""
    text = (text or "").strip()
    if _EXACT_ANSWER_RE.search(text):
        return text
    return f"Explanation: {text or 'insufficient evidence gathered'}\nExact Answer: Not found in evidence"


def extract_exact_answer(final_text: str) -> str:
    m = _EXACT_ANSWER_RE.search(final_text or "")
    text = m.group(1).strip() if m else (final_text or "").strip()
    return text.split("\n")[0]


class SingleToolAgent:
    """One system prompt, one search tool, one growing conversation.

    Each turn the model either calls the tool (executed via `search`) or
    answers; on the last allowed turn the tools are withheld so
    it must answer. Subclasses supply the skill, the tool schema, the
    argument name, `search()`, and optionally `prepare()` (extra context
    injected before the loop, e.g. a plan).
    """

    skill: str
    tool: dict
    arg_name: str

    def __init__(self) -> None:
        self.client = make_client()

    def search(self, argument: str) -> list[SearchHit]:
        raise NotImplementedError

    @staticmethod
    def _fit_to_budget(hits: list[SearchHit], budget: int) -> tuple[str, list[str]]:
        """hits_to_json, dropping the lowest-ranked hits until it fits."""
        hits = list(hits)
        if not hits:
            return hits_to_json(hits)
        while hits:
            out, docids = hits_to_json(hits)
            if len(out) <= budget:
                return out, docids
            hits.pop()
        return ("[] (search-result budget for this question is used up -- no more results "
                "will be shown; answer from the evidence already gathered)"), []

    def prepare(self, query_text: str, messages: list[dict], result: list[dict]) -> None:
        """Hook run once before the loop (inside its error handling)."""

    def answer(self, query_id: str, query_text: str, language: str = "") -> AgentResult:
        messages: list[dict] = [
            {"role": "system", "content": load_skill(self.skill)},
            {"role": "user", "content": query_text},
        ]
        retrieved_docids: list[list[str]] = []
        tool_call_counts: dict[str, int] = {"search": 0}
        result: list[dict] = []
        error: str | None = None
        debug(f"=== query {query_id} [{language}]: {query_text!r}")
        budget_left = config.tool_output_char_budget
        budget_spent = False

        # Any call can raise (timeout, 5xx, ...); catching here keeps the
        # turns already gathered instead of discarding the whole query.
        try:
            self.prepare(query_text, messages, result)
            for turn in range(config.max_turns):
                last_turn = turn == config.max_turns - 1 or budget_spent
                debug(f"--- turn {turn + 1}/{config.max_turns}{' (final, tools disabled)' if last_turn else ''}")
                if last_turn:
                    messages.append({"role": "user", "content": (
                        "You have used all available search turns and cannot call "
                        "any more tools. Based only on the evidence already "
                        "gathered, respond now in exactly this format:\n" + FINAL_ANSWER_FORMAT
                    )})
                # Last turn: omit tools entirely rather than tool_choice="none",
                # which some servers (vLLM + Gemma) answer with a pseudo tool
                # call written into `content`.
                tool_kwargs = {} if last_turn else {"tools": [self.tool], "tool_choice": "auto"}
                message = self.client.chat.completions.create(
                    model=config.chat_model,
                    messages=messages,
                    temperature=config.temperature,
                    max_tokens=config.max_output_tokens,
                    **tool_kwargs,
                ).choices[0].message
                messages.append(message.model_dump(exclude_none=True))

                reasoning = getattr(message, "reasoning", None) or getattr(message, "reasoning_content", None)
                if reasoning:
                    debug(f"reasoning: {reasoning[:500]}{'...' if len(reasoning) > 500 else ''}")
                    result.append(step("reasoning", reasoning))

                if not message.tool_calls:
                    final_answer = (message.content or "").strip()
                    debug(f"final answer: {final_answer!r}")
                    result.append(step("output_text", final_answer))
                    break

                for tool_call in message.tool_calls:
                    argument = json.loads(tool_call.function.arguments or "{}").get(self.arg_name, "")
                    tool_call_counts["search"] = tool_call_counts.get("search", 0) + 1
                    hits = self.search(argument)
                    # Equal share per search turn, so the first top_k=64 search
                    # can't consume the whole budget and leave later turns blind.
                    per_search = config.tool_output_char_budget // max(1, config.max_turns - 1)
                    tool_output, docids = self._fit_to_budget(hits, min(budget_left, per_search))
                    budget_left -= len(tool_output)
                    if hits and not docids:  # nothing fit: answer on the next turn
                        budget_spent = True
                    retrieved_docids.append(docids)
                    debug(f"search({argument!r}) -> {len(docids)} hits: {docids}")
                    result.append(step(
                        "tool_call", tool_output, tool_name="search",
                        arguments=f"{self.arg_name}: {json.dumps(argument, ensure_ascii=False)}",
                    ))
                    messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": tool_output})
        except Exception as exc:  # noqa: BLE001 -- save the partial trace rather than losing it
            error, entry = error_step(exc)
            result.append(entry)

        return AgentResult(query_id=query_id, language=language, retrieved_docids=retrieved_docids,
                           tool_call_counts=tool_call_counts, result=result, transcript=messages, error=error)
