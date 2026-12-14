"""`InteractAgent`: one Interact-RAG episode for one query.

    plan  ->  [gambit]  ->  turn 1..MAST_MAX_TURNS:
                               reason   (advisory analysis of the scratchpad)
                               execute  (up to 2 tool calls, or the final answer -> stop)
                               tools    (guarded, run on the engine)
                               summarize_turn -> scratchpad note for next turn

On the last turn the Reasoner is told to conclude and the Executor can't
call tools, so every episode ends with an `output_text` step (with a
fallback if a server ignores tool_choice="none"). Any exception keeps the
trace gathered so far, tagged with `error`. With `checkpoint_path`, the
trace is written to disk after every step, so even a hard kill loses at
most the step in progress.

The output record matches the baseline agents' (`AgentResult`); each
`result` step also carries `role` / `model` for the trace viewers.
"""
from __future__ import annotations

import json
import os

from ...config import config
from ...search import RETRIEVAL_ACTIONS, CorpusInteractionEngine, EntityGraph, PPRGraph, SearchIndex, dispatch
from ..common import AgentResult, debug, ensure_final_answer_format, error_step, make_client, step
from .gambit import QuestionsGambit
from .guards import RepeatQuestionGuard
from .roles import Roles


def write_checkpoint(path: str, **record: object) -> None:
    """Overwrite `path` with the trajectory so far (same shape as the final
    JSONL line), write-then-rename so a kill mid-write can't leave a torn file."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False)
    os.replace(tmp, path)


class _Episode:
    """Mutable state of one `answer()` call."""

    def __init__(self, query_id: str, language: str, checkpoint_path: str | None) -> None:
        self.query_id, self.language, self.checkpoint_path = query_id, language, checkpoint_path
        self.retrieved_docids: list[list[str]] = []
        self.tool_call_counts: dict[str, int] = {}
        self.result: list[dict] = []
        self.scratchpad_log: list[dict] = []
        self.transcript: list[dict] = []
        self.guard = RepeatQuestionGuard()
        self.error: str | None = None

    def log(self, entry: dict) -> None:
        self.result.append(entry)
        self.checkpoint()

    def count(self, name: str) -> None:
        self.tool_call_counts[name] = self.tool_call_counts.get(name, 0) + 1

    def checkpoint(self) -> None:
        if self.checkpoint_path:
            write_checkpoint(
                self.checkpoint_path, query_id=self.query_id, language=self.language,
                tool_call_counts=self.tool_call_counts, retrieved_docids=self.retrieved_docids,
                result=self.result,
            )

    def to_result(self) -> AgentResult:
        return AgentResult(
            query_id=self.query_id, language=self.language, retrieved_docids=self.retrieved_docids,
            tool_call_counts=self.tool_call_counts, result=self.result, transcript=self.transcript,
            error=self.error,
        )


class InteractAgent:
    def __init__(
        self, search_index: SearchIndex | None = None, entity_graph: EntityGraph | None = None,
        ppr_graph: PPRGraph | None = None,
    ) -> None:
        # Passing in shared entity_graph / ppr_graph matters for
        # self-consistency: k concurrent agents share one loaded copy.
        self.index = search_index or SearchIndex()
        self.engine = CorpusInteractionEngine(self.index, entity_graph=entity_graph, ppr_graph=ppr_graph)
        self.client = make_client()
        self.roles = Roles(self.client, self.engine)
        self.gambit = QuestionsGambit(self.client, self.engine)

    def answer(self, query_id: str, query_text: str, language: str = "",
               checkpoint_path: str | None = None) -> AgentResult:
        self.engine.reset()
        ep = _Episode(query_id, language, checkpoint_path)
        debug(f"=== query {query_id} [{language}]: {query_text!r}")
        try:
            plan = self.roles.plan(query_text, ep.transcript)
            debug(f"planner plan: {plan[:500]}{'...' if len(plan) > 500 else ''}")
            ep.log(step("reasoning", plan, role="planner", model=config.planner_model))
            if config.gambit_enabled:
                self._seed_with_gambit(query_text, ep)
            for turn in range(config.max_turns):
                if self._turn(query_text, plan, turn, ep):
                    break
        except Exception as exc:  # noqa: BLE001 -- save the partial trace rather than losing it
            ep.error, entry = error_step(exc)
            ep.log(entry)
        return ep.to_result()

    def _seed_with_gambit(self, question: str, ep: _Episode) -> None:
        note, docids = self.gambit.run(question, ep.transcript)
        debug(f"gambit opening context: {(note or '(nothing found)')[:300]}")
        if note is None:
            return
        ep.scratchpad_log.append({"turn": 0, "note": note})  # the Reasoner reads it on turn 1
        if docids:
            ep.retrieved_docids.append(docids)
        ep.count("gambit")
        ep.log(step("reasoning", note, role="gambit", model=config.gambit_model))

    def _turn(self, question: str, plan: str, turn: int, ep: _Episode) -> bool:
        """One Reasoner -> Executor -> tools -> scratchpad round. Returns
        True once the episode has its final answer."""
        last_turn = turn == config.max_turns - 1
        debug(f"--- turn {turn + 1}/{config.max_turns}{' (final, must answer)' if last_turn else ''}")
        tried, graph_hint = ep.guard.tried_summary(), ep.guard.graph_search_hint()

        decision = self.roles.reason(question, plan, ep.scratchpad_log, tried, graph_hint,
                                     force_answer=last_turn, turn=turn + 1, transcript=ep.transcript)
        debug(f"reasoner decision: {decision['decision']} - {decision['analysis'][:300]}")
        ep.log(step("reasoning", decision["analysis"], role="reasoner", model=config.reasoner_model,
                    decision=decision))

        executed = self.roles.execute(question, decision["analysis"], tried, graph_hint,
                                      force_answer=last_turn, turn=turn + 1, transcript=ep.transcript)
        if executed.final_text is not None:
            final_answer = ensure_final_answer_format(executed.final_text)
            debug(f"final answer: {final_answer!r}")
            ep.log(step("output_text", final_answer, role="executor", model=config.executor_model))
            return True
        if not executed.tool_calls:
            debug("executor returned no tool calls and no final answer")
            ep.log(step("reasoning", "(Executor neither searched nor answered this turn)",
                        role="executor", model=config.executor_model))
            return False

        tool_results = self._run_tools(executed.tool_calls, ep)
        if last_turn:
            # tool_choice="none" should make this impossible, but not every
            # OpenAI-compatible server honours it -- never end with no answer.
            debug("executor searched anyway on the forced final turn -- falling back")
            ep.result.append(step("output_text", ensure_final_answer_format(""),
                                  role="executor", model=config.executor_model))
        else:
            note = self.roles.summarize_turn(question, decision["analysis"], tool_results,
                                             turn=turn + 1, transcript=ep.transcript)
            ep.scratchpad_log.append({"turn": turn + 1, "note": note})
            debug(f"scratchpad note: {note[:300]}{'...' if len(note) > 300 else ''}")
            ep.result.append(step("reasoning", note, role="executor", model=config.scratchpad_model))
        ep.checkpoint()
        return False

    def _run_tools(self, tool_calls: list[tuple[str, dict]], ep: _Episode) -> list[tuple[str, dict, str]]:
        results = []
        for name, args in tool_calls:
            ep.count(name)
            blocked = ep.guard.check(name, args) if name in RETRIEVAL_ACTIONS else None
            output, docids = (json.dumps({"error": blocked}), []) if blocked else dispatch(self.engine, name, args)
            if name in RETRIEVAL_ACTIONS:
                ep.retrieved_docids.append(docids)
            results.append((name, args, output))
            debug(f"executor {name}({args}) -> {output[:300]}{'...' if len(output) > 300 else ''}")
            ep.log(step("tool_call", output, tool_name=name, arguments=json.dumps(args, ensure_ascii=False),
                        role="executor", model=config.executor_model))
        return results
