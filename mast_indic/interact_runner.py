"""CLI: run the Interact-RAG-style agent (`interact_agent.py`) over a
language's queries, write submission JSONL.

Output: runs/{chat_model}/interact_{language}.jsonl -- same record shape as
`runner.py` (`{query_id, language, retriever, llm, tool_call_counts,
retrieved_docids, result}`), so it drops straight into `mast_indic/eval.py`
unchanged. `retriever` is tagged `interact-rag/{embed_model}` to distinguish
these runs from plain single-`search`-tool runs when comparing summaries.
"""
from __future__ import annotations

import argparse
import json
import os

from tqdm import tqdm

from .config import INDIC_LANGUAGES, config
from .agents import InteractAgent, answer_self_consistent
from .search import EntityGraph, PPRGraph, SearchIndex
from .parallel import default_workers, imap_completed, per_thread
from .queries import load_queries


def _load_completed_query_ids(out_path: str) -> set[str]:
    """Query IDs that already have a written record in `out_path` from a
    prior run -- `--resume` skips these instead of re-running them.

    A record here means that query reached a terminal state last time
    (a real success, or a caught/recorded error) -- redoing recorded errors
    is a different feature (retry-failed-only), not plain resume. A query
    that was still in progress when the process was killed (frozen, OOM,
    Ctrl+C) has no record here at all -- it wasn't written until its whole
    try/except block completed -- so it's simply re-run from scratch, same
    as any other not-yet-attempted query; its leftover checkpoint file (if
    any) is harmless and just gets overwritten.
    """
    completed: set[str] = set()
    if not os.path.exists(out_path):
        return completed
    with open(out_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue  # a truncated last line from a mid-write kill -- treat as not completed
            qid = record.get("query_id")
            if qid:
                completed.add(qid)
    return completed


def run_language(
    language: str, limit: int | None = None, save_transcripts: bool = False,
    resume: bool = False, workers: int | None = None,
) -> str:
    queries = load_queries(language)
    if limit is not None:
        queries = queries[:limit]

    out_dir = os.path.join(config.runs_dir, config.chat_model)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"interact_{language}.jsonl")

    file_mode = "w"
    if resume:
        completed = _load_completed_query_ids(out_path)
        if completed:
            before = len(queries)
            queries = [q for q in queries if q.qid not in completed]
            print(
                f"[resume] {out_path}: {len(completed)} already-completed quer"
                f"{'y' if len(completed) == 1 else 'ies'} found, skipping "
                f"{before - len(queries)}, {len(queries)} remaining"
            )
            file_mode = "a"

    if not queries:
        print(f"[resume] nothing left to run for {language} -> {out_path}")
        return out_path

    search_index = SearchIndex()
    # Loaded once for the whole language run and shared everywhere below --
    # PPRGraph holds tens of GB of LinearRAG entity/sentence embeddings, so
    # constructing a fresh one per query (or per self-consistency attempt)
    # would reload that every time instead of once.
    shared_ppr_graph = PPRGraph(search_index=search_index)
    k = config.self_consistency_k
    if k > 1:
        # Parsed once and shared across every query's k attempts below,
        # rather than each of k*len(queries) InteractAgent instances
        # re-reading and re-parsing entity_graph.jsonl on its own.
        shared_entity_graph = EntityGraph()
    else:
        get_agent = per_thread(
            lambda: InteractAgent(search_index=search_index, ppr_graph=shared_ppr_graph))
    # Per-query checkpoint files: InteractAgent.answer() overwrites
    # checkpoint_path with the trajectory-so-far (scratchpad included)
    # after every turn, so a hard crash/kill mid-query -- not just the
    # exceptions caught below and inside answer() itself -- still leaves
    # the latest completed turn on disk. Removed once a query's real
    # record lands in out_path; left behind otherwise for postmortem.
    checkpoint_dir = os.path.join(out_dir, "checkpoints", language)
    os.makedirs(checkpoint_dir, exist_ok=True)

    def answer_one(q):
        """-> (record, error message or None, checkpoint files to clear). Never raises."""
        checkpoint_path = os.path.join(checkpoint_dir, f"{q.qid}.json")
        try:
            # answer()/answer_self_consistent() catch mid-run failures
            # (timeouts, connection drops, 5xx) and return whatever
            # partial trace they gathered rather than raising -- this
            # except is now only a last-resort safety net for something
            # unexpected outside that (e.g. a bug in our own code
            # before any LLM call).
            if k > 1:
                data = answer_self_consistent(
                    search_index, q.qid, q.query, q.language, k,
                    entity_graph=shared_entity_graph, ppr_graph=shared_ppr_graph,
                    checkpoint_dir=checkpoint_dir,
                )
            else:
                agent_result = get_agent().answer(
                    q.qid, q.query, language=q.language, checkpoint_path=checkpoint_path,
                )
                data = {
                    "query_id": agent_result.query_id,
                    "language": agent_result.language,
                    "tool_call_counts": agent_result.tool_call_counts,
                    "retrieved_docids": agent_result.retrieved_docids,
                    "result": agent_result.result,
                    "error": agent_result.error,
                }
                if save_transcripts:
                    data["transcript"] = agent_result.transcript
        except Exception as exc:  # noqa: BLE001 -- one bad query must not sink the batch
            record = {
                "query_id": q.qid,
                "language": q.language,
                "retriever": f"interact-rag/{config.embed_model}",
                "llm": config.chat_model,
                "tool_call_counts": {},
                "retrieved_docids": [],
                "result": [],
                "error": repr(exc),
            }
            return record, f"{q.qid} failed after retries: {exc!r}", []

        err = None
        record = {
            "query_id": data["query_id"],
            "language": data["language"],
            "retriever": f"interact-rag/{config.embed_model}",
            "llm": config.chat_model,
            "tool_call_counts": data["tool_call_counts"],
            "retrieved_docids": data["retrieved_docids"],
            "result": data["result"],
        }
        if data.get("error"):
            record["error"] = data["error"]
            err = f"{q.qid} failed mid-run (partial trace saved): {data['error']}"
        if "self_consistency" in data:
            record["self_consistency"] = data["self_consistency"]
        if "transcript" in data:
            record["transcript"] = data["transcript"]
        checkpoints_to_clear = (
            [os.path.join(checkpoint_dir, f"{q.qid}__attempt{i}.json") for i in range(k)]
            if k > 1 else [checkpoint_path]
        )
        return record, err, checkpoints_to_clear

    num_failed = 0
    workers = workers or default_workers()
    with open(out_path, file_mode, encoding="utf-8") as f:
        for record, err, checkpoints_to_clear in imap_completed(
                answer_one, queries, workers, desc=f"answering [interact/{language}]"):
            if err:
                num_failed += 1
                tqdm.write(f"[error] {err}")
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            # Only once the real record is on disk -- see the checkpoint note above.
            for path in checkpoints_to_clear:
                try:
                    os.remove(path)
                except OSError:
                    pass  # nothing was ever written (e.g. failed before the planner call) -- fine

    print(f"Wrote {len(queries)} records ({num_failed} failed) -> {out_path}")
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--language", choices=INDIC_LANGUAGES + ["all"], default="hi")
    parser.add_argument("--limit", type=int, default=None, help="only run first N queries (dev/testing)")
    parser.add_argument("--save-transcripts", action="store_true")
    parser.add_argument("--debug", action="store_true",
                         help="print each turn's reasoning/tool-calls/answer to stderr")
    parser.add_argument(
        "--resume", action="store_true",
        help="skip query IDs already present in runs/{chat_model}/interact_{language}.jsonl "
             "from a prior (interrupted) run, appending new records instead of overwriting. "
             "Without this flag, a run always starts fresh and overwrites that file.",
    )
    parser.add_argument("--workers", type=int, default=None,
                        help="queries answered concurrently (default: $MAST_WORKERS or 1)")
    args = parser.parse_args()

    if args.debug:
        config.debug = True

    langs = INDIC_LANGUAGES if args.language == "all" else [args.language]
    for lang in langs:
        run_language(lang, limit=args.limit, save_transcripts=args.save_transcripts, resume=args.resume,
                     workers=args.workers)
