"""Stage `kg`: per-chunk entities + triplets -> `entity_graph.jsonl`.

One line per chunk, keyed by the chunk's stable id (`store.chunk_uid`):

    {"doc_id": "41758__chunk_0001",
     "entities": [{"name": "Vikings", "type": "Team"}, ...],
     "triplets": [{"head": "Vikings", "relation": "aired on", "tail": "History"}, ...]}

This is the schema both consumers read: `entity_graph.py` (graph_search)
and the `linearrag` stage (whose entity/sentence nodes come from it).
(`concepts` / `tail_is_concept` are optional fields an external pipeline
may add; both readers accept them, this extractor just doesn't produce them.)

Two ways to get it:
- `--kg-import PATH`: adopt an externally-extracted file (validated against
  this store's chunk ids, then copied into place).
- default: LLM extraction over every chunk (`MAST_GRAPH_MODEL`, forced tool
  call so output is always valid JSON). Long chunks are split into
  overlapping windows first -- a single 8k-character wall of text yields
  fewer, worse relations than focused passages. Resumable: a chunk's line is
  written once all its windows are done (even if it found nothing), so the
  output file is its own progress log.

LLM extraction is noisy and non-exhaustive (no entity canonicalisation
beyond lowercasing downstream) -- treat graph hits as pointers to a chunk to
verify, not ground truth.
"""
from __future__ import annotations

import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm

from ..config import config, llm_headers
from ..store import StoreLayout, chunk_uid, iter_meta
from .common import log

DEFAULT_MAX_WINDOW_CHARS = 1500

EXTRACT_SYSTEM_PROMPT = """Extract the named entities (people, places, organizations, \
works, dates, events) in the passage below and the factual relations between them, by \
calling `extract_kg`. Only extract what the text explicitly states -- never infer, \
guess, or use outside knowledge. Use concise entity names exactly as they appear in the \
text, a short type for each entity (e.g. "Person", "Organization", "Place", "Date"), and \
short verb-phrase relations (e.g. "founded", "located in", "alumnus of", "CEO of"). If \
the passage states nothing useful, call `extract_kg` with empty lists.
"""

EXTRACT_TOOL = {
    "type": "function",
    "function": {
        "name": "extract_kg",
        "description": "Report the entities and factual entity relations found in the passage.",
        "parameters": {
            "type": "object",
            "properties": {
                "entities": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"name": {"type": "string"}, "type": {"type": "string"}},
                        "required": ["name"],
                    },
                },
                "triplets": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "head": {"type": "string"},
                            "relation": {"type": "string"},
                            "tail": {"type": "string"},
                        },
                        "required": ["head", "relation", "tail"],
                    },
                },
            },
            "required": ["entities", "triplets"],
        },
    },
}


def split_windows(text: str, max_chars: int) -> list[str]:
    """Word-level split of an over-long chunk into windows overlapping by
    1/8, so a relation straddling a split point isn't cut in half."""
    if len(text) <= max_chars:
        return [text]
    words = text.split()
    if not words:
        return []
    window = max(int(max_chars / max(len(text) / len(words), 1.0)), 20)
    step = max(window - window // 8, 1)
    out = []
    for start in range(0, len(words), step):
        out.append(" ".join(words[start:start + window]))
        if start + window >= len(words):
            break
    return out


def _clean(value) -> str | None:
    return value.strip() or None if isinstance(value, str) else None


def _extract_window(client, model: str, text: str, label: str) -> dict:
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": EXTRACT_SYSTEM_PROMPT},
                      {"role": "user", "content": text}],
            tools=[EXTRACT_TOOL],
            tool_choice={"type": "function", "function": {"name": "extract_kg"}},
            temperature=0.0,
            max_tokens=config.max_output_tokens,
        )
        calls = response.choices[0].message.tool_calls
        return json.loads(calls[0].function.arguments or "{}") if calls else {}
    except Exception as exc:  # noqa: BLE001 -- one bad window must not sink the batch
        tqdm.write(f"[ingest:kg] {label} failed: {exc!r}")
        return {}


def extract_chunk(client, model: str, uid: str, text: str, max_window_chars: int) -> dict:
    """All windows of one chunk -> one entity_graph.jsonl row (deduped)."""
    entities: dict[str, dict] = {}
    triplets: dict[tuple[str, str, str], dict] = {}
    windows = split_windows(text, max_window_chars)
    for i, window in enumerate(windows):
        label = uid if len(windows) == 1 else f"{uid} (window {i + 1}/{len(windows)})"
        out = _extract_window(client, model, window, label)
        for e in out.get("entities") or []:
            name = _clean(e.get("name")) if isinstance(e, dict) else None
            if name and name.lower() not in entities:
                entities[name.lower()] = {"name": name, "type": _clean(e.get("type")) or ""}
        for t in out.get("triplets") or []:
            if not isinstance(t, dict):
                continue
            h, r, tl = _clean(t.get("head")), _clean(t.get("relation")), _clean(t.get("tail"))
            if h and r and tl:
                triplets.setdefault((h.lower(), r.lower(), tl.lower()), {"head": h, "relation": r, "tail": tl})
    return {"doc_id": uid, "entities": list(entities.values()), "triplets": list(triplets.values())}


def _done_uids(path: str) -> set[str]:
    done: set[str] = set()
    if not os.path.exists(path):
        return done
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                done.add(json.loads(line)["doc_id"])
            except (json.JSONDecodeError, KeyError, TypeError):
                continue  # a torn last line from a crash -- that chunk just reruns
    return done


def _truncate_torn_tail(path: str) -> None:
    """Drop a partially-written final line left by a crash, so appending
    resumes on a clean line boundary."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return
    with open(path, "rb+") as f:
        end = f.seek(0, os.SEEK_END)
        f.seek(end - 1)
        if f.read(1) == b"\n":
            return
        # Scan backwards in blocks for the last newline (the file can be GBs).
        pos = end
        while pos > 0:
            start = max(0, pos - (1 << 20))
            f.seek(start)
            nl = f.read(pos - start).rfind(b"\n")
            if nl != -1:
                f.truncate(start + nl + 1)
                return
            pos = start
        f.truncate(0)


def import_kg(layout: StoreLayout, source: str) -> None:
    """Adopt an externally-built entity_graph.jsonl after checking its
    doc_ids actually line up with this store's chunking."""
    uids = {chunk_uid(m["docid"], m["chunk_id"]) for m in iter_meta(layout.meta)}
    total = matched = 0
    with open(source, encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            total += 1
            matched += row.get("doc_id") in uids
    if total == 0:
        raise SystemExit(f"[ingest:kg] {source} has no readable rows")
    log("kg", f"{matched:,}/{total:,} rows of {source} match this store's chunk ids")
    if matched / total < 0.9:
        log("kg", "WARNING: low overlap -- the KG was probably extracted from a different chunking "
                  "(MAST_CHUNK_CHARS/OVERLAP). graph_search still works per-document, but linearrag "
                  "only links rows whose chunk id exists here.")
    if os.path.abspath(source) != os.path.abspath(layout.entity_graph):
        shutil.copyfile(source, layout.entity_graph)
    layout.forget_stage("linearrag")
    layout.record_stage("kg", {"source": os.path.abspath(source), "rows": total, "rows_matching_chunks": matched})


def build_kg(
    layout: StoreLayout, limit: int | None = None, workers: int = 8, model: str | None = None,
    max_window_chars: int = DEFAULT_MAX_WINDOW_CHARS, fresh: bool = False,
) -> None:
    from openai import OpenAI

    if not os.path.exists(layout.meta):
        raise SystemExit("[ingest:kg] no meta.jsonl -- run the `chunks` stage first")
    if fresh and os.path.exists(layout.entity_graph):
        os.remove(layout.entity_graph)
    _truncate_torn_tail(layout.entity_graph)
    done = _done_uids(layout.entity_graph)

    pending = []
    for i, m in enumerate(iter_meta(layout.meta)):
        if limit is not None and i >= limit:
            break
        uid = chunk_uid(m["docid"], m["chunk_id"])
        if uid not in done:
            pending.append((uid, m["text"]))
    if not pending:
        log("kg", f"up to date ({len(done):,} chunks) -- skipping")
        return
    if done:
        log("kg", f"resuming: {len(done):,} chunks already extracted, {len(pending):,} to go")

    client = OpenAI(base_url=config.openai_base_url, api_key=config.openai_api_key,
                    timeout=config.request_timeout, max_retries=config.request_max_retries,
                    default_headers=llm_headers() or None)
    model = model or config.graph_model
    n_triplets = 0
    with open(layout.entity_graph, "a", encoding="utf-8") as out, \
            ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(extract_chunk, client, model, uid, text, max_window_chars)
                   for uid, text in pending]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="extracting KG", unit="chunk"):
            row = fut.result()
            n_triplets += len(row["triplets"])
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()

    layout.forget_stage("linearrag")
    layout.record_stage("kg", {"source": "llm", "model": model, "rows": len(done) + len(pending), "limit": limit})
    log("kg", f"{len(pending):,} chunks, {n_triplets:,} triplets -> {layout.entity_graph}")
