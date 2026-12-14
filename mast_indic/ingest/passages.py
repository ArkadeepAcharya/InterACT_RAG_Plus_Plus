"""Stages `chunks`, `dense`, `bm25`: the passage store every tool reads.

- chunks: stream the corpus, split each document into overlapping character
  windows (`MAST_CHUNK_CHARS` / `MAST_CHUNK_OVERLAP_CHARS`) -> `meta.jsonl`.
  Written to a temp file and renamed, so a half-written passage store never
  exists. Cheap (no model calls), so it isn't resumable -- it just reruns.
- dense: embed every `meta.jsonl` row -> `embeddings.npy` (L2-normalised;
  float32, or float16 with `--dtype float16` for half the disk/RAM).
  Resumable from the last completed batch.
- bm25: tokenise every row once -> `inverted_index.pkl`.

Changing chunking invalidates everything downstream (vectors, BM25, the KG's
chunk ids, LinearRAG's passage nodes), so `chunks` refuses to silently
re-chunk over an existing store with different settings -- pass `--fresh`.
"""
from __future__ import annotations

import itertools
import json
import os

from ..search.bm25 import BM25Index
from ..config import config
from ..corpus import chunk_text, iter_corpus
from ..store import StoreLayout, iter_meta
from ..vectors import num_rows
from .common import embed_to_file, log

DOWNSTREAM_OF_CHUNKS = ("dense", "bm25", "kg", "linearrag")


def _chunk_settings(limit: int | None) -> dict:
    return {
        "corpus_dataset": config.corpus_dataset,
        "chunk_chars": config.chunk_chars,
        "chunk_overlap_chars": config.chunk_overlap_chars,
        "limit": limit,
    }


def _same(recorded: dict, wanted: dict) -> bool:
    return all(recorded.get(k) == v for k, v in wanted.items())


def count_chunks(layout: StoreLayout) -> int:
    with open(layout.meta, "rb") as f:
        return sum(1 for line in f if line.strip())


def build_chunks(layout: StoreLayout, limit: int | None = None, fresh: bool = False) -> int:
    wanted = _chunk_settings(limit)
    if os.path.exists(layout.meta) and not fresh:
        recorded = layout.stage("chunks")
        if recorded and _same(recorded, wanted):
            n = count_chunks(layout)
            log("chunks", f"up to date ({n:,} chunks) -- skipping")
            return n
        raise SystemExit(
            f"[ingest:chunks] {layout.meta} already exists but was built with different (or "
            f"unrecorded) settings: {recorded or 'no manifest'} vs {wanted}. Re-chunking "
            "invalidates every downstream artifact; rerun with --fresh to do it anyway."
        )

    os.makedirs(layout.root, exist_ok=True)
    tmp = layout.meta + ".tmp"
    n_docs = n_chunks = 0
    with open(tmp, "w", encoding="utf-8") as f:
        for doc in iter_corpus(limit=limit):
            n_docs += 1
            for ci, chunk in enumerate(chunk_text(doc["text"], config.chunk_chars, config.chunk_overlap_chars)):
                f.write(json.dumps(
                    {"docid": doc["docid"], "chunk_id": ci, "url": doc["url"], "text": chunk},
                    ensure_ascii=False,
                ) + "\n")
                n_chunks += 1
    if n_chunks == 0:
        os.remove(tmp)
        raise SystemExit("[ingest:chunks] corpus produced no chunks -- check MAST_CORPUS_DATASET / --limit")
    os.replace(tmp, layout.meta)

    for stage in DOWNSTREAM_OF_CHUNKS:
        layout.forget_stage(stage)
    layout.record_stage("chunks", {**wanted, "num_docs": n_docs, "num_chunks": n_chunks})
    log("chunks", f"{n_docs:,} docs -> {n_chunks:,} chunks -> {layout.meta}")
    return n_chunks


def build_dense(
    layout: StoreLayout, batch_size: int = 32, workers: int = 4,
    dtype: str = "float32", fresh: bool = False,
) -> None:
    if not os.path.exists(layout.meta):
        raise SystemExit("[ingest:dense] no meta.jsonl -- run the `chunks` stage first")
    total = count_chunks(layout)
    recorded = layout.stage("dense")
    if (not fresh and os.path.exists(layout.embeddings) and num_rows(layout.embeddings) == total
            and not os.path.exists(layout.embeddings + ".partial")):
        if recorded is None or recorded.get("embed_model") in (None, config.embed_model):
            log("dense", f"up to date ({total:,} vectors) -- skipping")
            return
        raise SystemExit(
            f"[ingest:dense] embeddings.npy was built with {recorded.get('embed_model')!r}, "
            f"but MAST_EMBED_MODEL is {config.embed_model!r}; rerun with --fresh to re-embed."
        )

    def texts_from(start: int):
        return (m["text"] for m in itertools.islice(iter_meta(layout.meta), start, None))

    rows, dim = embed_to_file(
        "dense", layout.embeddings, total, texts_from,
        batch_size=batch_size, workers=workers, dtype=dtype, fresh=fresh, desc="passages",
    )
    layout.forget_stage("linearrag")  # its passage nodes are these rows
    layout.record_stage("dense", {"embed_model": config.embed_model, "num_vectors": rows, "dim": dim, "dtype": dtype})
    log("dense", f"{rows:,} x {dim} ({dtype}) -> {layout.embeddings}")


def build_bm25(layout: StoreLayout, fresh: bool = False) -> None:
    if not os.path.exists(layout.meta):
        raise SystemExit("[ingest:bm25] no meta.jsonl -- run the `chunks` stage first")
    total = count_chunks(layout)
    if not fresh and BM25Index.load(layout.bm25, layout.meta, total) is not None:
        log("bm25", f"up to date ({total:,} chunks) -- skipping")
        return
    index = BM25Index.build((m["text"] for m in iter_meta(layout.meta)), num_docs=total)
    index.save(layout.bm25, layout.meta)
    layout.record_stage("bm25", {"num_docs": index.num_docs, "vocab_size": len(index.postings)})
    log("bm25", f"{index.num_docs:,} chunks, {len(index.postings):,} terms -> {layout.bm25}")
