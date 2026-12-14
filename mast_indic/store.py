"""On-disk layout of the retrieval store -- the one place that knows where
every ingested artifact lives.

Everything is rooted at `MAST_INDEX_DIR` (default `index_store/`):

    index_store/
      manifest.json             what each ingest stage built, with which settings
      meta.jsonl                THE passage store: one chunk per line
                                {docid, chunk_id, url, text}; row i is passage i
                                for every tool below
      embeddings.npy            [|P|, d] dense passage vectors (semantic_search,
                                weighted_fusion, and LinearRAG's passage nodes)
      inverted_index.pkl        BM25 postings (exact/boolean/ripgrep prefilter)
      entity_graph.jsonl        per-chunk entities + triplets (graph_search, and
                                the input LinearRAG's graph is built from)
      linearrag/
        graph_store/            passage/entity/sentence graph + derived caches
        entity_embeddings.npy   [|E|, d]
        sentence_embeddings.npy [|S|, d]

The key property is that *all* tools share one chunking and one passage
matrix: LinearRAG's passage nodes are exactly `meta.jsonl`'s rows and reuse
`embeddings.npy`, instead of a second chunked `corpus.jsonl` with its own
passage embeddings.

Chunks are addressed two ways: by row index (fast, used internally), and by
a stable string id `"{docid}__chunk_{NNNN}"` (1-indexed), which is what
`entity_graph.jsonl` and LinearRAG's passage nodes use -- see `chunk_uid` /
`parse_chunk_uid`.

The older `MAST_PPR_*` variables still work: if they're set they point
`linear_rag_search` at an externally-built graph instead (see
`linearrag_paths`).
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterator

from .config import config

_CHUNK_UID_RE = re.compile(r"^(.*)__chunk_(\d+)$")


def chunk_uid(docid: str, chunk_id: int) -> str:
    """Stable string id for a chunk: `"{docid}__chunk_{NNNN}"`, 1-indexed
    (chunk_id 0 -> `__chunk_0001`), matching the convention external KG
    extraction pipelines already use."""
    return f"{docid}__chunk_{chunk_id + 1:04d}"


def parse_chunk_uid(uid) -> tuple[str, int]:
    """Inverse of `chunk_uid` -> (docid, 0-indexed chunk_id). A bare id
    without the `__chunk_` suffix is treated as chunk 0 of that doc."""
    if not isinstance(uid, str):
        return "", 0
    match = _CHUNK_UID_RE.match(uid)
    if not match:
        return uid, 0
    return match.group(1), max(int(match.group(2)) - 1, 0)


@dataclass(frozen=True)
class StoreLayout:
    root: str

    @classmethod
    def default(cls) -> "StoreLayout":
        return cls(config.index_dir)

    def _p(self, *parts: str) -> str:
        return os.path.join(self.root, *parts)

    @property
    def manifest(self) -> str:
        return self._p("manifest.json")

    @property
    def meta(self) -> str:
        return self._p("meta.jsonl")

    @property
    def embeddings(self) -> str:
        return self._p("embeddings.npy")

    @property
    def bm25(self) -> str:
        return self._p("inverted_index.pkl")

    @property
    def entity_graph(self) -> str:
        return self._p("entity_graph.jsonl")

    @property
    def entity_graph_progress(self) -> str:
        return self._p("entity_graph.progress.jsonl")

    @property
    def linearrag_dir(self) -> str:
        return self._p("linearrag")

    @property
    def graph_store(self) -> str:
        return self._p("linearrag", "graph_store")

    @property
    def entity_embeddings(self) -> str:
        return self._p("linearrag", "entity_embeddings.npy")

    @property
    def sentence_embeddings(self) -> str:
        return self._p("linearrag", "sentence_embeddings.npy")

    # -- manifest ------------------------------------------------------------

    def read_manifest(self) -> dict:
        if not os.path.exists(self.manifest):
            return {"stages": {}}
        with open(self.manifest, encoding="utf-8") as f:
            data = json.load(f)
        if "stages" not in data:
            # Pre-`ingest` manifest (flat keys written by the old index
            # builder) -- that build is the chunks+dense stages.
            data = {"stages": {"chunks": dict(data), "dense": dict(data)}}
        return data

    def stage(self, name: str) -> dict | None:
        return self.read_manifest()["stages"].get(name)

    def record_stage(self, name: str, info: dict) -> None:
        data = self.read_manifest()
        data["stages"][name] = {**info, "completed_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        os.makedirs(self.root, exist_ok=True)
        tmp = self.manifest + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, self.manifest)

    def forget_stage(self, name: str) -> None:
        data = self.read_manifest()
        if data["stages"].pop(name, None) is not None:
            with open(self.manifest, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)


def iter_meta(path: str) -> Iterator[dict]:
    """Yields `meta.jsonl` rows in order."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_meta(path: str) -> list[dict]:
    return list(iter_meta(path))


@dataclass(frozen=True)
class LinearRAGPaths:
    """Where `linear_rag_search`'s artifacts are, and whether its passage
    nodes are this store's own `meta.jsonl` rows (`shares_passages`) -- in
    which case the passage matrix/texts are reused from `SearchIndex`
    rather than loaded a second time."""
    graph_store: str
    entity_embeddings: str
    sentence_embeddings: str
    shares_passages: bool
    corpus: str | None = None              # external mode only
    passage_embeddings: str | None = None  # external mode only
    meta: str | None = None                # external mode only

    def missing(self) -> list[str]:
        required = [self.graph_store, self.entity_embeddings, self.sentence_embeddings]
        if not self.shares_passages:
            required += [self.corpus or "", self.passage_embeddings or ""]
        return [p or "(unset)" for p in required if not p or not os.path.exists(p)]


def linearrag_paths(layout: StoreLayout | None = None) -> LinearRAGPaths:
    """`MAST_PPR_GRAPH_STORE` set -> the legacy externally-built graph
    (`MAST_PPR_ENTITY_EMBEDDINGS`, `MAST_PPR_SENTENCE_EMBEDDINGS`,
    `MAST_PPR_CORPUS`, optional `MAST_PPR_PASSAGE_EMBEDDINGS`/`MAST_PPR_META`).
    Otherwise -> the store's own `linearrag/` built by
    `python -m mast_indic.ingest linearrag`."""
    layout = layout or StoreLayout.default()
    external = os.environ.get("MAST_PPR_GRAPH_STORE", "")
    if external:
        return LinearRAGPaths(
            graph_store=external,
            entity_embeddings=os.environ.get("MAST_PPR_ENTITY_EMBEDDINGS", ""),
            sentence_embeddings=os.environ.get("MAST_PPR_SENTENCE_EMBEDDINGS", ""),
            shares_passages=False,
            corpus=os.environ.get("MAST_PPR_CORPUS", ""),
            passage_embeddings=os.environ.get("MAST_PPR_PASSAGE_EMBEDDINGS") or layout.embeddings,
            meta=os.environ.get("MAST_PPR_META") or layout.meta,
        )
    return LinearRAGPaths(
        graph_store=layout.graph_store,
        entity_embeddings=layout.entity_embeddings,
        sentence_embeddings=layout.sentence_embeddings,
        shares_passages=True,
    )
