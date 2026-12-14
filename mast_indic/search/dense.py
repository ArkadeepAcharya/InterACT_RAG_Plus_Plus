"""Dense retrieval over the passage store: `SearchIndex` (chunk metadata +
memory-mapped passage matrix) and the `SearchHit` record every search tool
returns. Built by `python -m mast_indic.ingest chunks dense`; on-disk
layout: `mast_indic/store.py`.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass

import numpy as np

from ..config import config
from ..store import StoreLayout, load_meta
from ..vectors import embed_queries, load_matrix, matvec
from ..vectors import normalize as _normalize

EMBED_PATH_NAME = "embeddings.npy"
META_PATH_NAME = "meta.jsonl"

__all__ = ["EMBED_PATH_NAME", "META_PATH_NAME", "SearchHit", "SearchIndex"]


@dataclass
class SearchHit:
    docid: str
    url: str
    score: float
    snippet: str


class SearchIndex:
    """The passage store, loaded once per process and shared by every tool.

    `meta` is `meta.jsonl` (row i = chunk i); `matrix` is `embeddings.npy`,
    memory-mapped -- `linear_rag_search` reuses this same object for its
    passage nodes rather than loading the matrix again.
    """

    def __init__(self, layout: StoreLayout | None = None, mmap: bool = True) -> None:
        self.layout = layout or StoreLayout.default()
        if not os.path.exists(self.layout.embeddings) or not os.path.exists(self.layout.meta):
            raise FileNotFoundError(
                f"No index found at {self.layout.root}. Run `python -m mast_indic.ingest dense` first."
            )
        self.matrix = load_matrix(self.layout.embeddings, mmap=mmap)
        self.meta: list[dict] = load_meta(self.layout.meta)
        if len(self.meta) != self.matrix.shape[0]:
            raise ValueError(
                f"index/meta size mismatch: {self.matrix.shape[0]} vectors vs {len(self.meta)} "
                f"chunks in {self.layout.root} -- rerun `python -m mast_indic.ingest dense`."
            )
        built_with = (self.layout.stage("dense") or {}).get("embed_model")
        if built_with and built_with != config.embed_model:
            # Query vectors from a different model than the passages' are
            # silently meaningless -- dense/linear_rag_search would just
            # return noise -- so say so loudly.
            print(f"[index] WARNING: {self.layout.embeddings} was built with {built_with!r} but "
                  f"MAST_EMBED_MODEL={config.embed_model!r}; dense retrieval will be wrong.",
                  file=sys.stderr, flush=True)

    def dense_scores(self, query_text: str) -> np.ndarray:
        """Cosine similarity of every chunk to `query_text` (embedded as-is)."""
        qvec = _normalize(embed_queries([query_text]))[0]
        return matvec(self.matrix, qvec)

    def search(self, query: str, top_k: int = 5, snippet_max_words: int = 400) -> list[SearchHit]:
        scores = self.dense_scores(query)
        # rank chunks best-first, keep the best-scoring chunk per docid
        best_per_doc: dict[str, tuple[float, dict]] = {}
        for idx in np.argsort(-scores):
            m = self.meta[idx]
            score = float(scores[idx])
            if m["docid"] not in best_per_doc or score > best_per_doc[m["docid"]][0]:
                best_per_doc[m["docid"]] = (score, m)

        ranked = sorted(best_per_doc.items(), key=lambda kv: -kv[1][0])[:top_k]
        return [
            SearchHit(docid=docid, url=m["url"], score=score,
                      snippet=" ".join(m["text"].split()[:snippet_max_words]))
            for docid, (score, m) in ranked
        ]
