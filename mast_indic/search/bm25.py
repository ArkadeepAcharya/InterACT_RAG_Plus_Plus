"""BM25 inverted index over the passage store (`meta.jsonl`).

Backs `exact_search` (Okapi BM25 ranking), `boolean_search` (postings set
logic) and `ripgrep_search`'s prefilter. Built once by
`python -m mast_indic.ingest bm25` and cached to `inverted_index.pkl`; the
engine loads that cache, or builds it on first use if it's missing/stale
(`load_or_build`). The cache self-invalidates when `meta.jsonl`'s mtime or
chunk count changes, e.g. after re-chunking.

BM25 rather than a naive keyword count: term-frequency saturation (repeating
one term stops adding score linearly) plus document-length normalisation and
IDF -- which is what stops a long dictionary-style chunk repeating one
common word from outranking a chunk that genuinely covers several
distinguishing terms.
"""
from __future__ import annotations

import math
import os
import pickle
import threading
import re
from collections import Counter, defaultdict
from typing import Iterable

import numpy as np

# Standard Okapi BM25 parameters (Robertson & Zaragoza, 2009 defaults).
BM25_K1 = 1.5
BM25_B = 0.75


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


# Process-wide cache for load_or_build (see there).
_SHARED: dict[str, "BM25Index"] = {}
_SHARED_LOCK = threading.Lock()

class BM25Index:
    def __init__(
        self, postings: dict[str, dict[int, int]], doc_freq: dict[str, int],
        doc_lens: np.ndarray, num_docs: int, avg_doc_len: float,
    ) -> None:
        self.postings = postings
        self.doc_freq = doc_freq
        self.doc_lens = doc_lens
        self.num_docs = num_docs
        self.avg_doc_len = avg_doc_len

    # -- build / persist -----------------------------------------------------

    @classmethod
    def build(cls, texts: Iterable[str], num_docs: int | None = None) -> "BM25Index":
        """One tokenisation pass over every chunk -> term -> {chunk_idx: tf}."""
        postings: dict[str, dict[int, int]] = defaultdict(dict)
        doc_freq: dict[str, int] = defaultdict(int)
        lens: list[int] = []
        for i, text in enumerate(texts):
            tokens = tokenize(text)
            lens.append(len(tokens))
            for term, tf in Counter(tokens).items():
                postings[term][i] = tf
                doc_freq[term] += 1
        doc_lens = np.asarray(lens, dtype=np.float64)
        n = len(lens)
        if num_docs is not None and num_docs != n:
            raise ValueError(f"expected {num_docs} docs, tokenised {n}")
        return cls(postings, doc_freq, doc_lens, n, float(doc_lens.mean()) if n else 0.0)

    def save(self, cache_path: str, meta_path: str) -> None:
        """Atomic write (tmp + rename) so a crash can't leave a truncated cache."""
        payload = {
            "meta_mtime": os.path.getmtime(meta_path),
            "num_docs": self.num_docs,
            "postings": self.postings,
            "doc_freq": self.doc_freq,
            "doc_lens": self.doc_lens,
            "avg_doc_len": self.avg_doc_len,
        }
        tmp = f"{cache_path}.{os.getpid()}.{threading.get_ident()}.tmp"
        with open(tmp, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, cache_path)

    @classmethod
    def load(cls, cache_path: str, meta_path: str, num_docs: int) -> "BM25Index | None":
        """The cached index if it still matches `meta_path` (same mtime and
        chunk count), else None -- including on a corrupt/truncated file,
        which should fall back to rebuilding rather than crash."""
        if not os.path.exists(cache_path):
            return None
        try:
            with open(cache_path, "rb") as f:
                c = pickle.load(f)
        except Exception:  # noqa: BLE001
            return None
        if c.get("meta_mtime") != os.path.getmtime(meta_path) or c.get("num_docs") != num_docs:
            return None
        return cls(c["postings"], c["doc_freq"], c["doc_lens"], c["num_docs"], c["avg_doc_len"])

    @classmethod
    def load_or_build(cls, cache_path: str, meta_path: str, texts: list[str]) -> "BM25Index":
        """Loaded (or built) once per process and shared: every engine --
        e.g. one per worker thread -- gets the same read-only index instead
        of each loading its own copy or racing to rebuild/save the cache."""
        key = os.path.abspath(cache_path)
        with _SHARED_LOCK:
            index = _SHARED.get(key)
            if index is None or index.num_docs != len(texts):
                index = cls.load(cache_path, meta_path, len(texts))
                if index is None:
                    index = cls.build(texts)
                    index.save(cache_path, meta_path)
                _SHARED[key] = index
            return index

    # -- query ---------------------------------------------------------------

    def scores(self, keywords: str, k1: float = BM25_K1, b: float = BM25_B) -> np.ndarray:
        """Raw Okapi BM25 score of every chunk for `keywords`."""
        scores = np.zeros(self.num_docs, dtype=np.float64)
        terms = set(tokenize(keywords))
        if not terms or not self.num_docs:
            return scores
        for term in terms:
            postings = self.postings.get(term)
            if not postings:
                continue
            df = self.doc_freq[term]
            idf = math.log(1.0 + (self.num_docs - df + 0.5) / (df + 0.5))
            if idf <= 0:
                continue
            for doc_idx, tf in postings.items():
                norm_len = (self.doc_lens[doc_idx] / self.avg_doc_len) if self.avg_doc_len else 0.0
                scores[doc_idx] += idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * norm_len))
        return scores

    def docs_with(self, word: str) -> set[int]:
        """Chunk indices containing a single (already lowercased) word."""
        return set(self.postings.get(word, {}).keys())
