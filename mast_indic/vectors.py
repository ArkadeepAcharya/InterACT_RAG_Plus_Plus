"""Embedding-vector plumbing shared by every ingestion stage and every loader.

One place for the three things every vector store in this project needs --
dense passages (`semantic_search`), and LinearRAG's entity / sentence
vectors (`linear_rag_search`) all go through here:

1. **Embedding** -- `embed_texts` (one request) and `embed_stream` (many
   batches, several requests in flight, results kept in input order).
2. **Writing** -- `VectorWriter`: append-only and resumable. Batches are
   streamed into a raw `<name>.partial` file, so resuming is just "how many
   rows are on disk", and the finished `.npy` is written exactly once at the
   end. (The old index builder re-normalised and re-saved the *whole* matrix
   every 2000 chunks -- quadratic I/O, several TB of writes on the full
   corpus -- and LinearRAG's embedding script held every vector in RAM until
   the end with no resume at all.)
3. **Reading / scoring** -- `load_matrix` memory-maps the `.npy` instead of
   reading it into RAM, so several components can share one copy through the
   OS page cache, and `matvec` scores a query against a matrix block by
   block, which is what makes float16 storage (half the disk and RAM)
   practical: numpy would otherwise silently upcast the *entire* float16
   matrix to a float32 temporary on every query.
"""
from __future__ import annotations

import json
import os
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Iterable, Iterator

import httpx
import numpy as np

from .config import config

EMBED_MAX_RETRIES = 5
SUPPORTED_DTYPES = ("float32", "float16")
_SCORE_BLOCK_ROWS = 65_536


# -- embedding ---------------------------------------------------------------

_LOCAL_MODELS: dict = {}
_LOCAL_LOCK = __import__("threading").Lock()


def _local_model(name: str):
    """Lazily load (once per process) a sentence-transformers model, e.g.
    `MongoDB/mdbr-leaf-ir`, for `MAST_EMBED_BACKEND=local`."""
    with _LOCAL_LOCK:
        if name not in _LOCAL_MODELS:
            from sentence_transformers import SentenceTransformer
            _LOCAL_MODELS[name] = SentenceTransformer(name, device=config.embed_device or None)
        return _LOCAL_MODELS[name]


def _embed_local(texts: list[str], model: str, is_query: bool) -> np.ndarray:
    m = _local_model(model)
    with _LOCAL_LOCK:  # one forward pass at a time; embed_stream's threads just queue
        prompt = "query" if is_query and "query" in (m.prompts or {}) else None
        return np.asarray(m.encode(texts, prompt_name=prompt, batch_size=64,
                                   convert_to_numpy=True), dtype=np.float32)


def embed_queries(texts: list[str], model: str | None = None) -> np.ndarray:
    """Embed search *queries*. Same as `embed_texts` except a local model's
    query prompt (e.g. leaf-ir's "Represent this sentence for searching
    relevant passages: ") is applied -- documents are stored without one."""
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    if config.embed_backend == "local":
        return _embed_local(texts, model or config.embed_model, is_query=True)
    return embed_texts(texts, model)


def embed_texts(texts: list[str], model: str | None = None) -> np.ndarray:
    """Batch-embed documents: in-process via sentence-transformers when
    `MAST_EMBED_BACKEND=local`, otherwise via an OpenAI-compatible
    /embeddings endpoint (Ollama, vLLM, TEI, ...). Returns raw
    (un-normalised) float32 vectors.

    Retries on transient connection drops and 5xx -- a remote server can be
    healthy yet still refuse an occasional connection over a long run.
    """
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    if config.embed_backend == "local":
        return _embed_local(texts, model or config.embed_model, is_query=False)
    payload = {"model": model or config.embed_model, "input": texts}
    headers = {"Authorization": f"Bearer {config.embed_api_key}"}
    for attempt in range(EMBED_MAX_RETRIES):
        try:
            resp = httpx.post(
                f"{config.embed_base_url}/embeddings",
                json=payload, headers=headers, timeout=120.0,
            )
            resp.raise_for_status()
            break
        except httpx.TransportError as exc:
            if attempt == EMBED_MAX_RETRIES - 1:
                raise
            _backoff(attempt, exc)
        except httpx.HTTPStatusError as exc:
            print(f"embed server error {exc.response.status_code}: {exc.response.text[:2000]}")
            if attempt == EMBED_MAX_RETRIES - 1 or exc.response.status_code < 500:
                raise
            _backoff(attempt, exc)
    ranked = sorted(resp.json()["data"], key=lambda row: row["index"])
    return np.array([row["embedding"] for row in ranked], dtype=np.float32)


def _backoff(attempt: int, exc: Exception) -> None:
    wait = 2 ** attempt
    print(f"embed request failed ({exc!r}), retrying in {wait}s [{attempt + 1}/{EMBED_MAX_RETRIES}]...")
    time.sleep(wait)


def embed_stream(
    texts: Iterable[str], batch_size: int = 32, workers: int = 1,
) -> Iterator[tuple[int, np.ndarray]]:
    """Embeds `texts` in batches, keeping up to `workers` requests in flight,
    and yields `(num_texts, vectors)` per batch **in input order** -- so the
    caller can append straight to a `VectorWriter` and row i of the output
    always corresponds to text i. `workers=1` is plain sequential batching.
    """
    def batches() -> Iterator[list[str]]:
        batch: list[str] = []
        for t in texts:
            batch.append(t)
            if len(batch) >= batch_size:
                yield batch
                batch = []
        if batch:
            yield batch

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        in_flight: deque = deque()
        for batch in batches():
            in_flight.append((len(batch), pool.submit(embed_texts, batch)))
            if len(in_flight) >= max(1, workers):
                n, fut = in_flight.popleft()
                yield n, fut.result()
        while in_flight:
            n, fut = in_flight.popleft()
            yield n, fut.result()


def normalize(mat: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalisation (zero rows left as zero)."""
    mat = np.asarray(mat, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


# -- writing -----------------------------------------------------------------

class VectorWriter:
    """Resumable, append-only writer for one `[N, d]` embedding matrix.

    Rows are L2-normalised and appended as raw float32 to `<path>.partial`
    (dimension recorded in `<path>.partial.json`). `rows_done` is derived from
    the partial file's size, so a crash -- even mid-write -- resumes from the
    last complete row with no separate bookkeeping. `finalize()` streams the
    partial file into `<path>` (a normal `.npy`, cast to `dtype`) in blocks,
    then deletes the partial file.
    """

    def __init__(self, path: str, resume: bool = True) -> None:
        self.path = path
        self.partial_path = path + ".partial"
        self.info_path = path + ".partial.json"
        self.dim: int | None = None
        if not resume:
            for p in (self.partial_path, self.info_path):
                if os.path.exists(p):
                    os.remove(p)
        if os.path.exists(self.info_path):
            with open(self.info_path, encoding="utf-8") as f:
                self.dim = int(json.load(f)["dim"])
            self._truncate_to_whole_rows()

    @property
    def rows_done(self) -> int:
        if self.dim is None or not os.path.exists(self.partial_path):
            return 0
        return os.path.getsize(self.partial_path) // (self.dim * 4)

    def _truncate_to_whole_rows(self) -> None:
        if os.path.exists(self.partial_path):
            whole = self.rows_done * self.dim * 4
            if os.path.getsize(self.partial_path) != whole:
                with open(self.partial_path, "r+b") as f:
                    f.truncate(whole)

    def seed_from(self, matrix: np.ndarray, block_rows: int = _SCORE_BLOCK_ROWS) -> None:
        """Start the partial file from an existing (already-normalised)
        matrix's rows, block by block -- used to resume a build that
        predates this writer without reading the whole matrix into RAM."""
        for start in range(0, matrix.shape[0], block_rows):
            self.append(matrix[start:start + block_rows], already_normalized=True)

    def append(self, vecs: np.ndarray, already_normalized: bool = False) -> None:
        if len(vecs) == 0:
            return
        vecs = np.asarray(vecs, dtype=np.float32)
        if not already_normalized:
            vecs = normalize(vecs)
        if self.dim is None:
            self.dim = int(vecs.shape[1])
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            with open(self.info_path, "w", encoding="utf-8") as f:
                json.dump({"dim": self.dim}, f)
        elif vecs.shape[1] != self.dim:
            raise ValueError(f"{self.path}: got {vecs.shape[1]}-dim vectors, expected {self.dim}")
        with open(self.partial_path, "ab") as f:
            f.write(np.ascontiguousarray(vecs).tobytes())

    def finalize(self, dtype: str = "float32", block_rows: int = _SCORE_BLOCK_ROWS) -> tuple[int, int]:
        """Writes `<path>` from the partial file and removes it. Returns
        (rows, dim)."""
        if dtype not in SUPPORTED_DTYPES:
            raise ValueError(f"dtype must be one of {SUPPORTED_DTYPES}, got {dtype!r}")
        n = self.rows_done
        if n == 0 or self.dim is None:
            raise RuntimeError(f"{self.path}: nothing was embedded")
        src = np.memmap(self.partial_path, dtype=np.float32, mode="r", shape=(n, self.dim))
        tmp = self.path + ".tmp.npy"
        out = np.lib.format.open_memmap(tmp, mode="w+", dtype=dtype, shape=(n, self.dim))
        for start in range(0, n, block_rows):
            out[start:start + block_rows] = src[start:start + block_rows]
        out.flush()
        del out, src
        os.replace(tmp, self.path)
        os.remove(self.partial_path)
        os.remove(self.info_path)
        return n, self.dim


# -- reading / scoring -------------------------------------------------------

def load_matrix(path: str, mmap: bool = True) -> np.ndarray:
    """Opens an `[N, d]` `.npy` memory-mapped (default) rather than reading
    it into RAM: pages are loaded on demand and shared through the OS page
    cache, so two components (or k self-consistency threads) using the same
    file don't each hold their own copy."""
    return np.load(path, mmap_mode="r" if mmap else None)


def num_rows(path: str) -> int:
    """Row count of a `.npy` without loading it."""
    return int(np.load(path, mmap_mode="r").shape[0])


def matvec(matrix: np.ndarray, query: np.ndarray, block_rows: int = _SCORE_BLOCK_ROWS) -> np.ndarray:
    """`matrix @ query` in float32, for `query` of shape `(d,)` or `(d, k)`.

    float32 matrices go straight to BLAS. Anything else (float16 storage) is
    processed `block_rows` at a time, so only one small float32 block exists
    at once -- a plain `fp16_matrix @ fp32_query` makes numpy materialise a
    float32 copy of the whole matrix first.
    """
    query = np.asarray(query, dtype=np.float32)
    if matrix.dtype == np.float32:
        return matrix @ query
    out_shape = (matrix.shape[0],) + query.shape[1:]
    out = np.empty(out_shape, dtype=np.float32)
    for start in range(0, matrix.shape[0], block_rows):
        block = np.asarray(matrix[start:start + block_rows], dtype=np.float32)
        out[start:start + block_rows] = block @ query
    return out
