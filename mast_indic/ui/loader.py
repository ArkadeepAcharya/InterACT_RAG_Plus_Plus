"""Eager loading of a corpus for the control panel (no Streamlit here).

Selecting a corpus loads everything its Interact agent can touch, up front,
so the QA view never stalls on a first-use load mid-question:

    passage store (meta.jsonl + embeddings.npy)
    query embedder (warm-up call: loads a local model onto its device, or
                    checks an API endpoint answers)
    BM25 index
    entity graph       (if built and graph_search is on)
    LinearRAG graph    (if built and linear_rag_search is on)
    InteractAgent      (wired to the objects above)

Graphs for tools switched off on the corpus are *not* loaded: the agent gets
an empty stand-in instead, so nothing can trigger a load later either.
Turning such a tool on changes `load_key` and the corpus is loaded again.

`LoadedStores` keeps at most `max_loaded` corpora in memory (process-wide,
shared by every browser session) and evicts the least recently used.
"""
from __future__ import annotations

import gc
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Callable

from .corpora import Corpus

Progress = Callable[[str, float], None]   # (message, fraction done 0..1)

# Rough relative cost of each step, for the progress bar.
_WEIGHTS = {"passages": 1, "embedder": 1, "bm25": 1, "entity_graph": 1, "linearrag": 6, "agent": 0.2}


def load_key(corpus: Corpus) -> tuple:
    """Everything that changes what gets loaded."""
    enabled = set(corpus.enabled_tools())
    s = corpus.env_overrides()
    return (os.path.abspath(corpus.index_dir), s.get("MAST_EMBED_BACKEND") or os.environ.get("MAST_EMBED_BACKEND", ""),
            s.get("MAST_EMBED_MODEL") or os.environ.get("MAST_EMBED_MODEL", ""),
            os.environ.get("MAST_EMBED_BASE_URL", ""), os.environ.get("MAST_EMBED_DEVICE", ""),
            "graph_search" in enabled, "linear_rag_search" in enabled)


@dataclass
class LoadedCorpus:
    name: str
    key: tuple
    agent: object
    timings: dict = field(default_factory=dict)   # step -> seconds
    # One question at a time per loaded agent: its engine keeps per-question
    # state (reset() at the start of answer()), so concurrent sessions queue.
    lock: threading.Lock = field(default_factory=threading.Lock)
    notes: list = field(default_factory=list)      # what was skipped and why
    loaded_at: float = field(default_factory=time.time)


def load_corpus(corpus: Corpus, progress: Progress = lambda m, f: None) -> LoadedCorpus:
    """Load `corpus` completely. Expects the corpus's environment to be
    applied already (the control panel does that on selection)."""
    from ..agents import InteractAgent
    from ..search import BM25Index, EntityGraph, PPRGraph, SearchIndex
    from ..store import LinearRAGPaths, linearrag_paths
    from ..vectors import embed_queries

    enabled = set(corpus.enabled_tools())
    built = corpus.stage_status()
    want_kg = "graph_search" in enabled
    want_lr = "linear_rag_search" in enabled
    steps = ["passages", "embedder", "bm25"] + (["entity_graph"] if want_kg else []) + \
            (["linearrag"] if want_lr else []) + ["agent"]
    total = sum(_WEIGHTS[s] for s in steps)
    done = 0.0
    timings: dict[str, float] = {}
    notes: list[str] = []

    def step(name: str, label: str, fn):
        nonlocal done
        progress(label, done / total)
        t0 = time.time()
        out = fn()
        timings[name] = time.time() - t0
        done += _WEIGHTS[name]
        progress(f"{label} -- done in {timings[name]:.1f}s", done / total)
        return out

    index = step("passages", "Loading the passage store (meta.jsonl + embeddings.npy)", SearchIndex)
    step("embedder", "Loading the query embedder", lambda: embed_queries(["warm-up"]))
    lay = index.layout
    step("bm25", "Loading the BM25 index",
         lambda: BM25Index.load_or_build(lay.bm25, lay.meta, [m["text"] for m in index.meta]))

    if want_kg:
        entity_graph = step("entity_graph", "Loading the entity graph", EntityGraph)
    else:
        entity_graph = EntityGraph(relations_path=os.path.join(lay.root, ".graph-search-off"))
        notes.append("entity graph not loaded: " + ("graph_search is switched off" if built["kg"]
                                                    else "the kg stage isn't built"))
    if want_lr:
        ppr_graph = step("linearrag", "Loading the LinearRAG graph (the slow one on large stores)",
                         lambda: PPRGraph(search_index=index, paths=linearrag_paths(lay)))
        if not ppr_graph.is_built:
            notes.append("LinearRAG graph failed to load -- linear_rag_search unavailable (see server log)")
    else:
        ppr_graph = PPRGraph(search_index=index, paths=LinearRAGPaths("", "", "", shares_passages=True))
        notes.append("LinearRAG graph not loaded: " + ("linear_rag_search is switched off" if built["linearrag"]
                                                       else "the linearrag stage isn't built"))

    agent = step("agent", "Building the Interact agent",
                 lambda: InteractAgent(search_index=index, entity_graph=entity_graph, ppr_graph=ppr_graph))
    progress("Ready", 1.0)
    return LoadedCorpus(name=corpus.name, key=load_key(corpus), agent=agent, timings=timings, notes=notes)


class LoadedStores:
    """Process-wide LRU of loaded corpora, safe across browser sessions: a
    corpus being loaded by one session is waited for, not loaded twice."""

    def __init__(self, max_loaded: int = 2) -> None:
        self.max_loaded = max(1, max_loaded)
        self._items: OrderedDict[tuple, LoadedCorpus] = OrderedDict()
        self._lock = threading.Lock()
        self._loading: dict[tuple, threading.Lock] = {}

    def get(self, key: tuple) -> LoadedCorpus | None:
        with self._lock:
            item = self._items.get(key)
            if item is not None:
                self._items.move_to_end(key)
            return item

    def is_loading(self, key: tuple) -> bool:
        with self._lock:
            lock = self._loading.get(key)
        return bool(lock and lock.locked())

    def load(self, corpus: Corpus, progress: Progress) -> LoadedCorpus:
        key = load_key(corpus)
        with self._lock:
            lock = self._loading.setdefault(key, threading.Lock())
        with lock:  # a second session blocks here until the first finishes
            item = self.get(key)
            if item is not None:
                return item
            # Make room first, so the old store is freed before the new one loads.
            with self._lock:
                while len(self._items) >= self.max_loaded:
                    _, old = self._items.popitem(last=False)
                    _release(old)
            item = load_corpus(corpus, progress)
            with self._lock:
                self._items[key] = item
            return item

    def invalidate(self, index_dir: str) -> None:
        """Drop every loaded variant of a store (e.g. after re-ingesting it)."""
        index_dir = os.path.abspath(index_dir)
        with self._lock:
            for key in [k for k in self._items if k[0] == index_dir]:
                _release(self._items.pop(key))

    def loaded(self) -> list[LoadedCorpus]:
        with self._lock:
            return list(self._items.values())


def _release(item: LoadedCorpus) -> None:
    """Drop an evicted corpus, including the process-wide BM25 cache entry
    (it would otherwise keep the index alive)."""
    from ..search import bm25

    lay = item.agent.index.layout
    with bm25._SHARED_LOCK:
        bm25._SHARED.pop(os.path.abspath(lay.bm25), None)
    item.agent = None
    gc.collect()
