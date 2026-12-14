"""Run per-query work concurrently across threads.

Each query is LLM-latency bound (network / server-side generation), so
threads overlap the waiting. Agents keep per-instance clients/engines, so
`per_thread(factory)` builds one agent per worker thread while the heavy
shared objects (SearchIndex, PPRGraph) are passed in once and reused.
"""
from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Iterable, Iterator, TypeVar

from tqdm import tqdm

T = TypeVar("T")
R = TypeVar("R")


def default_workers() -> int:
    return max(1, int(os.environ.get("MAST_WORKERS", "1")))


def per_thread(factory: Callable[[], T]) -> Callable[[], T]:
    """Return a getter that lazily builds one `factory()` instance per thread."""
    local = threading.local()

    def get() -> T:
        if not hasattr(local, "obj"):
            local.obj = factory()
        return local.obj
    return get


def imap_completed(fn: Callable[[T], R], items: Iterable[T], workers: int, desc: str) -> Iterator[R]:
    """Yield fn(item) for every item, in completion order, with a progress bar.
    workers<=1 runs inline (identical to a plain loop)."""
    items = list(items)
    bar = tqdm(total=len(items), desc=desc)
    try:
        if workers <= 1:
            for it in items:
                yield fn(it)
                bar.update(1)
            return
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(fn, it) for it in items]
            for fut in as_completed(futures):
                yield fut.result()
                bar.update(1)
    finally:
        bar.close()
