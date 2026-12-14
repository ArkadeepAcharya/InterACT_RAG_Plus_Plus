"""Helpers shared by the ingest stages."""
from __future__ import annotations

import os
from typing import Callable, Iterator

from tqdm import tqdm

from ..vectors import VectorWriter, embed_stream, load_matrix, num_rows


def log(stage: str, msg: str) -> None:
    print(f"[ingest:{stage}] {msg}", flush=True)


def embed_to_file(
    stage: str,
    path: str,
    total: int,
    texts_from: Callable[[int], Iterator[str]],
    *,
    batch_size: int,
    workers: int,
    dtype: str,
    fresh: bool,
    desc: str,
    adopt_existing: bool = True,
) -> tuple[int, int]:
    """Embeds `total` texts into the `[total, d]` matrix at `path`,
    resuming from however many rows a previous interrupted run already
    wrote. `texts_from(i)` must yield texts i, i+1, ... in order.

    `adopt_existing`: a complete-looking `.npy` from an older build with
    fewer rows than `total` (the pre-`ingest` builder checkpointed directly
    into it) is used as the starting point instead of being thrown away.
    Returns (rows, dim).
    """
    writer = VectorWriter(path, resume=not fresh)
    if (not fresh and adopt_existing and writer.rows_done == 0
            and os.path.exists(path) and 0 < num_rows(path) < total):
        existing = load_matrix(path)
        log(stage, f"resuming from {existing.shape[0]:,} rows already in {os.path.basename(path)}")
        writer.seed_from(existing)
        del existing

    done = writer.rows_done
    if done > total:
        raise RuntimeError(
            f"{writer.partial_path} has {done:,} rows but only {total:,} inputs -- "
            "the inputs changed since that run; rerun with --fresh."
        )
    if done:
        log(stage, f"resuming {desc}: {done:,}/{total:,} already embedded")

    with tqdm(total=total, initial=done, desc=desc, unit="text", dynamic_ncols=True) as bar:
        for n, vecs in embed_stream(texts_from(done), batch_size=batch_size, workers=workers):
            writer.append(vecs)
            bar.update(n)
    return writer.finalize(dtype)
