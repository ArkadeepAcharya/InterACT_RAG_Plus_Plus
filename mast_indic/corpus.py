"""Reading the raw corpus and splitting it into chunks (used by ingestion
and `export_corpus`)."""
from __future__ import annotations

import os
from typing import Iterator

from .config import config


def iter_corpus(limit: int | None = None) -> Iterator[dict]:
    """Yield {docid, text, url} rows from the corpus: a Hugging Face dataset
    name (default: BrowseComp-Plus), or a local `.jsonl` file with one
    `{"docid", "text", "url"?}` object per line (e.g. a test corpus)."""
    from tqdm import tqdm

    if config.corpus_dataset.endswith(".jsonl") and os.path.isfile(config.corpus_dataset):
        import json
        with open(config.corpus_dataset, encoding="utf-8") as f:
            ds = [json.loads(line) for line in f if line.strip()]
    else:
        from datasets import load_dataset
        ds = load_dataset(config.corpus_dataset, split="train", streaming=limit is not None)
    for i, row in tqdm(enumerate(ds), desc="corpus", unit="doc"):
        if limit is not None and i >= limit:
            break
        yield {"docid": str(row["docid"]), "text": row["text"], "url": row.get("url", "")}


def chunk_text(text: str, chunk_chars: int, overlap_chars: int) -> list[str]:
    """Split text into overlapping character windows.

    Character-based rather than word-based: sizes chunks directly against
    the embedding model's context budget via a 1-token-~4-characters
    approximation, without a tokenizer -- and slicing raw characters can't
    produce a pathologically long "word" (a giant URL, minified code) the way
    a whitespace split could.
    """
    if not text:
        return []
    if len(text) <= chunk_chars:
        return [text]
    stride = max(chunk_chars - overlap_chars, 1)
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + chunk_chars])
        if start + chunk_chars >= len(text):
            break
        start += stride
    return chunks
