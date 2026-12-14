"""Convert the prebuilt Indic-MAST indexes into this repo's native store.

Source: the Hugging Face dataset `ArkaAcharya/IndicMAST_Indexes`
(~47 GB download, ~82 GB more once extracted):

    corpus.jsonl          the chunked BrowseComp-Plus corpus: {"id": "5412__chunk_0001", "contents", "url"}
    index_store.zip       meta.jsonl, embeddings.npy (Qwen3-Embedding-4B, 2560-d), entity_graph.jsonl, ...
    ppr_data.zip          LinearRAG graph: graph_store/, seed_store/{entity,sentence}_embeddings.npy
    test_queries/*.jsonl  50 questions + gold answers per language

The result is an ordinary `MAST_INDEX_DIR` (see `store.py`): exactly what
`python -m mast_indic.ingest all` would have produced, so every tool and agent
runs on it with no special casing -- in particular `linear_rag_search` uses
the store's own `linearrag/` (shared passages), not the `MAST_PPR_*` external
mode. What has to change on the way in:

- meta.jsonl: the prebuilt rows lost their identity (every row is
  `docid: "passage-<hash>", chunk_id: 0`) and carry a `"{row}:"` text prefix.
  Row i is corpus.jsonl row i (verified), so docid/chunk_id/url/text are
  restored from it -- making `chunk_uid(row)` equal the graph's passage ids
  and entity_graph.jsonl's `doc_id`s, and `retrieved_docids` real
  BrowseComp-Plus docids instead of hashes.
- inverted_index.pkl: rebuilt (~15 min), since the prebuilt one indexed the
  row-number prefix as a term (a search for "1967" would boost chunk 1967).
- linearrag/: the graph and its seed vectors move into the store; the files a
  native build also writes (sentence_index.json, sentences.jsonl,
  build_info.json) are derived from nodes.jsonl, so the `linearrag` stage
  sees the graph as current instead of rebuilding it.
- manifest.json: a native per-stage manifest (embed_model recorded, so
  `ingest dense` and SearchIndex can catch a mismatched MAST_EMBED_MODEL).

Usage (HF token in HF_TOKEN or HF_API_KEY, environment or .env):

    python -m mast_indic.ingest.indicmast            # download + convert into MAST_INDEX_DIR
    python -m mast_indic.ingest.indicmast convert    # convert an existing download
    python -m mast_indic.ingest.indicmast --dest /data/index_store --raw /data/hf_indexes

Then `MAST_ENV_FILE=indexes.env` (written next to the repo's .env) selects
the store, the matching embedder and the test queries.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import zipfile

import numpy as np

from ..config import config
from ..store import StoreLayout, chunk_uid, iter_meta, parse_chunk_uid
from .common import log

REPO_ID = "ArkaAcharya/IndicMAST_Indexes"
EMBED_MODEL = "Qwen/Qwen3-Embedding-4B"
LANGS = ["bn", "gu", "hi", "kn", "ml", "or", "pa", "ta", "te"]
SOURCE = f"hf:{REPO_ID}"


# -- download / extract -------------------------------------------------------

def download(raw: str) -> None:
    from dotenv import load_dotenv
    from huggingface_hub import snapshot_download

    load_dotenv()
    token = os.environ.get("HF_TOKEN") or os.environ.get("HF_API_KEY")
    if not token:
        raise SystemExit("[indicmast] set HF_TOKEN or HF_API_KEY (environment or .env)")
    log("indicmast", f"downloading {REPO_ID} -> {raw}")
    snapshot_download(REPO_ID, repo_type="dataset", local_dir=raw, token=token, max_workers=8)


def _extract(zip_path: str, targets: dict[str, str]) -> None:
    """Extract the members whose path ends with a key of `targets` to the
    mapped destination (the zips carry long build-machine prefixes).
    Resumable: a destination already present with the right size is kept."""
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            for suffix, out in targets.items():
                if suffix.endswith("/"):
                    if f"/{suffix}" not in f"/{info.filename}":
                        continue
                    out = os.path.join(out, info.filename.split(suffix, 1)[1])
                elif not info.filename.endswith("/" + suffix):
                    continue
                os.makedirs(os.path.dirname(out), exist_ok=True)
                if os.path.exists(out) and os.path.getsize(out) == info.file_size:
                    log("indicmast", f"  exists {out}")
                    break
                log("indicmast", f"  {out} ({info.file_size / 1e9:.2f} GB)")
                with z.open(info) as src, open(out + ".part", "wb") as dst:
                    shutil.copyfileobj(src, dst, 64 << 20)
                os.replace(out + ".part", out)
                break


# -- conversion steps ---------------------------------------------------------

def _rebuild_meta(layout: StoreLayout, raw_meta: str, corpus: str) -> tuple[int, int]:
    """meta.jsonl from corpus.jsonl, after checking row i is the same chunk
    in both (embeddings.npy row order follows the prebuilt meta.jsonl)."""
    tmp = layout.meta + ".tmp"
    n = 0
    docs: set[str] = set()
    with open(raw_meta, encoding="utf-8") as fm, open(corpus, encoding="utf-8") as fc, \
         open(tmp, "w", encoding="utf-8") as out:
        for m_line, c_line in zip(fm, fc):
            m, c = json.loads(m_line), json.loads(c_line)
            text = c.get("contents") or c.get("text") or ""
            old = m["text"]
            prefix = f"{n}:"
            if not (old == text or (old.startswith(prefix) and old[len(prefix):] == text)):
                os.remove(tmp)
                raise SystemExit(f"[indicmast] row {n}: corpus.jsonl and meta.jsonl disagree -- "
                                 "not the same chunk order, refusing to convert")
            uid = c["id"]
            docid, chunk_id = parse_chunk_uid(uid)
            if chunk_uid(docid, chunk_id) != uid:
                os.remove(tmp)
                raise SystemExit(f"[indicmast] row {n}: id {uid!r} isn't a '<docid>__chunk_NNNN' chunk id")
            out.write(json.dumps({"docid": docid, "chunk_id": chunk_id, "url": c.get("url", ""),
                                  "text": text}, ensure_ascii=False) + "\n")
            docs.add(docid)
            n += 1
        if fm.readline() or fc.readline():
            os.remove(tmp)
            raise SystemExit("[indicmast] corpus.jsonl and meta.jsonl have different row counts")
    os.replace(tmp, layout.meta)
    return n, len(docs)


def _write_sentence_files(graph_store: str) -> int:
    """sentence_index.json + sentences.jsonl, as a native build writes them.
    Same sentence nodes, in the same order, as the loader's fallback (named
    nodes that aren't passages/entities; nodes.jsonl labels) -- so loading is
    unchanged, but the store no longer looks half-built."""
    with open(os.path.join(graph_store, "passage_index.json")) as f:
        pe = set(json.load(f).values())
    with open(os.path.join(graph_store, "entity_index.json")) as f:
        pe |= set(json.load(f).values())
    with open(os.path.join(graph_store, "stats.json")) as f:
        stats = json.load(f)
    n_named = stats["n_passages"] + stats["n_entities"] + stats["n_triplets"]
    mask = np.ones(n_named, dtype=bool)
    mask[np.fromiter(pe, dtype=np.int64)] = False
    s_nids = np.nonzero(mask)[0]
    wanted = set(s_nids.tolist())
    labels: dict[int, str] = {}
    with open(os.path.join(graph_store, "nodes.jsonl"), encoding="utf-8") as f:
        for line in f:
            if '"sentence"' not in line and '"triplet"' not in line:
                continue
            node = json.loads(line)
            if node["nid"] in wanted:
                labels[node["nid"]] = node["label"]
    missing = len(wanted) - len(labels)
    if missing:
        raise SystemExit(f"[indicmast] {missing} sentence nodes have no label in nodes.jsonl")
    index: dict[str, int] = {}
    with open(os.path.join(graph_store, "sentences.jsonl.tmp"), "w", encoding="utf-8") as f:
        for nid in s_nids.tolist():
            label = labels[nid]
            f.write(json.dumps(label, ensure_ascii=False) + "\n")
            index[label if label not in index else f"{label} #{nid}"] = nid
    os.replace(os.path.join(graph_store, "sentences.jsonl.tmp"), os.path.join(graph_store, "sentences.jsonl"))
    with open(os.path.join(graph_store, "sentence_index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False)
    return len(s_nids)


def _check_passages_match(layout: StoreLayout) -> None:
    with open(os.path.join(layout.graph_store, "passage_index.json")) as f:
        graph_ids = set(json.load(f))
    store_ids = {chunk_uid(m["docid"], m["chunk_id"]) for m in iter_meta(layout.meta)}
    if graph_ids != store_ids:
        raise SystemExit(f"[indicmast] LinearRAG passages ({len(graph_ids):,}) != store chunks "
                         f"({len(store_ids):,}); {len(store_ids - graph_ids):,} chunks not in the graph")


def convert(raw: str, layout: StoreLayout, keep_zips: bool = True) -> None:
    from .linearrag import BUILD_INFO, _inputs_fingerprint
    from .passages import build_bm25

    root = layout.root
    os.makedirs(root, exist_ok=True)
    corpus = os.path.join(raw, "corpus.jsonl")
    for need in (corpus, os.path.join(raw, "index_store.zip"), os.path.join(raw, "ppr_data.zip")):
        if not os.path.exists(need):
            raise SystemExit(f"[indicmast] missing {need} -- run the download first")

    # 1. extract (embeddings + kg straight into place; raw meta only to verify against)
    raw_meta = os.path.join(root, "meta.indicmast-raw.jsonl")
    converted = (layout.stage("chunks") or {}).get("source") == SOURCE and os.path.exists(layout.meta)
    targets = {"index_store/embeddings.npy": layout.embeddings,
               "index_store/entity_graph.jsonl": layout.entity_graph}
    if not converted:
        targets["index_store/meta.jsonl"] = raw_meta
    log("indicmast", "extracting index_store.zip")
    _extract(os.path.join(raw, "index_store.zip"), targets)
    log("indicmast", "extracting ppr_data.zip")
    _extract(os.path.join(raw, "ppr_data.zip"), {
        "ppr_graph/graph_store/": layout.graph_store + "/",
        "seed_store/entity_embeddings.npy": layout.entity_embeddings,
        "seed_store/sentence_embeddings.npy": layout.sentence_embeddings,
    })

    # 2. meta.jsonl -- fresh native manifest from here on
    if converted:
        log("indicmast", "meta.jsonl already converted -- skipping")
    else:
        if os.path.exists(layout.manifest):
            os.remove(layout.manifest)
        log("indicmast", "rebuilding meta.jsonl from corpus.jsonl")
        n_chunks, n_docs = _rebuild_meta(layout, raw_meta, corpus)
        os.remove(raw_meta)
        layout.record_stage("chunks", {"source": SOURCE, "corpus": os.path.abspath(corpus),
                                       "num_docs": n_docs, "num_chunks": n_chunks})
        log("indicmast", f"{n_docs:,} docs, {n_chunks:,} chunks")
    n_chunks = layout.stage("chunks")["num_chunks"]

    # 3. dense
    emb = np.load(layout.embeddings, mmap_mode="r")
    if emb.shape[0] != n_chunks:
        raise SystemExit(f"[indicmast] embeddings.npy has {emb.shape[0]:,} rows, meta {n_chunks:,}")
    layout.record_stage("dense", {"embed_model": EMBED_MODEL, "num_vectors": int(emb.shape[0]),
                                  "dim": int(emb.shape[1]), "dtype": str(emb.dtype), "source": SOURCE})

    # 4. bm25 over the cleaned text (skips itself if already current)
    build_bm25(layout)

    # 5. kg -- already the native schema, keyed by chunk id
    uids = {chunk_uid(m["docid"], m["chunk_id"]) for m in iter_meta(layout.meta)}
    rows = matched = 0
    with open(layout.entity_graph, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows += 1
                matched += json.loads(line).get("doc_id") in uids
    layout.record_stage("kg", {"source": SOURCE, "rows": rows, "rows_matching_chunks": matched})
    log("indicmast", f"entity_graph.jsonl: {matched:,}/{rows:,} rows match a chunk")

    # 6. linearrag
    from .linearrag import A_NORM, A_NORM_T, C_COUNT
    needed = ["adjacency.npz", "passage_index.json", "entity_index.json", "stats.json", "nodes.jsonl",
              A_NORM, A_NORM_T, C_COUNT]
    absent = [n for n in needed if not os.path.exists(os.path.join(layout.graph_store, n))]
    if absent:  # the `linearrag` stage would otherwise rebuild the graph from scratch
        raise SystemExit(f"[indicmast] graph_store is missing {absent}")
    _check_passages_match(layout)
    n_sent = _write_sentence_files(layout.graph_store)
    with open(os.path.join(layout.graph_store, "stats.json")) as f:
        stats = json.load(f)
    ent = np.load(layout.entity_embeddings, mmap_mode="r")
    sent = np.load(layout.sentence_embeddings, mmap_mode="r")
    if ent.shape[0] != stats["n_entities"] or sent.shape[0] != n_sent:
        raise SystemExit(f"[indicmast] seed vectors ({ent.shape[0]:,} entities, {sent.shape[0]:,} sentences) "
                         f"don't match the graph ({stats['n_entities']:,}, {n_sent:,})")
    with open(os.path.join(layout.graph_store, BUILD_INFO), "w", encoding="utf-8") as f:
        json.dump(_inputs_fingerprint(layout), f)  # meta + kg are final now
    layout.record_stage("linearrag", {**stats, "n_sentences": n_sent, "dtype": str(ent.dtype),
                                      "passages_shared_with_index": True, "source": SOURCE})

    if not keep_zips:
        for z in ("index_store.zip", "ppr_data.zip"):
            if os.path.exists(os.path.join(raw, z)):
                os.remove(os.path.join(raw, z))
                log("indicmast", f"removed {os.path.join(raw, z)}")


def write_test_queries(raw: str, out_dir: str) -> None:
    """{lang}_en_gold.jsonl ({"question", "expected_answer"}) -> runner queries
    ({lang}.jsonl, for MAST_QUERIES_DATASET) + eval gold files
    (gold/{lang}_gold.jsonl), sharing the id `{lang}-{n}`."""
    src_dir = os.path.join(raw, "test_queries")
    os.makedirs(os.path.join(out_dir, "gold"), exist_ok=True)
    for lang in LANGS:
        src = os.path.join(src_dir, f"{lang}_en_gold.jsonl")
        if not os.path.exists(src):
            continue
        with open(src, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        with open(os.path.join(out_dir, f"{lang}.jsonl"), "w", encoding="utf-8") as q, \
             open(os.path.join(out_dir, "gold", f"{lang}_gold.jsonl"), "w", encoding="utf-8") as g:
            for n, r in enumerate(rows, 1):
                qid = f"{lang}-{n}"
                q.write(json.dumps({"qid": qid, "query": r["question"]}, ensure_ascii=False) + "\n")
                g.write(json.dumps({"task_id": qid, "question": r["question"],
                                    "gold_answer": r["expected_answer"]}, ensure_ascii=False) + "\n")
    log("indicmast", f"test queries -> {out_dir}")


ENV_TEMPLATE = """\
# Indic-MAST store converted from {repo} by `python -m mast_indic.ingest.indicmast`.
# Use: MAST_ENV_FILE=indexes.env python -m mast_indic.interact_runner --language hi
# (values here take precedence over .env; the shell environment beats both).
MAST_INDEX_DIR={index_dir}
# The passage vectors are {model}; queries must be embedded with the same model.
MAST_EMBED_BACKEND=local
MAST_EMBED_MODEL={model}
MAST_QUERIES_DATASET={queries}
"""


def main(argv: list[str] | None = None) -> None:
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap = argparse.ArgumentParser(description="Download ArkaAcharya/IndicMAST_Indexes and convert it "
                                             "into a native MAST_INDEX_DIR store.")
    ap.add_argument("step", nargs="?", choices=["all", "download", "convert"], default="all")
    ap.add_argument("--dest", default=config.index_dir, help="store to create (default: MAST_INDEX_DIR)")
    ap.add_argument("--raw", default=os.path.join(repo_root, "hf_indexes"), help="download directory")
    ap.add_argument("--queries-dir", default=os.path.join(repo_root, "test_queries"))
    ap.add_argument("--env-file", default=os.path.join(repo_root, "indexes.env"))
    ap.add_argument("--delete-zips", action="store_true", help="remove the zips after converting (~43 GB)")
    args = ap.parse_args(argv)

    raw = os.path.abspath(args.raw)
    if args.step in ("all", "download"):
        download(raw)
    if args.step in ("all", "convert"):
        layout = StoreLayout(os.path.abspath(args.dest))
        convert(raw, layout, keep_zips=not args.delete_zips)
        write_test_queries(raw, os.path.abspath(args.queries_dir))
        with open(args.env_file, "w", encoding="utf-8") as f:
            f.write(ENV_TEMPLATE.format(repo=REPO_ID, index_dir=layout.root, model=EMBED_MODEL,
                                        queries=os.path.abspath(args.queries_dir)))
        log("indicmast", f"done -> {layout.root}; settings in {args.env_file}. "
                         f"Check: MAST_ENV_FILE={args.env_file} python -m mast_indic.ingest status")


if __name__ == "__main__":
    main()
