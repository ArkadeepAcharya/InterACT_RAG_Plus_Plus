"""Stage `linearrag`: the Tri-Graph + vectors behind `linear_rag_search`.

Built from two things already in the store -- `meta.jsonl` (passages) and
`entity_graph.jsonl` (entities + triplets) -- so it adds no new chunking and
no new passage vectors:

    PASSAGE  node i  == meta.jsonl row i   (vectors: the shared embeddings.npy)
    ENTITY   node    one per lowercased entity name   -> entity_embeddings.npy
    SENTENCE node    one per verbalised "head relation tail" triplet
                                                       -> sentence_embeddings.npy
    edges (symmetric, binary): entity-passage, sentence-passage,
    entity-sentence, and passage-passage between consecutive chunks of one doc.

Node ids: passages [0, P), entities [P, P+E), sentences [P+E, P+E+S).

Writes `linearrag/graph_store/` in the format `LinearRAG.PrecomputedGraphIndex`
loads (passage/entity/sentence_index.json, stats.json, adjacency.npz), plus:
- `sentences.jsonl`: sentence labels in node order (the loader used to scan a
  multi-GB nodes.jsonl for these on every start),
- `a_norm_pe.npz` / `a_norm_pe_T.npz`: the row-normalised passage+entity
  subgraph PPR runs on,
- `c_count.npz`: passage x entity mention counts used by passage scoring,
which `ppr_graph.py` previously computed on the first server start.

Graph building is CPU-only and quick; the entity/sentence embeddings are the
expensive part and resume after a crash. A graph rebuild (because the KG or
passages changed) discards the old vectors, since node order may differ.
"""
from __future__ import annotations

import json
import os
from array import array
from typing import Iterable

import numpy as np
import scipy.sparse as sp

from ..store import StoreLayout, chunk_uid, iter_meta
from ..vectors import num_rows
from .common import embed_to_file, log

BUILD_INFO = "build_info.json"
SENTENCES = "sentences.jsonl"
A_NORM = "a_norm_pe.npz"
A_NORM_T = "a_norm_pe_T.npz"
C_COUNT = "c_count.npz"


def _canonical(name: str) -> str:
    return name.strip().lower()


def _clean(value) -> str | None:
    return value.strip() or None if isinstance(value, str) else None


def _iter_kg(path: str):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                yield row


# -- derived matrices (also used by ppr_graph.py as a runtime fallback) ------

def compute_a_norm(adjacency: sp.spmatrix, pe_nids: np.ndarray) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """Row-stochastic passage+entity subgraph (sentence nodes excluded, as
    in LinearRAG's own PPR) and its transpose."""
    a_pe = adjacency.tocsr()[pe_nids, :][:, pe_nids].tocsr().astype(np.float32)
    row_sums = np.asarray(a_pe.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    a_norm = (sp.diags(1.0 / row_sums, format="csr", dtype=np.float32) @ a_pe).tocsr()
    return a_norm, a_norm.T.tocsr()


def compute_c_count(contain: sp.csr_matrix, entity_names: list[str], passage_texts: Iterable[str]) -> sp.csr_matrix:
    """`[|P|, |E|]`: how many times entity e's name occurs (case-insensitive
    substring) in passage p, for every (p, e) pair linked in `contain`.
    `passage_texts` is consumed once, in passage order, so callers can
    stream it rather than hold every passage text in memory."""
    contain = contain.tocsr()
    rows, cols, vals = [], [], []
    for p, text in enumerate(passage_texts):
        if p >= contain.shape[0]:
            break
        linked = contain.indices[contain.indptr[p]:contain.indptr[p + 1]]
        if len(linked) == 0:
            continue
        text = text.lower()
        for e in linked.tolist():
            cnt = text.count(entity_names[e])
            if cnt:
                rows.append(p)
                cols.append(e)
                vals.append(float(cnt))
    return sp.csr_matrix(
        (np.asarray(vals, dtype=np.float32), (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32))),
        shape=contain.shape, dtype=np.float32,
    )


# -- graph -------------------------------------------------------------------

def _inputs_fingerprint(layout: StoreLayout) -> dict:
    kg = os.stat(layout.entity_graph)
    meta = os.stat(layout.meta)
    return {"kg_size": kg.st_size, "kg_mtime": kg.st_mtime, "meta_size": meta.st_size, "meta_mtime": meta.st_mtime}


def _graph_is_current(layout: StoreLayout) -> bool:
    path = os.path.join(layout.graph_store, BUILD_INFO)
    if not os.path.exists(path):
        return False
    needed = ["adjacency.npz", "passage_index.json", "entity_index.json", "sentence_index.json",
              "stats.json", SENTENCES, A_NORM, A_NORM_T, C_COUNT]
    if not all(os.path.exists(os.path.join(layout.graph_store, n)) for n in needed):
        return False
    with open(path, encoding="utf-8") as f:
        return json.load(f) == _inputs_fingerprint(layout)


def build_graph(layout: StoreLayout) -> dict:
    out = layout.graph_store
    os.makedirs(out, exist_ok=True)

    # Passages: meta.jsonl rows, in order.
    uid_to_p: dict[str, int] = {}
    docids: list[str] = []
    chunk_ids = array("i")
    for i, m in enumerate(iter_meta(layout.meta)):
        uid_to_p[chunk_uid(m["docid"], m["chunk_id"])] = i
        docids.append(m["docid"])
        chunk_ids.append(int(m["chunk_id"]))
    num_p = len(docids)

    entity_local: dict[str, int] = {}        # canonical name -> local id (insertion order)
    sentence_local: dict[str, int] = {}      # canonical verbalisation -> local id
    sentence_labels: list[str] = []          # display form, local-id order
    ep_e, ep_p = array("i"), array("i")      # entity  - passage
    sp_s, sp_p = array("i"), array("i")      # sentence - passage
    es_e, es_s = array("i"), array("i")      # entity  - sentence

    def entity(name: str) -> int:
        return entity_local.setdefault(_canonical(name), len(entity_local))

    rows_total = rows_matched = 0
    for row in _iter_kg(layout.entity_graph):
        rows_total += 1
        p = uid_to_p.get(row.get("doc_id"))
        if p is None:
            continue
        rows_matched += 1
        linked: set[int] = set()

        def link(e: int) -> None:
            if e not in linked:
                linked.add(e)
                ep_e.append(e)
                ep_p.append(p)

        for ent in row.get("entities") or []:
            name = _clean(ent.get("name")) if isinstance(ent, dict) else None
            if name:
                link(entity(name))
        for t in row.get("triplets") or []:
            if not isinstance(t, dict):
                continue
            h, r, tl = _clean(t.get("head")), _clean(t.get("relation")), _clean(t.get("tail"))
            if not (h and r and tl):
                continue
            label = f"{h} {r} {tl}"
            key = _canonical(label)
            s = sentence_local.get(key)
            if s is None:
                s = sentence_local[key] = len(sentence_labels)
                sentence_labels.append(label)
            sp_s.append(s)
            sp_p.append(p)
            for name in (h, tl):
                e = entity(name)
                es_e.append(e)
                es_s.append(s)
                link(e)

    if rows_matched == 0:
        raise SystemExit(
            f"[ingest:linearrag] none of the {rows_total:,} rows in {layout.entity_graph} match a chunk "
            "in meta.jsonl -- the KG was extracted from a different chunking. Re-extract it "
            "(`ingest kg --fresh`) or keep using the external graph via MAST_PPR_*."
        )
    if rows_matched < rows_total:
        log("linearrag", f"WARNING: {rows_total - rows_matched:,}/{rows_total:,} KG rows have no matching chunk "
                         "and were skipped")

    num_e, num_s = len(entity_local), len(sentence_labels)
    e_off, s_off = num_p, num_p + num_e
    n_nodes = num_p + num_e + num_s

    sib_a = [i - 1 for i in range(1, num_p) if docids[i] == docids[i - 1] and chunk_ids[i] == chunk_ids[i - 1] + 1]
    as_np = lambda a: np.frombuffer(a, dtype=np.int32) if len(a) else np.zeros(0, dtype=np.int32)  # noqa: E731
    sib_a = np.asarray(sib_a, dtype=np.int32)
    src = np.concatenate([as_np(ep_e) + e_off, as_np(sp_s) + s_off, as_np(es_e) + e_off, sib_a])
    dst = np.concatenate([as_np(ep_p), as_np(sp_p), as_np(es_s) + s_off, sib_a + 1])
    del ep_e, ep_p, sp_s, sp_p, es_e, es_s

    adjacency = sp.coo_matrix(
        (np.ones(2 * len(src), dtype=np.float32), (np.concatenate([src, dst]), np.concatenate([dst, src]))),
        shape=(n_nodes, n_nodes),
    ).tocsr()
    adjacency.sum_duplicates()
    adjacency.data[:] = 1.0
    sp.save_npz(os.path.join(out, "adjacency.npz"), adjacency)

    def dump(name: str, obj) -> None:
        with open(os.path.join(out, name), "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False)

    dump("passage_index.json", {uid: p for uid, p in uid_to_p.items()})
    dump("entity_index.json", {name: e_off + i for name, i in entity_local.items()})
    dump("sentence_index.json", {key: s_off + i for key, i in sentence_local.items()})
    with open(os.path.join(out, SENTENCES), "w", encoding="utf-8") as f:
        for label in sentence_labels:
            f.write(json.dumps(label, ensure_ascii=False) + "\n")
    stats = {
        "n_passages": num_p, "n_entities": num_e, "n_sentences": num_s, "n_triplets": num_s,
        "n_nodes": n_nodes, "n_edges_undirected": int(adjacency.nnz // 2),
        "kg_rows": rows_total, "kg_rows_matched": rows_matched, "passages_shared_with_index": True,
    }
    dump("stats.json", stats)

    # Derived caches, so the first query after a server start isn't paying for them.
    pe = np.arange(num_p + num_e, dtype=np.int32)
    a_norm, a_norm_t = compute_a_norm(adjacency, pe)
    sp.save_npz(os.path.join(out, A_NORM), a_norm)
    sp.save_npz(os.path.join(out, A_NORM_T), a_norm_t)
    del a_norm, a_norm_t
    contain = adjacency[:num_p, :][:, e_off:s_off].tocsr()
    entity_names = list(entity_local)
    c_count = compute_c_count(contain, entity_names, (m["text"] for m in iter_meta(layout.meta)))
    sp.save_npz(os.path.join(out, C_COUNT), c_count)

    dump(BUILD_INFO, _inputs_fingerprint(layout))
    log("linearrag", f"graph: |P|={num_p:,} |E|={num_e:,} |S|={num_s:,} edges={stats['n_edges_undirected']:,} -> {out}")
    return stats


def _ordered_keys(path: str) -> list[str]:
    with open(path, encoding="utf-8") as f:
        index = json.load(f)
    return [k for k, _ in sorted(index.items(), key=lambda kv: kv[1])]


def _read_sentences(graph_store: str) -> list[str]:
    with open(os.path.join(graph_store, SENTENCES), encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def build_linearrag(
    layout: StoreLayout, batch_size: int = 256, workers: int = 4,
    dtype: str = "float32", fresh: bool = False,
) -> None:
    for need, stage in ((layout.meta, "chunks"), (layout.embeddings, "dense"), (layout.entity_graph, "kg")):
        if not os.path.exists(need):
            raise SystemExit(f"[ingest:linearrag] missing {need} -- run the `{stage}` stage first")

    if fresh or not _graph_is_current(layout):
        stats = build_graph(layout)
        for path in (layout.entity_embeddings, layout.sentence_embeddings):  # node order may have changed
            for p in (path, path + ".partial", path + ".partial.json"):
                if os.path.exists(p):
                    os.remove(p)
    else:
        with open(os.path.join(layout.graph_store, "stats.json"), encoding="utf-8") as f:
            stats = json.load(f)
        log("linearrag", "graph up to date -- skipping graph build")

    # Entity vectors embed the canonical (lowercased) name; sentence vectors
    # the display label -- both stored without an instruction prefix, which
    # LinearRAG adds on the query side only.
    for name, path, texts in (
        ("entities", layout.entity_embeddings, _ordered_keys(os.path.join(layout.graph_store, "entity_index.json"))),
        ("sentences", layout.sentence_embeddings, _read_sentences(layout.graph_store)),
    ):
        if os.path.exists(path) and num_rows(path) == len(texts) and not os.path.exists(path + ".partial"):
            log("linearrag", f"{name} vectors up to date ({len(texts):,}) -- skipping")
            continue
        rows, dim = embed_to_file(
            "linearrag", path, len(texts), lambda start, t=texts: iter(t[start:]),
            batch_size=batch_size, workers=workers, dtype=dtype, fresh=False, desc=name,
            adopt_existing=False,
        )
        log("linearrag", f"{name}: {rows:,} x {dim} ({dtype}) -> {path}")

    stored = str(np.load(layout.entity_embeddings, mmap_mode="r").dtype)  # what's on disk, not the flag
    layout.record_stage("linearrag", {**stats, "dtype": stored})
