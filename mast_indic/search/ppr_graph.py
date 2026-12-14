"""LinearRAG retrieval -- thin adapter over the gold `LinearRAG` package.

Loads the graph + vectors once at startup and exposes `ppr_search()`, whose
return type matches `CorpusInteractionEngine` so `linear_rag_search` is a
drop-in action. All retrieval logic (NER, BFS, passage scoring, PPR) is
delegated to `LinearRAG.LinearRAG`.

Two ways to point it at a graph (resolved in `store.linearrag_paths`):

- **The store's own** `linearrag/` (default), built by
  `python -m mast_indic.ingest linearrag`. Its passage nodes *are*
  `SearchIndex`'s rows, so the passage matrix, texts and metadata are reused
  from the `SearchIndex` passed in -- nothing passage-sized is loaded twice.
- **An external graph** via `MAST_PPR_GRAPH_STORE`,
  `MAST_PPR_ENTITY_EMBEDDINGS`, `MAST_PPR_SENTENCE_EMBEDDINGS`,
  `MAST_PPR_CORPUS` (+ optional `MAST_PPR_PASSAGE_EMBEDDINGS` /
  `MAST_PPR_META`, defaulting to this store's own files), for a graph built
  elsewhere over a different chunking. Hit docids stay valid either way: the
  project scores at document level, so chunking only affects snippet
  boundaries.

If anything required is missing, `is_built` stays False and searches are
no-ops (the agent then hides the tool).
"""
from __future__ import annotations

import os
import sys

from ..config import config
from .dense import SearchHit, SearchIndex
from ..store import LinearRAGPaths, chunk_uid, linearrag_paths, load_meta, parse_chunk_uid
from ..vectors import embed_texts, normalize


class _EmbedModel:
    """Adapts `embed_texts()` to the `.encode(...)` interface
    `LinearRAGConfig.embedding_model` expects."""

    def encode(self, texts, normalize_embeddings=True, show_progress_bar=False, batch_size=None, **kwargs):
        single = isinstance(texts, str)
        vecs = embed_texts([texts] if single else list(texts))
        if normalize_embeddings:
            vecs = normalize(vecs)
        vecs = vecs.astype("float32")
        # LinearRAG calls encode() on a single string and expects a 1-D vector.
        return vecs[0] if single else vecs


class PPRGraph:
    """Wraps the gold LinearRAG class and exposes `ppr_search()`."""

    def __init__(self, search_index: SearchIndex | None = None, paths: LinearRAGPaths | None = None) -> None:
        self.is_built = False
        self._rag = None
        self.paths = paths or linearrag_paths()
        missing = self.paths.missing()
        if missing:
            print(f"[ppr_graph] linear_rag_search disabled -- missing: {missing}", file=sys.stderr)
            return
        try:
            self._load(search_index)
        except Exception as exc:  # noqa: BLE001 -- a broken graph disables one tool, not the agent
            print(f"[ppr_graph] load failed: {exc}", file=sys.stderr)
            import traceback
            traceback.print_exc()

    def _load(self, search_index: SearchIndex | None) -> None:
        from LinearRAG import LinearRAG, LinearRAGConfig

        p = self.paths
        if p.shares_passages:
            search_index = search_index or SearchIndex()
            meta = search_index.meta
            passage_kwargs = dict(
                precomputed_passage_ids=[chunk_uid(m["docid"], m["chunk_id"]) for m in meta],
                precomputed_passage_texts=[m["text"] for m in meta],
                precomputed_passage_matrix=search_index.matrix,
            )
            self._meta_rows = meta
        else:
            passage_kwargs = dict(
                precomputed_passage_embeddings_path=p.passage_embeddings,
                precomputed_corpus_path=p.corpus,
            )
            self._meta_rows = load_meta(p.meta) if p.meta and os.path.exists(p.meta) else []

        cfg = LinearRAGConfig(
            dataset_name="mast_indic",
            embedding_model=_EmbedModel(),
            use_spacy_ner=True,
            spacy_model="en_core_web_sm",
            retrieval_top_k=10,  # overridden per call
            precomputed_graph_store_path=p.graph_store,
            precomputed_entity_embeddings_path=p.entity_embeddings,
            precomputed_sentence_embeddings_path=p.sentence_embeddings,
            **passage_kwargs,
        )
        print(f"[ppr_graph] loading LinearRAG from {p.graph_store} "
              f"({'shared passage store' if p.shares_passages else 'external corpus'}) …", flush=True)
        self._rag = LinearRAG(cfg)
        self._load_derived_caches()

        self._passage_ids = self._rag.passage_hash_ids
        # Built once here -- ppr_search used to rebuild this {text: row} map
        # over every passage on every single call.
        self._text_to_row = {t: i for i, t in enumerate(self._rag.passage_embedding_store.texts)}
        if self._meta_rows and len(self._meta_rows) != len(self._passage_ids):
            print(f"[ppr_graph] warning: {len(self._meta_rows)} meta rows vs {len(self._passage_ids)} "
                  "passages -- snippet lookup may be off", file=sys.stderr)

        self.is_built = True
        print(f"[ppr_graph] ready. |P|={len(self._rag.passage_hash_ids):,}, "
              f"|E|={len(self._rag.entity_hash_ids):,}, |S|={len(self._rag.sentence_hash_ids):,}", flush=True)

    def _load_derived_caches(self) -> None:
        """A_norm (row-stochastic passage+entity subgraph PPR runs on) and
        C_count (passage x entity mention counts) -- written by the ingest
        stage; computed here and cached next to the graph only for stores
        built before that (or external graphs)."""
        import numpy as np
        import scipy.sparse as sp

        from ..ingest.linearrag import A_NORM, A_NORM_T, C_COUNT, compute_a_norm, compute_c_count

        store = self.paths.graph_store
        gi = self._rag.graph_index

        def cached(name: str):
            path = os.path.join(store, name)
            return sp.load_npz(path) if os.path.exists(path) else None

        def save(name: str, mat) -> None:
            try:
                sp.save_npz(os.path.join(store, name), mat)
            except OSError as exc:  # read-only external store: just don't cache
                print(f"[ppr_graph] couldn't cache {name}: {exc}", file=sys.stderr)

        a_norm, a_norm_t = cached(A_NORM), cached(A_NORM_T)
        if a_norm is None or a_norm_t is None:
            print("[ppr_graph] building P+E A_norm (one-off) …", flush=True)
            adjacency = sp.load_npz(os.path.join(store, "adjacency.npz"))
            a_norm, a_norm_t = compute_a_norm(adjacency, np.concatenate([gi.p_nids, gi.e_nids]))
            del adjacency
            save(A_NORM, a_norm)
            save(A_NORM_T, a_norm_t)
        self._rag._A_norm, self._rag._A_norm_T = a_norm, a_norm_t

        c_count = cached(C_COUNT)
        if c_count is None:
            print("[ppr_graph] building C_count (one-off) …", flush=True)
            names = [n.lower() for n in gi.entities]
            c_count = compute_c_count(gi.C, names, self._rag.passage_embedding_store.texts)
            save(C_COUNT, c_count)
        # CSC: per-entity column slicing is O(1) on CSC vs O(nnz) on CSR.
        self._rag._C_count = c_count.astype(np.float32).tocsc()

    # ------------------------------------------------------------------

    def ppr_search(
        self,
        query: str,
        top_k: int = 10,
        dpr_top_k: int = 200,
        max_iterations: int = 3,
        iteration_threshold: float = 0.3,
        top_k_sentence: int = 3,
        passage_ratio: float = 0.5,
        damping: float = 0.85,
        ppr_iters: int = 15,
        meta: list[dict] | None = None,   # kept for call-site compat
        entities: list[str] | None = None,
    ) -> list[SearchHit]:
        """Run the gold LinearRAG pipeline on `query` and return SearchHits.

        `entities`: explicit seed entities -- bypasses spaCy NER, which on
        question-form queries ("Hometown of X Founder") extracts junk seeds
        like "Hometown"/"Founder". e.g. entities=["Lady Shri Ram College"].
        """
        if not self.is_built or self._rag is None:
            return []

        cfg = self._rag.config
        cfg.retrieval_top_k = top_k
        cfg.max_iterations = max_iterations
        cfg.iteration_threshold = iteration_threshold
        cfg.top_k_sentence = top_k_sentence
        cfg.passage_ratio = passage_ratio
        cfg.damping = damping

        original_ner = None
        clean = [e.strip() for e in (entities or []) if e.strip()]
        if clean:
            class _FixedNER:
                def question_ner(self, _q):
                    return clean
            original_ner = self._rag.spacy_ner
            self._rag.spacy_ner = _FixedNER()
        try:
            results = self._rag.retrieve([{"question": query, "answer": ""}])
        finally:
            if original_ner is not None:
                self._rag.spacy_ner = original_ner
        if not results:
            return []

        hits: list[SearchHit] = []
        for text, score in zip(results[0].get("sorted_passage", []), results[0].get("sorted_passage_scores", [])):
            row = self._text_to_row.get(text)
            if row is None:
                continue
            # Passage node ids are "{docid}__chunk_NNNN"; strip back to the
            # corpus docid -- the only id space retrieved_docids/eval use.
            doc_id = parse_chunk_uid(self._passage_ids[row])[0]
            m = self._meta_rows[row] if row < len(self._meta_rows) else None
            hits.append(SearchHit(
                docid=doc_id,
                url=m["url"] if m else "",
                score=float(score),
                snippet=" ".join(m["text"].split()[:config.snippet_max_tokens]) if m else text[:500],
            ))
        return hits[:top_k]
