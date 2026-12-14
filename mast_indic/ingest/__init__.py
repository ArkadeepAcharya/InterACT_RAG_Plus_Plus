"""Corpus ingestion for every retrieval tool, as a small set of stages.

    python -m mast_indic.ingest all              # everything below, in order
    python -m mast_indic.ingest chunks dense     # just the passage store
    python -m mast_indic.ingest status           # what's built, sizes, settings

Stage       Writes (under MAST_INDEX_DIR)              Used by
---------   ----------------------------------------   ------------------------------
chunks      meta.jsonl                                 every tool (the passage store)
dense       embeddings.npy                             semantic_search, weighted_fusion,
                                                       linear_rag_search's passages
bm25        inverted_index.pkl                         exact/boolean/ripgrep_search
kg          entity_graph.jsonl                         graph_search, input to linearrag
linearrag   linearrag/graph_store/, linearrag/*.npy    linear_rag_search

Every stage is idempotent (skips work whose inputs/settings haven't changed,
recorded in manifest.json) and the expensive ones (dense, kg, linearrag's
embeddings) resume after a crash from the last completed batch. `--fresh`
forces a stage to rebuild. Layout: `mast_indic/store.py`.
"""
