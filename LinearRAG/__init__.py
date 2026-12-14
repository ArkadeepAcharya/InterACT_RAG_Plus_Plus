"""LinearRAG package
====================
Adapted from https://github.com/ArkadeepAcharya/LinearRAG/tree/main/src

Public API
----------
    from LinearRAG import LinearRAG, LinearRAGConfig
    from LinearRAG import PrecomputedGraphIndex

Precomputed mode (uses graph_store + .npy — no igraph required):
    cfg = LinearRAGConfig(
        dataset_name="my_dataset",
        embedding_model=my_model,
        use_spacy_ner=True,
        precomputed_graph_store_path="ppr_graph/graph_store",
        precomputed_passage_embeddings_path="index_store/embeddings.npy",
        precomputed_entity_embeddings_path="ppr_graph/seed_store/entity_embeddings.npy",
        precomputed_sentence_embeddings_path="ppr_graph/seed_store/sentence_embeddings.npy",
        precomputed_corpus_path="/path/to/corpus.jsonl",
    )
    rag = LinearRAG(cfg)
    results = rag.retrieve([{"question": "...", "answer": ""}])
"""

from LinearRAG.LinearRAG import LinearRAG, PrecomputedGraphIndex
from LinearRAG.config import LinearRAGConfig
from LinearRAG.utils import LLM_Model, min_max_normalize, normalize_answer, setup_logging
from LinearRAG.ner import SpacyNER, IndicNER

__all__ = [
    "LinearRAG",
    "LinearRAGConfig",
    "PrecomputedGraphIndex",
    "LLM_Model",
    "min_max_normalize",
    "normalize_answer",
    "setup_logging",
    "SpacyNER",
    "IndicNER",
]
