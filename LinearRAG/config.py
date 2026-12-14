"""LinearRAG configuration.

Extends the gold LinearRAGConfig with precomputed-graph paths so the same
dataclass works for both the original igraph-based mode and our precomputed
graph_store + .npy mode.
"""
from dataclasses import dataclass, field
from LinearRAG.utils import LLM_Model


@dataclass
class LinearRAGConfig:
    dataset_name: str

    # ------------------------------------------------------------------ #
    # Embedding / model settings
    # ------------------------------------------------------------------ #
    embedding_model: object = None          # sentence-transformers model instance
    embedding_model_name: str = "all-mpnet-base-v2"
    llm_model: LLM_Model = None
    chunk_token_size: int = 1000
    chunk_overlap_token_size: int = 100
    spacy_model: str = "en_core_web_trf"
    use_spacy_ner: bool = True
    kg_path: str = None                     # path to precomputed KG jsonl
    working_dir: str = "./import"
    batch_size: int = 256
    max_workers: int = 16

    # ------------------------------------------------------------------ #
    # Retrieval hyper-parameters  (gold defaults)
    # ------------------------------------------------------------------ #
    retrieval_top_k: int = 5
    max_iterations: int = 3
    top_k_sentence: int = 1
    passage_ratio: float = 1.5
    passage_node_weight: float = 0.05
    damping: float = 0.5
    iteration_threshold: float = 0.5
    use_vectorized_retrieval: bool = False

    # Qwen3 embedding query prompt
    use_qwen3_embedding: bool = False

    # Fuzzy seed entity matching threshold.
    # get_seed_entities tries token-overlap first; only falls back to embedding
    # similarity when the best overlap score is below this value.
    # 1.0 = all query tokens must appear in the corpus entity (exact containment).
    # Lower values (e.g. 0.5) allow partial matches before falling back.
    fuzzy_seed_threshold: float = 0.6
    dpr_top_k: int = 200          # ANN candidates per NER entity before fuzzy re-rank

    # Attribute-query hybrid boost
    enable_hybrid_attribute_fallback: bool = False
    attribute_keyword_boost: float = 0.25
    attribute_query_keywords: list = field(default_factory=lambda: [
        "born", "birth", "where", "when", "located", "location", "founded", "founder",
        "died", "death", "nationality", "capital", "date", "year"
    ])

    # ------------------------------------------------------------------ #
    # Precomputed graph paths  (set all four to enable precomputed mode)
    # ------------------------------------------------------------------ #
    precomputed_graph_store_path: str = None
    precomputed_passage_embeddings_path: str = None
    precomputed_entity_embeddings_path: str = None
    precomputed_sentence_embeddings_path: str = None
    precomputed_corpus_path: str = None

    # Passages supplied in-memory by the caller instead of corpus_path /
    # passage_embeddings_path (MAST-Indic's shared store: LinearRAG's passage
    # nodes are SearchIndex's own rows, so its matrix/texts are reused rather
    # than loaded a second time). Set all three together.
    precomputed_passage_ids: list = None       # node ids, row order
    precomputed_passage_texts: list = None     # same order
    precomputed_passage_matrix: object = None  # [|P|, d] ndarray (may be mmap)
