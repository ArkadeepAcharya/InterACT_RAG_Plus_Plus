"""LinearRAG — gold source adapted for precomputed graph_store + .npy embeddings.

All retrieval logic (calculate_entity_scores, calculate_passage_scores,
get_seed_entities, run_ppr, vectorized path) is taken verbatim from:
  https://github.com/ArkadeepAcharya/LinearRAG/blob/main/src/LinearRAG.py

The only additions are:
  1.  A `PrecomputedGraphIndex` dataclass that loads adjacency.npz,
      entity_embeddings.npy, sentence_embeddings.npy, passage_embeddings.npy
      and exposes the same interface the gold code uses internally.
  2.  A `precomputed` branch in __init__ / retrieve that bypasses igraph and
      EmbeddingStore entirely when the four precomputed paths are provided in
      the config.
  3.  Import paths use `LinearRAG.*` instead of `src.*`.

Everything else — class name, method signatures, algorithm bodies — is
identical to the gold source.
"""
from LinearRAG.utils import min_max_normalize, compute_mdhash_id
import os
import json
from collections import defaultdict
import numpy as np
import math
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
from LinearRAG.ner import SpacyNER, IndicNER
import re
import logging
import torch
import scipy.sparse as sp
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Load .env so MAST_EMBED_*_INSTRUCTION vars are available even when imported
# stand-alone.  A .env already sourced by the calling process is not overridden.
# ---------------------------------------------------------------------------
try:
    from dotenv import load_dotenv as _load_dotenv
    _load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
except ImportError:
    pass

# ---------------------------------------------------------------------------
# Qwen3-Embedding instruction prefixes (query side only — asymmetric).
# Corpus / entity / passage embeddings are stored without any prefix.
# ---------------------------------------------------------------------------
_SEED_INSTRUCTION    = os.environ.get(
    "MAST_EMBED_SEED_INSTRUCTION",
    "Instruct: Retrieve the most similar entity\nQuery: ",
).replace("\\n", "\n")

_PASSAGE_INSTRUCTION = os.environ.get(
    "MAST_EMBED_PASSAGE_INSTRUCTION",
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ",
).replace("\\n", "\n")

_SENTENCE_INSTRUCTION = os.environ.get(
    "MAST_EMBED_SENTENCE_INSTRUCTION",
    "Instruct: Retrieve sentences that are factually relevant to the query\nQuery: ",
).replace("\\n", "\n")

# Seed entity activation thresholds
_SEED_HIGH_THRESHOLD = float(os.environ.get("MAST_SEED_HIGH_SIM_THRESHOLD", "0.82"))
_SEED_LOW_THRESHOLD  = float(os.environ.get("MAST_SEED_LOW_SIM_THRESHOLD",  "0.75"))


def _matvec(matrix, query, block_rows: int = 65536):
    """`matrix @ query` in float32 without materialising a float32 copy of a
    float16 (or memory-mapped) `matrix` -- processed in row blocks. float32
    matrices go straight to BLAS."""
    query = np.asarray(query, dtype=np.float32)
    if matrix.dtype == np.float32:
        return matrix @ query
    out = np.empty((matrix.shape[0],) + query.shape[1:], dtype=np.float32)
    for start in range(0, matrix.shape[0], block_rows):
        out[start:start + block_rows] = np.asarray(matrix[start:start + block_rows], dtype=np.float32) @ query
    return out


# igraph is optional — only needed for the non-precomputed path
try:
    import igraph as ig
    _IGRAPH_AVAILABLE = True
except ImportError:
    ig = None
    _IGRAPH_AVAILABLE = False


# ---------------------------------------------------------------------------
# EmbeddingStore — used only in the non-precomputed path
# ---------------------------------------------------------------------------

class EmbeddingStore:
    """Minimal in-memory embedding store (no parquet dependency)."""
    def __init__(self, embedding_model, model_name_or_path=None,
                 db_filename=None, batch_size=256, namespace="", use_qwen3=False):
        self.embedding_model = embedding_model
        self.db_filename = db_filename
        self.batch_size = batch_size
        self.namespace = namespace
        self.use_qwen3 = use_qwen3

        self.hash_ids: List[str] = []
        self.texts: List[str] = []
        self.embeddings: List = []
        self.hash_id_to_text: Dict[str, str] = {}
        self.hash_id_to_idx: Dict[str, int] = {}
        self.text_to_hash_id: Dict[str, str] = {}

        self._load_data()

    def _load_data(self):
        if self.db_filename and os.path.exists(self.db_filename):
            try:
                import pandas as pd
                df = pd.read_parquet(self.db_filename)
                self.hash_ids = df["hash_id"].values.tolist()
                self.texts    = df["text"].values.tolist()
                self.embeddings = df["embedding"].values.tolist()
                self.hash_id_to_idx  = {h: i for i, h in enumerate(self.hash_ids)}
                self.hash_id_to_text = {h: t for h, t in zip(self.hash_ids, self.texts)}
                self.text_to_hash_id = {t: h for t, h in zip(self.texts, self.hash_ids)}
                logger.info(f"[{self.namespace}] Loaded {len(self.hash_ids)} records")
            except Exception as e:
                logger.warning(f"[{self.namespace}] Could not load {self.db_filename}: {e}")

    def insert_text(self, text_list):
        nodes_dict = {
            compute_mdhash_id(t, prefix=self.namespace + "-"): {"content": t}
            for t in text_list
        }
        existing   = set(self.hash_ids)
        missing_ids = [h for h in nodes_dict if h not in existing]
        texts_to_encode = [nodes_dict[h]["content"] for h in missing_ids]
        if not texts_to_encode:
            return
        _kw = {"prompt_name": "query"} if self.use_qwen3 else {}
        embs = self.embedding_model.encode(
            texts_to_encode, normalize_embeddings=True,
            show_progress_bar=False, batch_size=self.batch_size, **_kw
        )
        self._upsert(missing_ids, texts_to_encode, embs)

    def _upsert(self, hash_ids, texts, embeddings):
        self.hash_ids.extend(hash_ids)
        self.texts.extend(texts)
        self.embeddings.extend(embeddings)
        self.hash_id_to_idx  = {h: i for i, h in enumerate(self.hash_ids)}
        self.hash_id_to_text = {h: t for h, t in zip(self.hash_ids, self.texts)}
        self.text_to_hash_id = {t: h for t, h in zip(self.texts, self.hash_ids)}
        if self.db_filename:
            self._save_data()

    def _save_data(self):
        import pandas as pd
        df = pd.DataFrame({
            "hash_id": self.hash_ids,
            "text":    self.texts,
            "embedding": self.embeddings,
        })
        os.makedirs(os.path.dirname(self.db_filename), exist_ok=True)
        df.to_parquet(self.db_filename, index=False)

    def get_hash_id_to_text(self):
        from copy import deepcopy
        return deepcopy(self.hash_id_to_text)

    def encode_texts(self, texts):
        _kw = {"prompt_name": "query"} if self.use_qwen3 else {}
        return self.embedding_model.encode(
            texts, normalize_embeddings=True,
            show_progress_bar=False, batch_size=self.batch_size, **_kw
        )

    def get_embeddings(self, hash_ids):
        if not hash_ids:
            return np.array([])
        indices = np.array([self.hash_id_to_idx[h] for h in hash_ids], dtype=np.intp)
        return np.array(self.embeddings)[indices]


# ---------------------------------------------------------------------------
# PrecomputedGraphIndex — wraps our graph_store + .npy artifacts and exposes
# the same attributes the gold code expects: entity_hash_ids, sentence_hash_ids,
# passage_hash_ids, *_embeddings, entity_to_sentence CSR, etc.
# ---------------------------------------------------------------------------

@dataclass
class PrecomputedGraphIndex:
    """Loaded once at init, reused for every query.

    Attributes expose the same interface used inside LinearRAG methods so that
    the gold retrieve logic can read self.graph_index.* without modification.
    """
    # Lists / arrays
    entities:        List[str]           # canonical names, nid-ascending order
    sentences:       List[str]           # verbalized triplets, nid-ascending
    passage_doc_ids: List[str]           # corpus-row order
    p_nids:          np.ndarray          # [|P|] int32
    e_nids:          np.ndarray          # [|E|] int32
    s_nids:          np.ndarray          # [|S|] int32

    # Sub-matrices
    entity_to_sentence: sp.csr_matrix   # [|E|, |S|]
    sentence_to_entity: sp.csr_matrix   # [|S|, |E|]
    C:                  sp.csr_matrix   # [|P|, |E|] binary contain

    # Embeddings (memory-mapped OK)
    entity_embeddings:   np.ndarray      # [|E|, d]
    sentence_embeddings: np.ndarray      # [|S|, d]
    passage_embeddings:  np.ndarray      # [|P|, d]

    # Raw dicts kept for compatibility
    passage_nid: Dict[str, int] = field(default_factory=dict)
    entity_nid:  Dict[str, int] = field(default_factory=dict)
    stats:       Dict           = field(default_factory=dict)

    @staticmethod
    def load(
        graph_store: str,
        passage_embeddings_path: Optional[str],
        corpus_path: Optional[str],
        entity_embeddings_path: str,
        sentence_embeddings_path: str,
        passage_ids: Optional[List[str]] = None,
        passage_embeddings: Optional[np.ndarray] = None,
    ) -> "PrecomputedGraphIndex":
        """`passage_ids` / `passage_embeddings`, if given, are the passage
        order and matrix the caller already has in memory (MAST-Indic's own
        store shares them with `SearchIndex`) -- otherwise they're read from
        `corpus_path` / `passage_embeddings_path` as before. All .npy files
        are memory-mapped rather than read into RAM."""
        logger.info("[PrecomputedGraphIndex.load] loading indexes …")

        with open(os.path.join(graph_store, "passage_index.json")) as f:
            passage_nid: Dict[str, int] = json.load(f)
        with open(os.path.join(graph_store, "entity_index.json")) as f:
            entity_nid: Dict[str, int] = json.load(f)
        with open(os.path.join(graph_store, "stats.json")) as f:
            stats: Dict = json.load(f)

        # Entity ordering: ascending nid
        e_items  = sorted(entity_nid.items(), key=lambda x: x[1])
        e_nids   = np.array([nid for _, nid in e_items], dtype=np.int32)
        entities = [name for name, _ in e_items]

        # Sentence nids: prefer sentence_index.json, fall back to set-subtraction
        # (compatible with both the new LinearRAG/graph_store and old ppr_graph/graph_store)
        sentence_index_path = os.path.join(graph_store, "sentence_index.json")
        if os.path.exists(sentence_index_path):
            with open(sentence_index_path) as f:
                sent_nid_map: Dict[str, int] = json.load(f)
            s_items = sorted(sent_nid_map.items(), key=lambda x: x[1])
            s_nids  = np.array([nid for _, nid in s_items], dtype=np.int32)
        else:
            pe_set = set(passage_nid.values()) | set(entity_nid.values())
            # Use the named-node count (passages + entities + sentences) rather than
            # n_nodes, which may be larger when an adjacency patch has been merged in
            # (e.g. PMEB bridge nodes).  n_triplets == n_sentences in this graph.
            n_named = (stats["n_passages"] + stats["n_entities"]
                       + stats["n_triplets"])
            mask   = np.ones(n_named, dtype=bool)
            mask[np.array(sorted(pe_set), dtype=np.int32)] = False
            s_nids = np.nonzero(mask)[0].astype(np.int32)

        # Sentence labels, in s_nids order. `sentences.jsonl` (written by
        # `mast_indic.ingest linearrag`) has them directly; older stores only
        # have them inside nodes.jsonl (type="sentence" or "triplet").
        logger.info("[PrecomputedGraphIndex.load] reading sentence labels …")
        sentences_path = os.path.join(graph_store, "sentences.jsonl")
        if os.path.exists(sentences_path):
            with open(sentences_path, encoding="utf-8") as f:
                sentences = [json.loads(line) for line in f]
        else:
            s_nid_set = set(s_nids.tolist())
            nid_to_label: Dict[int, str] = {}
            with open(os.path.join(graph_store, "nodes.jsonl"), encoding="utf-8") as f:
                for line in f:
                    if '"sentence"' not in line and '"triplet"' not in line:
                        continue
                    node = json.loads(line)
                    nid  = node["nid"]
                    if nid in s_nid_set:
                        nid_to_label[nid] = node["label"]
            sentences = [nid_to_label[nid] for nid in s_nids.tolist()]

        # Passage ordering: the caller's (shared store) or corpus-row order
        if passage_ids is not None:
            passage_doc_ids = list(passage_ids)
        else:
            logger.info("[PrecomputedGraphIndex.load] scanning corpus …")
            passage_doc_ids = []
            with open(corpus_path, encoding="utf-8") as f:
                for line in f:
                    rec = json.loads(line)
                    passage_doc_ids.append(rec.get("id", "") or rec.get("doc_id", ""))
        p_nids = np.array([passage_nid[d] for d in passage_doc_ids], dtype=np.int32)

        # Sub-matrices from adjacency
        logger.info("[PrecomputedGraphIndex.load] loading adjacency.npz …")
        A   = sp.load_npz(os.path.join(graph_store, "adjacency.npz"))
        E2S = A[e_nids, :][:, s_nids].tocsr().astype(np.float32)
        S2E = E2S.T.tocsr()
        C   = A[p_nids, :][:, e_nids].tocsr().astype(np.float32)

        # Embeddings -- memory-mapped: pages load on demand and are shared via
        # the OS page cache instead of each being copied into process RAM
        # (these were ~38 GB / ~28 GB / ~5 GB np.load()s on the full corpus).
        logger.info("[PrecomputedGraphIndex.load] mapping embeddings …")
        entity_embeddings   = np.load(entity_embeddings_path, mmap_mode="r")
        sentence_embeddings = np.load(sentence_embeddings_path, mmap_mode="r")
        if passage_embeddings is None:
            passage_embeddings = np.load(passage_embeddings_path, mmap_mode="r")

        assert entity_embeddings.shape[0]   == len(entities),  \
            f"entity_embeddings {entity_embeddings.shape[0]} != |E|={len(entities)}"
        assert sentence_embeddings.shape[0] == len(sentences), \
            f"sentence_embeddings {sentence_embeddings.shape[0]} != |S|={len(sentences)}"
        assert passage_embeddings.shape[0]  == len(p_nids),    \
            f"passage_embeddings {passage_embeddings.shape[0]} != |P|={len(p_nids)}"

        logger.info(
            f"[PrecomputedGraphIndex.load] done. "
            f"|P|={len(p_nids)}, |E|={len(entities)}, |S|={len(sentences)}"
        )
        return PrecomputedGraphIndex(
            entities=entities,
            sentences=sentences,
            passage_doc_ids=passage_doc_ids,
            p_nids=p_nids, e_nids=e_nids, s_nids=s_nids,
            entity_to_sentence=E2S, sentence_to_entity=S2E, C=C,
            entity_embeddings=entity_embeddings,
            sentence_embeddings=sentence_embeddings,
            passage_embeddings=passage_embeddings,
            passage_nid=passage_nid, entity_nid=entity_nid, stats=stats,
        )


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class LinearRAG:
    def __init__(self, global_config):
        self.config = global_config
        logger.info(f"Initializing LinearRAG with config: {self.config}")

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.dataset_name = global_config.dataset_name
        self.llm_model    = self.config.llm_model

        # ----------------------------------------------------------------
        # Precomputed mode — load graph_store + .npy artifacts
        # ----------------------------------------------------------------
        cfg = self.config
        shared_passages = cfg.precomputed_passage_ids is not None
        self.precomputed = bool(
            cfg.precomputed_graph_store_path
            and cfg.precomputed_entity_embeddings_path
            and cfg.precomputed_sentence_embeddings_path
            and (shared_passages or (cfg.precomputed_passage_embeddings_path and cfg.precomputed_corpus_path))
        )

        if self.precomputed:
            logger.info("LinearRAG: precomputed mode — bypassing igraph/EmbeddingStore.")
            self.graph_index = PrecomputedGraphIndex.load(
                graph_store=cfg.precomputed_graph_store_path,
                passage_embeddings_path=cfg.precomputed_passage_embeddings_path,
                corpus_path=cfg.precomputed_corpus_path,
                entity_embeddings_path=cfg.precomputed_entity_embeddings_path,
                sentence_embeddings_path=cfg.precomputed_sentence_embeddings_path,
                passage_ids=cfg.precomputed_passage_ids,
                passage_embeddings=cfg.precomputed_passage_matrix,
            )
            # Expose flat arrays with the same names used in the gold BFS/vectorized code.
            # No np.array() here: that copied every (memory-mapped) matrix into RAM
            # a second time -- the single biggest memory cost of loading LinearRAG.
            self.entity_hash_ids    = self.graph_index.entities
            self.entity_embeddings  = self.graph_index.entity_embeddings
            self.sentence_hash_ids  = self.graph_index.sentences
            self.sentence_embeddings = self.graph_index.sentence_embeddings
            self.passage_hash_ids   = self.graph_index.passage_doc_ids
            self.passage_embeddings = self.graph_index.passage_embeddings

            # Build hash-id lookup dicts from CSR matrices (same structure gold code expects)
            logger.info("Building entity↔sentence hash-id dicts from CSR …")
            e2s_coo = self.graph_index.entity_to_sentence.tocoo()
            self.entity_hash_id_to_sentence_hash_ids: Dict[str, List[str]] = defaultdict(list)
            for e_idx, s_idx in zip(e2s_coo.row, e2s_coo.col):
                self.entity_hash_id_to_sentence_hash_ids[
                    self.entity_hash_ids[e_idx]
                ].append(self.sentence_hash_ids[s_idx])

            s2e_coo = self.graph_index.sentence_to_entity.tocoo()
            self.sentence_hash_id_to_entity_hash_ids: Dict[str, List[str]] = defaultdict(list)
            for s_idx, e_idx in zip(s2e_coo.row, s2e_coo.col):
                self.sentence_hash_id_to_entity_hash_ids[
                    self.sentence_hash_ids[s_idx]
                ].append(self.entity_hash_ids[e_idx])

            # Passage node index maps (corpus-row index IS the "node idx" here)
            self.node_name_to_vertex_idx: Dict[str, int] = {
                doc_id: i for i, doc_id in enumerate(self.passage_hash_ids)
            }
            # For entities: map entity name → its position in entity_hash_ids
            for i, name in enumerate(self.entity_hash_ids):
                self.node_name_to_vertex_idx[name] = len(self.passage_hash_ids) + i

            self.passage_node_indices = list(range(len(self.passage_hash_ids)))
            # p_idx == node_idx in precomputed mode (passages are nodes 0..|P|-1)
            self._p_idx_to_node_idx = np.arange(len(self.passage_hash_ids), dtype=np.int32)
            # entity hash_id → C_count column index (built once here, not lazily on first query)
            self._entity_hash_id_to_col = {
                hid: i for i, hid in enumerate(self.entity_hash_ids)
            }
            # sentence hash_id → row index in sentence_embeddings (was lazily built, costing
            # time on first BFS call; moved here so every query pays zero for this lookup)
            self._sid_to_idx = {s: i for i, s in enumerate(self.sentence_hash_ids)}
            # entity hash_id → node_idx in entity_weights vector (|P| + col_idx)
            num_p = len(self.passage_hash_ids)
            self._entity_hid_to_node_idx = {
                hid: num_p + i for i, hid in enumerate(self.entity_hash_ids)
            }

            # Fake EmbeddingStore-like objects so calculate_passage_scores can call
            # .hash_ids and .hash_id_to_text without branching
            self.passage_embedding_store = _PassageProxy(
                self.passage_hash_ids,
                cfg.precomputed_passage_texts if shared_passages
                else self._load_corpus_texts(cfg.precomputed_corpus_path),
            )
            self.entity_embedding_store = _EntityProxy(self.entity_hash_ids)

            # Vectorized sparse matrices (same build as gold _precompute_sparse_matrices)
            if self.config.use_vectorized_retrieval:
                logger.info("Building torch sparse matrices for vectorized retrieval …")
                self._build_sparse_from_graphindex()

        else:
            # ----------------------------------------------------------------
            # Original igraph + EmbeddingStore mode  (gold code unchanged)
            # ----------------------------------------------------------------
            if not _IGRAPH_AVAILABLE:
                raise ImportError("igraph is required for non-precomputed mode. "
                                  "Install it with: pip install python-igraph")
            retrieval_method = ("Vectorized Matrix-based"
                                if self.config.use_vectorized_retrieval else "BFS Iteration")
            logger.info(f"Using retrieval method: {retrieval_method}")
            self.load_embedding_store()
            self.graph = ig.Graph(directed=False)

        # NER setup
        if self.config.use_spacy_ner:
            self.spacy_ner = SpacyNER(self.config.spacy_model)
            self.llm_ner   = None
        elif self.precomputed:
            self.llm_ner = None
        else:
            self.llm_ner = IndicNER()

        # Fuzzy token index removed — seed selection now uses pure embedding
        # cosine similarity (see get_seed_entities / _SEED_HIGH_THRESHOLD).
        self._entity_tokens = None
        self._entity_names_lower = []
        self._token_to_entity_indices = {}

    # ------------------------------------------------------------------
    # Precomputed-mode helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _load_corpus_texts(corpus_path: str) -> List[str]:
        texts = []
        with open(corpus_path, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                texts.append(
                    rec.get("contents") or rec.get("text") or
                    rec.get("chunk") or rec.get("document", "")
                )
        return texts

    def _build_sparse_from_graphindex(self):
        """Build torch sparse COO tensors from the precomputed CSR matrices."""
        e2s_coo = self.graph_index.entity_to_sentence.tocoo()
        s2e_coo = self.graph_index.sentence_to_entity.tocoo()
        num_e   = len(self.entity_hash_ids)
        num_s   = len(self.sentence_hash_ids)

        e2s_idx = torch.tensor(
            np.stack([e2s_coo.row, e2s_coo.col]), dtype=torch.long)
        self.entity_to_sentence_sparse = torch.sparse_coo_tensor(
            e2s_idx,
            torch.ones(len(e2s_coo.data), dtype=torch.float32),
            (num_e, num_s), device=self.device,
        ).coalesce()

        s2e_idx = torch.tensor(
            np.stack([s2e_coo.row, s2e_coo.col]), dtype=torch.long)
        self.sentence_to_entity_sparse = torch.sparse_coo_tensor(
            s2e_idx,
            torch.ones(len(s2e_coo.data), dtype=torch.float32),
            (num_s, num_e), device=self.device,
        ).coalesce()

    # ------------------------------------------------------------------
    # Original non-precomputed methods (gold, unchanged)
    # ------------------------------------------------------------------

    def load_embedding_store(self):
        use_qwen3 = getattr(self.config, "use_qwen3_embedding", False)
        mn = getattr(self.config, "embedding_model_name", "all-mpnet-base-v2")
        self.passage_embedding_store  = EmbeddingStore(
            self.config.embedding_model, model_name_or_path=mn,
            db_filename=os.path.join(self.config.working_dir, self.dataset_name,
                                     "passage_embedding.parquet"),
            batch_size=self.config.batch_size, namespace="passage", use_qwen3=use_qwen3)
        self.entity_embedding_store   = EmbeddingStore(
            self.config.embedding_model, model_name_or_path=mn,
            db_filename=os.path.join(self.config.working_dir, self.dataset_name,
                                     "entity_embedding.parquet"),
            batch_size=self.config.batch_size, namespace="entity", use_qwen3=use_qwen3)
        self.sentence_embedding_store = EmbeddingStore(
            self.config.embedding_model, model_name_or_path=mn,
            db_filename=os.path.join(self.config.working_dir, self.dataset_name,
                                     "sentence_embedding.parquet"),
            batch_size=self.config.batch_size, namespace="sentence", use_qwen3=use_qwen3)

    def load_existing_data(self, passage_hash_ids):
        self.ner_results_path = os.path.join(
            self.config.working_dir, self.dataset_name, "ner_results.json")
        if os.path.exists(self.ner_results_path):
            existing = json.load(open(self.ner_results_path))
            ep = existing["passage_hash_id_to_entities"]
            es = existing["sentence_to_entities"]
            new_ids = set(passage_hash_ids) - set(ep.keys())
            return ep, es, new_ids
        return {}, {}, passage_hash_ids

    # ------------------------------------------------------------------
    # retrieve — dispatches to precomputed or igraph path
    # ------------------------------------------------------------------

    def retrieve(self, questions):
        if self.precomputed:
            return self._retrieve_precomputed(questions)
        return self._retrieve_igraph(questions)

    def _retrieve_precomputed(self, questions):
        retrieval_results = []
        for question_info in tqdm(questions, desc="Retrieving (precomputed)"):
            question = question_info["question"]

            # ── Step 0: NER (CPU-only, instant) ────────────────────────────
            if self.config.use_spacy_ner:
                ner_entities = list(self.spacy_ner.question_ner(question))
            else:
                ner_entities = list(self.llm_ner.question_ner(question))

            # ── Step 1: single batch embed call for everything ──────────────
            # Slots: [0] passage query, [1] sentence query, [2..] NER entities
            batch_texts = (
                [_PASSAGE_INSTRUCTION  + question,
                 _SENTENCE_INSTRUCTION + question]
                + [_SEED_INSTRUCTION + qe.lower() for qe in ner_entities]
            )
            _batch = self.config.embedding_model.encode(
                batch_texts, normalize_embeddings=True,
                show_progress_bar=False, batch_size=self.config.batch_size,
            )
            if _batch.ndim == 1:
                _batch = _batch[np.newaxis, :]
            _batch = _batch.astype(np.float32)

            question_embedding    = _batch[0]   # passage / DPR
            sentence_embedding    = _batch[1]   # BFS sentence gating
            ner_embeddings        = _batch[2:] if ner_entities else np.empty((0, _batch.shape[1]), dtype=np.float32)

            # ── Stage 1a: seed entities ─────────────────────────────────────
            seed_entity_indices, seed_entities, seed_entity_hash_ids, seed_entity_scores = \
                self.get_seed_entities(
                    question,
                    ner_entities=ner_entities,
                    ner_embeddings=ner_embeddings,
                )

            if seed_entities:
                sorted_hash_ids, sorted_scores = self.graph_search_with_seed_entities(
                    question, question_embedding,
                    seed_entity_indices, seed_entities,
                    seed_entity_hash_ids, seed_entity_scores,
                    sentence_embedding=sentence_embedding,
                )
                final_hash_ids = sorted_hash_ids[: self.config.retrieval_top_k]
                final_scores   = sorted_scores[: self.config.retrieval_top_k]
                final_passages = [
                    self.passage_embedding_store.hash_id_to_text[h]
                    for h in final_hash_ids
                ]
            else:
                sorted_indices, sorted_scores = self.dense_passage_retrieval(question_embedding)
                final_indices  = sorted_indices[: self.config.retrieval_top_k]
                final_scores   = sorted_scores[: self.config.retrieval_top_k]
                final_passages = [
                    self.passage_embedding_store.texts[i] for i in final_indices
                ]

            retrieval_results.append({
                "question":             question,
                "sorted_passage":       final_passages,
                "sorted_passage_scores": final_scores,
                "gold_answer":          question_info.get("answer", ""),
            })
        return retrieval_results

    def _retrieve_igraph(self, questions):
        """Original igraph-based retrieve (gold code, unchanged)."""
        self.entity_hash_ids   = list(self.entity_embedding_store.hash_id_to_text.keys())
        self.entity_embeddings = np.array(self.entity_embedding_store.embeddings)
        self.passage_hash_ids  = list(self.passage_embedding_store.hash_id_to_text.keys())
        self.passage_embeddings = np.array(self.passage_embedding_store.embeddings)
        self.sentence_hash_ids  = list(self.sentence_embedding_store.hash_id_to_text.keys())
        self.sentence_embeddings = np.array(self.sentence_embedding_store.embeddings)
        # Fuzzy token sets removed — seed selection uses embedding similarity
        self._entity_tokens = []
        self.node_name_to_vertex_idx = {
            v["name"]: v.index for v in self.graph.vs if "name" in v.attributes()
        }
        self.vertex_idx_to_node_name = {
            v.index: v["name"] for v in self.graph.vs if "name" in v.attributes()
        }

        if self.config.use_vectorized_retrieval:
            logger.info("Precomputing sparse adjacency matrices …")
            self._precompute_sparse_matrices()

        retrieval_results = []
        for question_info in tqdm(questions, desc="Retrieving"):
            question = question_info["question"]
            question_embedding = self.config.embedding_model.encode(
                question, normalize_embeddings=True,
                show_progress_bar=False, batch_size=self.config.batch_size)
            seed_entity_indices, seed_entities, seed_entity_hash_ids, seed_entity_scores = \
                self.get_seed_entities(question)
            if len(seed_entities) != 0:
                sorted_passage_hash_ids, sorted_passage_scores = \
                    self.graph_search_with_seed_entities(
                        question, question_embedding,
                        seed_entity_indices, seed_entities,
                        seed_entity_hash_ids, seed_entity_scores)
                final_passage_hash_ids = sorted_passage_hash_ids[: self.config.retrieval_top_k]
                final_passage_scores   = sorted_passage_scores[: self.config.retrieval_top_k]
                final_passages = [
                    self.passage_embedding_store.hash_id_to_text[h]
                    for h in final_passage_hash_ids
                ]
            else:
                sorted_passage_indices, sorted_passage_scores = \
                    self.dense_passage_retrieval(question_embedding)
                final_passage_indices = sorted_passage_indices[: self.config.retrieval_top_k]
                final_passage_scores  = sorted_passage_scores[: self.config.retrieval_top_k]
                final_passages = [
                    self.passage_embedding_store.texts[i] for i in final_passage_indices
                ]
            retrieval_results.append({
                "question":              question,
                "sorted_passage":        final_passages,
                "sorted_passage_scores": final_passage_scores,
                "gold_answer":           question_info["answer"],
            })
        return retrieval_results

    # ------------------------------------------------------------------
    # Gold retrieval core — VERBATIM from source
    # ------------------------------------------------------------------

    def _precompute_sparse_matrices(self):
        num_entities  = len(self.entity_hash_ids)
        num_sentences = len(self.sentence_hash_ids)

        e2s_indices, e2s_values = [], []
        for entity_hash_id, sentence_hash_ids in self.entity_hash_id_to_sentence_hash_ids.items():
            entity_idx = self.entity_embedding_store.hash_id_to_idx[entity_hash_id]
            for sentence_hash_id in sentence_hash_ids:
                sentence_idx = self.sentence_embedding_store.hash_id_to_idx[sentence_hash_id]
                e2s_indices.append([entity_idx, sentence_idx])
                e2s_values.append(1.0)

        s2e_indices, s2e_values = [], []
        for sentence_hash_id, entity_hash_ids in self.sentence_hash_id_to_entity_hash_ids.items():
            sentence_idx = self.sentence_embedding_store.hash_id_to_idx[sentence_hash_id]
            for entity_hash_id in entity_hash_ids:
                entity_idx = self.entity_embedding_store.hash_id_to_idx[entity_hash_id]
                s2e_indices.append([sentence_idx, entity_idx])
                s2e_values.append(1.0)

        if e2s_indices:
            e2s_t = torch.tensor(e2s_indices, dtype=torch.long).t()
            self.entity_to_sentence_sparse = torch.sparse_coo_tensor(
                e2s_t, torch.tensor(e2s_values, dtype=torch.float32),
                (num_entities, num_sentences), device=self.device).coalesce()
        else:
            self.entity_to_sentence_sparse = torch.sparse_coo_tensor(
                torch.zeros((2, 0), dtype=torch.long),
                torch.zeros(0, dtype=torch.float32),
                (num_entities, num_sentences), device=self.device)

        if s2e_indices:
            s2e_t = torch.tensor(s2e_indices, dtype=torch.long).t()
            self.sentence_to_entity_sparse = torch.sparse_coo_tensor(
                s2e_t, torch.tensor(s2e_values, dtype=torch.float32),
                (num_sentences, num_entities), device=self.device).coalesce()
        else:
            self.sentence_to_entity_sparse = torch.sparse_coo_tensor(
                torch.zeros((2, 0), dtype=torch.long),
                torch.zeros(0, dtype=torch.float32),
                (num_sentences, num_entities), device=self.device)

    def graph_search_with_seed_entities(self, question, question_embedding,
                                         seed_entity_indices, seed_entities,
                                         seed_entity_hash_ids, seed_entity_scores,
                                         sentence_embedding=None):
        # Use dedicated sentence embedding for BFS gating when provided
        _sent_emb = sentence_embedding if sentence_embedding is not None else question_embedding
        if self.config.use_vectorized_retrieval:
            entity_weights, actived_entities = self.calculate_entity_scores_vectorized(
                _sent_emb, seed_entity_indices, seed_entities,
                seed_entity_hash_ids, seed_entity_scores)
        else:
            entity_weights, actived_entities = self.calculate_entity_scores(
                _sent_emb, seed_entity_indices, seed_entities,
                seed_entity_hash_ids, seed_entity_scores)
        passage_weights = self.calculate_passage_scores(
            question, question_embedding, actived_entities)
        node_weights = entity_weights + passage_weights
        ppr_sorted_passage_indices, ppr_sorted_passage_scores = self.run_ppr(node_weights)
        return ppr_sorted_passage_indices, ppr_sorted_passage_scores

    def run_ppr(self, node_weights):
        if self.precomputed:
            return self._run_ppr_precomputed(node_weights)
        reset_prob = np.where(
            np.isnan(node_weights) | (node_weights < 0), 0, node_weights)
        pagerank_scores = self.graph.personalized_pagerank(
            vertices=range(len(self.node_name_to_vertex_idx)),
            damping=self.config.damping,
            directed=False, weights='weight',
            reset=reset_prob, implementation='prpack')
        doc_scores = np.array(
            [pagerank_scores[idx] for idx in self.passage_node_indices])
        sorted_idx = np.argsort(doc_scores)[::-1]
        return (
            [self.vertex_idx_to_node_name[self.passage_node_indices[i]]
             for i in sorted_idx],
            doc_scores[sorted_idx].tolist(),
        )

    def _run_ppr_precomputed(self, node_weights):
        """PPR over the P+E subgraph — matching the original igraph path.

        The original LinearRAG igraph only contains passage + entity nodes
        (sentences are used only during BFS, not PPR).  We replicate that here
        by slicing adjacency.npz to p_nids ∪ e_nids before building A_norm.

        node_weights is indexed as:
          [0 .. |P|-1]           → passage scores  (corpus-row order)
          [|P| .. |P|+|E|-1]     → entity scores
        All other entries are 0.

        The PE submatrix has ~4.16M nodes vs 7.7M for the full graph, which
        cuts PPR cost by ~3.5× compared to the full adjacency.
        """
        num_p = len(self.passage_hash_ids)
        num_e = len(self.entity_hash_ids)

        # Build (or reuse) the cached PE-subgraph A_norm.
        # _prewarm_a_norm in ppr_graph.py pre-builds this at startup.
        if not hasattr(self, "_A_norm"):
            logger.info("[PPR] building P+E subgraph A_norm (first call) …")
            self._build_pe_a_norm()

        # Restart vector in PE-local coordinates (length = num_p + num_e)
        r = np.zeros(num_p + num_e, dtype=np.float32)

        p_weights = node_weights[:num_p]
        nz_p = np.nonzero(p_weights)[0]
        if nz_p.size:
            r[nz_p] = p_weights[nz_p]          # passages are at local indices 0..num_p-1

        e_weights = node_weights[num_p: num_p + num_e]
        nz_e = np.nonzero(e_weights)[0]
        if nz_e.size:
            r[num_p + nz_e] = e_weights[nz_e]  # entities at local indices num_p..num_p+num_e-1

        r_sum = r.sum()
        if r_sum == 0:
            r[:num_p] = 1.0 / num_p
        else:
            r /= r_sum

        x   = r.copy()
        d1  = np.float32(1.0 - self.config.damping)
        d2  = np.float32(self.config.damping)
        top_k     = self.config.retrieval_top_k
        ppr_iters = int(getattr(self.config, "ppr_iters", 15))

        prev_top = None
        for iteration in range(ppr_iters):
            x = d1 * r + d2 * self._A_norm_T.dot(x)
            # Early stop: if top-K passage ranking hasn't changed, we've converged
            curr_top = frozenset(
                np.argpartition(x[:num_p], -top_k)[-top_k:].tolist()
            )
            if curr_top == prev_top:
                break
            prev_top = curr_top

        # Passage scores are in the first num_p slots of x
        passage_ppr = x[:num_p]
        top_local = np.argpartition(passage_ppr, -top_k)[-top_k:]
        top_local = top_local[np.argsort(passage_ppr[top_local])[::-1]]
        return (
            [self.passage_hash_ids[i] for i in top_local],
            passage_ppr[top_local].tolist(),
        )

    def _build_pe_a_norm(self):
        """Build row-stochastic A_norm over the P+E subgraph and cache on self.

        PE node ordering: passages first (corpus-row order = p_nids order),
        then entities (ascending nid order = e_nids order).  This matches the
        node_weights layout used by calculate_entity_scores / calculate_passage_scores.
        """
        logger.info("[PPR] loading adjacency.npz for P+E subgraph …")
        A = sp.load_npz(os.path.join(
            self.config.precomputed_graph_store_path, "adjacency.npz"))

        # global nid ordering for the PE subgraph: passages first, then entities
        pe_nids = np.concatenate([
            self.graph_index.p_nids,   # length num_p, corpus-row order
            self.graph_index.e_nids,   # length num_e, ascending nid order
        ])

        logger.info("[PPR] slicing P+E submatrix (%d nodes) …", len(pe_nids))
        A_pe = A[pe_nids, :][:, pe_nids].tocsr().astype(np.float32)

        row_sums = np.asarray(A_pe.sum(axis=1)).ravel()
        row_sums[row_sums == 0] = 1.0
        self._A_norm   = (sp.diags(1.0 / row_sums, format="csr", dtype=np.float32)
                          @ A_pe).tocsr()
        self._A_norm_T = self._A_norm.T.tocsr()
        logger.info("[PPR] P+E A_norm ready (%d × %d, nnz=%d)",
                    self._A_norm.shape[0], self._A_norm.shape[1], self._A_norm.nnz)

    def calculate_entity_scores(self, question_embedding, seed_entity_indices,
                                  seed_entities, seed_entity_hash_ids, seed_entity_scores):
        # Gold BFS — verbatim
        actived_entities = {}
        # node_weights size: passages + entities (precomputed) or full graph (igraph)
        nw_size = (len(self.passage_hash_ids) + len(self.entity_hash_ids)
                   if self.precomputed else len(self.graph.vs["name"]))
        entity_weights = np.zeros(nw_size)
        e2n = self._entity_hid_to_node_idx  # pre-built at __init__ — O(1) lookup
        for seed_entity_idx, seed_entity, seed_entity_hash_id, seed_entity_score in zip(
                seed_entity_indices, seed_entities,
                seed_entity_hash_ids, seed_entity_scores):
            actived_entities[seed_entity_hash_id] = (seed_entity_idx, seed_entity_score, 1)
            entity_weights[e2n[seed_entity_hash_id]] = seed_entity_score

        used_sentence_hash_ids: Set[str] = set()
        current_entities = actived_entities.copy()
        iteration = 1
        while len(current_entities) > 0 and iteration < self.config.max_iterations:
            new_entities = {}
            for entity_hash_id, (entity_id, entity_score, tier) in current_entities.items():
                if entity_score < self.config.iteration_threshold:
                    continue
                if entity_hash_id not in self.entity_hash_id_to_sentence_hash_ids:
                    continue
                sentence_hash_ids = [
                    sid for sid in self.entity_hash_id_to_sentence_hash_ids[entity_hash_id]
                    if sid not in used_sentence_hash_ids
                ]
                if not sentence_hash_ids:
                    continue
                sentence_indices = self._sentence_indices(sentence_hash_ids)
                sentence_embeddings = self.sentence_embeddings[sentence_indices]
                question_emb = (question_embedding.reshape(-1, 1)
                                if question_embedding.ndim == 1 else question_embedding)
                sentence_similarities = np.dot(sentence_embeddings, question_emb).flatten()
                top_sentence_indices = np.argsort(
                    sentence_similarities)[::-1][: self.config.top_k_sentence]
                for top_idx in top_sentence_indices:
                    top_sentence_hash_id = sentence_hash_ids[top_idx]
                    top_sentence_score   = float(sentence_similarities[top_idx])
                    used_sentence_hash_ids.add(top_sentence_hash_id)
                    for next_entity_hash_id in \
                            self.sentence_hash_id_to_entity_hash_ids[top_sentence_hash_id]:
                        next_entity_score = entity_score * top_sentence_score
                        if next_entity_score < self.config.iteration_threshold:
                            continue
                        next_node_idx = e2n.get(next_entity_hash_id)
                        if next_node_idx is None:
                            continue
                        entity_weights[next_node_idx] += next_entity_score
                        new_entities[next_entity_hash_id] = (
                            next_node_idx, next_entity_score, iteration + 1)
            actived_entities.update(new_entities)
            current_entities = new_entities.copy()
            iteration += 1
        return entity_weights, actived_entities

    def _sentence_indices(self, sentence_hash_ids: List[str]) -> List[int]:
        """Map sentence hash_ids → row indices into self.sentence_embeddings."""
        if self.precomputed:
            # _sid_to_idx is pre-built at __init__ time
            return [self._sid_to_idx[s] for s in sentence_hash_ids if s in self._sid_to_idx]
        return [self.sentence_embedding_store.hash_id_to_idx[sid]
                for sid in sentence_hash_ids]

    def calculate_entity_scores_vectorized(self, question_embedding,
                                            seed_entity_indices, seed_entities,
                                            seed_entity_hash_ids, seed_entity_scores):
        """GPU-accelerated vectorized path — gold code verbatim, node_weights size adapted."""
        nw_size = (len(self.passage_hash_ids) + len(self.entity_hash_ids)
                   if self.precomputed else len(self.graph.vs["name"]))
        entity_weights  = np.zeros(nw_size)
        num_entities    = len(self.entity_hash_ids)
        num_sentences   = len(self.sentence_hash_ids)

        question_emb = (question_embedding.reshape(-1, 1)
                        if question_embedding.ndim == 1 else question_embedding)
        sentence_similarities_np = _matvec(self.sentence_embeddings, question_emb).flatten()
        sentence_similarities = torch.from_numpy(
            sentence_similarities_np).float().to(self.device)
        used_sentence_mask = torch.zeros(
            num_sentences, dtype=torch.bool, device=self.device)

        seed_idx_t  = torch.tensor(
            [[i] for i in seed_entity_indices], dtype=torch.long).t()
        seed_vals_t = torch.tensor(seed_entity_scores, dtype=torch.float32)
        entity_scores_sparse = torch.sparse_coo_tensor(
            seed_idx_t, seed_vals_t, (num_entities,), device=self.device).coalesce()

        entity_scores_dense = torch.zeros(
            num_entities, dtype=torch.float32, device=self.device)
        entity_scores_dense.scatter_(
            0,
            torch.tensor(seed_entity_indices, device=self.device),
            torch.tensor(seed_entity_scores, dtype=torch.float32, device=self.device))

        actived_entities = {}
        for seed_entity_idx, seed_entity, seed_entity_hash_id, seed_entity_score in zip(
                seed_entity_indices, seed_entities,
                seed_entity_hash_ids, seed_entity_scores):
            actived_entities[seed_entity_hash_id] = (seed_entity_idx, seed_entity_score, 0)
            entity_weights[self.node_name_to_vertex_idx[seed_entity_hash_id]] = seed_entity_score

        current_entity_scores_sparse = entity_scores_sparse
        for iteration in range(1, self.config.max_iterations):
            cur_dense = current_entity_scores_sparse.to_dense()
            cur_dense = torch.where(
                cur_dense >= self.config.iteration_threshold,
                cur_dense, torch.zeros_like(cur_dense))
            nz_mask    = cur_dense > 0
            nz_indices = torch.nonzero(nz_mask, as_tuple=False).squeeze(-1)
            if len(nz_indices) == 0:
                break
            nz_values = cur_dense[nz_indices]
            current_entity_scores_sparse = torch.sparse_coo_tensor(
                nz_indices.unsqueeze(0), nz_values,
                (num_entities,), device=self.device).coalesce()

            cur_2d = torch.sparse_coo_tensor(
                torch.stack([nz_indices, torch.zeros_like(nz_indices)]),
                nz_values, (num_entities, 1), device=self.device).coalesce()

            sent_act = torch.sparse.mm(self.entity_to_sentence_sparse.t(), cur_2d)
            if sent_act.is_sparse:
                sent_act = sent_act.to_dense()
            sent_act = sent_act.squeeze()
            sent_act = torch.where(
                used_sentence_mask, torch.zeros_like(sent_act), sent_act)

            selected_list = []
            for i, entity_idx in enumerate(nz_indices):
                entity_row = self.entity_to_sentence_sparse[entity_idx].coalesce()
                entity_sent_indices = entity_row.indices()[0]
                if len(entity_sent_indices) == 0:
                    continue
                avail_mask = ~used_sentence_mask[entity_sent_indices]
                avail_sent = entity_sent_indices[avail_mask]
                if len(avail_sent) == 0:
                    continue
                sims = sentence_similarities[avail_sent]
                k = min(self.config.top_k_sentence, len(sims))
                if k > 0:
                    _, top_local = torch.topk(sims, k)
                    selected_list.append(avail_sent[top_local])

            if selected_list:
                all_selected = torch.unique(torch.cat(selected_list))
                used_sentence_mask[all_selected] = True
                weighted = sent_act * sentence_similarities
                mask2    = torch.zeros(num_sentences, dtype=torch.bool, device=self.device)
                mask2[all_selected] = True
                weighted = torch.where(mask2, weighted, torch.zeros_like(weighted))
            else:
                weighted = torch.zeros(num_sentences, dtype=torch.float32, device=self.device)

            wt_nz    = torch.nonzero(weighted > 0, as_tuple=False).squeeze(-1)
            if len(wt_nz) > 0:
                wt_2d = torch.sparse_coo_tensor(
                    torch.stack([wt_nz, torch.zeros_like(wt_nz)]),
                    weighted[wt_nz], (num_sentences, 1), device=self.device).coalesce()
                next_e = torch.sparse.mm(
                    self.sentence_to_entity_sparse.t(), wt_2d)
                if next_e.is_sparse:
                    next_e = next_e.to_dense()
                next_e = next_e.squeeze()
            else:
                next_e = torch.zeros(
                    num_entities, dtype=torch.float32, device=self.device)

            entity_scores_dense += next_e
            next_np = next_e.cpu().numpy()
            for eidx in np.where(
                    next_np >= self.config.iteration_threshold)[0]:
                score = float(next_np[eidx])
                ehid  = self.entity_hash_ids[eidx]
                actived_entities[ehid] = (int(eidx), score, iteration)

            next_nz = torch.nonzero(next_e > 0, as_tuple=False).squeeze(-1)
            if len(next_nz) > 0:
                current_entity_scores_sparse = torch.sparse_coo_tensor(
                    next_nz.unsqueeze(0), next_e[next_nz],
                    (num_entities,), device=self.device).coalesce()
            else:
                break

        final_np = entity_scores_dense.cpu().numpy()
        for eidx in np.where(final_np > 0)[0]:
            entity_weights[
                self.node_name_to_vertex_idx[self.entity_hash_ids[int(eidx)]]
            ] = float(final_np[eidx])
        return entity_weights, actived_entities

    def calculate_passage_scores(self, question, question_embedding, actived_entities):
        """Passage scoring for the PPR restart vector.

        Fast path (C_count available):
          All passages start at weight 0.  Passages linked to activated entities
          get a weight proportional to entity_bonus = C_count[:, e_indices] @ e_weights,
          where C_count stores occurrence counts from the graph build.
          No passage embedding dot-product is needed — candidate passages come
          directly from the sparse graph, not from a DPR embedding lookup.

        Slow fallback (no C_count):
          Original string-scan over DPR top-K candidates.
        """
        nw_size = (len(self.passage_hash_ids) + len(self.entity_hash_ids)
                   if self.precomputed else len(self.graph.vs["name"]))
        passage_weights = np.zeros(nw_size)

        if not actived_entities:
            return passage_weights

        # ── Fast path: C_count available — no DPR call needed ────────────────
        if hasattr(self, "_C_count"):
            # _entity_hash_id_to_col built at __init__ time — zero latency here
            h2col = self._entity_hash_id_to_col

            items = [
                (h2col[hid], score, tier)
                for hid, (_, score, tier) in actived_entities.items()
                if hid in h2col
            ]
            if not items:
                return passage_weights

            e_indices = np.array([c for c, _, _ in items], dtype=np.int32)
            e_scores  = np.array([s for _, s, _ in items], dtype=np.float32)
            e_tiers   = np.array([float(max(t, 1)) for _, _, t in items], dtype=np.float32)
            e_weights = e_scores / e_tiers                           # [|Ea|]

            # Slice the relevant entity columns, apply log(1+count), dot with e_weights.
            # _C_count is stored as CSC so column slicing is O(1).
            # Result is a dense [|P|] vector — non-zero only for graph-linked passages.
            C_cols = self._C_count[:, e_indices]                     # CSC [|P|, |Ea|]
            C_cols = C_cols.copy()
            C_cols.data = np.log1p(C_cols.data)                      # log(1+count) in-place
            entity_bonus = np.asarray(C_cols.dot(e_weights)).ravel() # [|P|]
            passage_ratio = float(self.config.passage_ratio) * self.config.passage_node_weight
            nz = np.nonzero(entity_bonus)[0]                         # [nnz]
            passage_weights[self._p_idx_to_node_idx[nz]] = passage_ratio * entity_bonus[nz]
            return passage_weights

        # ── Slow fallback: original string-scan over DPR top-K ───────────────
        dpr_top_k = int(getattr(self.config, "dpr_top_k", 200))
        dpr_passage_indices, dpr_passage_scores = self.dense_passage_retrieval(
            question_embedding, top_k=dpr_top_k)
        dpr_passage_scores = min_max_normalize(np.array(dpr_passage_scores))

        apply_attribute_boost = (
            getattr(self.config, "enable_hybrid_attribute_fallback", False)
            and self._is_attribute_query(question))
        question_lower = question.lower()

        for i, dpr_passage_index in enumerate(dpr_passage_indices):
            total_entity_bonus = 0.0
            passage_hash_id  = self.passage_embedding_store.hash_ids[dpr_passage_index]
            dpr_passage_score = float(dpr_passage_scores[i])
            passage_text_lower = self.passage_embedding_store.hash_id_to_text[
                passage_hash_id].lower()

            for entity_hash_id, (entity_id, entity_score, tier) in actived_entities.items():
                entity_lower = self.entity_embedding_store.hash_id_to_text[
                    entity_hash_id].lower()
                entity_occurrences = passage_text_lower.count(entity_lower)
                if entity_occurrences > 0:
                    denom = tier if tier >= 1 else 1
                    total_entity_bonus += (
                        entity_score * math.log(1 + entity_occurrences) / denom)

            passage_score = (self.config.passage_ratio * dpr_passage_score
                             + math.log(1 + total_entity_bonus))

            if apply_attribute_boost:
                overlap = self._attribute_keyword_overlap(
                    question_lower, passage_text_lower)
                if overlap > 0:
                    passage_score += (self.config.attribute_keyword_boost
                                      * math.log(1 + overlap))

            passage_node_idx = self.node_name_to_vertex_idx[passage_hash_id]
            passage_weights[passage_node_idx] = (
                passage_score * self.config.passage_node_weight)
        return passage_weights

    def dense_passage_retrieval(self, question_embedding, top_k: int = None):
        question_emb = question_embedding.reshape(1, -1)
        sims = _matvec(self.passage_embeddings, question_emb.T).flatten()
        if top_k is not None and top_k < len(sims):
            # argpartition is O(N) vs O(N log N) for full argsort
            top_idx = np.argpartition(sims, -top_k)[-top_k:]
            top_idx = top_idx[np.argsort(sims[top_idx])[::-1]]
        else:
            top_idx = np.argsort(sims)[::-1]
        return top_idx.tolist(), sims[top_idx].tolist()

    def _is_attribute_query(self, question):
        tokens = set(re.findall(r"\w+", question.lower()))
        return any(k in tokens
                   for k in getattr(self.config, "attribute_query_keywords", []))

    def _attribute_keyword_overlap(self, question_lower, passage_text_lower):
        return sum(
            1 for k in getattr(self.config, "attribute_query_keywords", [])
            if k in question_lower and k in passage_text_lower)

    def get_seed_entities(self, question,
                          ner_entities=None, ner_embeddings=None):
        """NER on query → seed entities by cosine similarity thresholds.

        For each NER entity:
          - Activate ALL corpus entities with sim > _SEED_HIGH_THRESHOLD (0.82).
          - If none exceed that bar, use top-1 only if sim > _SEED_LOW_THRESHOLD (0.75).

        Parameters
        ----------
        ner_entities   : pre-extracted NER tokens (skip NER when provided)
        ner_embeddings : pre-computed [|Eq|, d] float32 for ner_entities
                         (skip embed call when provided; already normalised)
        """
        if ner_entities is None:
            if self.config.use_spacy_ner:
                ner_entities = list(self.spacy_ner.question_ner(question))
            else:
                ner_entities = list(self.llm_ner.question_ner(question))
        if not ner_entities:
            return [], [], [], []

        if ner_embeddings is None or len(ner_embeddings) == 0:
            # Embed now — only reached when called outside _retrieve_precomputed
            instructed = [_SEED_INSTRUCTION + qe.lower() for qe in ner_entities]
            ner_embeddings = self.config.embedding_model.encode(
                instructed, normalize_embeddings=True,
                show_progress_bar=False, batch_size=self.config.batch_size,
            )
            if ner_embeddings.ndim == 1:
                ner_embeddings = ner_embeddings[np.newaxis, :]
        ner_embeddings = ner_embeddings.astype(np.float32)

        # Cosine similarity against all entity embeddings — [|E|, |Eq|]
        sims = _matvec(self.entity_embeddings, ner_embeddings.T)

        seed_entity_indices:  List[int]   = []
        seed_entity_texts:    List[str]   = []
        seed_entity_hash_ids: List[str]   = []
        seed_entity_scores:   List[float] = []

        for col_i in range(len(ner_entities)):
            col = sims[:, col_i]

            # Primary: all entities above the high threshold
            high_mask = col > _SEED_HIGH_THRESHOLD
            if high_mask.any():
                for e_idx in np.nonzero(high_mask)[0].tolist():
                    hash_id = self.entity_hash_ids[e_idx]
                    seed_entity_indices.append(e_idx)
                    seed_entity_texts.append(
                        self.entity_embedding_store.hash_id_to_text[hash_id])
                    seed_entity_hash_ids.append(hash_id)
                    seed_entity_scores.append(float(col[e_idx]))
            else:
                # Fallback: top-1 if it clears the low threshold
                best_idx   = int(np.argmax(col))
                best_score = float(col[best_idx])
                if best_score > _SEED_LOW_THRESHOLD:
                    hash_id = self.entity_hash_ids[best_idx]
                    seed_entity_indices.append(best_idx)
                    seed_entity_texts.append(
                        self.entity_embedding_store.hash_id_to_text[hash_id])
                    seed_entity_hash_ids.append(hash_id)
                    seed_entity_scores.append(best_score)

        return seed_entity_indices, seed_entity_texts, seed_entity_hash_ids, seed_entity_scores

    # ------------------------------------------------------------------
    # Indexing (non-precomputed path only — gold code, unchanged)
    # ------------------------------------------------------------------

    def index(self, passages, corpus_path=None):
        if self.precomputed:
            logger.info("Precomputed mode: skipping indexing.")
            return
        self.node_to_node_stats       = defaultdict(dict)
        self.entity_to_sentence_stats = defaultdict(dict)
        self.passage_embedding_store.insert_text(passages)
        hash_id_to_passage = self.passage_embedding_store.get_hash_id_to_text()
        ep, es, new_ids = self.load_existing_data(hash_id_to_passage.keys())
        if new_ids:
            new_h2p = {k: hash_id_to_passage[k] for k in new_ids}
            if self.config.use_spacy_ner:
                new_ep, new_es = self.spacy_ner.batch_ner(new_h2p, self.config.max_workers)
            else:
                new_ep, new_es = self.llm_ner.batch_ner(new_h2p, self.config.max_workers)
            self.merge_ner_results(ep, es, new_ep, new_es)
        self.save_ner_results(ep, es)
        entity_nodes, sentence_nodes, ph2e, self.entity_to_sentence, self.sentence_to_entity = \
            self.extract_nodes_and_edges(ep, es)
        self.sentence_embedding_store.insert_text(list(sentence_nodes))
        self.entity_embedding_store.insert_text(list(entity_nodes))
        self.entity_hash_id_to_sentence_hash_ids = {
            self.entity_embedding_store.text_to_hash_id[entity]:
                [self.sentence_embedding_store.text_to_hash_id[s] for s in sentences]
            for entity, sentences in self.entity_to_sentence.items()
        }
        self.sentence_hash_id_to_entity_hash_ids = {
            self.sentence_embedding_store.text_to_hash_id[sentence]:
                [self.entity_embedding_store.text_to_hash_id[e] for e in entities]
            for sentence, entities in self.sentence_to_entity.items()
        }
        self.add_entity_to_passage_edges(ph2e)
        self.add_adjacent_passage_edges()
        self.augment_graph()
        out = os.path.join(self.config.working_dir, self.dataset_name, "LinearRAG.graphml")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        self.graph.write_graphml(out)

    def add_adjacent_passage_edges(self):
        pid2text  = self.passage_embedding_store.get_hash_id_to_text()
        idx_pat   = re.compile(r'^(\d+):')
        items = sorted(
            [(int(m.group(1)), k)
             for k, t in pid2text.items()
             if (m := idx_pat.match(t.strip()))],
            key=lambda x: x[0])
        for (_, a), (_, b) in zip(items, items[1:]):
            self.node_to_node_stats[a][b] = 1.0

    def augment_graph(self):
        self.add_nodes()
        self.add_edges()

    def add_nodes(self):
        existing = {v["name"] for v in self.graph.vs if "name" in v.attributes()}
        eh2t = self.entity_embedding_store.get_hash_id_to_text()
        ph2t = self.passage_embedding_store.get_hash_id_to_text()
        passage_hash_ids = set(ph2t.keys())
        for hid, text in {**eh2t, **ph2t}.items():
            if hid not in existing:
                self.graph.add_vertex(name=hid, content=text)
        self.node_name_to_vertex_idx = {
            v["name"]: v.index for v in self.graph.vs if "name" in v.attributes()}
        self.passage_node_indices = [
            self.node_name_to_vertex_idx[p]
            for p in passage_hash_ids if p in self.node_name_to_vertex_idx]

    def add_edges(self):
        edges, weights = [], []
        for a, neighbors in self.node_to_node_stats.items():
            for b, w in neighbors.items():
                if a != b:
                    edges.append((a, b))
                    weights.append(w)
        self.graph.add_edges(edges)
        self.graph.es["weight"] = weights

    def add_entity_to_passage_edges(self, ph2e):
        p2ec  = {}
        p2all = defaultdict(int)
        for phid, entities in ph2e.items():
            passage = self.passage_embedding_store.hash_id_to_text[phid]
            for entity in entities:
                ehid  = self.entity_embedding_store.text_to_hash_id[entity]
                count = passage.count(entity)
                p2ec[(phid, ehid)] = count
                p2all[phid] += count
        for (phid, ehid), count in p2ec.items():
            self.node_to_node_stats[phid][ehid] = count / p2all[phid]

    def extract_nodes_and_edges(self, ep, es):
        entity_nodes, sentence_nodes = set(), set()
        ph2e = defaultdict(set)
        e2s  = defaultdict(set)
        s2e  = defaultdict(set)
        for phid, entities in ep.items():
            for e in entities:
                entity_nodes.add(e)
                ph2e[phid].add(e)
        for sent, entities in es.items():
            sentence_nodes.add(sent)
            for e in entities:
                entity_nodes.add(e)
                e2s[e].add(sent)
                s2e[sent].add(e)
        return entity_nodes, sentence_nodes, ph2e, e2s, s2e

    def merge_ner_results(self, ep, es, new_ep, new_es):
        ep.update(new_ep)
        es.update(new_es)
        return ep, es

    def save_ner_results(self, ep, es):
        with open(self.ner_results_path, "w") as f:
            json.dump({"passage_hash_id_to_entities": ep,
                       "sentence_to_entities": es}, f)


# ---------------------------------------------------------------------------
# Proxy objects that expose the passage/entity store interface required by
# calculate_passage_scores without needing actual EmbeddingStore objects.
# ---------------------------------------------------------------------------

class _PassageProxy:
    """Minimal read-only proxy over passage_doc_ids + corpus texts."""
    def __init__(self, doc_ids: List[str], texts: List[str]):
        self.hash_ids       = doc_ids
        self.texts          = texts
        self.hash_id_to_text = dict(zip(doc_ids, texts))

    def get_hash_id_to_text(self):
        return dict(self.hash_id_to_text)


class _EntityProxy:
    """Minimal read-only proxy over entity names."""
    def __init__(self, entity_names: List[str]):
        self.hash_ids        = entity_names
        # entity name == its own text in precomputed mode
        self.hash_id_to_text = {n: n for n in entity_names}

    def get_hash_id_to_text(self):
        return dict(self.hash_id_to_text)
