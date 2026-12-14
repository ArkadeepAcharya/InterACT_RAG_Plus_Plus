"""Corpus Interaction Engine -- fine-grained retrieval action primitives.

Inspired by Interact-RAG (arXiv:2510.27566), which reframes retrieval from a
single black-box "search" call into an explicit action space an LLM agent
can compose turn by turn:

- Multi-faceted retrieval: dense `semantic_search`, entity-seeded dense
  `linear_rag_search` (LinearRAG's embedding-based entity/passage graph,
  see `ppr_graph.py`), BM25-ranked sparse `exact_search`, exact
  `boolean_search` (AND/OR/NOT over terms, unranked), `weighted_fusion`
  blending dense with BM25, and `ripgrep_search` (regex over raw chunk
  text, unranked -- alternation, proximity, exclusion, optional characters,
  none of which the other actions can express).
- Anchored matching: `graph_search`, multi-hop traversal of a pre-built,
  LLM-extracted entity relationship graph (see
  `entity_graph.py`, built by `python -m mast_indic.ingest kg`) -- a different mechanism from
  `linear_rag_search`'s embedding-based graph.
- Context shaping: `include_docs` / `exclude_docs` pin or filter specific
  documents across subsequent retrievals in the same query. Every retrieval
  action also takes its own `top_k` to control how many chunks come back
  for that one call, falling back to a fixed default if omitted.

This module re-implements only that *interaction interface* on top of the
existing flat-numpy `SearchIndex` -- it does not reproduce the paper's
training pipeline (synthetic trajectory generation, SFT, GRPO). See
`mast_indic/agents/interact/` for the zero-shot, prompted agent that drives
these actions instead of a fine-tuned policy.

`exact_search`/`boolean_search` are backed by a real BM25 inverted index
(`bm25.py`), built by `python -m mast_indic.ingest bm25` and
cached to `inverted_index.pkl`; if that cache is missing or stale the engine
builds it on first construction instead.
"""
from __future__ import annotations

import re
import threading
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from .bm25 import BM25_B, BM25_K1, BM25Index
from .bm25 import tokenize as _tokenize
from ..config import config
from .entity_graph import EntityGraph
from .dense import SearchHit, SearchIndex
from .ppr_graph import PPRGraph


@dataclass
class InteractionState:
    """Context-shaping state that persists across actions within one query."""

    included_docids: set[str] = field(default_factory=set)
    excluded_docids: set[str] = field(default_factory=set)
    # Default result count for a retrieval action when it isn't given its own
    # top_k. Not adjustable via any tool -- InteractAgent leaves it at this
    # default for the whole run; other engine consumers (e.g. exact_agent.py)
    # can still set it directly to match their own config.
    scale: int = 5


def _contains_phrase(text: str, words: list[str]) -> bool:
    """True if `words` (already lowercased) appear as a contiguous, ordered
    run in `text` once tokenized the same way the inverted index is built --
    a real phrase match, not just each word appearing somewhere in the
    chunk. Only called on chunks already narrowed down by a per-word
    postings intersection (see `boolean_search`), so re-tokenizing here
    (rather than storing token positions in the index) stays cheap."""
    tokens = _tokenize(text)
    n = len(words)
    return any(tokens[i:i + n] == words for i in range(len(tokens) - n + 1))


def _clamp_scale(n: int) -> int:
    """Shared [1, 50] bound for any per-call `top_k` override."""
    return max(1, min(int(n), 50))



_SHARED: dict = {}
_SHARED_LOCK = threading.Lock()


def _shared(key, factory):
    """One instance per key per process, built under a lock (so concurrent
    first uses from worker threads build it once, not once each)."""
    with _SHARED_LOCK:
        if key not in _SHARED:
            _SHARED[key] = factory()
        return _SHARED[key]


class CorpusInteractionEngine:
    """Stateful wrapper around `SearchIndex` exposing Interact-RAG-style actions.

    One instance is meant to be reused across queries; call `reset()` between
    queries so pinned/excluded docs and result scale don't leak from one
    question to the next.
    """

    def __init__(
        self, search_index: SearchIndex, entity_graph: EntityGraph | None = None,
        ppr_graph: PPRGraph | None = None,
    ) -> None:
        self.index = search_index
        self.state = InteractionState()
        self._chunks_by_doc: dict[str, list[int]] = defaultdict(list)
        self._chunk_lookup: dict[tuple[str, int], int] = {}
        for i, m in enumerate(self.index.meta):
            self._chunks_by_doc[m["docid"]].append(i)
            self._chunk_lookup[(m["docid"], m["chunk_id"])] = i
        # Built on first use (graph_search / linear_rag_search), not here, and
        # shared per process: an agent that never calls those tools (e.g. the
        # exact-search baseline) never pays for them, and N per-thread engines
        # don't each parse entity_graph.jsonl / load the LinearRAG graph.
        self._entity_graph = entity_graph
        self._ppr_graph = ppr_graph
        layout = self.index.layout
        self.bm25 = BM25Index.load_or_build(layout.bm25, layout.meta, [m["text"] for m in self.index.meta])

    @property
    def entity_graph(self) -> EntityGraph:
        """index_store/entity_graph.jsonl; empty (`is_built` False) if absent."""
        if self._entity_graph is None:
            self._entity_graph = _shared(("entity_graph", self.index.layout.root), EntityGraph)
        return self._entity_graph

    @property
    def ppr_graph(self) -> PPRGraph:
        """The LinearRAG graph; `is_built` False if its artifacts are absent."""
        if self._ppr_graph is None:
            self._ppr_graph = _shared(("ppr_graph", id(self.index)),
                                      lambda: PPRGraph(search_index=self.index))
        return self._ppr_graph

    def _snippet_with_neighbors(self, idx: int) -> str:
        """A hit's full matched-chunk text, plus a small window of the
        immediately preceding/following chunk from the same document (looked
        up by (docid, chunk_id), not assumed-adjacent row position) -- so an
        answer split across a chunk boundary isn't invisible just because the
        chunk that scored best didn't happen to contain all of it.

        The matched chunk itself is sent in full, uncapped -- no
        `config.snippet_max_tokens` truncation here (that field still exists
        for `agent.py`'s baseline, which is unrelated). Only the neighbor
        context on each side stays capped at `config.neighbor_context_words`,
        since that's meant to be a small, fixed-size addition, not a second
        full chunk.
        """
        m = self.index.meta[idx]
        main = m["text"]
        n = config.neighbor_context_words

        prev_idx = self._chunk_lookup.get((m["docid"], m["chunk_id"] - 1))
        prev_tail = " ".join(self.index.meta[prev_idx]["text"].split()[-n:]) if prev_idx is not None else ""

        next_idx = self._chunk_lookup.get((m["docid"], m["chunk_id"] + 1))
        next_head = " ".join(self.index.meta[next_idx]["text"].split()[:n]) if next_idx is not None else ""

        parts = [p for p in (prev_tail, main, next_head) if p]
        return " ".join(parts)

    def reset(self) -> None:
        self.state = InteractionState()

    # -- inverted index (built once, shared by exact_search/boolean_search) --

    # -- scoring ---------------------------------------------------------

    def _dense_scores(self, query: str) -> np.ndarray:
        task = f'Given a web search query, retrieve relevant passages that answer the query\nQuery: {query}'
        return self.index.dense_scores(task)  # cosine sim, both sides normalized

    def _bm25_raw(self, keywords: str, k1: float = BM25_K1, b: float = BM25_B) -> np.ndarray:
        """Okapi BM25 over the inverted index (see `bm25.py`)."""
        return self.bm25.scores(keywords, k1=k1, b=b)

    def _sparse_scores(self, keywords: str) -> np.ndarray:
        """BM25 ranking, rescaled to ~[0, 1] alongside cosine similarity so
        weighted_fusion's linear blend with dense scores stays meaningful."""
        raw = self._bm25_raw(keywords)
        peak = raw.max()
        return raw / peak if peak > 0 else raw

    # -- ranking / context shaping ----------------------------------------

    def _rank(self, scores: np.ndarray, top_k: int | None = None) -> list[SearchHit]:
        top_k = self.state.scale if top_k is None else _clamp_scale(top_k)

        best_per_doc: dict[str, tuple[float, int]] = {}
        for idx in np.argsort(-scores):
            docid = self.index.meta[idx]["docid"]
            if docid in self.state.excluded_docids:
                continue
            score = float(scores[idx])
            if docid not in best_per_doc or score > best_per_doc[docid][0]:
                best_per_doc[docid] = (score, idx)

        # include_docs guarantees a pinned doc appears even if it didn't
        # naturally score for *this* action -- look up its own best chunk.
        for docid in self.state.included_docids:
            if docid in best_per_doc or docid in self.state.excluded_docids:
                continue
            idxs = self._chunks_by_doc.get(docid)
            if not idxs:
                continue
            best_idx = max(idxs, key=lambda i: scores[i])
            best_per_doc[docid] = (float(scores[best_idx]), best_idx)

        ranked_docids = sorted(best_per_doc, key=lambda d: -best_per_doc[d][0])
        pinned = [d for d in ranked_docids if d in self.state.included_docids]
        rest = [d for d in ranked_docids if d not in self.state.included_docids]

        hits = []
        for docid in (pinned + rest)[:top_k]:
            score, idx = best_per_doc[docid]
            m = self.index.meta[idx]
            hits.append(SearchHit(docid=docid, url=m["url"], score=score,
                                   snippet=self._snippet_with_neighbors(idx)))
        return hits

    def _rank_exact(self, matched: set[int], top_k: int | None = None) -> list[SearchHit]:
        """Like `_rank`, but for boolean/exact matches: returns *only* the
        chunks in `matched` (deduped per document, capped at the default
        result count or the per-call `top_k` override) -- never padded with
        non-matching filler the way `_rank`'s score-everything-then-take-top-K
        does, since "no match" has to mean zero results here, not the
        corpus's least-bad guess. Pinned docs from `include_docs` are
        intentionally NOT force-included -- forcing in a document that
        doesn't actually satisfy the boolean expression would contradict
        what this action is for.
        """
        limit = self.state.scale if top_k is None else _clamp_scale(top_k)
        best_per_doc: dict[str, int] = {}
        for idx in sorted(matched):
            docid = self.index.meta[idx]["docid"]
            if docid in self.state.excluded_docids or docid in best_per_doc:
                continue
            best_per_doc[docid] = idx

        hits = []
        for docid, idx in list(best_per_doc.items())[:limit]:
            m = self.index.meta[idx]
            hits.append(SearchHit(docid=docid, url=m["url"], score=1.0,
                                   snippet=self._snippet_with_neighbors(idx)))
        return hits

    # -- action primitives -------------------------------------------------

    def semantic_search(self, query: str, top_k: int | None = None) -> list[SearchHit]:
        """Dense retrieval: embedding similarity to the query. `top_k`
        overrides the default result count for this call only."""
        return self._rank(self._dense_scores(query), top_k)

    def exact_search(self, keywords: str, top_k: int | None = None) -> list[SearchHit]:
        """Sparse retrieval: BM25 ranking over the inverted index. `top_k`
        overrides the default result count for this call only."""
        return self._rank(self._sparse_scores(keywords), top_k)

    def boolean_search(
        self,
        and_terms: Iterable[str] | None = None,
        or_terms: Iterable[str] | None = None,
        not_terms: Iterable[str] | None = None,
        top_k: int | None = None,
    ) -> list[SearchHit]:
        """Exact boolean retrieval: set operations over the inverted index's
        postings lists, with no ranking at all -- every match is treated as
        equally valid (score 1.0), unlike BM25's graded relevance. AND
        requires every one of `and_terms` present; OR requires at least one
        of `or_terms`; if both are given, both constraints must hold
        (AND-of-ANDs-and-the-OR-group); NOT excludes any chunk containing a
        term in `not_terms`, applied last. Returns nothing if neither
        `and_terms` nor `or_terms` is given, since that would otherwise
        match (most of) the corpus.

        Each term may be a single word ("orchestra") or a multi-word phrase
        ("board chair") -- a phrase is matched as an adjacent, ordered
        run of words (see `_contains_phrase`), not a per-word AND. A plain
        postings lookup can't tell "board chair" from "chair ... board"
        appearing far apart in the same chunk; treating a phrase as
        one opaque postings key (the previous behavior here) is worse --
        that key was never indexed, so it silently matched nothing at all.
        """
        and_terms = [t.lower().strip() for t in (and_terms or []) if t and t.strip()]
        or_terms = [t.lower().strip() for t in (or_terms or []) if t and t.strip()]
        not_terms = [t.lower().strip() for t in (not_terms or []) if t and t.strip()]

        if not and_terms and not or_terms:
            return []

        matched: set[int] | None = None
        for term in and_terms:
            docs = self._term_docs(term)
            matched = docs if matched is None else (matched & docs)
            if not matched:
                matched = set()
                break

        if or_terms:
            or_union: set[int] = set()
            for term in or_terms:
                or_union |= self._term_docs(term)
            matched = or_union if matched is None else (matched & or_union)

        matched = matched or set()
        for term in not_terms:
            matched -= self._term_docs(term)

        return self._rank_exact(matched, top_k)

    def _term_docs(self, term: str) -> set[int]:
        """Chunk indices containing `term` -- a single word looked up directly
        in the postings, or (for a multi-word phrase) chunks containing every
        component word (cheap postings AND), narrowed further to only those
        where the words actually appear adjacent and in order (see
        `_contains_phrase`). Shared by `boolean_search`'s and/or/not terms and
        `ripgrep_search`'s `prefilter_terms`."""
        words = term.split()
        if len(words) <= 1:
            return self.bm25.docs_with(term)
        candidates: set[int] | None = None
        for w in words:
            w_docs = self.bm25.docs_with(w)
            candidates = w_docs if candidates is None else (candidates & w_docs)
            if not candidates:
                return set()
        return {i for i in candidates if _contains_phrase(self.index.meta[i]["text"], words)}

    def ripgrep_search(
        self,
        pattern: str,
        prefilter_terms: Iterable[str] | None = None,
        top_k: int | None = None,
    ) -> list[SearchHit]:
        """Regex retrieval over raw chunk text: `pattern` (compiled with
        IGNORECASE | DOTALL) is checked with `re.search` against every
        candidate chunk's own text -- not matched via postings -- so it can
        express things `boolean_search`'s set logic and `exact_search`'s
        BM25 ranking can't: alternation ("(William|Bill) Harrington"), proximity
        ("born.{0,40}191[0-9]"), optional characters ("colou?r"), word
        boundaries ("\\bPhD\\b"). Every match scores 1.0, same as
        `boolean_search` -- this is a precision filter, not a ranker.

        Negative-lookahead exclusion ("exclude chunks mentioning X") MUST be
        anchored with a leading `^`, e.g. "^(?!.*noise).*target" -- `re.search`
        tries every start position in the text, so an unanchored lookahead
        can "hop past" the excluded term and still match starting right
        after it; anchoring to position 0 (no MULTILINE flag is set, so `^`
        means the true start of the chunk) is what actually makes the
        lookahead see the whole chunk ahead of it, as intended.

        `prefilter_terms`, if given, narrows the scan to chunks that already
        contain every one of those terms (via `_term_docs`, so a multi-word
        prefilter term is itself AND-of-words, same as `boolean_search`)
        before the regex ever runs on them -- without it, this is an
        O(corpus size) regex scan with no per-call timeout, so a
        pathological pattern (catastrophic backtracking) can run long;
        always prefer supplying prefilter_terms when the query has any
        anchor term at all.

        Raises `re.error` if `pattern` fails to compile -- left uncaught
        here (rather than swallowed into an empty result) so the caller can
        surface a real "fix your pattern" message instead of a silent,
        indistinguishable-from-no-matches empty list.
        """
        compiled = re.compile(pattern, re.IGNORECASE | re.DOTALL)

        prefilter_terms = [t.lower().strip() for t in (prefilter_terms or []) if t and t.strip()]
        if prefilter_terms:
            candidates: set[int] | None = None
            for term in prefilter_terms:
                docs = self._term_docs(term)
                candidates = docs if candidates is None else (candidates & docs)
                if not candidates:
                    return []
        else:
            candidates = range(len(self.index.meta))

        matched = {idx for idx in candidates if compiled.search(self.index.meta[idx]["text"])}
        return self._rank_exact(matched, top_k)

    def weighted_fusion(
        self, query: str, w_semantic: float, w_exact: float, top_k: int | None = None,
    ) -> list[SearchHit]:
        """Blend dense and sparse scores for `query` with the given weights.
        `top_k` overrides the default result count for this call only."""
        dense = self._dense_scores(query)
        sparse = self._sparse_scores(query)
        return self._rank(w_semantic * dense + w_exact * sparse, top_k)

    def graph_search(self, entity: str, hops: int = 1, top_k: int | None = None) -> list[SearchHit]:
        """Traverse the entity relationship graph outward from `entity`.

        Returns nothing if `index_store/entity_graph.jsonl` doesn't exist for
        this corpus (see `entity_graph.py`). Results are deduped per source
        document (richest-in-relations document first, up to the default
        result count, or `top_k` if given for this call); the snippet is
        the extracted relation(s) themselves rather than raw
        chunk text, so the Executor sees *why* a document matched, not just
        that it did. A relation whose tail is a concept (not a literal
        entity) is marked `[concept]` so the Executor doesn't mistake it for
        another named entity to chase.
        """
        if not self.entity_graph.is_built:
            return []
        edges = self.entity_graph.neighbors(entity, hops=hops)

        per_doc: dict[str, list[dict]] = defaultdict(list)
        for edge in edges:
            if edge["docid"] in self.state.excluded_docids:
                continue
            per_doc[edge["docid"]].append(edge)

        limit = self.state.scale if top_k is None else _clamp_scale(top_k)
        ranked_docids = sorted(per_doc, key=lambda d: -len(per_doc[d]))[:limit]

        hits = []
        for docid in ranked_docids:
            doc_edges = per_doc[docid]
            relation_desc = "; ".join(
                f'{e["subject"]} {e["relation"]} {e["object"]}' + (" [concept]" if e.get("object_is_concept") else "")
                for e in doc_edges[:5]
            )
            idxs = self._chunks_by_doc.get(docid, [])
            chunk_id = doc_edges[0]["chunk_id"]
            idx = next((i for i in idxs if self.index.meta[i]["chunk_id"] == chunk_id), idxs[0] if idxs else None)
            url = self.index.meta[idx]["url"] if idx is not None else ""
            hits.append(SearchHit(docid=docid, url=url, score=float(len(doc_edges)), snippet=relation_desc))
        return hits

    def linear_rag_search(
        self, query: str, entities: list[str], top_k: int | None = None,
    ) -> list[SearchHit]:
        """Retrieve passages via LinearRAG's entity/passage graph, seeded by
        `entities` (an LLM-confirmed entity, not free text -- LinearRAG's own
        NER-then-dense-retrieval fallback for the no-entity case is
        deliberately not used here: a real run showed it returning the same
        near-zero-scored, irrelevant chunk across multiple query phrasings,
        so semantic_search is preferred for that case instead -- same
        reasoning as why graph_search takes a bare entity name rather than a
        question).

        Returns nothing if the LinearRAG graph/embedding artifacts
        (`MAST_PPR_*`) haven't been built/configured for this corpus -- fall
        back to exact_search or graph_search then. `top_k`/exclusion
        filtering are applied here rather than in `PPRGraph.ppr_search`
        itself, matching how every other action in this engine handles them.
        """
        if not self.ppr_graph.is_built:
            return []
        limit = self.state.scale if top_k is None else _clamp_scale(top_k)
        hits = self.ppr_graph.ppr_search(query, top_k=limit, entities=entities)
        return [h for h in hits if h.docid not in self.state.excluded_docids]

    def include_docs(self, doc_ids: Iterable[str]) -> str:
        doc_ids = list(doc_ids)
        self.state.included_docids.update(doc_ids)
        self.state.excluded_docids.difference_update(doc_ids)
        return f"Pinned {len(doc_ids)} doc(s) for inclusion in subsequent retrievals: {doc_ids}"

    def exclude_docs(self, doc_ids: Iterable[str]) -> str:
        doc_ids = list(doc_ids)
        self.state.excluded_docids.update(doc_ids)
        self.state.included_docids.difference_update(doc_ids)
        return f"Excluded {len(doc_ids)} doc(s) from subsequent retrievals: {doc_ids}"
