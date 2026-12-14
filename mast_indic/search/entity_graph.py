"""In-memory entity relationship graph, loaded from a pre-extracted JSONL.

Loads `index_store/entity_graph.jsonl` -- one JSON object per chunk, shaped
like:

    {
      "doc_id": "41758__chunk_0001",
      "entities": [{"id": "vikings", "name": "Vikings", "type": "Team"}, ...],
      "concepts": [{"id": "concept_historical_drama", "name": "Historical Drama",
                     "description": "...", "level": 1}, ...],
      "triplets": [{"head": "Vikings", "relation": "aired_on", "tail": "History",
                     "tail_is_concept": false}, ...]
    }

into an adjacency list keyed by lowercased name, for multi-hop lookups from
`CorpusInteractionEngine.graph_search`. Each triplet is indexed in both
directions (head->tail and tail->head) so traversal finds a node regardless
of which side named it. `entities`/`concepts` are enrichment, not a strict
node universe -- a triplet's `head`/`tail` can (and often does) name a
string that never appears in either list; those are still valid graph nodes,
just without a known `type`/`description`.

Produced by `python -m mast_indic.ingest kg` (LLM extraction, or
`--kg-import` of an externally-extracted file in this shape); this module
only loads and traverses it.

This is a flat in-memory structure, not a graph database -- fine at the
chunk/relation counts a single-pass extraction over this corpus produces;
swap in a real graph store (Neo4j, etc.) if you outgrow it.
"""
from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from dataclasses import dataclass

from ..store import StoreLayout, parse_chunk_uid

ENTITY_GRAPH_PATH_NAME = "entity_graph.jsonl"

# Minimum word-overlap (Jaccard) for `EntityGraph._fuzzy_match()` to accept a
# candidate that *doesn't* have a subset relationship with the query --
# subset matches (one name's tokens fully contained in the other's, e.g. a
# missing/extra title or middle name) are always preferred and don't need
# to clear this bar.
_FUZZY_MATCH_MIN_JACCARD = 0.5

# "{docid}__chunk_{NNNN}" (1-indexed) -> (docid, chunk_id); see
# `store.chunk_uid`. Best-effort: `graph_search` falls back to any chunk of
# the matched docid if that chunk_id isn't in this index's `meta.jsonl`, so
# a KG extracted over a different chunking still works per document -- it
# only affects which chunk supplies the shown URL.
_parse_doc_id = parse_chunk_uid


_ENTITY_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize_entity_name(name: str) -> frozenset[str]:
    """Lowercased word tokens, single letters dropped -- so an initial like
    "A." in "A. Fiori" doesn't count as a token (it would trivially match
    almost anything), while "Fiori" still does. Used only by the fuzzy
    fallback in `neighbors()` below."""
    return frozenset(w for w in _ENTITY_TOKEN_RE.findall(name.lower()) if len(w) > 1)


def _clean_str(value) -> str | None:
    """Returns a stripped non-empty string, or None for anything else
    (missing, wrong type, or blank) -- the extraction is externally
    produced and its field types aren't guaranteed, so every value coming
    out of it gets validated here rather than assumed."""
    if not isinstance(value, str):
        return None
    value = value.strip()
    return value or None


@dataclass
class GraphEdge:
    subject: str
    relation: str
    object: str
    docid: str
    chunk_id: int
    object_is_concept: bool = False


class EntityGraph:
    """Adjacency list over extracted (head, relation, tail) triplets, loaded
    once at startup, plus lowercased-name -> type/description lookups for
    the entities and concepts the extraction recognized.
    """

    def __init__(self, relations_path: str | None = None) -> None:
        self.path = relations_path or StoreLayout.default().entity_graph
        self.edges: list[GraphEdge] = []
        self.adjacency: dict[str, list[GraphEdge]] = defaultdict(list)
        self.entity_types: dict[str, str] = {}
        self.concept_descriptions: dict[str, str] = {}
        if not os.path.exists(self.path):
            return

        skipped_lines = 0
        skipped_triplets = 0
        total_lines = 0
        total_triplets = 0

        with open(self.path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                total_lines += 1
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    skipped_lines += 1
                    continue
                if not isinstance(row, dict):
                    skipped_lines += 1
                    continue

                docid, chunk_id = _parse_doc_id(row.get("doc_id"))

                for e in row.get("entities") or []:
                    if not isinstance(e, dict):
                        continue
                    name = _clean_str(e.get("name"))
                    if name:
                        etype = _clean_str(e.get("type")) or ""
                        self.entity_types[name.lower()] = etype
                for c in row.get("concepts") or []:
                    if not isinstance(c, dict):
                        continue
                    name = _clean_str(c.get("name"))
                    if name:
                        desc = _clean_str(c.get("description")) or ""
                        self.concept_descriptions[name.lower()] = desc

                for t in row.get("triplets") or []:
                    if not isinstance(t, dict):
                        skipped_triplets += 1
                        continue
                    total_triplets += 1
                    head = _clean_str(t.get("head"))
                    relation = _clean_str(t.get("relation"))
                    tail = _clean_str(t.get("tail"))
                    if not (head and relation and tail):
                        # Malformed triplet (wrong field type -- e.g. a
                        # literal `true`/`false` where a string was
                        # expected -- or a missing head/relation/tail).
                        # Skip it rather than crash the whole load; this is
                        # externally-produced data of unknown quality.
                        skipped_triplets += 1
                        continue
                    is_concept = bool(t.get("tail_is_concept"))
                    edge = GraphEdge(
                        subject=head, relation=relation, object=tail,
                        docid=docid, chunk_id=chunk_id, object_is_concept=is_concept,
                    )
                    self.edges.append(edge)
                    self.adjacency[head.lower()].append(edge)
                    # Index the reverse direction too, so a BFS starting from
                    # either side of the original triplet finds this edge.
                    self.adjacency[tail.lower()].append(GraphEdge(
                        subject=tail, relation=f"<-{relation}-", object=head,
                        docid=docid, chunk_id=chunk_id, object_is_concept=False,
                    ))

        if skipped_lines or skipped_triplets:
            print(
                f"[entity_graph] loaded {total_lines - skipped_lines}/{total_lines} line(s), "
                f"{total_triplets - skipped_triplets}/{total_triplets} triplet(s) "
                f"-- skipped {skipped_lines} malformed line(s) and {skipped_triplets} "
                f"malformed triplet(s) from {self.path}"
            )

        # Precomputed once so the fuzzy fallback in `neighbors()` (a linear
        # scan over every node) doesn't re-tokenize every node name on
        # every call that misses the exact lookup.
        self._node_tokens: dict[str, frozenset[str]] = {
            node: _tokenize_entity_name(node) for node in self.adjacency
        }

    @property
    def is_built(self) -> bool:
        return bool(self.edges)

    def _fuzzy_match(self, query: str) -> str | None:
        """Fallback for when `query` (already lowercased) isn't an exact
        key in `self.adjacency` -- the LLM-extracted graph and the model's
        own query for an entity frequently differ only by a title,
        initial, or middle name (e.g. querying "Mahama Duwiejua" when the
        graph stores "professor mahama duwiejua", or "A. Fiori" against a
        stored "Alessandro Fiori") -- the same class of name-form mismatch
        seen elsewhere in this project (see the final-answer-precision
        writeup in README.md). Blunt heuristic, not real NLP, same spirit
        as `_overcompound_query_error`/`_RepeatQuestionGuard` in
        `interact_agent.py`: prefer a node whose tokens are a subset of
        the query's (or vice versa) -- e.g. {"fiori"} <= {"alessandro",
        "fiori"} -- over one that merely shares some tokens without one
        containing the other, and only accept a non-subset match if it
        shares at least half its tokens (Jaccard) with the query. Returns
        the single best-scoring node name, or None if nothing plausible
        is found."""
        query_tokens = _tokenize_entity_name(query)
        if not query_tokens:
            return None
        best_node, best_score = None, 0.0
        for node, node_tokens in self._node_tokens.items():
            if not node_tokens:
                continue
            subset = node_tokens <= query_tokens or query_tokens <= node_tokens
            union = node_tokens | query_tokens
            jaccard = len(node_tokens & query_tokens) / len(union) if union else 0.0
            if not subset and jaccard < _FUZZY_MATCH_MIN_JACCARD:
                continue
            score = (1.0 + jaccard) if subset else jaccard
            if score > best_score:
                best_score, best_node = score, node
        return best_node

    def neighbors(self, entity: str, hops: int = 1) -> list[dict]:
        """BFS outward from `entity` up to `hops` hops; returns edges with provenance."""
        hops = max(1, min(hops, 3))
        start = entity.lower().strip()
        if not start:
            return []
        if start not in self.adjacency:
            fuzzy = self._fuzzy_match(start)
            if fuzzy is None:
                return []
            start = fuzzy
        visited = {start}
        frontier = [start]
        found: list[dict] = []
        seen_edges: set[tuple[str, str, str]] = set()

        for _ in range(hops):
            next_frontier = []
            for node in frontier:
                for edge in self.adjacency.get(node, []):
                    key = (edge.subject.lower(), edge.relation, edge.object.lower())
                    if key in seen_edges:
                        continue
                    seen_edges.add(key)
                    found.append({
                        "subject": edge.subject, "relation": edge.relation, "object": edge.object,
                        "docid": edge.docid, "chunk_id": edge.chunk_id,
                        "object_is_concept": edge.object_is_concept,
                    })
                    other = edge.object.lower()
                    if other not in visited:
                        visited.add(other)
                        next_frontier.append(other)
            frontier = next_frontier
            if not frontier:
                break
        return found
