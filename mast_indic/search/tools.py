"""Every search tool the agents can call: OpenAI tool schemas, availability,
and dispatch.

`DENSE_SEARCH_TOOL` / `EXACT_SEARCH_TOOL` are the single `search` tools of
the dense and BM25 baseline agents. `INTERACT_TOOLS` are the Interact
Executor's actions (the Corpus Interaction Engine, see `engine.py`);
`available_tools` drops the graph tools whose graph isn't built;
`dispatch` validates one call (see `guards.py`) and runs it on the engine.
"""
from __future__ import annotations

import json
import re

from ..config import config
from .engine import CorpusInteractionEngine
from .guards import non_english_arg_error, overcompound_query_error

# -- baseline agents (one `search` tool each) -----------------------------

DENSE_SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search",
        "description": (
            "Search the English evidence corpus and return the top matching "
            "documents (docid, url, score, and a text snippet)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "An English search query (keywords or a natural-language question).",
                }
            },
            "required": ["query"],
        },
    },
}

EXACT_SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search",
        "description": (
            "Search the English evidence corpus by exact keyword matching (no semantic/embedding "
            "matching) and return the top matching documents (docid, url, score, and a text snippet)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "keywords": {
                    "type": "string",
                    "description": (
                        "Space-separated keywords or an exact phrase to match literally -- "
                        "not a natural-language question paraphrase."
                    ),
                }
            },
            "required": ["keywords"],
        },
    },
}

# -- Interact agent ---------------------------------------------------------

INTERACT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "semantic_search",
            "description": (
                "Dense embedding retrieval: ranks chunks by conceptual similarity to a "
                "natural-language query. `query` must be plain prose, written the way "
                "a person would ask it or type it into a search box -- NEVER a "
                "structured/SQL-like expression. Bad: \"restaurant WHERE cuisine = "
                "Italian AND city = Chicago AND price_range = expensive\". "
                "Good: \"upscale Italian restaurant in Chicago\". Best for a single, "
                "self-contained factual question, a paraphrase-tolerant lookup, or any "
                "search where you don't yet have a confirmed named entity -- use "
                "linear_rag_search instead once you do, its entity-seeded graph search "
                "outperforms this for that case. Weak on complex multi-hop questions that "
                "chain several linked facts in one query -- it embeds the whole query "
                "into one vector, so packing multiple sub-facts together (structured "
                "or not) dilutes rather than resolves them; resolve one hop per call "
                "instead. Also weak at pinpointing exact names/numbers, which it can "
                "conflate with semantically similar but distinct ones -- use "
                "exact_search for those."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "An English natural-language search query."},
                    "top_k": {"type": "integer", "description": "Required: how many chunks to return from just this call (1-50)."},
                },
                "required": ["query", "top_k"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "exact_search",
            "description": (
                "Sparse BM25 retrieval: ranks chunks by how well they cover specific "
                "keywords/names/numbers/phrases, weighted by term rarity and chunk "
                "length. Best for anchoring on a term you expect to appear verbatim -- a "
                "name, date, title, or number embeddings tend to blur together with "
                "similar ones. Weak on paraphrases or synonyms (a chunk describing the "
                "same fact in different words won't match), and -- like semantic_search "
                "-- only resolves one hop per call; it can't itself bridge 'A relates to "
                "B, and B relates to C.'"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "keywords": {"type": "string", "description": "Space-separated keywords or a phrase to match literally."},
                    "top_k": {"type": "integer", "description": "Optional: how many chunks to return from just this call (1-50)."},
                },
                "required": ["keywords"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "boolean_search",
            "description": (
                "Exact AND/OR/NOT set retrieval over terms, with NO relevance "
                "ranking -- every match is equally valid, there's no 'close enough.' "
                "Each entry in and_terms/or_terms/not_terms may be a single token "
                "('orchestra') OR a multi-word phrase ('board chair', 'annual "
                "gala') -- a phrase is matched as an adjacent, ordered run of "
                "words, not just each word appearing somewhere in the chunk. Best "
                "for precisely narrowing an already-identified small set of "
                "candidates (must mention X and Y, must not mention Z) once you know "
                "the exact terms that separate them. Weak as a first/exploratory "
                "search since it can't rank or suggest anything close to a term you "
                "didn't specify, and returns nothing if you give only not_terms."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "and_terms": {"type": "array", "items": {"type": "string"}, "description": "Chunk must contain ALL of these (each a word or an adjacent-word phrase)."},
                    "or_terms": {"type": "array", "items": {"type": "string"}, "description": "Chunk must contain AT LEAST ONE of these (each a word or an adjacent-word phrase)."},
                    "not_terms": {"type": "array", "items": {"type": "string"}, "description": "Chunk must contain NONE of these (each a word or an adjacent-word phrase)."},
                    "top_k": {"type": "integer", "description": "Optional: how many chunks to return from just this call (1-50)."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "weighted_fusion",
            "description": (
                "Blends dense (semantic) and BM25 (exact) scoring for one query. Best "
                "when you're unsure whether the answer surfaces via conceptual "
                "similarity or a literal keyword match, and want to hedge rather than "
                "commit to one. Inherits both underlying limits: still a single query "
                "per call (no multi-hop), and a vague/generic query with high w_semantic "
                "can wash out what would otherwise be a strong exact-keyword signal."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "An English natural-language search query."},
                    "top_k": {"type": "integer", "description": "Optional: how many chunks to return from just this call (1-50)."},
                    "w_semantic": {"type": "number", "description": "Weight for dense/embedding similarity, e.g. 0.7."},
                    "w_exact": {"type": "number", "description": "Weight for sparse/keyword overlap, e.g. 0.3."},
                },
                "required": ["query", "w_semantic", "w_exact"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "graph_search",
            "description": (
                "Traverses a pre-built entity relationship graph outward from a named "
                "entity, 1-3 hops. This is the go-to action once you have a specific "
                "named entity: unlike every other search action here, it CAN resolve a "
                "multi-hop chain (entity -> relation -> entity -> relation -> entity) in "
                "a single call, and its snippets are the extracted relations themselves "
                "rather than raw chunk text, so you see exactly why a document matched. "
                "It returns nothing if the graph hasn't been built for this corpus -- "
                "fall back to exact_search then. The graph is LLM-extracted and may be "
                "incomplete, so an empty result doesn't prove a relationship doesn't exist."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "entity": {"type": "string", "description": "The entity name to start from, in English."},
                    "hops": {"type": "integer", "description": "How many relationship hops to traverse outward (1-3), default 1."},
                    "top_k": {"type": "integer", "description": "Optional: how many documents to return from just this call (1-50)."},
                },
                "required": ["entity"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "linear_rag_search",
            "description": (
                "Entity-seeded retrieval via LinearRAG's embedding-based entity/passage graph "
                "(entity co-occurrence + personalized PageRank) -- a different mechanism from "
                "graph_search's LLM-extracted relation graph, so it can surface connections "
                "graph_search's extraction missed, or vice versa. REQUIRES `entities`: the "
                "confirmed named entity/entities to seed the search, exactly as they appeared "
                "in an earlier result -- never a question fragment or descriptive phrase (e.g. "
                "entities=[\"Sachin Tendulkar\"], not entities=[\"the cricketer\"]). Use "
                "semantic_search instead if you don't have a confirmed entity yet -- this tool's "
                "own fallback for that case (automatic entity extraction from the query) is "
                "measurably weaker and can return near-irrelevant matches. Best for the second "
                "hop of a multi-hop question once the first entity is confirmed. Returns nothing "
                "if the LinearRAG graph hasn't been built for this corpus -- fall back to "
                "exact_search or graph_search then."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "An English natural-language description of what you're looking for, in the context of the confirmed entity."},
                    "entities": {
                        "type": "array", "items": {"type": "string"},
                        "description": "REQUIRED: the confirmed named entity (or entities) to seed the graph search, exactly as they appeared in an earlier result -- not a question or descriptive phrase.",
                    },
                    "top_k": {"type": "integer", "description": "Optional: how many chunks to return from just this call (1-50)."},
                },
                "required": ["query", "entities"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "include_docs",
            "description": (
                "Pins specific document IDs so they're guaranteed to appear in later "
                "retrievals. Use to lock in a document you've already confirmed is "
                "relevant, so a later call's top_k limit or reranking can't drop it. "
                "Not a search action itself -- it only shapes what later searches surface."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "doc_ids": {"type": "array", "items": {"type": "string"}, "description": "docids from earlier search results."},
                },
                "required": ["doc_ids"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "exclude_docs",
            "description": (
                "Filters specific document IDs out of later retrievals. Use to "
                "permanently remove a document you've confirmed is irrelevant or "
                "noisy, so it stops resurfacing across subsequent calls. Not a search "
                "action itself -- it only shapes what later searches surface."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "doc_ids": {"type": "array", "items": {"type": "string"}, "description": "docids from earlier search results."},
                },
                "required": ["doc_ids"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ripgrep_search",
            "description": (
                "Full Python regex search over raw chunk text (re.IGNORECASE | "
                "re.DOTALL applied automatically), checked with re.search against "
                "every candidate chunk. Every matching chunk scores 1.0 -- a "
                "precision filter, not a ranker. Use for things the other actions "
                "can't express: alternation between name variants "
                "('(William|Bill) Harrington'), proximity/order ('born.{0,40}191[0-9]' "
                "finds a year within 40 characters of \"born\"), optional characters "
                "('colou?r'), word boundaries ('\\\\bPhD\\\\b' avoids matching "
                "'PhDstudent'). For excluding chunks that mention a term, the "
                "negative-lookahead MUST be anchored with a leading ^, e.g. "
                "'^(?!.*bibliography).*target' -- an unanchored lookahead can match "
                "starting right after the excluded term instead of actually excluding "
                "the chunk. Always supply prefilter_terms when the query has any "
                "anchor term at all -- without it this scans the whole corpus with no "
                "per-call timeout, so a pathological pattern can run long."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Regex pattern as a plain JSON string -- do NOT use "
                                       "Python r'...' syntax, just write it directly. Use \\\\ "
                                       "for a literal backslash (e.g. \\\\b for word boundary). "
                                       "Examples: '(William|Bill) Harrington', "
                                       "'\\\\bPhD\\\\b.{0,60}\\\\b1989\\\\b', "
                                       "'^(?!.*bibliography).*target'.",
                    },
                    "prefilter_terms": {
                        "type": "array", "items": {"type": "string"},
                        "description": "Terms that must all be present in a chunk before the "
                                       "regex runs (a fast AND pre-filter, same semantics as "
                                       "boolean_search's and_terms) -- narrows an otherwise "
                                       "whole-corpus scan down to a small candidate set. "
                                       "Example: ['harrington', 'stadium']",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Optional: max chunks to return (1-50).",
                    },
                },
                "required": ["pattern"],
            },
        },
    },
]

# Actions that retrieve evidence (tracked in retrieved_docids); the rest
# (include_docs/exclude_docs) only mutate interaction state.
RETRIEVAL_ACTIONS = {
    "semantic_search", "exact_search", "boolean_search", "weighted_fusion", "graph_search",
    "ripgrep_search", "linear_rag_search",
}


def available_tools(engine: CorpusInteractionEngine) -> list[dict]:
    """INTERACT_TOOLS minus graph_search / linear_rag_search when their
    graph isn't built. Documenting "returns nothing if not built" isn't
    enough -- both are described as the go-to once an entity is known, so a
    model reaches for them anyway and wastes a turn on a guaranteed-empty
    call. Making them uncallable removes that failure mode."""
    drop = set(config.disabled_tools)
    # Disabled tools are checked first so their graphs are never touched (and
    # so never loaded) when they're switched off.
    if "graph_search" not in drop and not engine.entity_graph.is_built:
        drop.add("graph_search")
    if "linear_rag_search" not in drop and not engine.ppr_graph.is_built:
        drop.add("linear_rag_search")
    return [t for t in INTERACT_TOOLS if t["function"]["name"] not in drop] if drop else INTERACT_TOOLS


def dispatch(engine: CorpusInteractionEngine, name: str, args: dict) -> tuple[str, list[str]]:
    """Run one action against the engine; returns (tool_output_text, docids)."""
    if name in config.disabled_tools:
        return json.dumps({"error": f"{name} is disabled for this run; use another tool."}), []
    top_k = int(args["top_k"]) if args.get("top_k") is not None else None
    non_english_error = non_english_arg_error(name, args)
    if non_english_error:
        return json.dumps({"error": non_english_error}), []
    if name == "semantic_search":
        query = args.get("query", "")
        error = overcompound_query_error(query)
        if error:
            return json.dumps({"error": error}), []
        hits = engine.semantic_search(query, top_k)
    elif name == "exact_search":
        hits = engine.exact_search(args.get("keywords", ""), top_k)
    elif name == "boolean_search":
        hits = engine.boolean_search(
            and_terms=args.get("and_terms") or [],
            or_terms=args.get("or_terms") or [],
            not_terms=args.get("not_terms") or [],
            top_k=top_k,
        )
    elif name == "ripgrep_search":
        try:
            hits = engine.ripgrep_search(
                pattern=args.get("pattern", ""),
                prefilter_terms=args.get("prefilter_terms") or [],
                top_k=top_k,
            )
        except re.error as exc:
            return json.dumps({"error": f"invalid regex pattern: {exc}. Fix the pattern and retry."}), []
    elif name == "weighted_fusion":
        query = args.get("query", "")
        error = overcompound_query_error(query)
        if error:
            return json.dumps({"error": error}), []
        hits = engine.weighted_fusion(
            query,
            float(args.get("w_semantic", 0.5)),
            float(args.get("w_exact", 0.5)),
            top_k,
        )
    elif name == "graph_search":
        hits = engine.graph_search(args.get("entity", ""), int(args.get("hops", 1) or 1), top_k)
    elif name == "linear_rag_search":
        query = args.get("query", "")
        error = overcompound_query_error(query)
        if error:
            return json.dumps({"error": error}), []
        entities = [e.strip() for e in (args.get("entities") or []) if e and e.strip()]
        if not entities:
            return json.dumps({
                "error": "linear_rag_search requires 'entities' -- pass the confirmed named "
                         "entity/entities as a list, e.g. entities=['Sachin Tendulkar']. "
                         "Do not call without it. Use semantic_search if you don't have a "
                         "confirmed entity yet.",
            }), []
        hits = engine.linear_rag_search(query, entities, top_k)
    elif name == "include_docs":
        return engine.include_docs(args.get("doc_ids", []) or []), []
    elif name == "exclude_docs":
        return engine.exclude_docs(args.get("doc_ids", []) or []), []
    else:
        return json.dumps({"error": f"unknown action '{name}'"}), []

    docids = [h.docid for h in hits]
    payload = [
        {"docid": h.docid, "url": h.url, "score": round(h.score, 4), "snippet": h.snippet}
        for h in hits
    ]
    return json.dumps(payload, ensure_ascii=False), docids
