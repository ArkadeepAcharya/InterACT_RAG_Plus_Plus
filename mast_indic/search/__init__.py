"""Everything the agents search with -- one package, one import surface.

    search/
      dense.py         SearchIndex, SearchHit   -- dense passage retrieval (semantic_search)
      bm25.py          BM25Index, tokenize       -- sparse index (exact_search / boolean_search)
      entity_graph.py  EntityGraph               -- LLM-extracted KG traversal (graph_search)
      ppr_graph.py     PPRGraph                  -- LinearRAG entity/passage graph (linear_rag_search)
      engine.py        CorpusInteractionEngine   -- every retrieval action over one shared store
      guards.py        argument guards run before a call reaches the engine
      tools.py         tool schemas (baseline + Interact), available_tools, dispatch

Agents import from here (`from ..search import SearchIndex, dispatch, ...`);
the indexes themselves are built by `mast_indic/ingest/`.
"""
from .bm25 import BM25Index
from .dense import SearchHit, SearchIndex
from .engine import CorpusInteractionEngine
from .entity_graph import EntityGraph
from .guards import non_english_arg_error, overcompound_query_error
from .ppr_graph import PPRGraph
from .tools import (DENSE_SEARCH_TOOL, EXACT_SEARCH_TOOL, INTERACT_TOOLS, RETRIEVAL_ACTIONS, available_tools,
                    dispatch)

__all__ = [
    "BM25Index", "CorpusInteractionEngine", "DENSE_SEARCH_TOOL", "EXACT_SEARCH_TOOL", "EntityGraph",
    "INTERACT_TOOLS", "PPRGraph", "RETRIEVAL_ACTIONS", "SearchHit", "SearchIndex", "available_tools",
    "dispatch", "non_english_arg_error", "overcompound_query_error",
]
