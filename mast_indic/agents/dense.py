"""Dense-only baseline: one `search` tool over the passage embeddings.

An Indic-language query comes in, the LLM issues English `search` calls
against `SearchIndex`, and answers once it has enough evidence.
Prompt: `skills/dense-search/SKILL.md`.
"""
from __future__ import annotations

from ..config import config
from ..search import DENSE_SEARCH_TOOL, SearchHit, SearchIndex
from .common import SingleToolAgent


class SearchAgent(SingleToolAgent):
    skill = "dense-search"
    tool = DENSE_SEARCH_TOOL
    arg_name = "query"

    def __init__(self, search_index: SearchIndex | None = None) -> None:
        super().__init__()
        self.index = search_index or SearchIndex()

    def search(self, argument: str) -> list[SearchHit]:
        return self.index.search(argument, top_k=config.top_k, snippet_max_words=config.snippet_max_tokens)
