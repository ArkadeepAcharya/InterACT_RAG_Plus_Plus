"""Argument guards on retrieval tool calls (run by `tools.dispatch` before
the engine sees the call).

Prompts tell the model how to use each tool, but a model can ignore that and
burn a whole episode. These turn a guaranteed-wasted call into an error the
model can act on:

- `overcompound_query_error`: rejects dense queries that cram several
  constraints into one string (they embed into a vague vector).
- `non_english_arg_error`: rejects non-English text in literal-match
  arguments (the corpus is English; guaranteed zero hits).
"""
from __future__ import annotations

import re

# Dense retrieval embeds the whole query into one vector -- packing several
# constraints into one query string ("X founded in Y, alumni A, B, C, and D")
# dilutes that vector toward a generic match for *any* one clause instead of
# a sharp match for the document satisfying *all* of them. The tool
# descriptions and Executor prompt already tell the model not to do this,
# but a model that ignores that guidance can burn an entire run re-issuing
# the same overcompound query with cosmetic rewording (observed on real
# traces: 50+ semantic_search calls, all restatements of one 5-clause
# question, none of them converging). This is a blunt backstop, not a real
# parser -- word count + comma/and/or clause count -- so it only catches the
# common "long list of constraints" shape, not every way a query can be too
# broad.
_MAX_QUERY_WORDS = 14
_MAX_QUERY_CLAUSES = 3
_CLAUSE_SPLIT_RE = re.compile(r",|\band\b|\bor\b", re.IGNORECASE)


def overcompound_query_error(query: str) -> str | None:
    """Returns an error message if `query` packs multiple constraints into
    one search string, or None if it looks like a single atomic query."""
    words = query.split()
    clauses = len([c for c in _CLAUSE_SPLIT_RE.split(query) if c.strip()])
    if len(words) <= _MAX_QUERY_WORDS and clauses <= _MAX_QUERY_CLAUSES:
        return None
    preview = " ".join(words[:12]) + ("..." if len(words) > 12 else "")
    return (
        f'query rejected as overcompound: "{preview}" packs multiple facts '
        "into one search. Dense retrieval embeds the whole query into a "
        "single vector, so combining several constraints dilutes it into a "
        "vague match instead of resolving any one precisely. Split this into "
        "separate single-fact searches (one per date/entity/attribute) and "
        "narrow down using include_docs/exclude_docs across turns, rather "
        "than combining constraints into one query."
    )


# Complements `overcompound_query_error` above for a different failure
# mode, confirmed on a real run (version_1.6/interact_bn_v61.jsonl, 50
# Bengali queries): every one of the 13 boolean_search/ripgrep_search calls
# written in Bengali script returned zero hits (100% empty), while the 6
# Bengali-script semantic_search calls in that same run returned real hits
# just fine. The difference is mechanical, not incidental -- semantic_search
# (and weighted_fusion/linear_rag_search's own `query`) match via
# embeddings, which tolerate a language mismatch to some degree; the
# actions below match via literal tokens/regex/entity strings against an
# index built entirely from the English corpus (module docstring), so a
# non-English argument there is guaranteed empty, not just weaker. Blocking
# it before it reaches the engine turns a guaranteed-wasted turn into an
# error the model can act on immediately instead of silently burning a
# turn and (per the same run) sometimes retrying the same non-English
# phrasing again on the next one.
_NON_ASCII_RE = re.compile(r"[^\x00-\x7F]")

_LITERAL_MATCH_TEXT_FIELDS = {
    "exact_search": ["keywords"],
    "boolean_search": ["and_terms", "or_terms", "not_terms"],
    "ripgrep_search": ["pattern", "prefilter_terms"],
    "graph_search": ["entity"],
    "linear_rag_search": ["entities"],
}


def non_english_arg_error(name: str, args: dict) -> str | None:
    """Returns an error message if any of `name`'s literal-match text
    arguments (see `_LITERAL_MATCH_TEXT_FIELDS`) contains non-ASCII text,
    or None if they're all plain English/ASCII. Only checks the fields
    matched literally -- e.g. linear_rag_search's `entities` but not its
    embedding-based `query`."""
    for field in _LITERAL_MATCH_TEXT_FIELDS.get(name, []):
        value = args.get(field)
        if value is None:
            continue
        for item in (value if isinstance(value, list) else [value]):
            if isinstance(item, str) and _NON_ASCII_RE.search(item):
                return (
                    f"{name} rejected: {field} ({item!r}) contains non-English text. "
                    "The evidence corpus is entirely in English -- unlike "
                    "semantic_search's embeddings, this is a literal/exact-match "
                    "lookup that cannot bridge languages, so a non-English term "
                    "here is guaranteed to return zero results. Translate it into "
                    "English first (semantic_search can tolerate the source "
                    "language in the meantime if you need to search before you "
                    "have the English term)."
                )
    return None
