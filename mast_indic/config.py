"""Central config, populated from environment variables (.env supported)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

# MAST_ENV_FILE: an extra env file (e.g. indexes.env from
# scripts/download_indexes.py) loaded before .env, so its values win over
# .env's. Variables already set in the shell environment beat both.
if os.environ.get("MAST_ENV_FILE"):
    _env_file = os.environ["MAST_ENV_FILE"]
    if not os.path.exists(_env_file):
        raise FileNotFoundError(f"MAST_ENV_FILE={_env_file} does not exist")
    load_dotenv(_env_file)
load_dotenv()

INDIC_LANGUAGES = ["bn", "gu", "hi", "kn", "ml", "or", "pa", "ta", "te"]

# Submission records need the full English language name (e.g. "Bengali"),
# not the short code used internally for --language / dataset config
# selection -- keep the mapping in one place so every runner stays in sync.
INDIC_LANGUAGE_NAMES = {
    "bn": "Bengali",
    "gu": "Gujarati",
    "hi": "Hindi",
    "kn": "Kannada",
    "ml": "Malayalam",
    "or": "Odia",
    "pa": "Punjabi",
    "ta": "Tamil",
    "te": "Telugu",
}


def llm_headers() -> dict[str, str]:
    """Extra HTTP headers for chat/judge LLM requests. IBM RITS endpoints
    authenticate with a `RITS_API_KEY` header instead of (only) the usual
    `Authorization: Bearer` -- set `RITS_API_KEY` and it's sent on every
    chat, KG-extraction and judge call."""
    key = os.environ.get("RITS_API_KEY")
    return {"RITS_API_KEY": key} if key else {}


def _int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def _bool(name: str, default: bool) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class Config:
    # OpenAI-compatible chat/reasoning LLM (OpenAI, vLLM, Ollama's /v1, etc.)
    openai_base_url: str = field(default_factory=lambda: os.environ.get(
        "OPENAI_BASE_URL", "https://api.openai.com/v1"))
    openai_api_key: str = field(default_factory=lambda: os.environ.get(
        "OPENAI_API_KEY", "not-needed"))
    chat_model: str = field(default_factory=lambda: os.environ.get(
        "MAST_CHAT_MODEL", "gpt-4o-mini"))
    temperature: float = field(default_factory=lambda: _float("MAST_TEMPERATURE", 1.0))
    # Cap on generated tokens per agent/KG call. Without it a degenerate
    # (looping) generation runs until the request timeout -- and at
    # temperature 0 every retry repeats it -- failing the whole query.
    max_output_tokens: int = field(default_factory=lambda: _int("MAST_MAX_OUTPUT_TOKENS", 4096))
    # Per-request timeout to the chat LLM, and retries on transient failures
    # (connect/read timeouts, 5xx) before giving up on a single call. Keep
    # this well below your batch script's patience -- a hung/unreachable
    # endpoint should fail one query fast, not stall the whole run.
    request_timeout: float = field(default_factory=lambda: _float("MAST_REQUEST_TIMEOUT", 120.0))
    request_max_retries: int = field(default_factory=lambda: _int("MAST_REQUEST_MAX_RETRIES", 2))

    # LLM judge (mast_indic/eval.py): defaults to the chat LLM above, since a
    # single self-hosted endpoint is often all you have. Set MAST_JUDGE_* to
    # point evaluation at a separate/cheaper judge model instead.
    judge_base_url: str = field(default_factory=lambda: os.environ.get(
        "MAST_JUDGE_BASE_URL", os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")))
    judge_api_key: str = field(default_factory=lambda: os.environ.get(
        "MAST_JUDGE_API_KEY", os.environ.get("OPENAI_API_KEY", "not-needed")))
    judge_model: str = field(default_factory=lambda: os.environ.get(
        "MAST_JUDGE_MODEL", os.environ.get("MAST_CHAT_MODEL", "gpt-4o-mini")))

    # Interact-RAG-style agent (mast_indic/agents/interact/): one model per
    # role (Global-Planner / Adaptive-Reasoner / Executor), plus the
    # scratchpad-writer call added on top of the paper's three roles (see
    # that module's docstring) -- each defaulting to the chat LLM above; set
    # MAST_*_MODEL to split roles across models (e.g. a cheap model for
    # planning, a stronger one for the reasoner).
    planner_model: str = field(default_factory=lambda: os.environ.get(
        "MAST_PLANNER_MODEL", os.environ.get("MAST_CHAT_MODEL", "gpt-4o-mini")))
    reasoner_model: str = field(default_factory=lambda: os.environ.get(
        "MAST_REASONER_MODEL", os.environ.get("MAST_CHAT_MODEL", "gpt-4o-mini")))
    executor_model: str = field(default_factory=lambda: os.environ.get(
        "MAST_EXECUTOR_MODEL", os.environ.get("MAST_CHAT_MODEL", "gpt-4o-mini")))
    scratchpad_model: str = field(default_factory=lambda: os.environ.get(
        "MAST_SCRATCHPAD_MODEL", os.environ.get("MAST_CHAT_MODEL", "gpt-4o-mini")))

    # Entity relationship graph (`python -m mast_indic.ingest kg`, used by
    # CorpusInteractionEngine.graph_search): LLM used to extract
    # (subject, relation, object) triples per chunk. Defaults to the chat
    # LLM above; a cheaper/faster model is usually fine for this.
    graph_model: str = field(default_factory=lambda: os.environ.get(
        "MAST_GRAPH_MODEL", os.environ.get("MAST_CHAT_MODEL", "gpt-4o-mini")))

    # Embeddings: any OpenAI-compatible /v1/embeddings server (Ollama, vLLM, TEI, ...),
    # kept separate from the chat LLM on purpose. Defaults to local Ollama's
    # OpenAI-compat route; point at a vLLM server by setting MAST_EMBED_BASE_URL.
    embed_base_url: str = field(default_factory=lambda: os.environ.get(
        "MAST_EMBED_BASE_URL",
        os.environ.get("OLLAMA_HOST", "http://localhost:11434") + "/v1"))
    embed_api_key: str = field(default_factory=lambda: os.environ.get(
        "MAST_EMBED_API_KEY", "not-needed"))
    embed_model: str = field(default_factory=lambda: os.environ.get(
        "MAST_EMBED_MODEL", "embeddinggemma:300m"))
    # "api" (the endpoint above) or "local": load MAST_EMBED_MODEL in-process
    # with sentence-transformers (e.g. MongoDB/mdbr-leaf-ir); queries then get
    # the model's own "query" prompt automatically.
    embed_backend: str = field(default_factory=lambda: os.environ.get(
        "MAST_EMBED_BACKEND", "api").strip().lower())
    embed_device: str = field(default_factory=lambda: os.environ.get(
        "MAST_EMBED_DEVICE", ""))  # "" = auto (mps/cuda/cpu)

    # Corpus / index
    corpus_dataset: str = field(default_factory=lambda: os.environ.get(
        "MAST_CORPUS_DATASET", "Tevatron/browsecomp-plus-corpus"))
    queries_dataset: str = field(default_factory=lambda: os.environ.get(
        "MAST_QUERIES_DATASET", "mast-benchmark/indic-queries-2026"))
    index_dir: str = field(default_factory=lambda: os.environ.get(
        "MAST_INDEX_DIR", "index_store"))
    # Character-based chunking (index.py): sizes chunks directly against the
    # embedding model's token budget via a 1-token-~4-characters
    # approximation, rather than counting words. Defaults: 2048 tokens ~
    # 8192 chars per chunk, 50 tokens ~ 200 chars overlap.
    chunk_chars: int = field(default_factory=lambda: _int("MAST_CHUNK_CHARS", 8192))
    chunk_overlap_chars: int = field(default_factory=lambda: _int("MAST_CHUNK_OVERLAP_CHARS", 200))

    # Agent loop / search tool
    max_turns: int = field(default_factory=lambda: _int("MAST_MAX_TURNS", 8))
    top_k: int = field(default_factory=lambda: _int("MAST_TOP_K", 64))
    # Cap on the total characters of search results the single-tool agents
    # (dense / exact baselines, agents/common.py) put into their context
    # across all turns. Without it top_k=64 full chunks per search overflows
    # a 128k-token window in ~3 searches. Each search gets an equal share
    # (budget / (max_turns - 1)); lowest-ranked hits that don't fit are
    # dropped, and once nothing fits the agent is made to answer.
    tool_output_char_budget: int = field(default_factory=lambda: _int("MAST_TOOL_OUTPUT_CHAR_BUDGET", 200_000))
    top_p: float = field(default_factory=lambda: _float("MAST_TOP_P", 0.95))
    snippet_max_tokens: int = field(default_factory=lambda: _int("MAST_SNIPPET_MAX_TOKENS", 512))
    # Neighbor-chunk expansion (interact_engine.py's _rank/_rank_exact): how many
    # words of the immediately preceding/following chunk (same doc) to prepend/
    # append to a hit's snippet, so an answer split across a chunk boundary isn't
    # invisible just because the *matching* chunk didn't happen to contain all of
    # it. Kept much smaller than snippet_max_tokens -- this is deliberately a
    # small, fixed-size nudge applied to every hit, not a second full snippet.
    neighbor_context_words: int = field(default_factory=lambda: _int("MAST_NEIGHBOR_CONTEXT_WORDS", 100))
    # Self-consistency (agents/interact/voting.py answer_self_consistent()): run this
    # many independent episodes per query concurrently and vote on the final
    # answer, instead of trusting a single run -- see README.md for the
    # selection rule and why it's needed (this pipeline's own noise floor).
    # 1 (default) = off, i.e. today's single-episode behavior. Multiplies cost
    # by roughly this factor, so opt in deliberately rather than raising it
    # without thinking about budget.
    self_consistency_k: int = field(default_factory=lambda: _int("MAST_SELF_CONSISTENCY_K", 1))
    # Staged self-consistency: run this many episodes first and check whether
    # they already agree (see _select_winner's "decisive" reasons) before
    # spending the rest of the k budget. 0 (default) = disabled, run all k
    # episodes upfront as before. Only takes effect when < self_consistency_k.
    self_consistency_initial_k: int = field(default_factory=lambda: _int("MAST_SELF_CONSISTENCY_INITIAL_K", 0))

    # Question's Gambit (agents/interact/gambit.py, arXiv:2609.14412):
    # a first-move retrieval stage that decomposes the question into clues,
    # retrieves each independently with corpus-grounded expansion, and
    # reranks the merged pool against the full question -- seeded as a
    # synthetic "Turn 0" scratchpad entry before the Reasoner's first real
    # turn, instead of leaving the agent to search cold from the question
    # alone. Off by default -- adds roughly (1 + 2*clues + 1) extra LLM
    # calls per query; see README for the paper's own reported cost/gain
    # and this pipeline's adaptation of it.
    gambit_enabled: bool = field(default_factory=lambda: _bool("MAST_GAMBIT_ENABLED", False))
    gambit_model: str = field(default_factory=lambda: os.environ.get(
        "MAST_GAMBIT_MODEL", os.environ.get("MAST_CHAT_MODEL", "gpt-4o-mini")))
    gambit_max_clues: int = field(default_factory=lambda: _int("MAST_GAMBIT_MAX_CLUES", 8))
    gambit_feedback_k: int = field(default_factory=lambda: _int("MAST_GAMBIT_FEEDBACK_K", 3))
    gambit_per_clue_top_k: int = field(default_factory=lambda: _int("MAST_GAMBIT_PER_CLUE_TOP_K", 10))
    gambit_opening_k: int = field(default_factory=lambda: _int("MAST_GAMBIT_OPENING_K", 5))

    # Interact-agent tools switched off (comma-separated names, e.g.
    # "ripgrep_search,weighted_fusion"): hidden from the Executor and
    # refused if called anyway.
    disabled_tools: frozenset = field(default_factory=lambda: frozenset(
        t.strip() for t in os.environ.get("MAST_DISABLED_TOOLS", "").split(",") if t.strip()))

    # Output
    runs_dir: str = field(default_factory=lambda: os.environ.get("MAST_RUNS_DIR", "runs"))

    # Debugging: print each turn's reasoning/tool-calls/answer to stderr as they happen
    debug: bool = field(default_factory=lambda: _bool("MAST_DEBUG", False))


config = Config()


def reload_config() -> Config:
    """Re-read every field from the (possibly changed) environment, in
    place, so modules holding `config` see the new values."""
    config.__dict__.update(Config().__dict__)
    return config
