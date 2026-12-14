# InterACT-RAG++

A chat LLM which drives tool-calling based search loop over a local, embedding-indexed
copy of the BrowseComp-Plus corpus, answering queries from the
`mast-benchmark/indic-queries-2026` dataset in 9 Indic languages for MAST Indic (Track 2).

```
mast_indic/
  config.py          # env-driven settings
  store.py           # on-disk layout of every ingested artifact + chunk ids + manifest
  vectors.py         # embedding client, resumable vector writer, mmap loading, fp16-safe scoring
  corpus.py          # read the corpus (HF dataset or local .jsonl) + character chunking
  ingest/            # `python -m mast_indic.ingest`: corpus -> every tool's index, staged
    indicmast.py     #   prebuilt ArkaAcharya/IndicMAST_Indexes -> the same native store
  search/            # EVERY search tool, in one place -- agents import from here
    dense.py         #   SearchIndex / SearchHit: dense passage retrieval (semantic_search)
    bm25.py          #   BM25 inverted index (exact / boolean / ripgrep_search)
    entity_graph.py  #   KG adjacency list from entity_graph.jsonl (graph_search)
    ppr_graph.py     #   LinearRAG adapter, shares SearchIndex's passages (linear_rag_search)
    engine.py        #   CorpusInteractionEngine: every retrieval action over one store
    guards.py        #   per-call argument guards (overcompound query / non-English literal args)
    tools.py         #   tool schemas (dense + exact baselines, Interact), available_tools, dispatch
  queries.py         # loads indic-queries-2026 per language
  agents/            # every agent
    skills/<role>/SKILL.md   # one system prompt per role -- edit prompts here
    skills.py        # loads SKILL.md prompts
    common.py        # AgentResult, LLM client, the shared single-tool loop
    dense.py         # SearchAgent: one dense `search` tool
    exact.py         # ExactSearchAgent: one BM25 `search` tool + keyword planner
    interact/        # InteractAgent (Interact-RAG, arXiv:2510.27566):
      agent.py       #   episode loop
      roles.py       #   planner / reasoner / executor / scratchpad calls
      guards.py      #   repeat-question guard (episode-level)
      gambit.py      #   Question's Gambit first move (opt-in)
      voting.py      #   self-consistency over k episodes (opt-in)
  ui/app.py          # Streamlit control panel (InterACT-RAG: corpora, tools, skills, ask)
  ui/corpora.py      # its corpus registry (data/ui/corpora/<name>/corpus.json)
  runner.py / exact_runner.py / interact_runner.py   # CLIs -> submission JSONL
  export_corpus.py    # CLI: dumps each corpus document as its own Markdown file
  ask.py             # CLI: answer ad-hoc questions with the Interact agent
  eval.py            # CLI: LLM-judge scoring of a run against gold answers
scripts/
  ingest.sh            # every ingest stage (see section 1)
  build_index.sh       # = ingest.sh chunks dense
  run_track2.sh
  run_exact.sh
  run_interact.sh
  build_entity_graph.sh  # = ingest.sh kg
  export_corpus.sh
  ccc_run.sh           # CCC GPU-job wrapper for the prebuilt indexes
  ccc_smoke.sh         # CCC end-to-end dummy test (LOCAL_LLM=1: vLLM on the job GPU)
```

## Setup

With [uv](https://docs.astral.sh/uv/) (recommended -- Python 3.12 from
`.python-version`, exact versions from `uv.lock`):

```bash
uv sync                                  # full stack: all tools, LinearRAG, UI
uv sync --no-default-groups              # core only (dense / exact / interact without linear_rag_search)
uv sync --no-default-groups --extra ui   # core + UI (extras: ui, linearrag, local-embed, faiss, all)
cp .env.example .env   # then edit OPENAI_BASE_URL / OPENAI_API_KEY / MAST_CHAT_MODEL
```

Then prefix commands with `uv run`, e.g. `uv run python -m mast_indic.ingest all`,
`uv run bash scripts/run_interact.sh --language hi`, or
`PY="uv run python" ./data/dummy/run_smoke.sh` (end-to-end test on the dummy corpus).

With pip: `pip install -e '.[all]'` (or just `pip install -e .` for the core).

Defaults to `embeddinggemma:300m` for embeddings, since that's what's already
pulled locally (`ollama list`) and served through Ollama's OpenAI-compatible
`/v1/embeddings` route. To use a different embedding model instead, `ollama
pull <model>` and set `MAST_EMBED_MODEL` in `.env`.

The chat model and the embedding model are intentionally decoupled and both
go through OpenAI-compatible clients: `OPENAI_BASE_URL` for chat and
`MAST_EMBED_BASE_URL` for embeddings, each pointable at OpenAI itself or any
OpenAI-compatible server (vLLM, Ollama's `/v1`, TEI, etc.). To use a
vLLM-hosted embedding model, set `MAST_EMBED_BASE_URL` to that server's
`/v1` and `MAST_EMBED_MODEL` to the model it's serving.


## Using the prebuilt indexes (`ArkaAcharya/IndicMAST_Indexes`)

Instead of ingesting the corpus yourself (section 1), you can download the
ready-made Indic-MAST indexes and convert them into a normal store, the same
one `python -m mast_indic.ingest all` produces. The rest of the code then
has nothing special to handle: every tool and agent, `ingest status`, and
`linear_rag_search` in its native shared-passage mode work on it unchanged.

The indexes contain:
- the dense store: Qwen3-Embedding-4B, 2560-d, 457,769 chunks;
- the entity graph;
- the LinearRAG graph with its seed vectors;
- 50 test questions with gold answers per language.

You need:
- about 47 GB for the download, plus about 82 GB for the converted store
  (`--delete-zips` frees 43 GB afterwards);
- a Hugging Face token;
- RAM for the LinearRAG embeddings, about 50 GB resident at query time.

```bash
echo "HF_API_KEY=hf_..." >> .env                      # or export HF_TOKEN
uv run python -m mast_indic.ingest.indicmast          # download + convert into MAST_INDEX_DIR
MAST_ENV_FILE=indexes.env uv run python -m mast_indic.ingest status   # all five stages: built
```

`mast_indic/ingest/indicmast.py` downloads into `hf_indexes/`.
`python -m mast_indic.ingest.indicmast convert` runs just the conversion on
an existing download. `--dest` and `--raw` pick other locations. What the
conversion changes, and why:

- **`meta.jsonl`**: the prebuilt rows lost their chunk identity. Every row is
  `docid: "passage-<hash>", chunk_id: 0`, with a `"{row}:"` text prefix.
  Row *i* is the same chunk as row *i* of the bundled `corpus.jsonl`; the
  converter checks this for every row. It then restores the real
  `docid`/`chunk_id`/`url`/`text` from there. That keeps chunk ids in line
  with `entity_graph.jsonl` and the LinearRAG passage nodes (otherwise
  `graph_search` hits can't be mapped back to chunks), and it makes
  `retrieved_docids` real BrowseComp-Plus docids.
- **`inverted_index.pkl`**: rebuilt (about 15 min), because the prebuilt
  one indexed the row-number prefix as a term.
- **`linearrag/`**: the graph and its seed vectors are moved into the store.
  The bookkeeping files a native build writes (`sentence_index.json`,
  `sentences.jsonl`, `build_info.json`) are derived too. Without them, the
  `linearrag` stage would treat the graph as stale and rebuild it.
- **`manifest.json`**: rewritten per stage, recording
  `embed_model=Qwen/Qwen3-Embedding-4B`. `ingest dense` refuses, and
  `SearchIndex` warns, if `MAST_EMBED_MODEL` doesn't match, because query
  vectors from a different model make dense retrieval silently wrong.

The converter also writes `test_queries/{lang}.jsonl` (runner input) and
`test_queries/gold/{lang}_gold.jsonl` (`eval.py --gold`), plus
`indexes.env`. That file sets `MAST_INDEX_DIR`, the matching embedder
(`MAST_EMBED_BACKEND=local`, `MAST_EMBED_MODEL=Qwen/Qwen3-Embedding-4B`) and
`MAST_QUERIES_DATASET`.

`MAST_ENV_FILE=indexes.env` applies these settings on top of `.env`. Values
in `indexes.env` take precedence over `.env`, and the shell environment takes
precedence over both. Your `.env` still provides the chat LLM
(`OPENAI_BASE_URL`, `OPENAI_API_KEY`, `MAST_CHAT_MODEL`).

```bash
export MAST_ENV_FILE=indexes.env
# ad-hoc questions with the Interact agent; prints answers, traces -> runs/<model>/ask_hi.jsonl
uv run python -m mast_indic.ask --language hi "प्रश्न 1" "प्रश्न 2"     # or --file questions.txt
# the 50-question test set, then score it
uv run python -m mast_indic.interact_runner --language hi --workers 4
uv run python -m mast_indic.eval --predictions runs/$MAST_CHAT_MODEL \
  --gold test_queries/gold/hi_gold.jsonl
```

Each run loads the LinearRAG graph once (a few minutes). After that, each
query takes about 1-2 minutes with a remote chat endpoint. `--workers N` (or
`MAST_WORKERS`) answers N queries concurrently. All threads share one copy of
the index, BM25 and graph.

## Control panel (UI)

```bash
uv run streamlit run mast_indic/ui/app.py      # pip: pip install -e '.[ui]' && streamlit run ...
```

The control panel is built around the Interact (InterACT-RAG) agent.

- **Corpora** (opens first, with nothing loaded) lists every available corpus. For each one it
  shows which ingest stages are built, the chunk count and the embedding
  model, and a **Select** button. A corpus can come from:
  - an upload: **Ingest a new corpus** takes a `.jsonl` of
    `{"docid", "text", "url"?}`, and the selected corpus is then built
    stage by stage, with live output;
  - an existing store elsewhere: **Register an existing index store**.

  The converted Indic-MAST store (`python -m mast_indic.ingest.indicmast`)
  is registered automatically from `indexes.env`.
- **Tools** switches the agent's tools on or off for the selected corpus.
  A tool whose index stage isn't built (for example `graph_search` without
  `kg`) is greyed out, with the reason shown.
- **Skills** shows and edits the system prompts of the three Interact
  modules: **Global-Planner**, **Adaptive-Reasoner** and **Executor**. The
  scratchpad and Question's Gambit prompts are under "Supporting skills".
  Edits apply to every corpus from the next question on.
- **Selecting a corpus loads it in full** before the QA view unlocks, behind
  a loading screen with a progress bar and per-step timings
  (`mast_indic/ui/loader.py`). It loads, in order:
  1. the passage store;
  2. the query embedder, via a warm-up call that loads a local model or
     checks the API answers;
  3. BM25;
  4. the entity graph;
  5. the LinearRAG graph;
  6. the agent.

  No question ever waits on a first-use load. The graph of a tool that is
  switched off isn't loaded, so turning it on reloads the corpus. Loaded
  corpora are shared by all browser sessions. At most `MAST_UI_MAX_LOADED`
  (default 2) stay in memory, and the least recently used one is unloaded
  first. The full Indic-MAST store takes a few minutes and tens of GB of RAM.
- **Ask** runs a question through the loaded Interact agent and shows the
  answer and the full trace. Questions on the same corpus from different
  sessions run one at a time.
- **Config** holds the global LLM and agent settings, plus the embedding and
  chunk defaults used for new corpora.

Each corpus is a folder `data/ui/corpora/<name>/` with a `corpus.json`:

| Field | Contents |
|---|---|
| `kind` | `uploaded` or `registered` |
| `index_dir` | the store's location |
| `settings` | its own env overrides |
| `disabled_tools` | the tools switched off |

When you select a corpus, its settings are applied on top of `.env` and
**Config**. This covers its `MAST_INDEX_DIR` and its embedder: the model the
store's vectors were built with, read from its manifest. Switching corpora
therefore can't query a store with the wrong embedding model. An uploaded
corpus keeps the embedding and chunk settings it was created with, even if
the defaults change later.

## 1. Ingest the corpus (every tool's index)

```bash
./scripts/ingest.sh all --limit 2000                 # dev-scale: every stage below
./scripts/ingest.sh chunks dense bm25                # passage store only -- no LLM, no graph
./scripts/ingest.sh kg --kg-import /path/kg.jsonl    # adopt an existing KG extraction
./scripts/ingest.sh linearrag --dtype float16
./scripts/ingest.sh status                           # what's built, sizes, settings used
```

(`python -m mast_indic.ingest ...` is the same thing.) Ingestion is a
pipeline of stages, all writing under `MAST_INDEX_DIR` (default
`index_store/`; full layout in `mast_indic/store.py`):

| Stage | Writes | Used by |
| --- | --- | --- |
| `chunks` | `meta.jsonl` -- one chunk per line `{docid, chunk_id, url, text}` | every tool (the passage store) |
| `dense` | `embeddings.npy` -- `[chunks, d]`, L2-normalised | `semantic_search`, `weighted_fusion`, LinearRAG's passage nodes |
| `bm25` | `inverted_index.pkl` | `exact_search`, `boolean_search`, `ripgrep_search` prefilter |
| `kg` | `entity_graph.jsonl` -- per-chunk entities + triplets (LLM extraction, or `--kg-import`) | `graph_search`, input to `linearrag` |
| `linearrag` | `linearrag/graph_store/`, `linearrag/{entity,sentence}_embeddings.npy` | `linear_rag_search` |

`chunks` streams `Tevatron/browsecomp-plus-corpus` and splits each document
into overlapping character windows (default 8192 chars ≈ 2048 tokens, 200
chars ≈ 50 tokens overlap, via 1 token ≈ 4 characters).

**One passage store for every tool.** All tools read the same chunks.
LinearRAG's passage nodes are `meta.jsonl`'s rows and reuse `embeddings.npy`,
rather than having a separately chunked `corpus.jsonl` with its own passage
vectors. Each chunk has a stable id, `"{docid}__chunk_NNNN"` (1-indexed). The
KG is keyed by that id, and so are LinearRAG's passage nodes.

**Idempotent and resumable.** `manifest.json` records what each stage built
and with which settings, so rerunning a stage whose inputs haven't changed
does nothing. The expensive stages (`dense`, `kg`, and `linearrag`'s
embeddings) resume after a crash from the last completed batch:
- vectors are appended to a raw `*.partial` file and the `.npy` is written
  once at the end;
- the KG output file is its own progress log.

`--fresh` rebuilds the selected stages. `chunks` refuses to re-chunk over an
existing store with different `MAST_CHUNK_*` settings unless `--fresh` is
given, because that invalidates everything downstream.

**Memory and disk:**
- Every embedding matrix is opened memory-mapped, not read into RAM.
  `linear_rag_search` reuses `SearchIndex`'s passage matrix, texts and
  metadata instead of loading its own copies. LinearRAG no longer `np.array()`
  copies its entity and sentence matrices on load, which on the full corpus
  were the ~38 GB and ~28 GB items.
- `--dtype float16` halves disk and RAM for any embedding matrix. Scoring
  works in float32 blocks, so a float16 matrix is never upcast as a whole.
- `linearrag` also precomputes the PPR subgraph (`a_norm_pe*.npz`) and the
  passage×entity counts (`c_count.npz`). Previously these were built on the
  first server start.

Useful flags: `--workers N` (concurrent embedding/LLM requests, default 4),
`--batch-size N`, `--limit N`, `--kg-model`, `--kg-window-chars`.

**Existing stores keep working.**
- A store built by the old `index build` (flat `manifest.json`) is recognised
  as its `chunks` + `dense` stages.
- An old interrupted `embeddings.npy` is adopted as the resume point.
- `inverted_index.pkl` caches are unchanged.
- An externally built LinearRAG graph still works via `MAST_PPR_GRAPH_STORE` /
  `MAST_PPR_ENTITY_EMBEDDINGS` / `MAST_PPR_SENTENCE_EMBEDDINGS` /
  `MAST_PPR_CORPUS`. When those are set they take precedence over the store's
  own `linearrag/`; unset them to use the store's own.
- `./scripts/build_index.sh` = `ingest chunks dense`, and
  `./scripts/build_entity_graph.sh` = `ingest kg`.

**Scaling note:** the full corpus is ~100k docs / ~5,200 words average, so
full-corpus indexing means embedding several hundred thousand chunks locally —
expect this to take a while and to use several GB of RAM for the brute-force
matrix. For iteration, use `--limit`. For a real submission at scale, either
run indexing against a GPU-backed embedding server (e.g. vLLM), or swap
`SearchIndex` for FAISS / the BrowseComp-Plus repo's pre-built BM25 or
Qwen3-Embedding indexes
(see `scripts_build_index/download_indexes.sh` in
[texttron/BrowseComp-Plus](https://github.com/texttron/BrowseComp-Plus)).

**Browsing the raw corpus:** `export_corpus.py` dumps each document as its
own `.md` file, independent of the embedding index -- no API keys, no LLM,
just streams `MAST_CORPUS_DATASET` and writes `{docid}.md` (title, source
URL if present, then the full text) into an output directory:

```bash
./scripts/export_corpus.sh --limit 200                        # dev-scale subset
./scripts/export_corpus.sh --output-dir corpus_markdown        # full corpus (many files)
```

Resumable by default (skips a docid whose `.md` file already exists); pass
`--fresh` to re-export everything. Useful for manually checking what a
document actually says when a search result looks off -- grep/open the file
directly rather than only ever seeing a truncated snippet.

## 2. Run the agent

```bash
./scripts/run_track2.sh --language hi --limit 5    # smoke test, 5 queries
./scripts/run_track2.sh --language hi               # full Hindi run
./scripts/run_track2.sh --language all              # all 9 languages
```

Writes `runs/{MAST_CHAT_MODEL}/{language}.jsonl`, one record per query:

```json
{
  "query_id": "hi-235",
  "language": "hi",
  "retriever": "embeddinggemma-300m",
  "llm": "gpt-4o-mini",
  "tool_call_counts": {"search": 3},
  "retrieved_docids": [["d123", "d456"], ["d789", "d123"]],
  "result": [
    {"type": "reasoning", "tool_name": null, "arguments": null, "output": "..."},
    {"type": "tool_call", "tool_name": "search", "arguments": "query: \"...\"", "output": "[{\"docid\": \"d123\", ...}]"},
    {"type": "output_text", "tool_name": null, "arguments": null, "output": "Explanation: ...\nExact Answer: Marie Curie"}
  ]
}
```

`retrieved_docids` is one list per search round (not deduped across rounds).
`result` is the step-by-step trace: a `reasoning` entry per turn where the
model returned reasoning content, a `tool_call` entry per `search` call, and
a final `output_text` entry with the model's `Explanation:` / `Exact Answer:`
response.

Add `--save-transcripts` to also dump the full message transcript per query
(useful for debugging/error analysis, strip before final submission).

Add `--debug` (or set `MAST_DEBUG=true` in `.env`) to print each turn's
reasoning, search queries, hit counts/docids, and final answer to stderr as
they happen -- useful for seeing where a run stalls or loops without waiting
for the whole JSONL file.

**Partial results survive a mid-run failure.** If a query hits a timeout,
connection drop, or 5xx partway through (say, on turn 8 of a long-running
one), the turns already completed aren't discarded -- `result` still
contains everything gathered before the failure, with a trailing
`{"type": "error", "output": "Agent failed mid-run: ..."}` entry and a
top-level `"error"` field on the record (also picked up by `eval.py` and
`tools/trace_viewer.html` the same way an incomplete run already is). Only
a crash *before* the first LLM call (e.g. a bug outside the agent loop
itself) falls back to the old all-or-nothing `"result": []` shape.

**Before submitting:** double-check this record shape against the live
example runs / evaluation code in the BrowseComp-Plus repo
(`search_agent/`, `scripts_evaluation/evaluate_run.py`) — this skeleton
mirrors the fields documented on the repo page, but the repo itself is the
source of truth, and the max-3-runs-per-language-per-team rule still applies.

## 3. Evaluate

```bash
python -m mast_indic.eval \
  --predictions runs/gpt-4o-mini/hi.jsonl \
  --gold data/hi_gold.jsonl
```

`--predictions` accepts one or more run JSONL files, or a directory of them
(each file is scored independently). `--gold` expects one JSON object per
line with `task_id`, `question`, `gold_answer` fields.

There are no relevance judgments (qrels) for this track, so this only scores
answer correctness -- no retrieval recall, no citation precision/recall.

For each query, an LLM judge grades the model's final answer against
`gold_answer` and the script reports:

- **Accuracy** -- % of responses the judge marks `correct: yes`
- **Exact Match / F1** -- SQuAD-style string metrics comparing the model's
  `Exact Answer:` line (or the judge's extracted answer, if parsed) against
  `gold_answer`
- **Calibration Error** -- from the judge's extracted confidence scores
  (needs >=100 scored queries to be meaningful; reported as `N/A` below that)

The judge is any OpenAI-compatible chat endpoint. It defaults to this
project's `OPENAI_BASE_URL` / `OPENAI_API_KEY` / `MAST_CHAT_MODEL` from
`.env`, but you'll usually want a separate/cheaper judge model -- override
with `--judge_base_url` / `--judge_api_key` / `--judge_model` (or the
`MAST_JUDGE_BASE_URL` / `MAST_JUDGE_API_KEY` / `MAST_JUDGE_MODEL` env vars),
e.g. to point at a self-hosted vLLM/Ollama server serving something like
`Qwen/Qwen3-32B`.

Judging is cached per `query_id` in `{run}_eval.jsonl` -- rerunning without
`--force` skips already-judged queries and only judges new/missing ones, so
it's safe to rerun after adding predictions or recovering from a judge
endpoint failure (a `401`/timeout on one query prints an error and records a
parse error for that query instead of aborting the run).

For each predictions file, writes to `--eval_dir` (default `./evals`):

- `{run}_eval.jsonl` -- per-query judge prompt/response/parsed verdict (the resumable cache)
- `{run}_summary.json` -- aggregate Accuracy/Exact Match/F1/Calibration Error + per-query metrics
- `{run}_detailed.csv` -- one row per query: predicted vs. correct answer, judge verdict, EM/F1

If multiple predictions files are evaluated in one invocation, also writes
`evaluation_overview.json` with all of their summaries.

## Prompts are skills (`mast_indic/agents/skills/`)

Every system prompt lives in its own `skills/<name>/SKILL.md`: YAML
frontmatter (`name`, `description`, `used_by`) followed by the prompt,
verbatim. Code loads them with `load_skill(name)`, so a prompt change is a
Markdown edit, with no Python involved:

| Skill | Role |
| --- | --- |
| `dense-search` | dense baseline agent |
| `exact-search`, `exact-planner` | BM25 baseline agent and its keyword planner |
| `interact-planner` | Interact-RAG Global-Planner |
| `interact-reasoner` | Adaptive-Reasoner |
| `interact-executor` | Executor (the only role with tools) |
| `interact-scratchpad` | per-turn scratchpad writer |
| `gambit-decompose`, `gambit-expand`, `gambit-rerank` | Question's Gambit stages |

## How the agent works (`mast_indic/agents/dense.py`)

1. System prompt tells the LLM: query is in an Indic language, corpus and
   answer are English, use the `search` tool iteratively, then answer with
   an `Explanation:` / `Exact Answer:` pair.
2. Each turn, the LLM either calls `search(query: str)` (executed against the
   local index, returns top-`MAST_TOP_K` docs with score + snippet) or
   returns a final answer.
3. Each search round's docids are appended as their own list to
   `retrieved_docids`; tool calls are tallied into `tool_call_counts`.
4. On the final allowed turn, `tool_choice` is forced to `"none"` so the model
   must answer rather than call another tool.

No translation step is hard-coded — capable chat models handle the Indic
query directly and formulate English search queries themselves. If you find a
particular language/model combination struggles with this, consider adding an
explicit translate-then-search step in `agents/dense.py`.

## Alternative agent: exact-search-only baseline (`mast_indic/agents/exact.py`)

Same loop as `agents/dense.py` above -- one system prompt, one `search` tool, one
growing conversation -- but the tool is backed by
`CorpusInteractionEngine.exact_search` (sparse, distinct-term-coverage
keyword matching) instead of `SearchIndex.search`'s dense cosine similarity.
No other tools, no dense retrieval fallback, and (since exact-search never
calls the embedding server) no embedding calls at runtime at all -- `search/dense.py
build` still needs to have been run once, though, since this searches over
the same `index_store/meta.jsonl` chunk text.

The system prompt is adjusted to match: it tells the model this tool only
does literal keyword matching, so it should write short specific
keywords/names/phrases rather than paraphrased natural-language questions.

**Planning step:** before the search loop starts, a separate LLM call
(mirroring `agents/interact/`'s Global-Planner, sharing its
`MAST_PLANNER_MODEL` config) decomposes the question into a list of ATOMIC
sub-queries -- short keyword-style phrases, one per distinguishing fact
(e.g. `"founded 1962"`, `"Acme Manufacturing Corp"`), not the kind of
broader sub-questions a general planner would produce, since exact_search
specifically needs something already shaped like a usable keyword query.
The plan is logged in `result` (tagged `role: "planner"`) and injected into
the conversation as context for the model to use as a starting point -- it's
not a tool the model calls, and the search loop that follows is otherwise
identical to `agents/dense.py`'s: one tool, no forced ordering through the plan.

This exists as a sparse-only counterpart to `agents/dense.py`'s dense-only
baseline, so you can compare dense-only vs. sparse-only vs. the full
multi-tool `agents/interact/` on the same queries:

```bash
./scripts/run_exact.sh --language hi --limit 5   # smoke test
./scripts/run_exact.sh --language hi              # full Hindi run
```

Writes `runs/{MAST_CHAT_MODEL}/exact_{language}.jsonl` -- same record shape
as the other two agents (`retriever` is tagged `exact-search`), so it
evaluates with `eval.py` unchanged.

## Alternative agent: Interact-RAG-style interaction (`mast_indic/agents/interact/`)

[Interact-RAG (arXiv:2510.27566)](https://arxiv.org/abs/2510.27566) argues
that a single black-box `search(query)` tool is too coarse: it forces the
agent to encode every retrieval decision into one query string. Instead it
gives the agent an explicit **Corpus Interaction Engine** of composable
actions, and a **Global-Planner / Adaptive-Reasoner / Executor** workflow
for deciding when to use which.

Interaction actions live in `search/engine.py`, on top of the same
`SearchIndex`:

- `semantic_search(query, top_k=None)` — dense embedding retrieval (what
  `agents/dense.py`'s `search` tool does)
- `exact_search(keywords, top_k=None)` — sparse retrieval, real Okapi BM25
  over an inverted index (term-frequency saturation + document-length
  normalization + IDF — see the module docstring for why that matters over
  a naive keyword-count). Building it is an O(corpus size) tokenization
  pass, so it's cached to `index_dir/inverted_index.pkl` and reloaded on the
  next process start rather than redone from scratch on every run; the
  cache self-invalidates (falls back to rebuilding) if `meta.jsonl`'s mtime
  or chunk count no longer match what was cached, e.g. after a corpus
  rebuild
- `boolean_search(and_terms, or_terms, not_terms, top_k=None)` — exact
  AND/OR/NOT set retrieval over the same inverted index, with **no
  ranking**: every match is equally valid. For when you need strict logical
  control rather than a best-guess ranking
- `weighted_fusion(query, w_semantic, w_exact, top_k=None)` — blends dense
  with BM25 for one query
- `graph_search(entity, hops, top_k=None)` — multi-hop traversal of a
  pre-built entity relationship graph (see below), from a named entity
  outward; the go-to action once you have a specific entity name, since
  (unlike every other action here) it can resolve a chain of relations in
  one call. Returns nothing until you build a graph
- `include_docs(doc_ids)` / `exclude_docs(doc_ids)` — pin or filter specific
  documents across the rest of that query's retrievals

Every retrieval action above's Python `top_k` parameter is optional and
clamped to 1-50, falling back to a fixed default (`InteractionState.scale`
in `search/engine.py`, 5 chunks) when omitted -- there's no separate
action to change that default from within a run. The Executor's tool
schemas are stricter than that, though: `semantic_search` and
`boolean_search` mark `top_k` as a *required* argument (the model must
always decide and state a count for those two), while `exact_search`,
`weighted_fusion`, and `graph_search` still leave it optional there.

Unlike `agents/dense.py` (one system prompt, one model, one growing conversation),
`agents/interact/` reproduces the paper's three-module workflow as three
*separate* LLM calls with distinct prompts and no shared conversation
thread — each call gets only the context it needs, assembled from a
Python-side plan + evidence log rather than raw chat history:

- **Global-Planner** — one call per query. Plain text, no tools; the prompt
  follows Interact-RAG's actual published planner prompt: a single
  comprehensive query for direct questions, decomposition into simple
  sub-tasks (further subdivided if not simple enough) for complex ones,
  flagging sub-tasks that don't depend on each other and can run in
  parallel, and no answering or inventing facts itself. Output is free-text
  reasoning followed by a `Primary Plan:` numbered list, passed to the
  Reasoner as-is (not parsed).
- **Adaptive-Reasoner** — one call per turn, also free text: Interact-RAG's
  actual published reasoner prompt. Summarizes findings so far, then chooses
  one of three paths -- A) Proceed (propose the next search, up to two in
  parallel), B) Conclude (announce completion, summarize key findings), C)
  Reflect & Refine (diagnose why the last search failed, propose a different
  one; after 3 failed attempts on one sub-task, move on). This is advisory
  analysis only, not a control-flow gate -- **the Reasoner never ends the
  episode itself**, matching the paper. Which path it narrated is recovered
  by regex purely for trace/debug purposes (`_parse_reasoner_response`).
- **Executor** — one call *every* turn, also Interact-RAG's actual published
  prompt. Given the original question plus the Reasoner's analysis, it alone
  decides each turn whether to call up to 2 of the action calls above, or
  formulate the final answer instead -- matching the paper's actual control
  flow, where the Executor (not the Reasoner) is the one that concludes.
  The one deliberate deviation from the paper: its Executor's final answer
  is just "concise and direct words," but ours must end with fixed
  `Explanation:`/`Exact Answer:` lines, since `eval.py` depends on that
  format to score answers (`_ensure_final_answer_format` wraps whatever the
  model actually said if it didn't comply). Termination is still guaranteed:
  on the last allowed turn the Executor's `tool_choice` is forced to
  `"none"` (same trick `agents/dense.py` uses), and if a non-compliant server
  somehow searches anyway on that turn, a fallback answer still gets
  appended rather than ending with no answer at all.

Both the Reasoner and Executor prompts explicitly teach dense-vs-sparse
retrieval tradeoffs, since naively dumping a whole multi-clause question
into one query tends to fail either way: dense retrieval averages a long
sentence into a vague embedding that matches broadly-related-but-wrong
documents, while sparse retrieval is literal keyword matching, so a common
word repeated many times in one irrelevant document (e.g. a dictionary
entry) can outrank a genuinely relevant chunk that only mentions it once.
The prompts push toward decomposing a multi-constraint question into one
distinguishing sub-fact per turn, short single-concept queries for
`semantic_search`, short exact phrases/names/numbers for `exact_search`
rather than descriptive paraphrases, and reaching for `graph_search` (not
another `exact_search`) once a specific named entity is already known.

**Overcompound query guard:** telling the model not to concatenate
constraints doesn't always work -- a weaker model can ignore that guidance
and burn an entire run re-issuing cosmetic rewordings of the same multi-
clause question (observed on a real trace: 50+ `semantic_search` calls, all
restating one 5-constraint question, none of them converging, since dense
retrieval collapses that whole sentence into one vector that's diluted
toward *any* one clause rather than sharp on the document satisfying all of
them). `search/tools.py`'s `dispatch` rejects `semantic_search`/
`weighted_fusion` queries that look overcompound (`_overcompound_query_error`
-- longer than 14 words or more than 3 comma/and/or-separated clauses)
before they ever reach the engine, returning an error explaining why and
pushing the Executor to split the question into single-fact searches
instead. (The `semantic_search` check was disabled for most of this
session's v2-v12 tuning -- re-enabled to test against the now-settled
`MAST_MAX_TURNS`/guard/seed config, see below.) This is a blunt heuristic,
not a real parser: it reliably catches comma-separated lists of constraints
but can miss an equally overcompound query that omits punctuation (e.g. a
run of nouns with no "and"/comma between them). `exact_search`/
`boolean_search` aren't gated the same way -- BM25 doesn't dilute the same
way dense retrieval does, so more terms mostly just narrows the match
rather than blurring it.

**Repeat-question guard:** a related but distinct failure mode from the one
above: instead of one overcompound query, the model re-issues essentially
the *same* sub-question turn after turn -- paraphrased, or bounced between
`semantic_search`/`exact_search`/`boolean_search`/`weighted_fusion`/
`graph_search` -- without converging (observed on real traces: a single
query burning 80+ retrieval calls, nearly all restatements of one unresolved
sub-task). The Reasoner prompt already says "if a sub-task remains
unresolved after 3 attempts, consider moving on," but that's advisory text a
model is free to ignore. `RepeatQuestionGuard` in `agents/interact/guards.py`
enforces it: each retrieval call's query text (the relevant argument per
tool -- `query`, `keywords`, `entity`, or `and_terms`+`or_terms`) is matched
by word-overlap (Jaccard, stopwords stripped) against every prior call in
the episode, joining whichever prior call's cluster it's nearest to --
paraphrases that drift turn-by-turn still chain into one cluster even when
two non-adjacent calls in it don't directly overlap much. Once a cluster has been attempted more than `_REPEAT_MAX_ATTEMPTS` times,
further calls into it are blocked before reaching the engine, returning a
message telling the Executor to try a genuinely different angle
(`graph_search` on a known entity, `boolean_search` narrowing, a different
language) or set the sub-task aside for now -- deliberately *not* offering
"conclude" as an out, see below.

Both constants have needed real tuning against live evals, not just trace
replay -- three rounds so far, each changing exactly one thing:

| version | max_turns | threshold | max attempts | "conclude" offered | seed | blocks fired | Accuracy | EM | F1 | max calls/query |
|---|---|---|---|---|---|---|---|---|---|---|
| v2 (no guard) | 50 | -- | -- | -- | no | 0 | 62.00% | 54.00% | 61.40% | 98 |
| v3 | 50 | 0.35 | 3 | yes | no | 244 | 44.00% | 38.00% | 43.33% | -- |
| v4 | 50 | 0.65 | 3 | no | no | 117 | 50.00% | 34.00% | 46.57% | -- |
| v5 | 50 | 0.8 | 5 | no | no | 8 | 56.00% | 46.00% | 53.98% | -- |
| v6 (both "conclude" bugs fixed) | 50 | 0.8 | 5 | no | no | 41 | 60.00% | 52.00% | 58.85% | 97 |
| v7 | 25 | 0.8 | 5 | no | no | 6 | 50.00% | 40.00% | 47.91% | -- |
| v8 | 35 | 0.8 | 5 | no | 1234 | 15 | 58.00% | 48.00% | 57.27% | 67 |
| v9 (v8 rerun, identical config+seed) | 35 | 0.8 | 5 | no | 1234 | 17 | 62.00% | 50.00% | 58.24% | 68 |

v3's 0.35 threshold was clearly too aggressive: replayed against
`runs/interact_hi_v2.jsonl` it blocked 69% of all retrieval calls
(738/1067), and a live eval on it flipped 6 queries from correct to "Not
found" with 0 improvements. Root cause, visible in `hi-10`'s trace: several
of this benchmark's hard multi-hop questions were only ever solved by
sweeping many differently-worded/differently-languaged attempts at the same
sub-question until one happened to surface a bridging entity name to pivot
onto -- exactly the sweep a low threshold clusters together and shuts down
early, and the original block message's "...or conclude with your best
answer" phrasing actively invited giving up rather than continuing to sweep
(traces showed "Not found" answers 10-16 turns into a 50-turn budget, not
because turns ran out).

v4 (0.65, "conclude" removed from the message) recovered part of the gap
but not all of it, and EM (unlike Accuracy/F1) didn't recover at all --
still ~12pts of Accuracy short of baseline with 117 blocks still firing.
Checking whether that gap is still the guard's doing: `hi-10` failed again
in v4, but its trace looked different from v3's -- 22 tool calls across four
languages plus boolean narrowing, only 2 blocked, no early-surrender
framing in its reasoning -- more consistent with this run's retrieval
genuinely not surfacing the right snippet (`temperature=1.0`, no fixed seed,
so some run-to-run variance is expected regardless of the guard) than with
the guard suppressing exploration outright.

0.8/5 (v5) kept climbing -- Accuracy 50%->56%, F1 46.57%->53.98%, closing
most but not all of the gap to 62%/61.40% -- confirming the guard's blocking
threshold is still a real lever, not just noise. But v5 only fired 8 blocks
total, and still fell short of baseline; digging into why with blocking
almost entirely inactive turned up a second copy of the same "conclude"
bug, missed when the block message was fixed for v4: `_run_reasoner`'s
`tried_summary` prompt text (below) independently told the Reasoner "if a
sub-task's queries are already at 3+ attempts, propose ... concluding
instead" -- fires every turn purely from the list piling up, regardless of
whether the guard's own threshold ever triggers a block. Fixed to only
suggest a different retrieval mode or sub-task, explicitly *not* concluding
just because one sub-task's tried-list is long.

v6 (both "conclude" mentions removed) landed within ~2pts of the unguarded
v2 baseline on every metric -- close enough to be within noise for a
50-question eval. But checking the *worst-case* queries told a different
story: v6's top calls-per-query (97, 96, 96, 95, 88) were essentially
unchanged from v2's (98, 97, 95, 94, 94). At settings loose enough to
preserve accuracy, the guard had stopped meaningfully constraining the
original runaway-loop problem at all -- it was just a light touch (41
blocks) on top of behavior that looked like v2 again.

That prompted checking whether the grinding on those worst-case queries was
even buying anything: bucketing `runs/interact_hi_v2.jsonl` by calls-per-query,
accuracy craters well before the 80-98-call extreme --

| calls-per-query | below cutoff: accuracy | at/above cutoff: accuracy |
|---|---|---|
| < 20 / >= 20 | 83% (n=23) | 33% (n=27) |
| < 40 / >= 40 | 72% (n=32) | 28% (n=18) |
| < 60 / >= 60 | 73% (n=37) | 8% (n=13) |
| < 70 / >= 70 | 70% (n=40) | 0% (n=10) |

Queries still searching past ~60 calls succeed 8% of the time; past 70,
0/10. The similarity-threshold guard was the wrong lever for this all
along -- it targets *how* the model rephrases queries, when the actual
signal is *how long* it's been searching without resolving anything, and a
model that's going to fail tends to fail slowly (burning the full turn
budget on the way down) rather than getting cut off early. Tuning that
similarity knob took 4 rounds and swung Accuracy by up to 18 points because
it's an indirect, fragile proxy for the thing that actually matters.

Acted on directly instead: `MAST_MAX_TURNS` lowered from 50 to 25 in `.env`
(see the comment there for the same numbers). This caps compute at the
point the data shows further searching essentially stops paying off,
without touching accuracy on the queries that were going to succeed anyway.
The repeat-guard is left at its current 0.8/5 setting rather than tuned
further -- once the turn cap handles the actual runaway-cost problem, the
guard's marginal value is small next to how large its accuracy swings have
been historically.

25 turned out too aggressive, though -- v7's regressions weren't all
"doomed anyway" queries. Checking what the model was doing near the cutoff
(not just how many turns it took) showed `hi-58` mid-converging on the
right answer (had already identified the specific paper and authors, was
searching for the exact acknowledgment detail) when it got cut off, and
`hi-560` had needed 27 turns in v6's run to succeed -- both genuine costs
of capping too low, not just formalizing failure. Raised to `MAST_MAX_TURNS
= 35` as a middle ground (v8): `hi-58` promptly resolved correctly in 6
turns, and worst-case calls/query dropped from v2/v6's ~97-98 to 67 --
real compute savings on the pathological tail while giving back the room
the 25-turn cap had taken from genuinely-converging queries.

Also added in v8: `seed=1234` on all four role calls (`_run_planner`
through `_run_scratchpad`), to separate real config effects from sampling
noise going forward. It matters more than expected -- **rerunning v8's
exact config and seed unchanged (v9) still moved Accuracy 58.00%->62.00%,
EM 48.00%->50.00%, F1 57.27%->58.24%**. The self-hosted vLLM-style endpoint
here doesn't guarantee full determinism even with a seed set (concurrent
request scheduling, GPU floating-point non-determinism, and multi-role
call chains compounding small divergences are all plausible causes). Net
effect: **~4 points of Accuracy is this eval's noise floor**, even seeded --
every version-to-version comparison in this section should be read with
that margin in mind, and a single 50-question run isn't enough to
distinguish a real effect from noise smaller than that. `MAST_MAX_TURNS=35`
+ guard at 0.8/5 is the settled configuration: both v8 and v9 land at or
above the v2 baseline's Accuracy while cutting worst-case calls/query by
roughly a third (98 -> 67-68).

The guard above only catches a repeat *after* the Executor has already
regenerated it. `_RepeatQuestionGuard.tried_summary()` addresses the cause,
not just the symptom: it renders one line per distinct sub-question cluster
seen so far -- its first query string plus an attempt count, e.g. `-
semantic_search("historian wrote biography at request of niece") -- tried
3x` -- and both `_run_reasoner` and `_run_executor` are given this digest in
their prompts every turn, alongside an explicit instruction not to reword
something already on the list. This is prevention layered on top of the
guard's blocking: the scratchpad note the Reasoner otherwise relies on
synthesizes *outcomes* ("what was found"), not the literal query strings
used to get there, so without this the model can lose track of exactly what
phrasing it already tried and regenerate a near-duplicate in good faith,
not just by ignoring guidance.

**Tried and reverted: per-cluster tool-diversity tracking.** v10 extended
`tried_summary()` to also track, per cluster, which retrieval mode(s) it's
been attempted through and render which ones haven't -- e.g. `-
semantic_search("historian wrote biography at request of niece") -- tried
3x via exact_search/semantic_search (not yet tried: boolean_search,
graph_search, weighted_fusion)`, on the theory that this would nudge
diversification purely as context (never enforced, unlike `check()`'s hard
block) and so couldn't repeat the guard's history of overcorrecting.

It made things worse anyway: Accuracy dropped 62%->50% (v9->v10), well past
the ~4pt noise floor. Checking why on `hi-1184`/`hi-1182` (2 of the 3
regressions inspected) found the actual mechanism: in v9, the model would
spot a strong candidate and immediately pivot to `graph_search` on that
specific entity to verify it -- both solved in 5-8 turns this way. With the
"not yet tried: ..." framing added, it instead kept broadly reformulating
the whole compound question through untried tools and never called
`graph_search` on the candidate at all, grinding 23-29 turns to a wrong
"not found." The framing competed with the more important behavior --
once you have a specific lead, stop diversifying broadly and verify it --
by making "you haven't tried X yet" look actionable regardless of whether
there's actually a lead worth verifying yet. Being informational rather
than enforced didn't save it: the *prompt itself* was enough to redirect
attention away from the winning move. Reverted back to the plain
attempt-count-only version above.

**Non-English argument guard, and blind-phrasing guessing:** diagnosed
against `version_1.6/interact_bn_v61.recovered.jsonl` (50 Bengali queries).
Two distinct findings: (1) `boolean_search`/`ripgrep_search` calls written
in Bengali script (the question's own language) against the English-only
corpus were 13/13 (100%) empty, while Bengali-script `semantic_search`
calls in the same run (6 of them) returned real hits just fine --
embeddings tolerate a language mismatch, literal token/regex/entity-string
matching cannot. (2) Even in English, `boolean_search`/`ripgrep_search`
were still ~51% empty (87/167 combined), almost all of them guessing
unconfirmed exact phrasing (`and_terms=["formally established", "West
Africa", "1950s"]`, `pattern="dedicate.{0,100}wife.{0,100}four
children"`) rather than narrowing on wording already seen in a prior hit --
while `semantic_search`/`exact_search`/`linear_rag_search` on the same
questions were 0/583 empty. Together these two tools were 30% of all
tool calls but 99.3% of all empty results (143/144).

Fixed two ways: `non_english_arg_error` in `search/guards.py` rejects
non-ASCII text in the literal-match arguments specifically (`exact_search`'s
`keywords`, `boolean_search`'s `and_terms`/`or_terms`/`not_terms`,
`ripgrep_search`'s `pattern`/`prefilter_terms`, `graph_search`'s `entity`,
`linear_rag_search`'s `entities`) before it reaches the engine, returning an
error instead of a guaranteed-empty call -- deliberately scoped to only
those fields, not `semantic_search`/`weighted_fusion`/`linear_rag_search`'s
own `query`, which stays embedding-based and empirically handles the
language mismatch fine. And both `REASONER_SYSTEM_PROMPT` and
`EXECUTOR_SYSTEM_PROMPT` now explicitly warn against guessing unconfirmed
phrasing with `boolean_search`/`ripgrep_search`, citing these numbers, and
say to reach for them only once the exact words are already in hand (from a
prior snippet, or stated verbatim in the question).

**Checkpointed at every step, not just every turn:** confirmed against the
same run -- `bn-1174` has no final answer because generation was
interrupted mid-turn (its `result` ends right on a `tool_call` step with
nothing after it, no `error` field, identical before and after hash-docid
recovery so it's not a recovery-script artifact). That's exactly the gap
between a per-turn-only checkpoint and a kill mid-turn: `checkpoint()` (see
below) now also fires after the reasoner's analysis and after each
individual tool call within a turn, not only at turn boundaries, so a kill
between two tool calls in the same turn -- or during the scratchpad call
that follows them -- still leaves everything completed up to that exact
point on disk.

**Scratchpad instead of raw evidence:** rather than restating every turn's
raw search results to the Reasoner on the next turn, a dedicated
scratchpad-writer call (its own model/prompt, not reused from the Executor's
own call) condenses each turn's tool call(s) and their output into a short
`Goal:`/`Observations:`/`Achieved:`/`Next Steps:` note. That note -- not the
raw output -- is what the Reasoner reads on subsequent turns. Restating raw
history unbounded would grow with turn count and can overflow the model's
context window on a long-running query -- or even from a single retrieval
call with a large `top_k` (up to 50 chunks x ~400-word snippets is ~26k
tokens by itself); condensed notes stay small regardless of turn count, so there's no
character budget or truncation/dropping to reason about. This only changes
what's sent to the LLM -- the full raw tool output still ends up in the
run's own `result`/`transcript` trace, alongside the note itself (tagged
`role: "executor"`, `model: MAST_SCRATCHPAD_MODEL`).

Each role defaults to `MAST_CHAT_MODEL`, but can be pointed at its own model
via `MAST_PLANNER_MODEL` / `MAST_REASONER_MODEL` / `MAST_EXECUTOR_MODEL` /
`MAST_SCRATCHPAD_MODEL` / `MAST_GAMBIT_MODEL` in `.env` (e.g. a cheap model
for planning, a stronger one for reasoning) — see `config.py`.

**Question's Gambit, opt-in (`MAST_GAMBIT_ENABLED=true`):** a first-move
retrieval stage adapted from [arXiv:2609.14412](https://arxiv.org/pdf/2609.14412),
which reports +5.5 to +10.9pts answer accuracy on BrowseComp-Plus (the
benchmark this pipeline's own dataset descends from) by giving the agent a
curated opening context instead of letting it search cold from the question
alone. Runs once, right after the planner and before turn 1 (`_run_gambit`
in `agents/interact/`):
1. **Decompose** -- one LLM call splits the question into ~5-8 atomic,
   independently-verifiable English clues (a date, a name, an affiliation,
   ...) -- the same "questions bundle several constraints together"
   observation behind the overcompound-query guard above, but used here to
   *search each constraint on its own* rather than to reject a query.
2. **Per-clue retrieve + expand** (parallel across clues): each clue is
   retrieved as-is first (`weighted_fusion`, dense+BM25 blended) to see how
   the corpus actually phrases it, an LLM expands the clue in that
   corpus-grounded terminology (MUGI-style query expansion, not the model's
   own guessed wording), then the clue+expansion is retrieved again for the
   real candidate list. No raw-question anchor is appended to that second
   query the way the paper's own `ci ⊕ ĉi ⊕ q` does -- our `q` is the
   original, possibly non-English question text, and appending it would
   dilute an all-English retrieval query against the English-only corpus.
3. **Merge + rerank** -- every clue's candidates are deduplicated into one
   pool and reranked against the *full* question by a single LLM call
   (listwise), standing in for the paper's dedicated cross-encoder (Cohere
   Rerank4 Pro), which this pipeline has no equivalent of. The top
   `MAST_GAMBIT_OPENING_K` (default 5) become the opening context.

The opening context is seeded into `scratchpad_log` as a synthetic "Turn 0"
entry (`role: "gambit"` in the `result` trace) -- the Reasoner's very first
real turn already sees it in its Scratchpad Log, via the exact same
delivery mechanism the scratchpad otherwise builds up turn by turn, just
pre-populated before the loop starts. Its docids are folded into
`retrieved_docids` too, so recall metrics reflect it. Retrieval calls go
straight through `CorpusInteractionEngine.weighted_fusion`, not through
`_dispatch`'s Executor-facing tool layer -- that layer's guards (the
overcompound-query check in particular) exist to police the Executor's
*own* query formulation and would reject this module's deliberately
multi-part clue+expansion queries.

Off by default -- adds roughly `1 + 2×clues + 1` extra LLM calls per query
(a handful of retrieval calls run in parallel per clue via
`ThreadPoolExecutor`, safe here since -- unlike `answer_self_consistent`'s
k parallel *episodes*, which each need their own engine because they
mutate its `InteractionState` -- every Gambit call is a read-only
retrieval against the one shared engine). `MAST_GAMBIT_MAX_CLUES` (default
8), `MAST_GAMBIT_FEEDBACK_K` (default 3), and `MAST_GAMBIT_PER_CLUE_TOP_K`
(default 10) all scale down from the paper's own numbers (9.6 clues, top-1000
per-clue retrieval against a 100k-doc BM25 index) to bound cost against
this pipeline's per-token LLM billing instead of a fixed local reranker.
Not yet tuned against a live eval the way the guard thresholds above were
-- do that before trusting the defaults on a full run.

**v61 baseline tool usage across languages (Gambit off, for comparison):**
average calls per tool, from `version_1.6/interact_{lang}_v61.jsonl`, n=50
queries per language (450 total), before Gambit existed:

| tool | bn | gu | hi | kn | ml | or | pa | ta | te | mean |
|---|---|---|---|---|---|---|---|---|---|---|
| `semantic_search` | 6.26 | 5.28 | 6.00 | 4.86 | 7.02 | 7.84 | 5.66 | 7.82 | 6.18 | **6.32** |
| `ripgrep_search` | 3.72 | 3.08 | 3.76 | 2.82 | 4.28 | 4.96 | 3.64 | 4.46 | 4.24 | **3.88** |
| `linear_rag_search` | 3.52 | 2.48 | 2.28 | 2.10 | 3.02 | 2.28 | 2.76 | 2.60 | 2.60 | **2.63** |
| `exact_search` | 1.88 | 2.28 | 1.94 | 1.64 | 2.14 | 1.58 | 1.92 | 2.22 | 2.34 | **1.99** |
| `boolean_search` | 1.70 | 2.08 | 1.76 | 1.82 | 2.14 | 1.72 | 1.60 | 2.12 | 2.34 | **1.92** |
| `graph_search` | 0.86 | 0.92 | 0.94 | 0.78 | 1.20 | 0.80 | 0.70 | 1.02 | 1.00 | **0.91** |
| `include_docs` | 0.00 | 0.00 | 0.02 | 0.00 | 0.02 | 0.00 | 0.02 | 0.10 | 0.00 | **0.02** |
| `weighted_fusion` | 0.00 | 0.00 | 0.00 | 0.00 | 0.02 | 0.00 | 0.00 | 0.00 | 0.00 | **0.00** |

`semantic_search` dominates in every language; `weighted_fusion`/
`include_docs` are effectively unused across the whole 450-query set;
`or`/`ta` run noticeably more total calls than `kn`/`gu`. Useful as a
reference point for a future "does Gambit change in-loop tool usage"
comparison (see Table 4/5's search-call-count analysis in the Gambit
paper for the shape of that question) -- not yet done here.

**Checkpointing mechanics:** `interact_runner.py` passes `answer()` a
`checkpoint_path` (`runs/{model}/checkpoints/{language}/{query_id}.json`),
which gets overwritten with the trajectory so far -- scratchpad notes
included, since they're already part of `result` -- at each of the points
listed in "Checkpointed at every step" above (write-then-rename, so a kill
mid-write can't corrupt it). This is on top of the mid-run failure handling
described earlier: that covers exceptions `answer()` catches itself
(timeouts, connection drops, 5xx), while the checkpoint file covers a hard
crash or kill that skips that `except` entirely. The checkpoint is deleted
once the query's real record lands in the run's JSONL; left behind
otherwise for postmortem.

**Tracing what each role did:** every step lands in the run JSONL's `result`
field (always written, no flag needed) tagged with `role`
(`planner`/`reasoner`/`executor`) and `model`; reasoner steps additionally
carry the parsed `decision` object (`decision` and the full free-text
`analysis`), so the analysis that drove the Executor is never lost even
though it was never a structured field to begin with. For the exact
system/user messages sent to and parsed back from each role's API call
(full request/response reproduction, not just the distilled trace), add
`--save-transcripts` to get a `transcript` field alongside `result`. Add
`--debug` to stream the same decisions live to stderr as they happen.

**Visualizing a run:** open `tools/trace_viewer.html` directly in a browser
(no server, no build step) and drop a run JSONL onto it to interactively
walk through each query's Planner → Reasoner → Executor turns -- decisions,
search results with scores/snippets, and the final answer, all rendered
turn by turn. Nothing leaves the browser; it reads the file locally via the
File API. Passing `--save-transcripts` when generating the run lets it also
show the original question text inline.

**Visualizing an *eval* trace:** `tools/eval_trace_viewer.html` is a separate,
equally standalone viewer for the eval harness's own per-task record shape
(`{task_id, question, generated_answer, eval_trajectory: [...], ...}`) rather
than `agents/interact/`'s own run-log format above -- drop or paste one
task's JSON onto it to walk through the same Planner → Reasoner → Executor
turns, including tool-call arguments, the raw `<passage_N>` hits a tool
result returned, per-turn scratchpad notes, and the final `generated_answer`.

**What this is not:** the paper trains its agent (SFT on synthetic
trajectories, then GRPO) to use these three roles well. There's no training
pipeline here — `agents/interact/` is a zero-shot, prompted reproduction of
just the *interaction interface and module split*, relying on the chat
model's own instruction-following rather than a fine-tuned policy. Whether
it beats the plain single-`search` agent (or a single-prompt version of this
same workflow) depends entirely on how well your chosen model(s) follow
these narrower, more structured prompts zero-shot — and it costs roughly
2-3x the LLM calls per turn to find out.

```bash
./scripts/run_interact.sh --language hi --limit 5   # smoke test
./scripts/run_interact.sh --language hi              # full Hindi run
```

Writes `runs/{MAST_CHAT_MODEL}/interact_{language}.jsonl` — same record
shape as `runner.py` (`retriever` is tagged `interact-rag/{embed_model}` to
tell the two apart), so it evaluates with `eval.py` unchanged:

```bash
python -m mast_indic.eval \
  --predictions runs/gpt-4o-mini/interact_hi.jsonl \
  --gold data/hi_gold.jsonl
```

**Chunk size (2026-08-21):** `.env` had `MAST_CHUNK_WORDS`/`MAST_CHUNK_OVERLAP_WORDS`
set, implying word-based ~2000-word chunks -- but `config.py` never reads those, only
`MAST_CHUNK_CHARS`/`MAST_CHUNK_OVERLAP_CHARS` (chunking is character-based, see
`corpus.py`'s `chunk_text`); actual chunk size had silently been `MAST_CHUNK_CHARS=4000`
(~700-750 words) the whole time. Fixing this required checking two more things first,
both real findings independent of the dead-config issue:

1. Retrieval always collapses to **one best-scoring chunk per document**
   (`CorpusInteractionEngine._rank`/`_rank_exact` in `search/engine.py`) -- never
   multiple chunks from the same doc.
2. The snippet the Reasoner/Executor actually see for that one chunk was hardcoded to
   `words[:400]` in both methods, completely ignoring `MAST_SNIPPET_MAX_TOKENS`/
   `config.snippet_max_tokens` (it happened to match because `.env` also set that to
   400) -- now fixed to read `config.snippet_max_tokens` for real.

Put together: whatever chunk wins as a doc's best match, only its first N words are ever
shown, regardless of chunk size. At the old 4000-char/~700-word chunks, ~40-45% of a
matched chunk's tail was already invisible. Restoring the originally-intended ~2000-word
chunks would have made this far worse (~80% invisible) -- if the answer-bearing sentence
sits past the snippet cutoff, the model never sees it even though retrieval correctly
found the right chunk. There's also the document-side version of the same principle
behind the overcompound-query guard above: a very large chunk crams many facts into one
embedding vector, diluting it, just like an overcompound query does.

Landed on **`MAST_CHUNK_CHARS=2800`, `MAST_CHUNK_OVERLAP_CHARS=120`** -- small enough
that a chunk's full text fits inside the (now-honored) 400-word snippet window, so
nothing a correctly-matched chunk contains is silently dropped, while still large enough
to hold a complete thought. This needs a fresh `./scripts/build_index.sh --fresh` to take
effect -- unlike every other change in this section, chunking happens once at index-build
time, not per query, so nothing changes until the index is rebuilt.

**Embedding model: switched to `Qwen/Qwen3-Embedding-4B`** (from `-0.6B`), the other
lever from the "ideating on search improvements" list that got tested. Same agent config,
same reindexed (2800/120) corpus, just a different `MAST_EMBED_MODEL` + its own
`--fresh` reindex (embeddings from different models aren't interchangeable). Compared
5 runs of each on Accuracy/EM/F1:

| | run 1 | run 2 | run 3 | run 4 | run 5 | mean |
|---|---|---|---|---|---|---|
| 0.6B | 52/42/51.09 | 56/44/54.68 | 66/54/63.56 | -- | -- | 58.0/46.67/56.44 (n=3) |
| 4B | 58/52/57.12 | 60/50/58.18 | 60/52/59.96 | 66/54/61.37 | 64/50/60.63 | 61.6/51.6/59.45 (n=5) |

Every 4B run landed at or above the 0.6B mean -- not just a higher average but a visibly
tighter spread (sample std ~3.3 vs ~7.2), i.e. fewer bad runs rather than occasional great
ones pulling the mean up. It also needs ~11% fewer total retrieval calls/query on average
to get there (`semantic_search` and `boolean_search` both drop noticeably; `exact_search`/
`graph_search`/`weighted_fusion` stay flat) -- consistent with a stronger embedding model
needing less paraphrase-sweeping to land on a useful chunk. One data wrinkle: the very
first 4B run hit 6/50 `APITimeoutError`s (the *chat* LLM's 1800s timeout, not the embed
call's separate 120s one) -- confirmed transient via 4 subsequent 4B runs with zero
timeouts, not something the embedding swap itself caused. Adopted as the new default;
the 0.6B side has fewer runs (3 vs 5) so treat the comparison as strong-but-not-fully-
matched evidence, not a closed case.

**Neighbor-chunk expansion.** `_rank`/`_rank_exact` (used by `semantic_search`/
`weighted_fusion` and `exact_search`/`boolean_search` respectively) always collapse to
one best-scoring chunk per document -- but a full-corpus token-length scan
(`scripts/corpus_seq_len_histogram.py --corpus-dir data/corpus`) showed the median
document is ~2,351 tokens against a chunk size of ~2800 chars (~700 tokens), i.e. most
documents span multiple chunks (p90 doc length is 14,788 tokens -- several chunks), so an
answer sitting right at a chunk boundary can be split across two chunks with neither one
scoring as the single best match. `CorpusInteractionEngine._snippet_with_neighbors`
addresses the common case of this cheaply: every hit's snippet is now the matched
chunk's text plus a small window (`MAST_NEIGHBOR_CONTEXT_WORDS`, default 100 words each
side) of the immediately preceding/following chunk *of the same document*, looked up by
`(docid, chunk_id)` (built once at `CorpusInteractionEngine.__init__` into
`self._chunk_lookup`, not assumed to be at an adjacent row in `meta.jsonl`). Falls back
to whichever neighbor(s) exist at a document's start/end.

This is deliberately a small, fixed-size addition applied to *every* hit in a call, not
a full-document fetch -- the corpus's long right tail (one document is 3,038,416 tokens)
means "just fetch the whole document" isn't safe to do broadly, and even this modest
window needs watching: at `top_k=20` and the default 100-word window each side, a single
call's total snippet volume rises about 25-50% over the pre-expansion baseline. Only
catches the boundary-adjacent case -- an answer sitting several chunks away from the
best-scoring one (e.g. chunk 9 of 12) isn't covered by this; that would need a full-
document-or-summarize approach for the single top-ranked hit instead, discussed but not
yet implemented as of this writing.

Evaluated at matched sample sizes (n=5 runs each, same 4B-embedding config): pre-expansion
58/60/60/66/64 (mean 61.6%/51.6%/59.45% Accuracy/EM/F1, std ~2.9-3.3) vs post-expansion
66/60/58/70/62 (mean 63.2%/52.0%/60.13%, std ~4.3-4.8). The mean nudged up slightly on all
three metrics, but the spread widened too, and the post-expansion values span the entire
pre-expansion range plus one higher outlier rather than showing a systematic upward shift
-- unlike the 4B-embedding-model comparison above, where every run landed at-or-above the
0.6B mean with a *tighter* spread. **Verdict: kept for correctness (it fixes a real,
demonstrated gap), accuracy effect unproven** -- a ~1.6-2pt mean difference smaller than
either sample's own std doesn't clear the bar the other changes in this section needed.

**Pipeline state as of this section: tagged v1.1** (settled agent-orchestration config +
2800/120 chunking + Qwen3-Embedding-4B + neighbor-chunk expansion). v1.0 would be the
pre-repeat-guard baseline this whole section started from (v2 baseline, 62.00%/54.00%/
61.40%, `MAST_MAX_TURNS=50`, no guard, `Qwen3-Embedding-0.6B`).

### Entity relationship graph (`graph_search`)

`graph_search` needs a graph first and returns nothing until one exists.
`./scripts/ingest.sh kg` builds it at `index_store/entity_graph.jsonl` in one
of two ways:
- LLM extraction over every chunk (`MAST_GRAPH_MODEL`).
- `--kg-import PATH`, which adopts your own extraction after checking that its
  `doc_id`s match this store's chunks.

The file has one JSON object per chunk:

```json
{
  "doc_id": "41758__chunk_0001",
  "entities": [{"id": "vikings", "name": "Vikings", "type": "Team"}, ...],
  "concepts": [{"id": "concept_historical_drama", "name": "Historical Drama",
                 "description": "Series set in specific historical periods...", "level": 1}, ...],
  "triplets": [{"head": "Vikings", "relation": "aired_on", "tail": "History",
                 "tail_is_concept": false}, ...]
}
```

- `doc_id` is `"{docid}__chunk_NNNN"` (1-indexed) -- `search/entity_graph.py` splits
  it back into `(docid, chunk_id)` to source a `graph_search` hit's URL and
  provenance. Exact chunk-index alignment with this project's own
  `index_store/meta.jsonl` isn't required for correctness: if the specific
  chunk isn't found, it falls back to any chunk of the same `docid`.
- `entities`/`concepts` are enrichment (types, descriptions), not a strict
  node universe -- a `head`/`tail` naming something outside either list is
  still a perfectly valid graph node, just without a known type/description.
- `tail_is_concept` marks whether a triplet's tail refers to something in
  `concepts` rather than a literal named entity; `graph_search` surfaces
  this as a `[concept]` tag on the relation so the Executor doesn't mistake
  a concept for another entity worth chasing further.

`search/entity_graph.py` loads that file into an in-memory adjacency list, indexed
in both directions (head→tail and tail→head) so a lookup finds a node
regardless of which side of the triplet named it. The agent's
`graph_search(entity, hops)` action (1-3 hops) BFS-traverses it and turns
each nearby relation back into a source-chunk hit, deduped per document,
with the relation itself as the snippet (e.g. `"Vikings aired_on History;
Vikings distributed_on Prime Video"`) rather than raw chunk text -- so the
Executor sees *why* a document matched. Multi-hop genuinely resolves in one
call this way (entity → relation → entity → relation → entity), which is
the whole reason this action exists alongside the text-search ones.

**This is only as good as your own extraction pipeline** -- `search/entity_graph.py`
just loads and traverses whatever you hand it; expect the usual
LLM/NER-extraction caveats (missed relations, inconsistent entity naming
across chunks since no canonicalization is attempted here, occasional
hallucinated relations) to be whatever your own pipeline's caveats are.
Treat `graph_search` results as a pointer back to a real chunk worth
verifying, not as ground truth. If `index_store/entity_graph.jsonl` doesn't
exist (or has no valid triplets), `graph_search` isn't offered to the
Executor as a tool at all -- the agent falls back to `exact_search` instead
(both prompts say to do this).

**Entity lookup has a fuzzy fallback** (`EntityGraph._fuzzy_match()`), added after
noticing several of the `graph_search` calls that returned nothing (see the
`graph_search` underuse investigation above) queried an entity by a slightly different
surface form than however the extraction pipeline happened to name it -- a missing
title (`"Mahama Duwiejua"` vs. an extraction that stored `"Professor Mahama Duwiejua"`),
an abbreviated first name (`"A. Fiori"` vs. `"Alessandro Fiori"`), an extra middle
initial. `neighbors()`'s lookup was a strict exact match (case/whitespace-normalized
only) against `self.adjacency`'s keys -- any of those near-misses returned `[]`
outright, the same name-form-mismatch failure mode as the final-answer-precision
investigation above, just showing up in retrieval instead of the final answer.

Now, when the exact lookup misses, it falls back to a blunt token-based heuristic (not
real NLP, same spirit as `_overcompound_query_error`/`_RepeatQuestionGuard` in
`agents/interact/`): each node's name is tokenized into lowercased words (single
letters dropped, so an initial like `"A."` doesn't trivially match everything), and a
node whose token set is a subset of the query's (or vice versa) is preferred over one
that merely shares some words without one containing the other; a non-subset candidate
is only accepted if it shares at least half its tokens (Jaccard) with the query.
Verified against exactly the three patterns above (missing title, abbreviated first
name, extra middle initial) plus negative controls (an unrelated name; a same-first-name
different-surname collision) -- all resolved as expected. Node tokens are precomputed
once at graph-load time so this fallback (a linear scan) stays cheap on repeated calls.
Not yet eval'd as of this writing.

The built-in extractor (`mast_indic/ingest/kg.py`) writes this same schema
(`entities` + `triplets`; it doesn't produce `concepts`). It splits long chunks
into overlapping windows before calling the LLM, and resumes from the last
extracted chunk. The same file is also the input to the `linearrag` stage.

### Final-answer precision (diagnosed, prompt changes reverted for now)

A "does a better Planner help" investigation (reading the plan for 26 real wrong-answer
cases from v1.1's runs) found the Planner essentially never at fault -- ~85% of its plans
correctly decomposed every constraint in the question; failures were downstream. Two
follow-on traces turned up a different, cheaper-to-fix pattern instead: in both cases the
Executor did the hard identification work correctly (one ground through 24 turns of
genuinely well-diversified search to correctly identify the right person; the other
correctly chained several distinct clues down to the right individual) but then answered
with the subject's commonly-known/stage name instead of the "full birth name"/"full name"
the question explicitly asked for -- in both cases the gold answer was that same
individual's actual full legal name, not the name the Executor gave. At least 5 of the 26
wrong-answer cases (~19%) trace to this same shape: correct identification, imprecise
final form (3 more were formatting-only mismatches a real judge would likely still score
correct, but show the same underlying habit of reaching for the familiar form over the
literal one asked for). Specific query_ids and gold answers are intentionally omitted
here -- this file isn't fed to the model, but keeping literal gold answers out of it
avoids exposing them to anyone else working against the same benchmark.

A prompt-based fix was attempted and then reverted before it was ever validated by an
eval that reflected the corrected version -- three real problems were found and fixed in
quick succession, each only by inspection, not by running anything:

1. First version illustrated the pattern with the two motivating cases' actual names --
   real test-set leakage, since (unlike this README) `EXECUTOR_SYSTEM_PROMPT` *is* fed to
   the model every run. Rewritten to describe the pattern abstractly.
2. First eval of that version (3 runs) showed no effect. Tracing one motivating case
   found why: the question asks for this in the source language (this track's queries are
   in Hindi), but the check only listed *English* trigger phrases in quotes -- likely
   anchoring the model toward literal English string-matching instead of recognizing the
   translated request. Revised to say explicitly: check the question's wording in
   whatever language it was asked in.
3. That revision named Hindi as its one example, which risks the identical anchoring
   problem shifted onto a second language instead of fixed -- this benchmark covers
   several Indian languages, not just Hindi. Revised again to state the principle without
   naming any single language's script.
4. Separately, the check only ever lived in `EXECUTOR_SYSTEM_PROMPT`, which never
   receives the Global-Planner's plan text at all (only the original question and the
   Adaptive-Reasoner's current-turn analysis) -- a single point of failure that fires
   exactly once, at the final turn. Added the same requirement to `PLANNER_SYSTEM_PROMPT`
   (as an explicit numbered plan step) and `REASONER_SYSTEM_PROMPT`'s Conclude path (to
   carry it forward into the analysis text the Executor actually reads), so it would be
   reinforced across the whole episode instead of depending on one read.

None of these four corrected versions were ever eval'd -- each was caught and fixed
before the next run happened. Given how many real problems surfaced in inspection alone,
the choice was to revert to the validated v1.1 baseline (`PLANNER_SYSTEM_PROMPT`/
`REASONER_SYSTEM_PROMPT`/`EXECUTOR_SYSTEM_PROMPT` back to their pre-diagnostic text)
rather than ship a fifth untested variant. The diagnosis itself stands and is worth
revisiting with a fresh attempt -- language-agnostic from the start, reinforced across
all three roles from the start, no benchmark-specific examples -- rather than continuing
to patch the same three-times-wrong version.

### graph_search underuse: a code-level nudge instead of a prompt edit

`graph_search` has stayed chronically underused all session (~1 call/query on average,
next to 10-17 for `semantic_search`/`exact_search`). Digging into why, across all local
`runs_qwen_4B/interact_hi_v*.jsonl` traces (600 query-runs):

- **40% of query-runs never call `graph_search` at all** -- and of those, 71% still land
  on a specific, concrete final answer, so plenty of them do have a confirmed entity to
  hop from; they just don't.
- **Of the calls that do happen, 24% return empty** -- but several of those are misuse
  (e.g. passing a whole descriptive phrase as the `entity` argument instead of a clean
  name), not a graph coverage gap.
- Checked whether this is a "wrong Reasoner path" issue (the Reasoner's prompt only
  mentions `graph_search` under path C, Reflect & Refine, not path A, Proceed, where a
  just-confirmed entity would actually come up) -- real, but only a partial explanation:
  42% of actual `graph_search` calls are preceded by clearly "Proceed"-style success
  language anyway, since the *Executor* decides tool calls, not the Reasoner, and the
  Executor's own tool description for `graph_search` already says it's "the go-to action
  once you have a specific entity name."
- A specific trace (`hi-894`) shows the real pattern directly: once `exact_search`
  confirms a person's name, the next **10 calls** are all `semantic_search`/`exact_search`
  variations chasing more facts about that same confirmed person -- never once
  `graph_search` on them, despite that being exactly "hop onto a second fact about an
  entity you've already found," the tool's own stated purpose.

Given this session's track record (the repeat-guard's mechanical, state-tracking nudge
worked; pure prompt-wording edits for the final-answer-precision issue above needed four
rounds of correction and still went untested), built a **code-level** nudge instead of
another prompt edit: `_RepeatQuestionGuard` (the same class behind `tried_summary()`) now
also tracks candidate entities (a blunt heuristic -- consecutive Title-Case words, not
real NER, same spirit as `_overcompound_query_error`) mentioned across
`semantic_search`/`exact_search`/`boolean_search` calls, and separately tracks which
entities have actually been passed to `graph_search`. `graph_search_hint()` surfaces any
entity mentioned `_ENTITY_MIN_MENTIONS` (2) or more times that's never been graph-searched,
as a concrete, per-episode-computed line (e.g. `- "Dianne Sutherland" appeared in 5
search(es) but graph_search has never been tried on it...`) injected into both the
Reasoner's and Executor's prompts, guarded behind `entity_graph.is_built` the same way
`tried_summary()` already is.

This is deliberately not the same shape as the tool-diversity extension that was tried
and reverted earlier (see `tried_summary()`'s docstring): that one nudged toward *any*
untried tool for *any* sub-question, which competed with and diluted the more important
"stop diversifying, verify your lead" behavior. This nudge only ever points toward
`graph_search` specifically, and only once a concrete entity has recurred -- it
reinforces "you have a lead, hop from it" rather than competing with it. Verified by
replaying `hi-894`'s real trace through the new logic: "Dianne Sutherland" is correctly
flagged starting from its 2nd mention, growing to "8 search(es)" by the point the real
trace gave up -- exactly the missed opportunity the trace shows. Also verified the
suppression side: calling `graph_search` on an entity immediately clears its hint. Not
yet eval'd as of this writing.

### Self-consistency: run k independent episodes, vote on the answer

Motivated directly by the run-to-run flip investigation above: pooling many same-config
runs, ~44% of this benchmark's 50 queries flip between correct and wrong purely
depending on which random fork the model happened to take turn by turn -- confirmed to
happen even with the identical plan, the identical first search, and the identical
retrieved documents (see the non-determinism discussion: `seed` pins down the RNG used
to *sample* a token, not the exact floating-point logits a batched serving backend
computes, and at `temperature=1.0` a microscopic numeric difference is sometimes enough
to flip which of two similarly-good next steps gets chosen -- and once that happens
early in a 20-90-turn episode, the two runs are on genuinely different paths by the end).

Considered branching *within* an episode (spawn k threads at a fork, prune to the most
promising, repeat every turn) -- rejected for now on two grounds: it needs a reliable way
to score a *partial*, unfinished research thread's promise, and we have direct evidence
in our own traces that's dangerous (`hi-391`: the Reasoner sounded confident -- "matches
almost every criterion" -- while chasing the wrong, more-famous person; a naive
promisingness heuristic would have kept exactly the wrong thread and pruned the right
one). It also multiplies cost at every turn, not just once. Went with the standard,
well-established alternative instead -- self-consistency: run k *complete* independent
episodes and vote only once, on finished answers, which sidesteps the partial-scoring
problem entirely.

**Voting rule** (`_select_winner` in `agents/interact/`), applied in order:
1. Cluster the k final answers by substring-containment similarity (same matching used
   throughout this project's own diagnostics -- e.g. "Lady Shri Ram College" and
   "...College (LSR)" cluster together).
2. Answers matching an abstain pattern ("Not found"/"unable to determine"/etc.) are
   never allowed to win by being the most common -- a majority of abstentions carries
   ~no positive evidence the answer doesn't exist, it just means most threads didn't get
   there. If even one thread produced a concrete answer, it wins outright over any number
   of abstaining threads.
3. If multiple threads produced concrete (non-matching) answers, the largest cluster wins
   if it's a clear plurality; tie-break within the winning cluster, or across a genuine
   tie between clusters, by fewest turns to conclude -- justified by this project's own
   `MAST_MAX_TURNS` tuning history: queries that resolve in fewer turns succeed far more
   often than ones that grind on, so it's a real signal here, not an arbitrary tie-break.
   (A judge-model call comparing evidence was considered for the genuine-tie case instead
   of the turns tie-break, but skipped for simplicity/cost.)

**Implementation** (`answer_self_consistent()`): runs k `InteractAgent` episodes
concurrently via a thread pool (all network-I/O-bound, so threads, not processes, are
the right tool). Each of the k gets its *own* `InteractAgent`/`CorpusInteractionEngine`
instance -- the engine's per-query `InteractionState` (pinned/excluded docs, result
scale) lives on `self` and gets mutated all through `answer()`, so k threads sharing one
engine would corrupt each other's state mid-run. What *is* shared across all k: the
`SearchIndex` (the embeddings matrix -- expensive to reload) and the `EntityGraph`
(parsed once, not k times) -- both read-only during a query, so sharing them across
threads is safe. `InteractAgent.__init__` was extended to accept a pre-built
`EntityGraph` to make this possible (previously each instance always built its own).

**Output**: `interact_runner.py` writes the *winning* attempt's own trace as the run
record's `result` (so `eval.py` needs no changes at all), plus a new `self_consistency`
field carrying every attempt's full trace, final answer, abstain flag, and turn count --
nothing from the k-1 losing attempts is discarded, all of it stays inspectable in the
same JSONL record. Each attempt gets its own checkpoint file
(`{query_id}__attempt{i}.json`) rather than sharing the single-episode checkpoint path.

**Opt-in, off by default**: `MAST_SELF_CONSISTENCY_K` (default 1 = today's single-episode
behavior). This is the most expensive change made this session -- it multiplies the
whole pipeline's cost by roughly k, so raise it deliberately, not by default. Verified
with a mocked `InteractAgent` (no real LLM calls) that: k distinct instances are created,
each gets its own checkpoint path, and the four voting branches (all-abstain,
lone-answer-wins, clear-majority, genuine-tie) all pick the expected winner. Not yet run
against a real endpoint as of this writing.

## What's stubbed vs. real

- **Real**: corpus loading, chunking, batch embedding, cosine search,
  all three tool-calling agent loops (dense-only, sparse-only, and
  Interact-RAG-style), entity-relationship graph loading and multi-hop
  traversal (`search/entity_graph.py`, plus an LLM-extraction stage in
  `mast_indic/ingest/kg.py`), JSONL output, and LLM-judge answer
  scoring (`mast_indic/eval.py`) — Accuracy, Exact Match, F1, and
  calibration error.
- **Not included**: Interact-RAG's SFT+RL training pipeline — `agents/interact/`
  is a zero-shot, prompted reproduction of its interaction interface only,
  not a trained policy (see above). The entity graph is only as good as
  its extraction (the built-in LLM stage, or your own via `--kg-import`; see
  the graph section above); treat `graph_search` results as a hint pointing
  back to a real chunk, not ground truth. Also not included: retrieval
  recall and citation
  precision/recall against qrels — there are no relevance-judgment files
  for the Indic queries, so `eval.py` only scores final-answer correctness.
  If real qrels become available, see the BrowseComp-Plus repo's
  `scripts_evaluation/` for the retrieval-metric approach to port over.

# License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
