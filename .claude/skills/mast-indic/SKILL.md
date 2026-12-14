---
name: mast-indic
description: "How to work in the MAST-Indic repo (MAST @ FIRE 2026 Track 2: agentic search over BrowseComp-Plus for questions in 9 Indic languages). Use before running, changing, or debugging anything here: building or loading indexes (own corpus or the prebuilt ArkaAcharya/IndicMAST_Indexes), running the Interact (InterACT-RAG) agent or the baselines, evaluating, editing agent prompts, adding tools, the Streamlit UI, or running on the CCC GPU cluster."
---

# Working in MAST-Indic

An OpenAI-compatible chat LLM drives a tool-calling search loop over one
local, multi-index copy of a corpus. The questions are in Indic languages;
the corpus and the answers are in English. The **Interact agent**
(`mast_indic/agents/interact/`, an InterACT-RAG reproduction) is the main
system. The dense and exact agents are single-tool baselines.

README.md is the reference. This file tells you which part of it you need,
and the rules that aren't obvious from the code. Code layout:
[README top](../../../README.md) (the tree under the title).

## What do you need to do?

| Task | Do this | Details |
|---|---|---|
| Set up | `uv sync`, then `cp .env.example .env` and set the chat LLM (`OPENAI_BASE_URL`, `OPENAI_API_KEY`, `MAST_CHAT_MODEL`) | README "Setup" |
| Use the real Indic-MAST indexes | `uv run python -m mast_indic.ingest.indicmast`. Then prefix commands with `MAST_ENV_FILE=indexes.env` | README "Using the prebuilt indexes" |
| Index your own corpus | `python -m mast_indic.ingest <stages>` (chunks, dense, bm25, kg, linearrag), then `... ingest status` | README "1. Ingest the corpus" |
| Quick end-to-end check | `PY="uv run python" ./data/dummy/run_smoke.sh` (12 docs, needs Ollama). On CCC: `scripts/ccc_smoke.sh` | README "Setup" and "On CCC" |
| Answer a few questions | `python -m mast_indic.ask --language hi "q1" "q2"` (Interact agent; prints answers, saves traces) | README "Using the prebuilt indexes" |
| Run a test set or submission | `python -m mast_indic.interact_runner --language hi --workers 4` (`--limit N` to try a few, `--resume` after a crash) | README "2. Run the agent" and the Interact section |
| Run the baselines | `python -m mast_indic.runner` (dense) and `python -m mast_indic.exact_runner` (BM25), same flags | README "How the agent works" and "Alternative agent: exact-search-only baseline" |
| Score a run | `python -m mast_indic.eval --predictions runs/<model>/<file>.jsonl --gold <gold.jsonl>` | README "3. Evaluate" |
| Change what an agent role says | Edit `mast_indic/agents/skills/<role>/SKILL.md`, not Python | README "Prompts are skills" |
| Change agent behaviour or guards | `mast_indic/agents/interact/` (`agent.py` loop, `roles.py`, `guards.py`, `gambit.py`, `voting.py`) | README "Alternative agent: Interact-RAG-style interaction" |
| Add or change a search tool | `mast_indic/search/tools.py` (schema + `dispatch`), `search/engine.py` (implementation), and `ui/corpora.py` `TOOL_STAGES` (which ingest stage it needs) | README "Alternative agent: Interact-RAG-style interaction" |
| Use or extend the UI | `uv run streamlit run mast_indic/ui/app.py` | README "Control panel (UI)" |
| Run on CCC | `scripts/ccc_run.sh <module> [args]` inside a GPU `bsub`, submitted from `tmux` | README "On CCC" and the CCC section below |

Don't confuse the two kinds of `SKILL.md`: the files under
`mast_indic/agents/skills/` are the **agents'** system prompts, loaded at
runtime by `load_skill()`. This file is for **you**.

## Invariants: don't break these

- **One passage store for every tool.** Row *i* of `meta.jsonl` is row *i* of
  `embeddings.npy`, BM25 doc *i*, and LinearRAG passage *i*. Chunk ids are
  `"{docid}__chunk_{NNNN}"` (1-indexed), built with `store.chunk_uid()`.
  `entity_graph.jsonl` and the LinearRAG graph are keyed by them. Never reorder
  or filter `meta.jsonl` without rebuilding everything downstream.
  (`store.py`, README "1. Ingest the corpus")
- **Query embedder = passage embedder.** The store's `manifest.json` records
  `stages.dense.embed_model`, and `MAST_EMBED_MODEL` must match it. If it
  doesn't, dense and LinearRAG retrieval silently return noise; `SearchIndex`
  only prints a warning. The Indic-MAST store is `Qwen/Qwen3-Embedding-4B`
  (2560-d) with `MAST_EMBED_BACKEND=local`.
- **Never run `ingest chunks --fresh` (or re-chunk) on the converted Indic-MAST
  store.** Its vectors and graphs can't be rebuilt locally in reasonable time.
  To redo it, rerun `python -m mast_indic.ingest.indicmast convert`. Don't
  hand-edit index files.
- **`meta.jsonl`'s mtime is part of the BM25 cache key** (and of the
  LinearRAG `build_info.json`). Copying or extracting a store without keeping
  mtimes (use `cp -p` or `rsync -t`) triggers a ~15 min BM25 rebuild and makes
  `ingest linearrag` treat the graph as stale.
- **Process-shared, thread-local.** BM25, the entity graph and the LinearRAG
  graph are loaded once per process and shared (`search/bm25.py` and the
  `_shared` cache in `search/engine.py`). Agent and engine instances keep
  per-question state, so use one per worker thread (`parallel.per_thread`)
  and never share one agent across concurrent questions.
- **Output formats are contracts.** Run records (README "2. Run the agent"),
  gold files (`task_id`, `question`, `gold_answer`) and the final
  `Exact Answer:` line are what `eval.py` and the BrowseComp-Plus tooling read.

## Configuration

- Everything is env-driven (`mast_indic/config.py`; every variable is
  documented in `.env.example`). Precedence: shell environment >
  `MAST_ENV_FILE` (e.g. `indexes.env`) > `.env` > code defaults.
- Some code defaults differ from `.env.example`, for example
  `MAST_TOP_K=64` versus 5. If a `.env` doesn't set a value, the code default
  applies.
- `MAST_TOOL_OUTPUT_CHAR_BUDGET` caps how much search output the baseline
  agents put in context. `MAST_MAX_OUTPUT_TOKENS` caps each generation. Both
  exist because the real corpus overflowed a 128k-token window, and an
  uncapped generation looped until the request timed out.
- `MAST_WORKERS` / `--workers` set query concurrency in every runner.

## Verifying a change

1. Import-check every module, e.g. with `pkgutil.walk_packages` over
   `mast_indic`.
2. Run the dummy smoke test end to end. It catches wiring bugs but **not
   scale bugs**: its chunks are 400 characters and it has 18 of them.
3. For anything touching retrieval, context size, loading or concurrency, also
   run `--limit 3 --workers 3` on the real Indic-MAST store, then `eval`. The
   context overflow and the duplicate per-thread graph loads only showed up
   there.
4. Accuracy on 3–5 queries is noise. Treat it as a smoke signal, not a result.

## CCC (GPU cluster)

Paths and job commands are in README "On CCC". Beyond those:

- **Data and code** live under `/proj/arka/MAST-Indic`; caches are in
  `/proj/arka/cache`. The home directory has little space.
- **Submit jobs from `tmux`.** An interactive `bsub -Is` dies with the SSH
  session that started it, even under `nohup`. Run long downloads in `tmux` on
  the login node.
- **Keep Hugging Face offline.** Jobs set `HF_HUB_OFFLINE=1` (`ccc_run.sh`),
  because anonymous Hub checks get rate-limited (429) with multi-minute
  backoffs. Cache models before you need them.
- **The GPU is `exclusive_process`.** Only one process can use it: vLLM
  (`LOCAL_LLM=1` in `ccc_smoke.sh`) or the in-process embedder, not both. With
  a local vLLM, the embedder has to run on CPU, which is too slow for the full
  store. For the full store, use the remote chat endpoint and keep the GPU for
  the embedder.
- **Memory and load time.** The full Indic-MAST store needs about 50 GB of
  RAM. The LinearRAG graph takes about 4 minutes to load.
- **No GitHub access on CCC.** Update it with `rsync` from a local clone,
  including `.git`, and exclude data and outputs: `.venv`, `.env`,
  `index_store`, `hf_indexes`, `runs`, `logs`, `data/ui`, `test_queries`,
  `indexes.env`.
  - Check `git status` on CCC first. Prompts edited in the UI there are only
    on disk, and an rsync from a clean local clone overwrites them.
- **Serving the UI.** Run Streamlit in a GPU job on `0.0.0.0`, then tunnel
  from your machine with
  `ssh -N -L <port>:<compute-node>:<port> <user>@<login-node>`. It has no
  authentication, so stop the job when you're done.

## Don't

- Don't commit `.env`, `data/ui/settings.json`, indexes, `hf_indexes/`,
  `runs/` or `logs/`. They hold secrets or are large, and they're gitignored.
- Don't change an agent prompt in Python. Edit its `SKILL.md`.
- Don't add a tool without saying which ingest stage it needs
  (`ui/corpora.py` `TOOL_STAGES`). The UI and the loader rely on that mapping.
