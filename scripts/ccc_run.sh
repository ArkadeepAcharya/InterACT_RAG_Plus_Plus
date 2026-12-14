#!/usr/bin/env bash
# Run any mast_indic module against the prebuilt indexes (indexes.env, from
# scripts/download_indexes.py) inside a CCC GPU bsub job.
#   Embeddings: Qwen/Qwen3-Embedding-4B in-process on the job's GPU.
#   Chat LLM:   the OPENAI_BASE_URL endpoint from .env.
#
#   bsub <gpu flags> -Is bash scripts/ccc_run.sh ask --language hi "question" ...
#   bsub <gpu flags> -Is bash scripts/ccc_run.sh interact_runner --language hi --limit 5
#   bsub <gpu flags> -Is bash scripts/ccc_run.sh eval --predictions runs/<model> \
#        --gold test_queries/gold/hi_gold.jsonl
#
# Submit from tmux on the login node: an interactive bsub dies with your SSH session.
set -euo pipefail
cd "$(dirname "$0")/.."
[ $# -ge 1 ] || { echo "usage: $0 <module> [args...]   (e.g. ask, interact_runner, eval)"; exit 2; }
module=$1; shift

export UV_CACHE_DIR=${UV_CACHE_DIR:-/proj/arka/cache/uv}
export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-/proj/arka/cache/uv-python}
# Models are pre-cached; anonymous Hub checks get rate-limited (429, multi-minute backoffs).
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export MAST_ENV_FILE=${MAST_ENV_FILE:-indexes.env}
export MAST_EMBED_DEVICE=${MAST_EMBED_DEVICE:-cuda}
[ -f "$MAST_ENV_FILE" ] || { echo "$MAST_ENV_FILE missing: run scripts/download_indexes.py first"; exit 1; }
nvidia-smi -L || true

uv run python -m "mast_indic.$module" "$@"
