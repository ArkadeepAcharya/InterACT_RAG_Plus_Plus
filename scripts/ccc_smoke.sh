#!/usr/bin/env bash
# Dummy end-to-end smoke test on CCC (run inside a GPU bsub job).
# Embeddings: BAAI/bge-m3 in-process on the GPU (no Ollama on CCC).
# Chat LLM:   the OPENAI_BASE_URL endpoint from .env, or with LOCAL_LLM=1 a
#             vLLM server started on this job's GPU (VLLM_MODEL).
# Caches live under /proj/arka.
#
#   bsub ... -Is bash scripts/ccc_smoke.sh
#   LOCAL_LLM=1 MAST_WORKERS=8 MAST_MAX_TURNS=4 bsub ... -Is bash scripts/ccc_smoke.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_CACHE_DIR=${UV_CACHE_DIR:-/proj/arka/cache/uv}
export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-/proj/arka/cache/uv-python}
export HF_HOME=${HF_HOME:-/proj/arka/cache/hf}
# Models are pre-cached; anonymous Hub HEAD checks get rate-limited (429 with
# multi-minute backoffs per process), so load from cache only by default.
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
# Smoke-test knobs (override from the environment).
SMOKE_WORKERS=${MAST_WORKERS:-8}
SMOKE_MAX_TURNS=${MAST_MAX_TURNS:-4}
set -a; [ -f .env ] && source .env; source data/dummy/dummy.env
MAST_EMBED_BACKEND=local
MAST_EMBED_MODEL=BAAI/bge-m3
MAST_EMBED_DEVICE=cuda
MAST_WORKERS=$SMOKE_WORKERS
MAST_MAX_TURNS=$SMOKE_MAX_TURNS
set +a
PY="uv run python"
nvidia-smi -L || true

if [ -n "${LOCAL_LLM:-}" ]; then
  VLLM=${VLLM:-/u/arkadeep17/miniconda3/bin/vllm}
  VLLM_MODEL=${VLLM_MODEL:-google/gemma-4-26B-A4B-it}
  VLLM_NAME=${VLLM_NAME:-gemma-4-26b-local}
  VLLM_PORT=${VLLM_PORT:-8011}
  mkdir -p logs
  "$VLLM" serve "$VLLM_MODEL" --served-model-name "$VLLM_NAME" --port "$VLLM_PORT" \
    --max-model-len 32768 --gpu-memory-utilization 0.90 \
    --enable-auto-tool-choice --tool-call-parser gemma4 \
    > logs/vllm.log 2>&1 &
  VLLM_PID=$!
  trap 'kill $VLLM_PID 2>/dev/null || true' EXIT
  echo "waiting for vLLM ($VLLM_MODEL) on :$VLLM_PORT ..."
  until curl -sf "http://localhost:$VLLM_PORT/health" >/dev/null; do
    kill -0 $VLLM_PID 2>/dev/null || { echo "vLLM died:"; tail -50 logs/vllm.log; exit 1; }
    sleep 10
  done
  echo "vLLM ready"
  export OPENAI_BASE_URL="http://localhost:$VLLM_PORT/v1" OPENAI_API_KEY=not-needed
  # The GPU is exclusive_process: vLLM owns it, so embeddings must run on CPU.
  export MAST_EMBED_DEVICE=cpu
  export MAST_CHAT_MODEL="$VLLM_NAME" MAST_JUDGE_MODEL="$VLLM_NAME" MAST_GRAPH_MODEL="$VLLM_NAME"
  unset MAST_JUDGE_BASE_URL MAST_JUDGE_API_KEY RITS_API_KEY
fi
echo "LLM=$MAST_CHAT_MODEL @ $OPENAI_BASE_URL  embed=$MAST_EMBED_DEVICE  workers=$MAST_WORKERS  max_turns=$MAST_MAX_TURNS"

if [ -z "${SKIP_INGEST:-}" ]; then
  $PY -m mast_indic.ingest all --fresh --workers 4
fi
$PY -m mast_indic.ingest status

for lang in hi bn; do
  $PY -m mast_indic.runner --language "$lang"
  $PY -m mast_indic.exact_runner --language "$lang"
  $PY -m mast_indic.interact_runner --language "$lang"
done

$PY -m mast_indic.eval --predictions "$MAST_RUNS_DIR/$MAST_CHAT_MODEL" \
  --gold data/dummy/gold.jsonl --eval_dir data/dummy/evals
