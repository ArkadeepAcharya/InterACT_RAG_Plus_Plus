#!/usr/bin/env bash
# End-to-end smoke test on the dummy dataset, fully local (Ollama):
# ingest every stage -> run all three agents on hi + bn -> LLM-judge eval.
#
# Usage: ./data/dummy/run_smoke.sh            # needs `ollama pull bge-m3 qwen3.5`
#        SKIP_INGEST=1 ./data/dummy/run_smoke.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
set -a; [ -f .env ] && source .env; source data/dummy/dummy.env; set +a
PY=${PY:-python}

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
