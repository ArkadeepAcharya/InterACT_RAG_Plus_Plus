#!/usr/bin/env bash
# Ingest the corpus for every retrieval tool (mast_indic/ingest/).
#
# Usage:
#   ./scripts/ingest.sh all --limit 2000            # dev-scale, every stage
#   ./scripts/ingest.sh chunks dense bm25           # passage store only (no LLM)
#   ./scripts/ingest.sh kg --kg-import final_doc_kg.jsonl
#   ./scripts/ingest.sh linearrag --dtype float16
#   ./scripts/ingest.sh status
set -euo pipefail
cd "$(dirname "$0")/.."
python -m mast_indic.ingest "$@"
