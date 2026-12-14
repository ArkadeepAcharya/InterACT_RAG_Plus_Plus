#!/usr/bin/env bash
# Build the passage store: chunk the corpus and embed every chunk.
# Same as `./scripts/ingest.sh chunks dense` -- see that script for the
# other stages (bm25, kg, linearrag).
#
# Usage:
#   ./scripts/build_index.sh --limit 2000   # dev smoke test
#   ./scripts/build_index.sh                # full corpus
set -euo pipefail
cd "$(dirname "$0")/.."
python -m mast_indic.ingest chunks dense "$@"
