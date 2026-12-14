#!/usr/bin/env bash
# Build entity_graph.jsonl for graph_search (and as LinearRAG's input):
# LLM extraction over every chunk, or adopt an external extraction.
# Same as `./scripts/ingest.sh kg`.
#
# Usage:
#   ./scripts/build_entity_graph.sh --limit 500                    # dev-scale subset
#   ./scripts/build_entity_graph.sh --kg-import /path/to/kg.jsonl  # adopt an existing extraction
set -euo pipefail
cd "$(dirname "$0")/.."
python -m mast_indic.ingest kg "$@"
