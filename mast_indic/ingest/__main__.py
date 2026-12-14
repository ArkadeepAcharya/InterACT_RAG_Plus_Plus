"""CLI: `python -m mast_indic.ingest <stage> [<stage> ...] [options]`.

    python -m mast_indic.ingest all --limit 2000          # dev-scale everything
    python -m mast_indic.ingest chunks dense bm25         # no LLM / graph stages
    python -m mast_indic.ingest kg --kg-import /path/final_doc_kg.jsonl
    python -m mast_indic.ingest linearrag --dtype float16
    python -m mast_indic.ingest status

Stages run in pipeline order regardless of the order given. See
`mast_indic/ingest/__init__.py` for what each one writes.
"""
from __future__ import annotations

import argparse
import json
import os

from ..config import config
from ..store import StoreLayout, linearrag_paths
from ..vectors import SUPPORTED_DTYPES

ORDER = ["chunks", "dense", "bm25", "kg", "linearrag"]


def _size(path: str) -> str:
    if not os.path.exists(path):
        return "-"
    if os.path.isdir(path):
        total = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs)
    else:
        total = os.path.getsize(path)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if total < 1024 or unit == "TB":
            return f"{total:.1f} {unit}" if unit != "B" else f"{total} B"
        total /= 1024
    return ""


def status(layout: StoreLayout) -> None:
    manifest = layout.read_manifest()["stages"]
    artifacts = {
        "chunks": [layout.meta],
        "dense": [layout.embeddings],
        "bm25": [layout.bm25],
        "kg": [layout.entity_graph],
        "linearrag": [layout.graph_store, layout.entity_embeddings, layout.sentence_embeddings],
    }
    print(f"store: {os.path.abspath(layout.root)}\n")
    for stage in ORDER:
        info = manifest.get(stage)
        built = all(os.path.exists(p) for p in artifacts[stage])
        print(f"{stage:<10} {'built' if built else 'missing':<8} {info.get('completed_at', '') if info else ''}")
        for p in artifacts[stage]:
            partial = "  (partial run in progress)" if os.path.exists(p + ".partial") else ""
            print(f"    {os.path.relpath(p, layout.root):<38} {_size(p):>10}{partial}")
        if info:
            shown = {k: v for k, v in info.items() if k != "completed_at"}
            print(f"    {json.dumps(shown)}")
    lr = linearrag_paths(layout)
    if not lr.shares_passages:
        print(f"\nlinear_rag_search uses an EXTERNAL graph (MAST_PPR_GRAPH_STORE={lr.graph_store}); "
              "unset MAST_PPR_* to use the store's own linearrag/.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m mast_indic.ingest", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stages", nargs="+", choices=ORDER + ["all", "status"])
    parser.add_argument("--index-dir", default=None, help=f"store root (default MAST_INDEX_DIR={config.index_dir})")
    parser.add_argument("--fresh", action="store_true", help="rebuild the selected stages from scratch")
    parser.add_argument("--limit", type=int, default=None, help="chunks: first N docs; kg: first N chunks")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="texts per embedding request (default 32 for passages, 256 for entities/sentences)")
    parser.add_argument("--workers", type=int, default=4, help="concurrent embedding / LLM requests")
    parser.add_argument("--dtype", choices=SUPPORTED_DTYPES, default="float32",
                        help="storage dtype for embedding matrices (float16 halves disk and RAM)")
    parser.add_argument("--kg-import", default=None, metavar="PATH",
                        help="kg: adopt an externally-extracted entity_graph.jsonl instead of LLM extraction")
    parser.add_argument("--kg-model", default=None, help="kg: override MAST_GRAPH_MODEL")
    parser.add_argument("--kg-window-chars", type=int, default=None,
                        help="kg: split chunks longer than this into windows before extraction")
    # Accepted for compatibility with the old `index build` flags.
    parser.add_argument("--checkpoint-every", type=int, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    layout = StoreLayout(args.index_dir) if args.index_dir else StoreLayout.default()
    if "status" in args.stages:
        status(layout)
        return
    selected = ORDER if "all" in args.stages else [s for s in ORDER if s in args.stages]

    # Imported lazily so `status` (and stages that don't need them) don't
    # pull in datasets/scipy/openai.
    for stage in selected:
        if stage == "chunks":
            from .passages import build_chunks
            build_chunks(layout, limit=args.limit, fresh=args.fresh)
        elif stage == "dense":
            from .passages import build_dense
            build_dense(layout, batch_size=args.batch_size or 32, workers=args.workers,
                        dtype=args.dtype, fresh=args.fresh)
        elif stage == "bm25":
            from .passages import build_bm25
            build_bm25(layout, fresh=args.fresh)
        elif stage == "kg":
            from .kg import DEFAULT_MAX_WINDOW_CHARS, build_kg, import_kg
            if args.kg_import:
                import_kg(layout, args.kg_import)
            else:
                build_kg(layout, limit=args.limit if "chunks" not in selected else None,
                         workers=args.workers, model=args.kg_model,
                         max_window_chars=args.kg_window_chars or DEFAULT_MAX_WINDOW_CHARS, fresh=args.fresh)
        elif stage == "linearrag":
            from .linearrag import build_linearrag
            build_linearrag(layout, batch_size=args.batch_size or 256, workers=args.workers,
                            dtype=args.dtype, fresh=args.fresh)


if __name__ == "__main__":
    main()
