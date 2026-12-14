"""Corpus registry for the control panel -- no Streamlit, so it's testable.

A corpus is a directory `data/ui/corpora/<name>/` holding `corpus.json`:

    {"kind": "uploaded" | "registered",
     "index_dir": ".../index_store",        # the MAST_INDEX_DIR store
     "corpus_path": ".../corpus.jsonl",     # uploaded corpora: ingest input
     "settings": {"MAST_EMBED_MODEL": ..., ...},   # per-corpus env overrides
     "disabled_tools": ["graph_search", ...],      # Interact tools switched off
     "description": "..."}

- **uploaded**: `corpus.jsonl` + `index_store/` live in the directory; built
  with `python -m mast_indic.ingest`. The embedding/chunk settings in force
  when it was created are snapshotted into `settings`, so changing the global
  config later can't silently mismatch its vectors.
- **registered**: points at an existing store elsewhere (e.g. the converted
  Indic-MAST store from `python -m mast_indic.ingest.indicmast`). Its
  embedder comes from the store's manifest.

Directories without `corpus.json` (made by older versions of the UI) are read
as uploaded corpora with default settings.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field

from ..store import StoreLayout

STAGES = ["chunks", "dense", "bm25", "kg", "linearrag"]

# Interact tool -> the ingest stages it needs to return anything.
TOOL_STAGES: dict[str, list[str]] = {
    "semantic_search": ["dense"],
    "exact_search": ["bm25"],
    "boolean_search": ["bm25"],
    "ripgrep_search": ["bm25"],
    "weighted_fusion": ["dense", "bm25"],
    "graph_search": ["kg"],
    "linear_rag_search": ["linearrag"],
    "include_docs": [],
    "exclude_docs": [],
}
RETRIEVAL_TOOLS = [t for t in TOOL_STAGES if t not in ("include_docs", "exclude_docs")]

# Settings snapshotted into an uploaded corpus at creation (they decide what
# its index contains, so they must stay fixed for that corpus).
SNAPSHOT_KEYS = ["MAST_EMBED_BACKEND", "MAST_EMBED_BASE_URL", "MAST_EMBED_MODEL",
                 "MAST_CHUNK_CHARS", "MAST_CHUNK_OVERLAP_CHARS"]


def slugify(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "-", name).strip("-") or "corpus"


@dataclass
class Corpus:
    name: str
    root: str                      # data/ui/corpora/<name>
    kind: str = "uploaded"
    index_dir: str = ""
    corpus_path: str = ""
    settings: dict = field(default_factory=dict)
    disabled_tools: list = field(default_factory=list)
    description: str = ""

    @property
    def layout(self) -> StoreLayout:
        return StoreLayout(self.index_dir)

    # -- store state ---------------------------------------------------------

    def stage_status(self) -> dict[str, bool]:
        lay = self.layout
        artifacts = {
            "chunks": [lay.meta],
            "dense": [lay.embeddings],
            "bm25": [lay.bm25],
            "kg": [lay.entity_graph],
            "linearrag": [lay.graph_store, lay.entity_embeddings, lay.sentence_embeddings],
        }
        return {s: all(os.path.exists(p) for p in ps) for s, ps in artifacts.items()}

    def manifest(self) -> dict:
        try:
            return self.layout.read_manifest()["stages"]
        except (OSError, ValueError):
            return {}

    def num_chunks(self) -> int | None:
        return (self.manifest().get("chunks") or {}).get("num_chunks")

    def embed_model(self) -> str:
        """What the passage vectors were built with (manifest), else what
        this corpus is configured to build them with."""
        return ((self.manifest().get("dense") or {}).get("embed_model")
                or self.settings.get("MAST_EMBED_MODEL", ""))

    def tool_availability(self) -> dict[str, str | None]:
        """tool -> None if usable on this store, else why not."""
        built = self.stage_status()
        out = {}
        for tool, stages in TOOL_STAGES.items():
            missing = [s for s in stages if not built[s]]
            out[tool] = f"needs the {' + '.join(missing)} stage" if missing else None
        return out

    def enabled_tools(self) -> list[str]:
        avail = self.tool_availability()
        return [t for t in TOOL_STAGES if avail[t] is None and t not in self.disabled_tools]

    # -- environment ---------------------------------------------------------

    def env_overrides(self) -> dict[str, str]:
        """Env vars that make the rest of the code work on this corpus."""
        env = dict(self.settings)
        env["MAST_INDEX_DIR"] = self.index_dir
        if self.corpus_path:
            env["MAST_CORPUS_DATASET"] = self.corpus_path
        built_with = (self.manifest().get("dense") or {}).get("embed_model")
        if built_with:  # queries must use the model the vectors were built with
            env["MAST_EMBED_MODEL"] = built_with
        env["MAST_DISABLED_TOOLS"] = ",".join(self.disabled_tools)
        return env

    def save(self) -> None:
        os.makedirs(self.root, exist_ok=True)
        data = {k: v for k, v in asdict(self).items() if k not in ("name", "root")}
        tmp = os.path.join(self.root, "corpus.json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)
        os.replace(tmp, os.path.join(self.root, "corpus.json"))


class Registry:
    def __init__(self, corpora_dir: str) -> None:
        self.dir = corpora_dir
        os.makedirs(self.dir, exist_ok=True)

    def _load(self, name: str) -> Corpus:
        root = os.path.join(self.dir, name)
        path = os.path.join(root, "corpus.json")
        data = {}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        c = Corpus(name=name, root=root, **{k: v for k, v in data.items() if k in Corpus.__dataclass_fields__})
        if c.kind == "uploaded":
            c.index_dir = c.index_dir or os.path.join(root, "index_store")
            c.corpus_path = c.corpus_path or os.path.join(root, "corpus.jsonl")
        return c

    def all(self) -> list[Corpus]:
        names = sorted(d for d in os.listdir(self.dir) if os.path.isdir(os.path.join(self.dir, d)))
        return [self._load(n) for n in names]

    def get(self, name: str | None) -> Corpus | None:
        if not name or not os.path.isdir(os.path.join(self.dir, name)):
            return None
        return self._load(name)

    def _new_name(self, name: str) -> str:
        slug = slugify(name)
        if os.path.exists(os.path.join(self.dir, slug)):
            raise ValueError(f"a corpus named {slug!r} already exists")
        return slug

    def create_uploaded(self, name: str, jsonl_lines: list[str], env: dict) -> Corpus:
        slug = self._new_name(name)
        root = os.path.join(self.dir, slug)
        c = Corpus(name=slug, root=root, kind="uploaded",
                   index_dir=os.path.join(root, "index_store"), corpus_path=os.path.join(root, "corpus.jsonl"),
                   settings={k: env[k] for k in SNAPSHOT_KEYS if env.get(k)})
        os.makedirs(root)
        with open(c.corpus_path, "w", encoding="utf-8") as f:
            f.write("\n".join(jsonl_lines) + "\n")
        c.save()
        return c

    def register(self, name: str, index_dir: str, settings: dict | None = None, description: str = "") -> Corpus:
        index_dir = os.path.abspath(os.path.expanduser(index_dir))
        if not os.path.exists(os.path.join(index_dir, "meta.jsonl")):
            raise ValueError(f"{index_dir} has no meta.jsonl -- not a MAST index store")
        slug = self._new_name(name)
        c = Corpus(name=slug, root=os.path.join(self.dir, slug), kind="registered", index_dir=index_dir,
                   settings=dict(settings or {}), description=description)
        c.save()
        return c

    def find_by_index(self, index_dir: str) -> Corpus | None:
        index_dir = os.path.abspath(index_dir)
        return next((c for c in self.all() if os.path.abspath(c.index_dir) == index_dir), None)

    def autodiscover_indicmast(self, env_file: str) -> Corpus | None:
        """Register the converted Indic-MAST store (indexes.env, written by
        `python -m mast_indic.ingest.indicmast`) once, if it exists."""
        if not os.path.exists(env_file):
            return None
        from dotenv import dotenv_values

        vals = {k: v for k, v in dotenv_values(env_file).items() if v}
        index_dir = vals.get("MAST_INDEX_DIR")
        if not index_dir or not os.path.exists(os.path.join(index_dir, "meta.jsonl")):
            return None
        if self.find_by_index(index_dir):
            return None
        settings = {k: v for k, v in vals.items() if k != "MAST_INDEX_DIR"}
        name = "indic-mast"
        n = 2
        while os.path.exists(os.path.join(self.dir, name)):
            name, n = f"indic-mast-{n}", n + 1
        return self.register(name, index_dir, settings,
                             description="Prebuilt ArkaAcharya/IndicMAST_Indexes (converted)")
