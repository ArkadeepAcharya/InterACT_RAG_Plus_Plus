"""MAST-Indic control panel (Streamlit) for the Interact (InterACT-RAG) agent.

    streamlit run mast_indic/ui/app.py

Opens on the corpus list. Selecting a corpus loads all of it up front behind
a loading screen (passage store, query embedder, BM25, entity graph,
LinearRAG graph; see `loader.py`) before the QA view unlocks; loaded corpora
are shared by all browser sessions (at most MAST_UI_MAX_LOADED, default 2).

Tabs:
  Corpora -- every available corpus (uploaded ones and registered existing
             stores, e.g. the converted Indic-MAST store) with what's built;
             pick one, ingest a new one, or build/update the selected one
  Ask     -- run a question through the Interact agent on the loaded corpus
  Tools   -- which Interact tools the agent may use on the selected corpus
  Skills  -- the system prompts of the three Interact modules (Global-Planner,
             Adaptive-Reasoner, Executor), plus the supporting ones
  Config  -- global LLM / agent settings (saved to data/ui/settings.json)

Environment for everything run from here = `.env` + Config overrides + the
selected corpus's own settings (index dir, embedder, disabled tools), applied
to this process (`reload_config`) and to every ingest subprocess.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time

import streamlit as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from mast_indic.agents.skills import get_skill, save_skill  # noqa: E402
from mast_indic.config import INDIC_LANGUAGES, reload_config  # noqa: E402
from mast_indic.search import INTERACT_TOOLS  # noqa: E402
from mast_indic.ui.corpora import (  # noqa: E402
    RETRIEVAL_TOOLS, SNAPSHOT_KEYS, STAGES, TOOL_STAGES, Corpus, Registry,
)
from mast_indic.ui.loader import LoadedCorpus, LoadedStores, load_key  # noqa: E402

UI_DIR = os.environ.get("MAST_UI_DIR") or os.path.join(ROOT, "data", "ui")
SETTINGS_PATH = os.path.join(UI_DIR, "settings.json")
registry = Registry(os.path.join(UI_DIR, "corpora"))

# The Interact agent's three modules (InterACT-RAG) and the skills behind them.
MODULES = [
    ("Global-Planner", "interact-planner", "Decomposes the question into an investigation plan."),
    ("Adaptive-Reasoner", "interact-reasoner", "Reads the evidence each turn and decides the next step."),
    ("Executor", "interact-executor", "Turns the reasoner's instruction into tool calls, or the final answer."),
]
SUPPORTING_SKILLS = ["interact-scratchpad", "gambit-decompose", "gambit-expand", "gambit-rerank"]

# (env var, label, kind, help). kind: text | secret | int | float | bool | choice:a,b
CONFIG_FIELDS = {
    "Chat LLM": [
        ("OPENAI_BASE_URL", "Base URL", "text", "OpenAI-compatible /v1 endpoint"),
        ("OPENAI_API_KEY", "API key", "secret", ""),
        ("RITS_API_KEY", "RITS_API_KEY header", "secret", "Sent as an extra header when set"),
        ("MAST_CHAT_MODEL", "Chat model", "text", "Default for every role"),
        ("MAST_TEMPERATURE", "Temperature", "float", ""),
        ("MAST_REQUEST_TIMEOUT", "Request timeout (s)", "float", ""),
        ("MAST_REQUEST_MAX_RETRIES", "Max retries", "int", ""),
    ],
    "Per-module models (blank = chat model)": [
        ("MAST_PLANNER_MODEL", "Global-Planner", "text", ""),
        ("MAST_REASONER_MODEL", "Adaptive-Reasoner", "text", ""),
        ("MAST_EXECUTOR_MODEL", "Executor", "text", ""),
        ("MAST_SCRATCHPAD_MODEL", "Scratchpad", "text", ""),
        ("MAST_GRAPH_MODEL", "KG extraction (ingest)", "text", ""),
    ],
    "Agent": [
        ("MAST_MAX_TURNS", "Max turns", "int", ""),
        ("MAST_TOP_K", "Top-k hits per search", "int", ""),
        ("MAST_SELF_CONSISTENCY_K", "Self-consistency k", "int", ""),
        ("MAST_GAMBIT_ENABLED", "Question's Gambit", "bool", "Opening multi-clue retrieval move"),
        ("MAST_GAMBIT_MAX_CLUES", "Gambit max clues", "int", ""),
        ("MAST_DEBUG", "Debug logging", "bool", ""),
    ],
    "Defaults for new corpora (fixed per corpus once created)": [
        ("MAST_EMBED_BACKEND", "Embedding backend", "choice:api,local",
         "api = HTTP endpoint, local = sentence-transformers"),
        ("MAST_EMBED_BASE_URL", "Embedding base URL", "text", "api backend only"),
        ("MAST_EMBED_API_KEY", "Embedding API key", "secret", ""),
        ("MAST_EMBED_MODEL", "Embedding model", "text", "e.g. bge-m3:latest"),
        ("MAST_CHUNK_CHARS", "Chunk size (chars)", "int", ""),
        ("MAST_CHUNK_OVERLAP_CHARS", "Chunk overlap (chars)", "int", ""),
    ],
}
CORPUS_KEYS = {"MAST_INDEX_DIR", "MAST_CORPUS_DATASET", "MAST_DISABLED_TOOLS"}  # owned by the corpus now


# -- settings ---------------------------------------------------------------

def load_settings() -> dict:
    if os.path.exists(SETTINGS_PATH):
        with open(SETTINGS_PATH, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_settings(s: dict) -> None:
    os.makedirs(UI_DIR, exist_ok=True)
    with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
        json.dump(s, f, indent=1)


if "base_env" not in st.session_state:
    st.session_state.base_env = dict(os.environ)  # .env already loaded by config import

settings = load_settings()


def global_env() -> dict:
    env = dict(st.session_state.base_env)
    for k, v in settings.items():
        if k.startswith("UI_"):
            continue
        if v in ("", None):
            env.pop(k, None)
        else:
            env[k] = str(v)
    return env


def _migrate() -> None:
    """Older UI versions kept the corpus's index/tools in the global settings
    and had no corpus.json: move those onto the corpora."""
    env = global_env()
    for c in registry.all():
        if not os.path.exists(os.path.join(c.root, "corpus.json")):
            c.settings = {k: env[k] for k in SNAPSHOT_KEYS if env.get(k)}
            if c.name == settings.get("UI_ACTIVE_CORPUS") and settings.get("MAST_DISABLED_TOOLS"):
                c.disabled_tools = [t for t in settings["MAST_DISABLED_TOOLS"].split(",") if t]
            c.save()
    if any(k in settings for k in CORPUS_KEYS):
        for k in CORPUS_KEYS:
            settings.pop(k, None)
        save_settings(settings)


_migrate()
registry.autodiscover_indicmast(os.environ.get("MAST_UI_INDEXES_ENV") or os.path.join(ROOT, "indexes.env"))

@st.cache_resource
def loaded_stores() -> LoadedStores:
    """Process-wide: every browser session shares the loaded corpora."""
    return LoadedStores(int(os.environ.get("MAST_UI_MAX_LOADED", "2")))


stores = loaded_stores()

# Nothing is selected (or loaded) when the page first opens: you start at the
# corpus list. Selecting one loads it completely before the QA view unlocks.
active: Corpus | None = registry.get(st.session_state.get("selected"))


def apply_env(corpus: Corpus | None) -> dict:
    env = global_env()
    if corpus is not None:
        env.update(corpus.env_overrides())
    os.environ.clear()
    os.environ.update(env)
    reload_config()
    return env


env = apply_env(active)


def set_active(name: str | None) -> None:
    st.session_state["selected"] = name
    if name:
        settings["UI_LAST_CORPUS"] = name
        save_settings(settings)


def loadable(c: Corpus) -> bool:
    return c.stage_status()["dense"]


# -- page -------------------------------------------------------------------

st.set_page_config(page_title="MAST-Indic", layout="wide")
st.title("MAST-Indic · InterACT-RAG control panel")

loaded: LoadedCorpus | None = stores.get(load_key(active)) if active and loadable(active) else None

with st.sidebar:
    st.subheader("Selected corpus")
    if active:
        st.markdown(f"**{active.name}**" + (f"  \n{active.description}" if active.description else ""))
        built = active.stage_status()
        st.caption(" ".join(f"{'✅' if built[s] else '⬜'} {s}" for s in STAGES))
        st.caption(f"Embeddings: `{active.embed_model() or '?'}`")
        st.caption(f"Tools on: {len(active.enabled_tools())}/{len(TOOL_STAGES)}")
        if loaded:
            st.success(f"Loaded in {sum(loaded.timings.values()):.0f}s -- ready")
        elif not loadable(active):
            st.warning("Not loadable yet: build its dense stage in **Corpora**.")
        if st.button("Back to the corpus list"):
            set_active(None)
            st.rerun()
    else:
        st.info("Select a corpus in **Corpora**.")
    st.caption(f"Chat model: `{env.get('MAST_CHAT_MODEL', '?')}`")
    if stores.loaded():
        st.caption("In memory: " + ", ".join(f"`{x.name}`" for x in stores.loaded()))

# -- loading screen ---------------------------------------------------------
# A selected, loadable corpus that isn't in memory yet is loaded here, in
# full, before anything else renders -- no first-use loading mid-question.

if active and loadable(active) and loaded is None:
    st.subheader(f"Loading {active.name} …")
    st.caption("Everything the Interact agent can use is loaded now -- passage store, query embedder, BM25, "
               "entity graph, LinearRAG graph -- so questions don't wait on it later. Large stores take "
               "a few minutes and tens of GB of RAM.")
    key = load_key(active)
    if stores.is_loading(key):
        with st.spinner(f"{active.name} is being loaded by another session -- waiting for it…"):
            stores.load(active, lambda m, f: None)
    else:
        bar = st.progress(0.0, text="Starting…")
        log = st.empty()
        lines: list[str] = []

        def report(message: str, fraction: float) -> None:
            bar.progress(min(max(fraction, 0.0), 1.0), text=message)
            if lines and message.startswith(lines[-1].split(" -- ")[0]):
                lines[-1] = message
            else:
                lines.append(message)
            log.markdown("\n".join(f"- {x}" for x in lines))

        try:
            stores.load(active, report)
        except Exception as exc:  # noqa: BLE001 -- show it, don't leave a half-loaded corpus selected
            st.error(f"Loading {active.name} failed: {exc!r}")
            if st.button("Back to the corpus list", key="load-failed-back"):
                set_active(None)
                st.rerun()
            st.stop()
    st.rerun()

tab_corpora, tab_ask, tab_tools, tab_skills, tab_config = st.tabs(
    ["Corpora", "Ask", "Tools", "Skills", "Config"])


def run_ingest(args: list[str], run_env: dict) -> int:
    cmd = [sys.executable, "-u", "-m", "mast_indic.ingest", *args]
    st.caption("`" + " ".join(cmd[2:]) + "`")
    box = st.empty()
    lines: list[str] = []
    proc = subprocess.Popen(cmd, cwd=ROOT, env=run_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1)
    buf, last = "", 0.0
    for ch in iter(lambda: proc.stdout.read(1), ""):
        if ch in "\r\n":
            if buf.strip():
                if ch == "\r" and lines and lines[-1].split(":")[0] == buf.split(":")[0]:
                    lines[-1] = buf  # tqdm redraw
                else:
                    lines.append(buf)
            buf = ""
            if time.time() - last > 0.3:
                box.code("\n".join(lines[-40:]))
                last = time.time()
        else:
            buf += ch
    proc.wait()
    box.code("\n".join(lines[-40:] + ([buf] if buf else [])))
    return proc.returncode


# -- Corpora ----------------------------------------------------------------

with tab_corpora:
    all_corpora = registry.all()
    st.markdown(f"**{len(all_corpora)} {'corpus' if len(all_corpora) == 1 else 'corpora'} available.** "
                "Select one to work with it in **Tools**, **Skills** and **Ask**.")
    if all_corpora:
        hdr = st.columns([2.2, 1.1, 3.2, 1.1, 2.2, 1])
        for col, label in zip(hdr, ["Corpus", "Source", "Stages built", "Chunks", "Embeddings", ""]):
            col.markdown(f"**{label}**")
        for c in all_corpora:
            built = c.stage_status()
            row = st.columns([2.2, 1.1, 3.2, 1.1, 2.2, 1])
            row[0].markdown(f"{'▶ ' if active and c.name == active.name else ''}**{c.name}**"
                            + (f"  \n<small>{c.description}</small>" if c.description else ""),
                            unsafe_allow_html=True)
            row[1].write(c.kind)
            row[2].write(" ".join(f"{'✅' if built[s] else '⬜'}{s}" for s in STAGES))
            n = c.num_chunks()
            row[3].write(f"{n:,}" if n else "–")
            row[4].write(f"`{c.embed_model() or '?'}`")
            if active and c.name == active.name:
                row[5].write("selected")
            elif row[5].button("Select", key=f"select-{c.name}"):
                set_active(c.name)
                st.rerun()

    with st.expander("➕ Ingest a new corpus", expanded=not all_corpora):
        st.markdown("Upload a `.jsonl` corpus with one `{\"docid\", \"text\", \"url\"?}` object per line. "
                    "It's indexed with the embedding/chunk defaults from **Config** "
                    f"(now: `{env.get('MAST_EMBED_MODEL', '?')}`, "
                    f"{env.get('MAST_CHUNK_CHARS', 'default')} chars per chunk), fixed for this corpus.")
        up = st.file_uploader("Corpus file", type=["jsonl"])
        new_name = st.text_input("Corpus name", value=(os.path.splitext(up.name)[0] if up else ""),
                                 key="new-corpus-name")
        if up and st.button("Create corpus", type="primary"):
            rows, bad = [], 0
            for line in up.getvalue().decode("utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    assert isinstance(row, dict) and str(row.get("docid", "")) and isinstance(row.get("text"), str)
                    rows.append(line)
                except Exception:  # noqa: BLE001
                    bad += 1
            if not rows:
                st.error("No valid rows: each line needs a `docid` and a string `text`.")
            else:
                try:
                    c = registry.create_uploaded(new_name, rows, global_env())
                except ValueError as exc:
                    st.error(str(exc))
                else:
                    set_active(c.name)
                    st.success(f"Created `{c.name}` with {len(rows)} docs" +
                               (f" ({bad} invalid lines skipped)" if bad else "") +
                               " -- now build its index below.")
                    st.rerun()

    with st.expander("📂 Register an existing index store"):
        st.markdown("Point at a store built elsewhere (a directory with `meta.jsonl`, `embeddings.npy`, …), "
                    "e.g. the Indic-MAST store converted by `python -m mast_indic.ingest.indicmast` "
                    "(found automatically from `indexes.env`).")
        r1, r2 = st.columns([1, 3])
        reg_name = r1.text_input("Name", key="reg-name")
        reg_path = r2.text_input("Index directory", key="reg-path")
        if st.button("Register", disabled=not (reg_name.strip() and reg_path.strip())):
            try:
                c = registry.register(reg_name, reg_path)
            except ValueError as exc:
                st.error(str(exc))
            else:
                set_active(c.name)
                st.rerun()

    if active:
        st.divider()
        st.subheader(f"Selected: {active.name}")
        st.caption(f"Index: `{active.index_dir}`" +
                   (f"  \nCorpus file: `{active.corpus_path}`" if active.kind == "uploaded" else ""))
        built = active.stage_status()
        missing = [s for s in STAGES if not built[s]]
        if active.kind == "uploaded":
            st.markdown("**Build / update the index**" +
                        (f" -- still missing: {', '.join(missing)}" if missing else " -- every stage built"))
            c1, c2, c3, c4 = st.columns(4)
            stages = c1.multiselect("Stages", STAGES, default=missing or STAGES)
            fresh = c2.checkbox("Fresh (rebuild)", value=False)
            workers = c3.number_input("Workers", 1, 64, 4)
            limit = c4.number_input("Limit (0 = all)", 0, 10_000_000, 0)
            kg_import = st.text_input("Import an existing entity_graph.jsonl (optional; skips LLM KG extraction)")
            b1, b2, _ = st.columns([1, 1, 4])
            if b1.button("Run ingest", type="primary", disabled=not stages):
                args = [s for s in STAGES if s in stages] + ["--workers", str(workers)]
                if fresh:
                    args.append("--fresh")
                if limit:
                    args += ["--limit", str(limit)]
                if kg_import.strip():
                    args += ["--kg-import", kg_import.strip()]
                stores.invalidate(active.index_dir)  # its files are about to change
                code = run_ingest(args, env)
                (st.success if code == 0 else st.error)(f"ingest exited with code {code}")
                if code == 0 and loadable(active):
                    st.button("Load the updated index")  # any rerun shows the loading screen
            if b2.button("Status"):
                run_ingest(["status"], env)
        else:
            st.markdown("Registered store: built elsewhere, used as-is." +
                        (f" Missing stages: {', '.join(missing)}." if missing else ""))
            b1, b2, _ = st.columns([1, 1.4, 4])
            if b1.button("Status"):
                run_ingest(["status"], env)
            if b2.button("Remove from list"):  # only the registration; the store itself is left alone
                stores.invalidate(active.index_dir)
                shutil.rmtree(active.root)
                set_active(None)
                st.rerun()

# -- Tools ------------------------------------------------------------------

with tab_tools:
    if not active:
        st.info("Select a corpus in **Corpora** first.")
    else:
        st.markdown(f"Tools the Interact agent's **Executor** may call on **{active.name}**. "
                    "Switched-off tools are hidden from the model and refused if called anyway. "
                    "Tools whose index stage isn't built can't be switched on. Switching `graph_search` or "
                    "`linear_rag_search` reloads the corpus (their graphs are only loaded while they're on).")
        avail = active.tool_availability()
        descriptions = {t["function"]["name"]: t["function"]["description"] for t in INTERACT_TOOLS}
        with st.form("tools"):
            choice = {}
            for tool in TOOL_STAGES:
                c1, c2 = st.columns([1.3, 4])
                reason = avail[tool]
                choice[tool] = c1.toggle(tool, value=reason is None and tool not in active.disabled_tools,
                                         disabled=reason is not None, key=f"tool-{active.name}-{tool}")
                desc = descriptions.get(tool, "")
                c2.caption((f"⚠️ unavailable: {reason}. " if reason else "") +
                           desc[:280] + ("…" if len(desc) > 280 else ""))
            if st.form_submit_button("Save tools", type="primary"):
                on = [t for t, v in choice.items() if v and avail[t] is None]
                if not any(t in on for t in RETRIEVAL_TOOLS):
                    st.error("Keep at least one retrieval tool on.")
                else:
                    # Unavailable tools keep whatever they were set to, so they
                    # come back as before once their stage is built.
                    active.disabled_tools = [t for t in TOOL_STAGES if avail[t] is None and t not in on] + \
                                            [t for t in active.disabled_tools if avail.get(t) is not None]
                    active.save()
                    st.success(f"Saved for {active.name}.")
                    st.rerun()

# -- Skills -----------------------------------------------------------------


def render_skill(name: str) -> None:
    get_skill.cache_clear()
    skill = get_skill(name)
    st.caption(f"`{os.path.relpath(skill.path, ROOT)}` · used by {skill.used_by}")
    with st.form(f"skill-{name}"):
        desc = st.text_input("Description", value=skill.description)
        prompt = st.text_area("System prompt", value=skill.prompt, height=480)
        c1, c2 = st.columns([1, 5])
        save = c1.form_submit_button("Save", type="primary")
        revert = c2.form_submit_button("Revert to last commit")
    if save:
        save_skill(name, prompt if prompt.endswith("\n") else prompt + "\n", description=desc)
        st.success("Saved -- used from the next question on.")
    if revert:
        r = subprocess.run(["git", "checkout", "--", os.path.relpath(skill.path, ROOT)], cwd=ROOT,
                           capture_output=True, text=True)
        (st.success("Reverted.") if r.returncode == 0 else st.error(r.stderr))
        st.rerun()
    diff = subprocess.run(["git", "diff", "--stat", "--", os.path.relpath(skill.path, ROOT)], cwd=ROOT,
                          capture_output=True, text=True).stdout.strip()
    if diff:
        st.caption(f"Modified vs. git: {diff}")


with tab_skills:
    st.markdown("System prompts of the Interact agent's three modules. Edits apply to every corpus "
                "from the next question on.")
    for tab, (label, name, blurb) in zip(st.tabs([m[0] for m in MODULES]), MODULES):
        with tab:
            st.markdown(f"**{label}** -- {blurb}")
            render_skill(name)
    with st.expander("Supporting skills (scratchpad, Question's Gambit)"):
        sub = st.selectbox("Skill", SUPPORTING_SKILLS)
        render_skill(sub)

# -- Ask --------------------------------------------------------------------

with tab_ask:
    if not active:
        st.info("Select a corpus in **Corpora** -- it's loaded, then you can ask here.")
    elif not loadable(active):
        st.warning(f"**{active.name}** has no dense index yet -- build it in **Corpora**.")
    elif loaded is None:
        st.info(f"{active.name} isn't loaded yet.")
    else:
        st.markdown(f"Ask the Interact agent about **{active.name}**.")
        st.caption(f"Tools: {', '.join(active.enabled_tools())}" +
                   (f"  \n{'; '.join(loaded.notes)}" if loaded.notes else ""))
        c1, c2 = st.columns([5, 1])
        question = c1.text_area("Question (any language)", height=110)
        language = c2.selectbox("Language", INDIC_LANGUAGES, index=INDIC_LANGUAGES.index("hi"))
        # Not disabled while empty: a text_area only commits on blur, so a
        # disabled-until-typed button would swallow the first click.
        asked = st.button("Ask", type="primary")
        if asked and not question.strip():
            st.warning("Type a question first.")
        elif asked:
            busy = loaded.lock.locked()
            with st.spinner("Waiting for another session's question on this corpus…" if busy else "Thinking…"):
                with loaded.lock:
                    t0 = time.time()
                    res = loaded.agent.answer("ui", question.strip(), language)
            final = next((s["output"] for s in reversed(res.result) if s["type"] == "output_text"), None)
            st.subheader("Answer")
            if res.error:
                st.error(res.error)
            st.markdown(final or "_no final answer_")
            st.caption(f"{time.time() - t0:.1f}s · tool calls: {res.tool_call_counts} · "
                       f"docs retrieved: {sorted({d for ds in res.retrieved_docids for d in ds})}")
            st.subheader("Trace")
            for i, s in enumerate(res.result):
                title = s["type"] + (f" · {s['tool_name']}({s['arguments']})" if s.get("tool_name") else "")
                with st.expander(f"{i + 1}. {title[:160]}", expanded=s["type"] == "output_text"):
                    out = s.get("output") or ""
                    try:
                        st.json(json.loads(out))
                    except (json.JSONDecodeError, TypeError):
                        st.text(out)

# -- Config -----------------------------------------------------------------

with tab_config:
    st.markdown("Global settings; they override `.env`. Leave a field blank to fall back to `.env` / the "
                "default. The selected corpus's own index, embedder and tools still take precedence.")
    with st.form("config"):
        new = {}
        for section, fields in CONFIG_FIELDS.items():
            st.subheader(section)
            cols = st.columns(2)
            for i, (key, label, kind, help_) in enumerate(fields):
                col = cols[i % 2]
                current = settings.get(key, st.session_state.base_env.get(key, ""))
                label = f"{label}  ·  `{key}`"
                if kind == "bool":
                    new[key] = "true" if col.checkbox(label, value=str(current).lower() in ("1", "true", "yes", "on"),
                                                      help=help_ or None) else "false"
                elif kind.startswith("choice:"):
                    opts = kind.split(":", 1)[1].split(",")
                    new[key] = col.selectbox(label, opts, index=opts.index(current) if current in opts else 0,
                                             help=help_ or None)
                else:
                    new[key] = col.text_input(label, value=str(current), help=help_ or None,
                                              type="password" if kind == "secret" else "default").strip()
        if st.form_submit_button("Save config", type="primary"):
            errors = []
            for fields in CONFIG_FIELDS.values():
                for key, label, kind, _ in fields:
                    v = new[key]
                    try:
                        if v and kind == "int":
                            int(v)
                        elif v and kind == "float":
                            float(v)
                    except ValueError:
                        errors.append(f"{label}: expected a number, got {v!r}")
            if errors:
                st.error("\n".join(errors))
            else:
                base = st.session_state.base_env
                for k, v in new.items():
                    if v == base.get(k, ""):
                        settings.pop(k, None)  # same as .env -> don't duplicate it
                    else:
                        settings[k] = v
                save_settings(settings)
                st.success("Saved.")
                st.rerun()
    st.caption(f"Stored in `{os.path.relpath(SETTINGS_PATH, ROOT)}` (gitignored; secrets included -- keep it local).")
