"""Loads the agents' system prompts from `skills/<name>/SKILL.md`.

Each role's prompt lives in its own Markdown file, so prompts can be read,
diffed and edited without touching Python:

    ---
    name: interact-executor
    description: "what this role does"
    used_by: "where it's called from"
    ---

    <the system prompt, verbatim>

`load_skill(name)` returns the body (everything after the frontmatter and the
blank line that follows it), exactly as written -- trailing newline included.
Files are read once per process and cached.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache

SKILLS_DIR = os.path.join(os.path.dirname(__file__), "skills")


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    used_by: str
    prompt: str
    path: str


def _parse_value(raw: str) -> str:
    raw = raw.strip()
    if raw.startswith('"'):
        return json.loads(raw)
    return raw


@lru_cache(maxsize=None)
def get_skill(name: str) -> Skill:
    path = os.path.join(SKILLS_DIR, name, "SKILL.md")
    with open(path, encoding="utf-8") as f:
        text = f.read()
    if not text.startswith("---\n"):
        raise ValueError(f"{path}: missing '---' frontmatter")
    head, sep, body = text[4:].partition("\n---\n")
    if not sep:
        raise ValueError(f"{path}: unterminated frontmatter")
    meta = {}
    for line in head.splitlines():
        key, _, value = line.partition(":")
        if key.strip():
            meta[key.strip()] = _parse_value(value)
    if meta.get("name") != name:
        raise ValueError(f"{path}: frontmatter name {meta.get('name')!r} != directory {name!r}")
    if body.startswith("\n"):
        body = body[1:]
    return Skill(name=name, description=meta.get("description", ""),
                 used_by=meta.get("used_by", ""), prompt=body, path=path)


def load_skill(name: str) -> str:
    """The system prompt text of skill `name`."""
    return get_skill(name).prompt


def list_skills() -> list[str]:
    return sorted(d for d in os.listdir(SKILLS_DIR) if os.path.exists(os.path.join(SKILLS_DIR, d, "SKILL.md")))


def save_skill(name: str, prompt: str, description: str | None = None, used_by: str | None = None) -> Skill:
    """Rewrite `skills/<name>/SKILL.md` (frontmatter kept unless overridden)
    and drop the cache so the next `load_skill` sees it."""
    old = get_skill(name)
    head = (f"---\nname: {name}\n"
            f"description: {json.dumps(old.description if description is None else description, ensure_ascii=False)}\n"
            f"used_by: {json.dumps(old.used_by if used_by is None else used_by, ensure_ascii=False)}\n---\n\n")
    with open(old.path, "w", encoding="utf-8") as f:
        f.write(head + prompt)
    get_skill.cache_clear()
    return get_skill(name)
