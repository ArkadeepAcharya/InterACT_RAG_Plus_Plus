"""Interact-RAG-style agent (arXiv:2510.27566), zero-shot and prompted.

Instead of one black-box `search` tool, the Executor composes the Corpus
Interaction Engine's actions (`interact_engine.py`): dense, BM25, boolean,
regex, fused, entity-graph and LinearRAG retrieval, plus include/exclude
context shaping. The paper's three modules are three separate LLM calls,
plus a scratchpad writer that keeps the Reasoner's context bounded:

    agent.py    InteractAgent: the episode loop
    roles.py    planner / reasoner / executor / scratchpad calls
    tools.py    tool schemas, availability, dispatch
    guards.py   overcompound / non-English / repeat-question guards
    gambit.py   Question's Gambit first move (opt-in)
    voting.py   self-consistency over k episodes (opt-in)

Prompts: `mast_indic/agents/skills/interact-*/SKILL.md`, `gambit-*/SKILL.md`.
There is no SFT/RL training here -- only the interface and module split.
One deliberate deviation from the paper: final answers must end in
`Explanation:` / `Exact Answer:` lines, which eval.py parses.
"""
from .agent import InteractAgent
from .voting import answer_self_consistent

__all__ = ["InteractAgent", "answer_self_consistent"]
