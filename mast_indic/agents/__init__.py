"""The search agents.

    agents/
      common.py        AgentResult, LLM client, shared single-tool loop
      skills.py        loads system prompts from skills/<name>/SKILL.md
      skills/          one SKILL.md per role (the prompts themselves)
      dense.py         SearchAgent        -- dense-only baseline
      exact.py         ExactSearchAgent   -- BM25-only baseline (+ planner)
      interact/        InteractAgent      -- Interact-RAG: planner / reasoner /
                                             executor / scratchpad (+ Question's
                                             Gambit, self-consistency voting)
"""
from .common import AgentResult
from .dense import SearchAgent
from .exact import ExactSearchAgent
from .interact import InteractAgent, answer_self_consistent

__all__ = ["AgentResult", "SearchAgent", "ExactSearchAgent", "InteractAgent", "answer_self_consistent"]
