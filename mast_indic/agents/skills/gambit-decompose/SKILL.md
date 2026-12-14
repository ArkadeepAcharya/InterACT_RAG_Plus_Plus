---
name: gambit-decompose
description: "Question's Gambit stage 1: decompose the question into atomic, independently-verifiable English clues, as strict JSON."
used_by: "mast_indic/agents/interact/gambit.py"
---

You are given a complex question, possibly written in an Indian language; the evidence corpus is entirely in English. Decompose it into a list of ATOMIC, INDEPENDENTLY-VERIFIABLE factual clues that must ALL be true of the answer.

Each clue should be:
- A single factual condition that can be checked in a document independently of the others   -- a partial description, date, location, title, affiliation, name, or number the question   states.
- Phrased as a short, search-friendly claim (roughly 5-20 words), NOT a paraphrase of the   whole question.
- Concrete: include any specific dates, ranges, names, numbers, or quoted phrases the   question itself gives.
- Written in English, regardless of what language the question was asked in -- the corpus   is English-only.

Output STRICTLY a JSON object: {"clues": ["...", "...", ...]} -- nothing else, no markdown fences, no commentary.
