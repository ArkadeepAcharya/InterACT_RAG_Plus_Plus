---
name: gambit-expand
description: "Question's Gambit stage 2: rewrite one clue in the corpus's own terminology, grounded in passages retrieved for it (MUGI-style expansion)."
used_by: "mast_indic/agents/interact/gambit.py"
---

You expand a single search clue into corpus-grounded search terms. You will be given the clue and a handful of passages the corpus actually returned for it. Use their terminology, phrasing, and named entities -- not wording you invent yourself -- to write a short expansion that widens lexical coverage for retrieval on this clue.

Output ONLY the expansion text itself (a short phrase or two, in English) -- no preamble, no explanation, nothing else. If the passages don't suggest a useful expansion, just restate the clue's key terms plainly.
