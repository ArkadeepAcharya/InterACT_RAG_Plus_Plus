"""CLI: answer ad-hoc questions with the Interact agent and print the answers.

    python -m mast_indic.ask --language hi "question 1" "question 2"
    python -m mast_indic.ask --language hi --file questions.txt   # one per line

Full records (trace, retrieved docids) go to runs/{chat_model}/ask_{language}.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os

from .agents import InteractAgent
from .config import config
from .parallel import default_workers, imap_completed, per_thread
from .search import PPRGraph, SearchIndex


def final_answer(result: list[dict]) -> str:
    texts = [s["output"] for s in result if s.get("type") == "output_text" and s.get("output")]
    return texts[-1] if texts else "(no answer)"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("questions", nargs="*")
    parser.add_argument("--file", help="text file, one question per line")
    parser.add_argument("--language", default="hi")
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    questions = list(args.questions)
    if args.file:
        with open(args.file, encoding="utf-8") as f:
            questions += [line.strip() for line in f if line.strip()]
    if not questions:
        parser.error("no questions given")

    search_index = SearchIndex()
    ppr_graph = PPRGraph(search_index=search_index)
    get_agent = per_thread(lambda: InteractAgent(search_index=search_index, ppr_graph=ppr_graph))

    def run(item):
        i, q = item
        return i, q, get_agent().answer(f"ask-{i + 1}", q, language=args.language)

    out_dir = os.path.join(config.runs_dir, config.chat_model)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"ask_{args.language}.jsonl")
    done = []
    with open(out_path, "w", encoding="utf-8") as f:
        for i, q, r in imap_completed(run, list(enumerate(questions)), args.workers or default_workers(),
                                      desc="answering"):
            f.write(json.dumps({"query_id": r.query_id, "question": q, "answer": final_answer(r.result),
                                "error": r.error, "tool_call_counts": r.tool_call_counts,
                                "retrieved_docids": r.retrieved_docids, "result": r.result},
                               ensure_ascii=False) + "\n")
            done.append((i, q, r))

    for i, q, r in sorted(done, key=lambda t: t[0]):
        print(f"\n=== Q{i + 1}: {q}\n--- answer: {final_answer(r.result)}")
        if r.error:
            print(f"--- error: {r.error}")
        print(f"--- tools: {r.tool_call_counts}")
    print(f"\nfull traces -> {out_path}")


if __name__ == "__main__":
    main()
