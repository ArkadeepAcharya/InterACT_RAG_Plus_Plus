"""Report the real search-call cost of self-consistency runs (MAST_SELF_CONSISTENCY_K > 1).

eval.py's avg_tool_stats only sums each query's *winning* attempt's
tool_call_counts (the top-level `tool_call_counts` field written by
interact_runner.py). For a self-consistency run that undercounts the real
cost by close to a factor of k, since the k-1 losing episodes made real
tool calls too -- they just aren't reflected anywhere in eval.py's summary.

This script reads the `self_consistency.attempts` field directly (present
only on records made with MAST_SELF_CONSISTENCY_K > 1) and reports the true
total-across-k call counts per query and per tool, next to the winner-only
numbers eval.py already shows, so the two can be compared.

Usage:
    python scripts/self_consistency_cost_report.py runs/<model>/interact_hi.jsonl
    python scripts/self_consistency_cost_report.py runs/<model>/          # a directory of *.jsonl
    python scripts/self_consistency_cost_report.py runs/<model>/interact_hi.jsonl --per-query
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mast_indic.eval import load_predictions, resolve_prediction_files


def _sum_counts(counts_list: Iterable[Dict[str, int]]) -> Dict[str, int]:
    total: Dict[str, int] = defaultdict(int)
    for counts in counts_list:
        for tool, n in counts.items():
            total[tool] += n
    return dict(total)


def _total_calls(counts: Dict[str, int]) -> int:
    return sum(counts.values())


def report_file(path: Path, per_query: bool) -> None:
    records = load_predictions(path)
    sc_records = [r for r in records if "self_consistency" in r]
    if not sc_records:
        print(f"[{path.name}] no self-consistency records found (all k=1 runs?) -- skipping")
        return

    k = sc_records[0]["self_consistency"]["k"]
    n = len(sc_records)
    winner_totals: Dict[str, int] = defaultdict(int)
    true_totals: Dict[str, int] = defaultdict(int)
    winner_grand_total = 0
    true_grand_total = 0
    escalated_count = 0
    attempts_run_total = 0
    staged = "initial_k" in sc_records[0]["self_consistency"]

    rows = []
    for r in sc_records:
        sc = r["self_consistency"]
        attempts = sc["attempts"]
        winner_counts = attempts[sc["winner_index"]]["tool_call_counts"]
        true_counts = _sum_counts(a["tool_call_counts"] for a in attempts)

        for tool, count in winner_counts.items():
            winner_totals[tool] += count
        for tool, count in true_counts.items():
            true_totals[tool] += count
        winner_grand_total += _total_calls(winner_counts)
        true_grand_total += _total_calls(true_counts)
        attempts_run_total += len(attempts)
        if sc.get("escalated"):
            escalated_count += 1

        rows.append((r["query_id"], winner_counts, true_counts))

    print(f"\n[{path.name}] {n} self-consistency records, k={k}")
    if staged:
        initial_k = sc_records[0]["self_consistency"]["initial_k"]
        print(
            f"staged mode: initial_k={initial_k} -- escalated to full k on "
            f"{escalated_count}/{n} queries ({escalated_count / n * 100:.1f}%), "
            f"{attempts_run_total / n:.2f} episodes run per query on average (vs {k} unstaged)"
        )
    print(f"{'tool':<24}{'winner-only avg/query':>24}{'true total avg/query':>24}")
    for tool in sorted(set(winner_totals) | set(true_totals)):
        print(f"{tool:<24}{winner_totals[tool] / n:>24.2f}{true_totals[tool] / n:>24.2f}")
    winner_avg = winner_grand_total / n
    true_avg = true_grand_total / n
    print(f"{'TOTAL':<24}{winner_avg:>24.2f}{true_avg:>24.2f}")
    print(
        f"(true total is ~{true_avg / winner_avg:.2f}x the winner-only number eval.py reports "
        f"-- expected close to k={k} if the k episodes explore mostly independently)"
    )

    if per_query:
        print("\nper-query breakdown (true total across all k attempts):")
        for query_id, winner_counts, true_counts in rows:
            tools_str = ", ".join(f"{t}={true_counts.get(t, 0)}" for t in sorted(true_counts))
            print(
                f"  {query_id}: winner_total={_total_calls(winner_counts)} "
                f"true_total={_total_calls(true_counts)} [{tools_str}]"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("predictions", nargs="+", help="Run JSONL file(s), or directories containing them")
    parser.add_argument(
        "--per-query", action="store_true", help="Also print a per-query, per-tool breakdown"
    )
    args = parser.parse_args()

    for path in resolve_prediction_files(args.predictions):
        report_file(path, args.per_query)


if __name__ == "__main__":
    main()
