#!/usr/bin/env python3
"""Side-by-side numbers for two result files, e.g. the Lab 3 hand loop and the Lab 4 graph:

    uv run compare.py ../../chapter-03/lab03/results-hosted-good.csv results-graph-hosted.csv
"""
import csv, sys
from pathlib import Path

GRADED = ("PASS", "FAIL", "UNGROUNDED")


def stats(path: Path) -> dict:
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit(f"{path} has no rows")
    n = len(rows)
    g = [r for r in rows if r["verdict"] in GRADED]
    avg = lambda k: sum(float(r[k]) for r in rows) / n
    return {"runs": n, "pass rate": f"{sum(r['verdict'] == 'PASS' for r in g) / len(g):.0%}" if g else "n/a",
            "steps / run": f"{avg('steps'):.1f}", "tool calls / run": f"{avg('tool_calls'):.1f}",
            "tokens in / run": f"{avg('tokens_in'):.0f}", "tokens out / run": f"{avg('tokens_out'):.0f}",
            "$ / run": f"{avg('cost'):.5f}", "seconds / run": f"{avg('seconds'):.1f}",
            "non-final stops": str(sum(r["stop"] != "final" for r in rows))}


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    a, b = Path(sys.argv[1]), Path(sys.argv[2])
    sa, sb = stats(a), stats(b)
    w = max(len(a.name), len(b.name), 12)
    print(f"{'':<18}{a.name:>{w + 2}}{b.name:>{w + 2}}")
    for k in sa:
        print(f"{k:<18}{sa[k]:>{w + 2}}{sb[k]:>{w + 2}}")
    if sa["runs"] != sb["runs"]:
        print("\nNote: different numbers of runs (for example --repeat 3 vs 1). Compare rates, not totals.")


if __name__ == "__main__":
    main()
