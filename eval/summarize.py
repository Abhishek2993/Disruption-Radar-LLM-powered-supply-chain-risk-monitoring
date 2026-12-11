"""Print a markdown comparison table of every model evaluated (reads eval/results/*.json).

    python -m eval.summarize
"""
from __future__ import annotations

import json
from pathlib import Path

RESULTS = Path(__file__).parent / "results"


def pct(x):
    return "n/a" if x is None else f"{x:.0%}"


def main():
    rows = []
    for p in sorted(RESULTS.glob("*.json")):
        if p.name == "latency.json":
            continue
        r = json.loads(p.read_text())
        d, t, l = r["detection"], r["event_type"], r["location"]
        cost = r["cost_usd_per_1000_articles"]
        rows.append(
            f"| `{r['model'].split('/')[-1]}` | {pct(d['precision'])} ({d['tp']}/{d['n_pred']}) | "
            f"{pct(d['recall'])} ({d['tp']}/{d['n_gold']}) | {pct(t['precision'])} ({t['tp']}/{t['n_pred']}) | "
            f"{pct(t['recall'])} ({t['tp_gold']}/{t['n_gold']}) | {pct(l['precision'])} ({l['tp']}/{l['n_pred']}) | "
            f"{pct(l['recall'])} ({l['tp_gold']}/{l['n_gold']}) | {r['latency_ms']['median'] / 1000:.1f} s | "
            f"{'$0 (local)' if not cost else f'${cost:.2f}'} |")
    print("| model | detection precision | detection recall | event_type precision | event_type recall | "
          "location precision | location recall | median latency / headline | API cost / 1,000 headlines |")
    print("|---|---|---|---|---|---|---|---|---|")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
