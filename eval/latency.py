"""Publish-to-alert latency, measured from the pipeline's own timestamps.

    python -m eval.latency

Only articles that appeared *while the pipeline was running in live mode* count: an article is
"live" if it was first ingested by a live run (lookback <= 12 h, e.g.
`python -m src.pipeline --watch 15 --days 0.1`) and was published after the first live run
started. Backfilled articles are excluded: their latency would only measure when we pressed run.

For each live article that produced an event we record
    source lag   = ingested_at - published_at   (polling interval + feed delay)
    processing   = event created_at - ingested_at  (LLM / rules, resolution, scoring)
    total        = event created_at - published_at
"published_at" is the source's own timestamp: GDELT's first-seen time for news and the RSS
pubDate for GDACS alerts. Risk scores are recomputed in the same run, right after extraction.
"""
from __future__ import annotations

import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path

from src import db

OUT = Path(__file__).parent / "results" / "latency.json"
LIVE_MAX_LOOKBACK_DAYS = 0.5


def _dt(s):
    d = datetime.fromisoformat(s)
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def _summ(xs: list[float]) -> dict:
    if not xs:
        return {"n": 0}
    xs = sorted(xs)
    return {"n": len(xs), "median_min": round(statistics.median(xs), 1),
            "p90_min": round(xs[math.ceil(0.9 * len(xs)) - 1], 1), "max_min": round(xs[-1], 1)}


def measure(db_path=None) -> dict:
    with db.session(db_path) as conn:
        runs = [dict(r) for r in conn.execute(
            "SELECT * FROM pipeline_runs WHERE lookback_days <= ? AND finished_at IS NOT NULL ORDER BY started_at",
            (LIVE_MAX_LOOKBACK_DAYS,))]
        if not runs:
            return {"error": "no completed live runs; run `python -m src.pipeline --watch 15 --days 0.1`"}
        t0 = runs[0]["started_at"]
        rows = [dict(r) for r in conn.execute(
            """SELECT a.source, a.published_at, a.ingested_at, MIN(e.created_at) AS created_at
               FROM articles a JOIN events e ON e.article_id = a.id
               WHERE a.published_at >= ? AND a.ingested_at >= ?
               GROUP BY a.id""", (t0, t0))]
        n_live_articles = conn.execute(
            "SELECT source, COUNT(*), SUM(passed_prefilter) FROM articles WHERE published_at >= ? AND ingested_at >= ? "
            "GROUP BY source", (t0, t0)).fetchall()
        alerts = [dict(r) for r in conn.execute(
            "SELECT * FROM alerts WHERE first_published_at >= ? AND alerted_at >= ?", (t0, t0))]
    out = {"live_since": t0, "live_runs": len(runs),
           "live_window_hours": round((_dt(runs[-1]["finished_at"]) - _dt(t0)).total_seconds() / 3600, 2),
           "live_articles": {r[0]: {"ingested": r[1], "passed_prefilter": r[2]} for r in n_live_articles},
           "run_duration_min": _summ([(_dt(r["finished_at"]) - _dt(r["started_at"])).total_seconds() / 60 for r in runs])}
    for src in ("gdelt", "gdacs", None):
        sel = [r for r in rows if src is None or r["source"] == src]
        key = src or "all"
        out[key] = {
            "source_lag": _summ([(_dt(r["ingested_at"]) - _dt(r["published_at"])).total_seconds() / 60 for r in sel]),
            "processing": _summ([(_dt(r["created_at"]) - _dt(r["ingested_at"])).total_seconds() / 60 for r in sel]),
            "publish_to_scored": _summ([(_dt(r["created_at"]) - _dt(r["published_at"])).total_seconds() / 60 for r in sel]),
        }
    out["alerts"] = _summ([(_dt(a["alerted_at"]) - _dt(a["first_published_at"])).total_seconds() / 60 for a in alerts])
    return out


def main():
    res = measure()
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
