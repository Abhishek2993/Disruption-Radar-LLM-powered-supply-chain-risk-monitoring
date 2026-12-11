"""One command for the whole pipeline: ingest -> pre-filter -> extract -> resolve -> dedupe -> score.

    python -m src.pipeline                          # backfill the last 7 days, both sources
    python -m src.pipeline --limit 50 --budget-usd 1.00
    python -m src.pipeline --provider ollama        # run fully local
    python -m src.pipeline --watch 15 --days 0.1    # live mode: poll every 15 min (used for latency)
"""
from __future__ import annotations

import argparse
import json
import logging
import time

from . import config, db, extract, ingest

log = logging.getLogger("pipeline")


def run_once(days: float, sources: tuple[str, ...], skip_ingest: bool, limit: int | None, provider: str,
             budget_usd: float | None, mode: str = "backfill", db_path=None) -> dict:
    with db.session(db_path) as conn:
        run_id = conn.execute("INSERT INTO pipeline_runs (started_at, mode, lookback_days) VALUES (?,?,?)",
                              (db.utcnow_iso(), mode, days)).lastrowid
    stats: dict = {}
    if not skip_ingest:
        # live polling must not spend the whole interval waiting out GDELT rate limits
        budget = 300 if days <= 0.5 else None
        stats["ingest"] = ingest.run(days, sources, db_path, gdelt_time_budget_s=budget)
    stats["extract"] = extract.extract_pending(limit, provider, budget_usd, db_path)
    from . import risk  # imported here so ingestion/extraction work even while scoring is being changed
    t0 = time.perf_counter()
    stats["risk"] = risk.score_and_alert(db_path=db_path)
    stats["risk"]["scoring_ms"] = round((time.perf_counter() - t0) * 1000)
    with db.session(db_path) as conn:
        conn.execute("UPDATE pipeline_runs SET finished_at=?, stats=? WHERE id=?",
                     (db.utcnow_iso(), json.dumps(stats), run_id))
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=float, default=config.LOOKBACK_DAYS)
    ap.add_argument("--source", choices=["gdelt", "gdacs", "all"], default="all")
    ap.add_argument("--skip-ingest", action="store_true", help="only process already-cached articles")
    ap.add_argument("--limit", type=int, default=None, help="max news articles sent to the LLM this run")
    ap.add_argument("--provider", default=config.LLM_PROVIDER, choices=["auto", "anthropic", "ollama"])
    ap.add_argument("--budget-usd", type=float, default=None, help="stop LLM calls once spend reaches this")
    ap.add_argument("--watch", type=float, default=None, metavar="MIN",
                    help="keep running, polling every MIN minutes (live mode)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    sources = ("gdelt", "gdacs") if args.source == "all" else (args.source,)
    while True:
        t0 = time.time()
        stats = run_once(args.days, sources, args.skip_ingest, args.limit, args.provider, args.budget_usd,
                         mode="watch" if args.watch else "backfill")
        print(json.dumps(stats), flush=True)
        if not args.watch:
            break
        time.sleep(max(0.0, args.watch * 60 - (time.time() - t0)))


if __name__ == "__main__":
    main()
