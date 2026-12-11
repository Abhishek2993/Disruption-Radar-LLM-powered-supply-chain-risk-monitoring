"""Freeze the evaluation sample: 50 distinct GDELT headlines from the article cache.

    python -m eval.build_set            # writes eval/labels.csv with empty gold columns

Selection is deterministic: near-identical headlines are collapsed (syndicated copies), then
articles are ordered by their id (a hash of the URL, i.e. effectively random) and the first 50
are taken. The sample is NOT restricted to articles that passed the keyword pre-filter, so the
evaluation also measures what the pre-filter throws away.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

from src import db
from src.ingest import _norm_title

OUT = Path(__file__).with_name("labels.csv")
FIELDS = ["article_id", "published_at", "domain", "title", "url", "passed_prefilter",
          "gold_is_disruption", "gold_event_type", "gold_location_name", "gold_node", "notes", "reviewed"]


def main(n: int = 50) -> None:
    if OUT.exists() and "--force" not in sys.argv:
        sys.exit(f"{OUT} exists (use --force to overwrite and lose labels)")
    with db.session() as conn:
        rows = [dict(r) for r in conn.execute(
            "SELECT id, published_at, domain, title, url, passed_prefilter FROM articles "
            "WHERE source='gdelt' AND title IS NOT NULL ORDER BY id")]
    seen, picked = set(), []
    for r in rows:
        key = _norm_title(r["title"])[:60]
        if key in seen:
            continue
        seen.add(key)
        picked.append(r)
        if len(picked) == n:
            break
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        for r in picked:
            w.writerow({"article_id": r["id"], "published_at": r["published_at"], "domain": r["domain"],
                        "title": r["title"], "url": r["url"], "passed_prefilter": r["passed_prefilter"],
                        "reviewed": 0})
    print(f"wrote {len(picked)} rows to {OUT}")


if __name__ == "__main__":
    main()
