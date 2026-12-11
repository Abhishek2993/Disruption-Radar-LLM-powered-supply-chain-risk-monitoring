"""Ingest the last N days of news (GDELT 2.0 DOC API) and hazard alerts (GDACS RSS).

Raw records are cached in SQLite (`articles` table). A cheap keyword + network-proximity
pre-filter runs here so that only plausible supply-chain items ever reach the LLM.

    python -m src.ingest                 # last 7 days, both sources
    python -m src.ingest --days 2 --source gdacs
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime

import requests
from rapidfuzz import fuzz

from . import config, db
from .graph import LocationResolver, load_network

log = logging.getLogger("ingest")

_DISRUPTION_RE = re.compile(r"\b(?:" + "|".join(config.DISRUPTION_PATTERNS) + r")\b", re.I)
_CONTEXT_RE = re.compile(r"\b(?:" + "|".join(config.CONTEXT_PATTERNS) + r")\b", re.I)

# GDELT full-text queries. Several focused queries recall far more relevant items than one
# broad query (which mostly returns geopolitics). OR-blocks are ANDed; GDELT does not allow
# nested OR blocks, and phrases must be quoted. Each is ANDed with sourcelang:english.
GDELT_QUERIES = {
    "labour": '("port strike" OR "dock strike" OR dockworkers OR longshoremen OR "port workers" OR "truckers strike")',
    "closure": '("port closed" OR "port closure" OR "port shut" OR "terminal closed" OR "suspended operations" OR "halted operations") (port OR terminal OR shipping)',
    "congestion": '("port congestion" OR "vessel queue" OR "berthing delays" OR "container backlog" OR "waiting time" OR "yard congestion")',
    "chokepoints": '("Suez Canal" OR "Panama Canal" OR "Red Sea" OR "Strait of Hormuz" OR "Bab el-Mandeb" OR "Strait of Malacca" OR "Taiwan Strait") (shipping OR vessels OR tanker OR transit OR diverted)',
    "weather": '(typhoon OR cyclone OR hurricane OR storm OR flooding) (port OR shipping OR vessels OR terminal)',
    "vessel_incident": '("container ship" OR "cargo ship" OR tanker OR "bulk carrier" OR "car carrier") (fire OR explosion OR attack OR grounded OR collision OR seized OR sank)',
    "sanctions": '(sanctions OR embargo OR "export ban" OR blockade) (shipping OR tanker OR cargo OR freight OR port)',
}
def article_id(url: str) -> str:
    return hashlib.sha1(url.encode("utf-8")).hexdigest()[:16]


def _session() -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = config.HTTP_USER_AGENT
    return s


# ------------------------------------------------------------------------------ GDELT
def _gdelt_ts(dt: datetime) -> str:
    return dt.strftime("%Y%m%d%H%M%S")


def _parse_gdelt_seendate(s: str) -> str | None:
    # e.g. "20261209T143000Z"
    try:
        return datetime.strptime(s, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc).isoformat()
    except (TypeError, ValueError):
        return None


class _GdeltClient:
    """Rate-limited GDELT DOC client with retry/backoff on 429 and transport errors."""

    def __init__(self, session: requests.Session | None = None, max_tries: int = 5,
                 time_budget_s: float | None = None):
        self.s = session or _session()
        self.max_tries = max_tries
        self.deadline = time.monotonic() + time_budget_s if time_budget_s else None
        self._last = 0.0
        self.calls = 0

    def artlist(self, query: str, t0: datetime, t1: datetime) -> list[dict] | None:
        params = {"query": f"{query} sourcelang:english", "mode": "ArtList", "format": "json", "sort": "DateDesc",
                  "maxrecords": config.GDELT_MAX_RECORDS, "startdatetime": _gdelt_ts(t0), "enddatetime": _gdelt_ts(t1)}
        backoff = 10.0
        for attempt in range(1, self.max_tries + 1):
            wait = config.GDELT_MIN_INTERVAL_S - (time.monotonic() - self._last)
            if self.out_of_time(max(wait, 0)):
                return None
            if wait > 0:
                time.sleep(wait)
            try:
                r = self.s.get(config.GDELT_DOC_API, params=params, timeout=60)
                self._last = time.monotonic()      # measured from the end of the previous call
                self.calls += 1
                if r.status_code == 429 or r.status_code >= 500:
                    delay = float(r.headers.get("Retry-After") or backoff)
                    log.info("GDELT %s (attempt %d); retrying in %.0fs", r.status_code, attempt, delay)
                    if self.out_of_time(delay):
                        return None
                    time.sleep(delay)
                    backoff *= 2
                    continue
                r.raise_for_status()
                try:
                    return r.json().get("articles", []) or []
                except ValueError:
                    # GDELT returns plain-text errors (e.g. query syntax) with HTTP 200
                    log.warning("GDELT non-JSON response for query %r: %s", query[:60], r.text[:200])
                    return None
            except requests.RequestException as e:
                self._last = time.monotonic()
                log.info("GDELT transport error (attempt %d): %s; retrying in %.0fs", attempt, e, backoff)
                if self.out_of_time(backoff):
                    return None
                time.sleep(backoff)
                backoff *= 2
        log.warning("GDELT gave up after %d attempts for %s..%s", self.max_tries, t0, t1)
        return None

    def out_of_time(self, upcoming_wait: float = 0.0) -> bool:
        if self.deadline is not None and time.monotonic() + upcoming_wait > self.deadline:
            log.warning("GDELT time budget used up; skipping the rest of this run's queries")
            return True
        return False


def _gdelt_record(a: dict, query_name: str) -> dict | None:
    url = a.get("url")
    if not url:
        return None
    a = {**a, "query": query_name}
    return {"id": article_id(url), "source": "gdelt", "url": url, "title": (a.get("title") or "").strip(),
            "body": None, "domain": a.get("domain"), "language": a.get("language"),
            "source_country": a.get("sourcecountry"),
            "published_at": _parse_gdelt_seendate(a.get("seendate")), "raw_json": json.dumps(a)}


def fetch_gdelt(days: float = config.LOOKBACK_DAYS, queries: dict[str, str] | None = None,
                min_window_hours: float = 6.0, session: requests.Session | None = None,
                time_budget_s: float | None = None) -> list[dict]:
    """Run each query over the whole lookback window; if a call hits the 250-record cap,
    split that window in half (down to `min_window_hours`) so nothing is silently dropped.
    `time_budget_s` bounds the total time spent (incl. back-off), for live polling."""
    client = _GdeltClient(session, time_budget_s=time_budget_s)
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=days)
    out: dict[str, dict] = {}
    for name, q in (queries or GDELT_QUERIES).items():
        stack = [(start, end)]
        n_q = 0
        while stack and not (client.deadline and client.out_of_time()):
            t0, t1 = stack.pop()
            arts = client.artlist(q, t0, t1)
            if arts is None:
                continue
            if len(arts) >= config.GDELT_MAX_RECORDS and (t1 - t0) > timedelta(hours=2 * min_window_hours):
                mid = t0 + (t1 - t0) / 2
                stack += [(t0, mid), (mid, t1)]
                continue
            if len(arts) >= config.GDELT_MAX_RECORDS:
                log.warning("GDELT %s: %s..%s still capped at %d", name, t0, t1, len(arts))
            for a in arts:
                rec = _gdelt_record(a, name)
                if rec and rec["id"] not in out:
                    out[rec["id"]] = rec
                    n_q += 1
        log.info("GDELT query %-15s -> %4d new articles", name, n_q)
    log.info("GDELT: %d unique articles from %d API calls", len(out), client.calls)
    return list(out.values())


# ------------------------------------------------------------------------------ GDACS
def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag.split(":")[-1]


def _gdacs_item_to_dict(item: ET.Element) -> dict:
    """Flatten an RSS <item>, ignoring XML namespaces (gdacs:, geo:, georss:)."""
    d: dict = {}
    for child in item:
        name = _local(child.tag)
        if name == "Point":            # <geo:Point><geo:lat/><geo:long/></geo:Point>
            for c in child:
                d[_local(c.tag)] = (c.text or "").strip()
            continue
        text = (child.text or "").strip()
        if child.attrib and not text:
            d[name] = dict(child.attrib)
        elif name in d:                  # repeated tags -> keep first
            continue
        else:
            d[name] = text
            if child.attrib:
                d[name + "_attrs"] = dict(child.attrib)
    if "point" in d and ("lat" not in d or "long" not in d):   # <georss:point>lat lon</georss:point>
        try:
            lat, lon = d["point"].split()[:2]
            d.setdefault("lat", lat)
            d.setdefault("long", lon)
        except ValueError:
            pass
    return d


def _rfc822_to_iso(s: str | None) -> str | None:
    if not s:
        return None
    try:
        dt = parsedate_to_datetime(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    except (TypeError, ValueError):
        return None


def parse_gdacs_rss(xml_text: str) -> list[dict]:
    root = ET.fromstring(xml_text)
    out = []
    for item in root.iter():
        if _local(item.tag) != "item":
            continue
        d = _gdacs_item_to_dict(item)
        url = d.get("link") or d.get("guid")
        if not url:
            continue
        out.append({
            "id": article_id(url), "source": "gdacs", "url": url, "title": d.get("title", ""),
            "body": d.get("description"), "domain": "gdacs.org", "language": "english",
            "source_country": d.get("country"),
            "published_at": _rfc822_to_iso(d.get("pubDate")) or _rfc822_to_iso(d.get("fromdate")),
            "raw_json": json.dumps(d),
        })
    return out


def fetch_gdacs(days: int = config.LOOKBACK_DAYS, session: requests.Session | None = None) -> list[dict]:
    s = session or _session()
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    for url in config.GDACS_FEEDS:
        try:
            r = s.get(url, timeout=60)
            r.raise_for_status()
            items = parse_gdacs_rss(r.text)
            log.info("GDACS %s: %d items", url, len(items))
            break
        except (requests.RequestException, ET.ParseError) as e:
            log.warning("GDACS feed %s failed: %s", url, e)
    else:
        return []
    return [i for i in items if not i["published_at"] or datetime.fromisoformat(i["published_at"]) >= cutoff]


# ------------------------------------------------------------------------------ pre-filter
class PreFilter:
    """Decides which raw items are worth an LLM call.

    GDELT: title must contain a disruption keyword AND (a logistics word OR a known
    port/chokepoint name). GDACS: the hazard's coordinates must be within reach of a
    network node (cyclone 400 km, quake 250 km, ...). Everything else is cached but skipped.
    """

    GDACS_TYPES = {"TC": "tropical_cyclone", "FL": "flood", "EQ": "earthquake", "DR": "weather_other",
                   "VO": "other", "WF": "fire_explosion", "TS": "other"}

    def __init__(self, resolver: LocationResolver):
        self.resolver = resolver
        names = sorted({a for n in resolver.nodes.values() for a in [n["name"], *n["aliases"]] if len(a) >= 4},
                       key=len, reverse=True)
        self._place_re = re.compile(r"\b(?:" + "|".join(re.escape(n) for n in names) + r")\b", re.I)

    def check(self, art: dict) -> tuple[bool, str]:
        if art["source"] == "gdacs":
            raw = json.loads(art["raw_json"] or "{}")
            try:
                lat, lon = float(raw.get("lat")), float(raw.get("long"))
            except (TypeError, ValueError):
                return False, "gdacs: no coordinates"
            etype = self.GDACS_TYPES.get(raw.get("eventtype", ""), "other")
            hits = self.resolver.by_coords(lat, lon, etype)
            if not hits:
                return False, f"gdacs: no network node within reach ({etype})"
            return True, "gdacs: near " + ",".join(h.node_id for h in hits[:5])
        title = art.get("title") or ""
        m = _DISRUPTION_RE.search(title)
        if not m:
            return False, "no disruption keyword in title"
        ctx = _CONTEXT_RE.search(title) or self._place_re.search(title)
        if not ctx:
            return False, f"keyword '{m.group(0)}' but no logistics context/place"
        return True, f"keyword '{m.group(0)}' + context '{ctx.group(0)}'"


def _norm_title(t: str) -> str:
    t = re.sub(r"\s+[-|–]\s+[^-|–]{2,40}$", "", t or "")     # strip " - Publisher Name"
    return re.sub(r"[^a-z0-9 ]+", "", t.lower()).strip()


# ------------------------------------------------------------------------------ store
def store(conn, items: list[dict], prefilter: PreFilter) -> dict:
    """Insert new items (by URL hash), apply pre-filter, mark near-duplicate titles."""
    now = db.utcnow_iso()
    stats = {"fetched": len(items), "new": 0, "passed_prefilter": 0, "duplicates": 0}
    # titles already in the DB from the lookback window, for near-duplicate detection
    recent = [(r["id"], _norm_title(r["title"])) for r in conn.execute(
        "SELECT id, title FROM articles WHERE source='gdelt' AND passed_prefilter=1 AND dup_of IS NULL")]
    for it in items:
        if conn.execute("SELECT 1 FROM articles WHERE id=?", (it["id"],)).fetchone():
            continue
        ok, reason = prefilter.check(it)
        dup_of = None
        if ok and it["source"] == "gdelt":
            nt = _norm_title(it["title"])
            for rid, rt in recent:
                if nt and rt and fuzz.ratio(nt, rt) >= 92:
                    dup_of = rid
                    break
            if dup_of is None:
                recent.append((it["id"], nt))
        conn.execute(
            """INSERT INTO articles (id, source, url, title, body, domain, language, source_country,
                   published_at, ingested_at, raw_json, passed_prefilter, prefilter_reason, dup_of)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (it["id"], it["source"], it["url"], it["title"], it["body"], it["domain"], it["language"],
             it["source_country"], it["published_at"], now, it["raw_json"], int(ok), reason, dup_of))
        stats["new"] += 1
        stats["passed_prefilter"] += int(ok and dup_of is None)
        stats["duplicates"] += int(dup_of is not None)
    return stats


def run(days: float = config.LOOKBACK_DAYS, sources: tuple[str, ...] = ("gdelt", "gdacs"), db_path=None,
        gdelt_time_budget_s: float | None = None) -> dict:
    net = load_network()
    pf = PreFilter(LocationResolver(net))
    results = {}
    with db.session(db_path) as conn:
        if "gdacs" in sources:
            results["gdacs"] = store(conn, fetch_gdacs(days), pf)
            conn.commit()
        if "gdelt" in sources:
            results["gdelt"] = store(conn, fetch_gdelt(days, time_budget_s=gdelt_time_budget_s), pf)
    return results


def refilter(db_path=None) -> dict:
    """Re-apply the (possibly updated) pre-filter to every cached article. Existing
    extractions are kept; newly passing articles become pending for extraction."""
    pf = PreFilter(LocationResolver(load_network()))
    changed = {"now_pass": 0, "now_fail": 0}
    with db.session(db_path) as conn:
        for r in conn.execute("SELECT * FROM articles").fetchall():
            ok, reason = pf.check(dict(r))
            if int(ok) != (r["passed_prefilter"] or 0):
                changed["now_pass" if ok else "now_fail"] += 1
            conn.execute("UPDATE articles SET passed_prefilter=?, prefilter_reason=? WHERE id=?",
                         (int(ok), reason, r["id"]))
    return changed


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=float, default=config.LOOKBACK_DAYS)
    ap.add_argument("--source", choices=["gdelt", "gdacs", "all"], default="all")
    ap.add_argument("--refilter", action="store_true", help="re-apply the pre-filter to cached articles and exit")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    if args.refilter:
        print(refilter())
        return
    sources = ("gdelt", "gdacs") if args.source == "all" else (args.source,)
    for src, st in run(args.days, sources).items():
        print(f"{src:6s} fetched={st['fetched']:5d} new={st['new']:5d} "
              f"passed_prefilter={st['passed_prefilter']:4d} near_duplicates={st['duplicates']:4d}")


if __name__ == "__main__":
    main()
