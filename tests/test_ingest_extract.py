"""Ingestion parsing, pre-filter, GDACS rule extraction and event de-duplication (no network)."""
import json
from pathlib import Path

import pytest

from src import db
from src.extract import EventType, cluster_events, events_from_gdacs, store_events, DisruptionEvent
from src.graph import LocationResolver, load_network
from src.ingest import PreFilter, article_id, parse_gdacs_rss, store

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def resolver():
    return LocationResolver(load_network())


@pytest.fixture
def conn(tmp_path):
    c = db.connect(tmp_path / "t.db")
    yield c
    c.close()


def gdelt(title, url=None, published="2026-12-09T10:00:00+00:00", domain="example.com"):
    url = url or f"https://{domain}/{abs(hash(title))}"
    return {"id": article_id(url), "source": "gdelt", "url": url, "title": title, "body": None, "domain": domain,
            "language": "English", "source_country": None, "published_at": published, "raw_json": "{}"}


def test_parse_gdacs_fixture():
    items = parse_gdacs_rss((FIX / "gdacs_sample.xml").read_text())
    assert len(items) == 2
    tc = json.loads(items[0]["raw_json"])
    assert tc["eventtype"] == "TC" and tc["alertlevel"] == "Orange"
    assert float(tc["lat"]) == 22.1 and float(tc["long"]) == 114.5
    assert items[0]["published_at"].startswith("2026-12-08T06:00")
    eq = json.loads(items[1]["raw_json"])          # georss:point form
    assert float(eq["lat"]) == -60.5


def test_gdacs_prefilter_uses_distance(resolver):
    items = parse_gdacs_rss((FIX / "gdacs_sample.xml").read_text())
    pf = PreFilter(resolver)
    ok_tc, why_tc = pf.check(items[0])
    ok_eq, _ = pf.check(items[1])
    assert ok_tc and "HKHKG" in why_tc
    assert not ok_eq


@pytest.mark.parametrize("title,expected", [
    ("Dockworkers strike shuts Port of Antwerp for second day", True),
    ("Cyclone forces closure of Chennai port", True),
    ("Typhoon disrupts Kaohsiung terminals", True),
    ("Houthi attack on container ship in Red Sea", True),
    ("Fire breaks out at Jebel Ali warehouse", True),
    ("Pitcher strikes out 12 in season opener", False),          # no logistics context
    ("Port authority announces record container volumes", False),  # no disruption keyword
    ("Restaurant fire in downtown Chicago", False),
])
def test_news_prefilter(resolver, title, expected):
    ok, _ = PreFilter(resolver).check(gdelt(title))
    assert ok is expected


def test_store_marks_near_duplicate_titles(conn, resolver):
    pf = PreFilter(resolver)
    items = [gdelt("Dockworkers strike shuts Port of Antwerp - Reuters", domain="a.com"),
             gdelt("Dockworkers strike shuts port of Antwerp - Lloyd's List", domain="b.com"),
             gdelt("Dockworkers strike shuts Port of Antwerp - Reuters", domain="a.com")]   # same URL? no: new url
    items[2]["url"], items[2]["id"] = items[0]["url"], items[0]["id"]                     # exact re-fetch
    st = store(conn, items, pf)
    assert st["new"] == 2 and st["duplicates"] == 1


def test_gdacs_rule_event(conn, resolver):
    items = parse_gdacs_rss((FIX / "gdacs_sample.xml").read_text())
    evs = events_from_gdacs(items[0])
    assert len(evs) == 1
    e = evs[0]
    assert e.event_type is EventType.tropical_cyclone and e.severity == 4 and e.confidence == 0.6
    assert e.expected_duration_days >= 3 and e.source_url.startswith("https://www.gdacs.org")


def _ev(article_id, loc, etype="strike", published="2026-12-09T10:00:00+00:00", conf=0.6, sev=3, url=None):
    return DisruptionEvent(event_type=etype, location_name=loc, lat=None, lon=None, affected_entities=[],
                           severity=sev, expected_duration_days=2, confidence=conf, evidence="...",
                           source_url=url or f"https://x/{article_id}", published_at=published,
                           article_id=article_id, extractor="test")


def test_cluster_merges_same_incident_from_two_outlets(conn, resolver):
    pf = PreFilter(resolver)
    a1 = gdelt("Strike halts Antwerp port", domain="a.com", published="2026-12-09T08:00:00+00:00")
    a2 = gdelt("Antwerp dock strike enters day two", domain="b.com", published="2026-12-10T09:00:00+00:00")
    a3 = gdelt("Strike at Port of Santos", domain="c.com", published="2026-12-10T09:00:00+00:00")
    store(conn, [a1, a2, a3], pf)
    store_events(conn, [_ev(a1["id"], "Port of Antwerp", published=a1["published_at"], conf=0.6, sev=3)], resolver)
    store_events(conn, [_ev(a2["id"], "Antwerp", published=a2["published_at"], conf=0.7, sev=4)], resolver)
    store_events(conn, [_ev(a3["id"], "Santos", published=a3["published_at"])], resolver)
    n = cluster_events(conn)
    assert n == 2
    k = conn.execute("SELECT * FROM event_clusters WHERE node_ids LIKE '%BEANR%'").fetchone()
    assert k["n_sources"] == 2 and k["severity"] == 4
    assert abs(k["confidence"] - (1 - 0.4 * 0.3)) < 1e-6     # noisy-OR over independent outlets


def test_cluster_keeps_distant_reports_separate(conn, resolver):
    pf = PreFilter(resolver)
    a1 = gdelt("Strike halts Antwerp port", domain="a.com", published="2026-12-01T08:00:00+00:00")
    a2 = gdelt("New strike hits Antwerp port", domain="b.com", published="2026-12-09T08:00:00+00:00")
    store(conn, [a1, a2], pf)
    store_events(conn, [_ev(a1["id"], "Antwerp", published=a1["published_at"])], resolver)
    store_events(conn, [_ev(a2["id"], "Antwerp", published=a2["published_at"])], resolver)
    assert cluster_events(conn) == 2
