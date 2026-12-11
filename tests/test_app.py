"""Dashboard smoke test: render app.py against a temporary database with one synthetic event."""
from datetime import datetime, timedelta, timezone

import pytest

from src import config, db, extract
from src.graph import LocationResolver, load_network

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest


@pytest.fixture
def tmp_db(tmp_path, monkeypatch):
    path = tmp_path / "radar.db"
    pub = (datetime.now(timezone.utc) - timedelta(hours=6)).replace(microsecond=0)
    with db.session(path) as conn:
        conn.execute("INSERT INTO articles (id, source, url, title, domain, published_at, ingested_at, passed_prefilter)"
                     " VALUES ('a1', 'gdelt', 'https://example.org/suez', 'Suez Canal closed after grounding',"
                     " 'example.org', ?, ?, 1)", (pub.isoformat(), db.utcnow_iso()))
        ev = extract.DisruptionEvent(event_type="vessel_accident", location_name="Suez Canal", lat=None, lon=None,
                                     affected_entities=["Suez Canal"], severity=5, expected_duration_days=5,
                                     confidence=0.9, evidence="Suez Canal closed", source_url="https://example.org/suez",
                                     published_at=pub, article_id="a1", extractor="test")
        extract.store_events(conn, [ev], LocationResolver(load_network()))
        extract.cluster_events(conn)
    monkeypatch.setattr(config, "DB_PATH", path)
    return path


def test_dashboard_renders_and_explains(tmp_db):
    at = AppTest.from_file("../app.py", default_timeout=60).run()
    assert not at.exception
    assert at.metric[0].value == "1"                                 # one active event
    assert any("Why is this at risk?" in h.value for h in at.subheader)
    why = [m.value for m in at.markdown if "risk (score" in m.value]
    assert why and "Suez Canal" in why[0] and "https://example.org/suez" in why[0]
