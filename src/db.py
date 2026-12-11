"""SQLite storage: raw articles cache, LLM extractions, resolved events and event clusters."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS articles (
    id              TEXT PRIMARY KEY,   -- sha1(url)
    source          TEXT NOT NULL,      -- 'gdelt' | 'gdacs'
    url             TEXT NOT NULL,
    title           TEXT,
    body            TEXT,               -- description / text if available
    domain          TEXT,
    language        TEXT,
    source_country  TEXT,
    published_at    TEXT,               -- ISO-8601 UTC
    ingested_at     TEXT NOT NULL,      -- ISO-8601 UTC, first time we saw it
    raw_json        TEXT,               -- raw record from the source
    passed_prefilter INTEGER,           -- 1/0
    prefilter_reason TEXT,
    dup_of          TEXT                -- id of the article this near-duplicates
);
CREATE INDEX IF NOT EXISTS idx_articles_pub ON articles(published_at);

CREATE TABLE IF NOT EXISTS extractions (
    article_id      TEXT PRIMARY KEY REFERENCES articles(id),
    provider        TEXT,
    model           TEXT,
    extracted_at    TEXT,
    latency_ms      INTEGER,
    input_tokens    INTEGER,
    output_tokens   INTEGER,
    cost_usd        REAL,
    is_disruption   INTEGER,
    n_events        INTEGER,
    raw_output      TEXT,
    error           TEXT
);

CREATE TABLE IF NOT EXISTS events (
    id                      TEXT PRIMARY KEY,   -- article_id:index
    article_id              TEXT REFERENCES articles(id),
    event_type              TEXT,
    location_name           TEXT,
    lat                     REAL,
    lon                     REAL,
    affected_entities       TEXT,               -- JSON list
    severity                INTEGER,
    expected_duration_days  REAL,
    confidence              REAL,
    evidence                TEXT,
    source_url              TEXT,
    published_at            TEXT,
    extractor               TEXT,               -- 'llm:<model>' | 'gdacs-rules'
    created_at              TEXT,
    cluster_id              TEXT
);

CREATE TABLE IF NOT EXISTS event_nodes (
    event_id     TEXT REFERENCES events(id),
    node_id      TEXT,
    method       TEXT,     -- alias_exact | alias_fuzzy | alias_contained | geo_radius
    score        REAL,
    distance_km  REAL,
    PRIMARY KEY (event_id, node_id)
);

CREATE TABLE IF NOT EXISTS event_clusters (
    id                      TEXT PRIMARY KEY,
    event_type              TEXT,
    node_ids                TEXT,     -- JSON list
    location_name           TEXT,
    lat                     REAL,
    lon                     REAL,
    severity                INTEGER,
    confidence              REAL,
    expected_duration_days  REAL,
    first_published_at      TEXT,
    last_published_at       TEXT,
    n_sources               INTEGER,
    source_urls             TEXT,     -- JSON list
    event_ids               TEXT,     -- JSON list
    created_at              TEXT
);

CREATE TABLE IF NOT EXISTS pipeline_runs (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at   TEXT NOT NULL,
    finished_at  TEXT,
    mode         TEXT,      -- 'backfill' | 'watch'
    lookback_days REAL,
    stats        TEXT       -- JSON
);

CREATE TABLE IF NOT EXISTS alerts (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    target_id           TEXT NOT NULL,   -- lane / product / port / chokepoint id
    target_type         TEXT NOT NULL,
    level               TEXT NOT NULL,   -- MEDIUM | HIGH
    score               REAL,
    cluster_id          TEXT,            -- top driver
    first_published_at  TEXT,            -- earliest source article of the driving cluster
    alerted_at          TEXT NOT NULL,
    explanation         TEXT,
    UNIQUE (target_id, level, cluster_id)
);
"""


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def connect(path: Path | str | None = None) -> sqlite3.Connection:
    path = Path(path or config.DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    return conn


@contextmanager
def session(path: Path | str | None = None):
    conn = connect(path)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()
