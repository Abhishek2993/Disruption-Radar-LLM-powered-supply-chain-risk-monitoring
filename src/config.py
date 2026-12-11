"""Central configuration. Everything tunable lives here or in environment variables."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
NETWORK_DIR = DATA_DIR / "network"
DB_PATH = Path(os.environ.get("RADAR_DB", DATA_DIR / "radar.db"))

# ---- LLM -------------------------------------------------------------------
# provider: "anthropic", "ollama", or "auto" (Anthropic if credentials are set, else Ollama)
LLM_PROVIDER = os.environ.get("RADAR_LLM_PROVIDER", "auto")
ANTHROPIC_MODEL = os.environ.get("RADAR_ANTHROPIC_MODEL", "claude-haiku-5-5")
# Effort controls how much the model thinks; extraction is simple, so "low" keeps cost down.
ANTHROPIC_EFFORT = os.environ.get("RADAR_ANTHROPIC_EFFORT", "low")
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("RADAR_OLLAMA_MODEL", "qwen2.5:14b")

# USD per million tokens (input, output). Source: Anthropic pricing as of 2026-11.
# Update if prices change; cost reporting reads from here.
PRICES_PER_MTOK = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}

# ---- Ingestion ---------------------------------------------------------------
LOOKBACK_DAYS = int(os.environ.get("RADAR_LOOKBACK_DAYS", "7"))
GDELT_DOC_API = "https://api.gdeltproject.org/api/v2/doc/doc"
GDELT_MAX_RECORDS = 250          # API maximum per request
GDELT_MIN_INTERVAL_S = 6.0       # GDELT asks for <= 1 request every 5 seconds
GDACS_FEEDS = [
    "https://www.gdacs.org/xml/rss_7d.xml",
    "https://www.gdacs.org/xml/rss.xml",
]
HTTP_USER_AGENT = "disruption-radar/0.1 (research prototype)"

# Keyword pre-filter applied to article titles BEFORE any LLM call.
# Core list from the project brief, plus obvious inflections/synonyms.
DISRUPTION_PATTERNS = [
    r"strik\w*", r"walkouts?", r"port\s+shut\w*",
    r"canals?", r"cyclon\w*", r"typhoons?", r"hurricanes?", r"storms?", r"floods?\w*",
    r"earthquakes?", r"tsunami\w*", r"blockad\w*", r"blocked", r"clos(?:e|ed|es|ing|ure|ures)",
    r"shut\w*", r"suspend\w*", r"halt\w*", r"fires?", r"blaze", r"explosions?",
    r"congest\w*", r"backlogs?", r"sanction\w*", r"attack\w*", r"divert\w*", r"drought",
    r"grounded|grounding|aground|collision|capsiz\w*", r"explod\w*", r"seiz\w*", r"hijack\w*",
    r"sinks?|sank|sunk|sinking", r"disrupt\w*",
]
# Logistics context words; a title must also contain one of these OR a known port/chokepoint name.
CONTEXT_PATTERNS = [
    r"ports?", r"shipping", r"ships?", r"vessels?", r"containers?", r"cargo", r"freight",
    r"canals?", r"straits?", r"terminals?", r"harbou?rs?", r"maritime", r"logistics",
    r"supply\s+chains?", r"docks?", r"dockworkers?", r"longshore\w*", r"tankers?", r"carriers?",
    r"berths?", r"shipments?", r"seafarers?", r"red\s+sea", r"trade\s+routes?",
]

# ---- Location resolution -------------------------------------------------------
FUZZY_THRESHOLD = 90  # rapidfuzz score (0-100) for alias matching
# Max distance (km) from an event's coordinates to a port for it to count as affected,
# by event type. Chokepoints add their own 'extent_km' (they are long, not points).
GEO_RADIUS_KM = {
    "tropical_cyclone": 400,
    "flood": 150,
    "earthquake": 250,
    "weather_other": 200,
    "default": 75,
}

# ---- Risk scoring ------------------------------------------------------------
# Score thresholds for the HIGH / MEDIUM / LOW labels (scores are in [0, 1]).
RISK_LEVELS = [(0.40, "HIGH"), (0.15, "MEDIUM"), (0.03, "LOW")]
# Half-life of an event's signal when the extractor gave no expected duration.
RISK_DEFAULT_HALF_LIFE_DAYS = 3.0
# Events whose decayed signal is below this are treated as over.
RISK_MIN_SIGNAL = 0.01
