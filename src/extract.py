"""LLM extraction of supply-chain disruption events, location resolution and de-duplication.

* News articles (GDELT) -> LLM (Anthropic Claude, or a local Ollama model) -> strict JSON
  validated with Pydantic.
* Hazard alerts (GDACS) are already structured, so they are converted with fixed rules (no
  LLM call: cheaper, and more accurate than asking a model to re-read coordinates).
* Every event is resolved to port/chokepoint nodes of the supply graph, then events reported
  by several articles are merged into clusters.

    python -m src.extract --limit 40          # extract up to 40 pending articles
    python -m src.extract --show              # print extracted events
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import statistics
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path

import requests
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from rapidfuzz import fuzz

from . import config, db
from .graph import LocationResolver, NodeMatch, load_network

log = logging.getLogger("extract")


# ============================================================================ schema
class EventType(str, Enum):
    strike = "strike"
    congestion = "congestion"
    closure = "closure"
    blockade_or_attack = "blockade_or_attack"
    fire_explosion = "fire_explosion"
    vessel_accident = "vessel_accident"
    tropical_cyclone = "tropical_cyclone"
    flood = "flood"
    earthquake = "earthquake"
    weather_other = "weather_other"
    sanctions_trade_restriction = "sanctions_trade_restriction"
    other = "other"


class ExtractedEvent(BaseModel):
    """What the LLM returns for each event (all fields required; nullable where noted)."""
    model_config = ConfigDict(extra="forbid")

    event_type: EventType
    location_name: str = Field(description="Most specific port, canal, strait or city affected, as named in the text")
    lat: float | None = Field(ge=-90, le=90, description="Approximate latitude, or null if not inferable")
    lon: float | None = Field(ge=-180, le=180, description="Approximate longitude, or null if not inferable")
    affected_entities: list[str] = Field(description="Named ports, terminals, carriers, canals, companies or commodities")
    severity: int = Field(ge=1, le=5, description="1 minor ... 5 severe, see rubric")
    expected_duration_days: float | None = Field(ge=0, description="Expected duration from publication, or null")
    confidence: float = Field(ge=0, le=1, description="Confidence this is a real, current disruption as stated")
    evidence: str = Field(description="Short quote (<= 25 words) from the input supporting the event")


class ArticleExtraction(BaseModel):
    """Top-level LLM output for one article."""
    model_config = ConfigDict(extra="forbid")

    is_supply_chain_disruption: bool
    events: list[ExtractedEvent]


class DisruptionEvent(ExtractedEvent):
    """An extracted event plus provenance; this is what gets stored and scored.
    source_url / published_at come from the article metadata, not from the model."""
    source_url: str
    published_at: datetime | None
    article_id: str
    extractor: str


SYSTEM_PROMPT = """You extract maritime supply-chain disruption events from news headlines, article text and hazard alerts, for a risk-monitoring system that maps events onto ports, shipping lanes and chokepoints.

If the item is NOT about a current, imminent or recently ended disruption to ports, shipping lanes, canals/straits or cargo flows, return is_supply_chain_disruption=false and an empty events list. Typical negatives: sports "strikes"; military strikes unrelated to shipping; fires with no port, vessel, warehouse or cargo link; opinion pieces; historical retrospectives; stock-market or earnings news; general trade-policy commentary without a concrete measure; port expansion or investment news.

Otherwise return one event per distinct disruption (usually one). Fields:
- event_type, one of:
  strike: labour action by dockworkers, port staff, truckers, rail workers, customs, pilots or seafarers
  congestion: vessel queues, yard congestion, berth delays, backlogs
  closure: port, terminal, canal or strait closed, suspended or restricted, when no other type below describes the cause
  blockade_or_attack: military action, piracy, attacks on vessels, blockades, security threats to shipping
  fire_explosion: fire or explosion at a port, terminal, vessel or warehouse
  vessel_accident: grounding, collision, sinking, capsizing, lost containers
  tropical_cyclone: cyclone, typhoon or hurricane
  flood: flooding
  earthquake: earthquake or tsunami
  weather_other: drought or low water, storms, fog, ice, extreme heat
  sanctions_trade_restriction: sanctions, export bans, embargoes or tariffs that block or reroute cargo
  other: any other disruption to cargo flows
  Use the root cause: a strike that closes a port is "strike"; a typhoon that closes a port is "tropical_cyclone".
- location_name: the most specific port, canal, strait, sea area or city affected, as named in the text (e.g. "Port of Rotterdam", "Red Sea", "Chennai"). Use a country only if nothing finer is given.
- lat, lon: approximate decimal coordinates of that location if you can infer them from general geographic knowledge; otherwise null.
- affected_entities: named ports, terminals, carriers, canals, companies or commodities affected (may be empty).
- severity (integer 1-5):
  1 minor, local, hours of delay
  2 limited: a day or two of disruption at one facility
  3 significant: multi-day disruption at a major port, or partial restriction of a chokepoint
  4 major: closure of a major port, or sustained diversion of traffic away from a chokepoint
  5 severe: prolonged closure of a major chokepoint or a top-20 container port, with global ripple effects
- expected_duration_days: best estimate of how long the disruption lasts from publication; null if there is no basis.
- confidence (0-1): how sure you are that this is a real, current disruption with this location and type. Headline-only or vague items: at most 0.6. Forecasts and warnings: 0.3-0.6. Confirmed official reports: 0.8 or higher.
- evidence: a short quote (at most 25 words) from the input that supports the event.

Do not add events or facts the input does not support."""


def article_prompt(art: dict, max_body_chars: int = 3000) -> str:
    parts = [f"Source: {art.get('domain') or 'unknown'}",
             f"Published: {art.get('published_at') or 'unknown'}",
             f"Title: {art.get('title') or ''}"]
    if art.get("body"):
        parts.append("Text: " + art["body"][:max_body_chars])
    return "\n".join(parts)


# ============================================================================ extractors
@dataclass
class ExtractionOutcome:
    result: ArticleExtraction | None
    provider: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: int = 0
    raw: str = ""
    error: str | None = None


def price_usd(model: str, input_tokens: int, output_tokens: int,
              cache_write_tokens: int = 0, cache_read_tokens: int = 0) -> float:
    pin, pout = config.PRICES_PER_MTOK.get(model, (0.0, 0.0))
    return (input_tokens * pin + cache_write_tokens * pin * 1.25 + cache_read_tokens * pin * 0.1
            + output_tokens * pout) / 1e6


class AnthropicExtractor:
    provider = "anthropic"
    # Models that accept the server-side refusal fallback (re-runs a declined request on a
    # fallback model inside the same call).
    _FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2", "claude-fable-5-1", "claude-opus-5"}

    def __init__(self, model: str = config.ANTHROPIC_MODEL, effort: str = config.ANTHROPIC_EFFORT):
        import anthropic  # imported lazily so Ollama-only users don't need credentials
        self._anthropic = anthropic
        self.client = anthropic.Anthropic()
        self.model = model
        self.effort = effort

    def extract(self, art: dict) -> ExtractionOutcome:
        a = self._anthropic
        kwargs = dict(
            model=self.model,
            max_tokens=8000,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": article_prompt(art)}],
            output_format=ArticleExtraction,
            output_config={"effort": self.effort},
        )
        if self.model in self._FALLBACK_MODELS:
            kwargs.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        t0 = time.perf_counter()
        try:
            resp = self.client.beta.messages.parse(**kwargs)
        except ValidationError as e:
            return ExtractionOutcome(None, self.provider, self.model, latency_ms=_ms(t0), error=f"schema: {e}")
        except a.AuthenticationError as e:
            raise RuntimeError("Anthropic authentication failed - check ANTHROPIC_API_KEY") from e
        except a.APIStatusError as e:
            return ExtractionOutcome(None, self.provider, self.model, latency_ms=_ms(t0),
                                     error=f"api {e.status_code}: {e.message}")
        except a.APIConnectionError as e:
            return ExtractionOutcome(None, self.provider, self.model, latency_ms=_ms(t0), error=f"connection: {e}")
        u = resp.usage
        served_by = resp.model or self.model
        cost = price_usd(served_by, u.input_tokens, u.output_tokens,
                         getattr(u, "cache_creation_input_tokens", 0) or 0, getattr(u, "cache_read_input_tokens", 0) or 0)
        text = next((b.text for b in resp.content if b.type == "text"), "")
        out = ExtractionOutcome(resp.parsed_output, self.provider, served_by, u.input_tokens, u.output_tokens,
                                cost, _ms(t0), text)
        if resp.stop_reason == "refusal":
            out.result, out.error = None, "refusal"
        elif resp.stop_reason == "max_tokens":
            out.result, out.error = None, "max_tokens"
        return out


class OllamaExtractor:
    provider = "ollama"

    def __init__(self, model: str = config.OLLAMA_MODEL, host: str = config.OLLAMA_HOST):
        self.model, self.host = model, host.rstrip("/")

    def available(self) -> bool:
        try:
            r = requests.get(f"{self.host}/api/tags", timeout=2)
            return r.ok and any(m.get("name", "").startswith(self.model.split(":")[0]) for m in r.json().get("models", []))
        except requests.RequestException:
            return False

    def extract(self, art: dict) -> ExtractionOutcome:
        body = {
            "model": self.model, "stream": False, "options": {"temperature": 0},
            "format": ArticleExtraction.model_json_schema(),
            "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": article_prompt(art)}],
        }
        t0 = time.perf_counter()
        try:
            r = requests.post(f"{self.host}/api/chat", json=body, timeout=600)
            r.raise_for_status()
            data = r.json()
        except requests.RequestException as e:
            return ExtractionOutcome(None, self.provider, self.model, latency_ms=_ms(t0), error=f"ollama: {e}")
        raw = data.get("message", {}).get("content", "")
        out = ExtractionOutcome(None, self.provider, self.model, data.get("prompt_eval_count", 0),
                                data.get("eval_count", 0), 0.0, _ms(t0), raw)
        try:
            out.result = ArticleExtraction.model_validate_json(raw)
        except ValidationError as e:
            out.error = f"schema: {e.errors()[:3]}"
        return out


class FallbackExtractor:
    """Use the primary extractor; on an API/transport failure, retry with the secondary."""

    def __init__(self, primary, secondary):
        self.primary, self.secondary = primary, secondary
        self.provider, self.model = primary.provider, primary.model

    def extract(self, art: dict) -> ExtractionOutcome:
        out = self.primary.extract(art)
        if out.error and not out.error.startswith("schema"):
            log.warning("primary extractor failed (%s); falling back to %s", out.error, self.secondary.provider)
            return self.secondary.extract(art)
        return out


def _has_anthropic_credentials() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
                or (Path.home() / ".config" / "anthropic").exists())


def get_extractor(provider: str = config.LLM_PROVIDER):
    if provider == "anthropic":
        return AnthropicExtractor()
    if provider == "ollama":
        return OllamaExtractor()
    ollama = OllamaExtractor()
    if _has_anthropic_credentials():
        return FallbackExtractor(AnthropicExtractor(), ollama) if ollama.available() else AnthropicExtractor()
    if ollama.available():
        log.info("No Anthropic credentials found; using local Ollama model %s", ollama.model)
        return ollama
    raise RuntimeError("No LLM available: set ANTHROPIC_API_KEY (or run `ant auth login`), "
                       f"or start Ollama with `ollama pull {config.OLLAMA_MODEL}`.")


def _ms(t0: float) -> int:
    return int((time.perf_counter() - t0) * 1000)


# ============================================================================ GDACS rules
GDACS_TYPE = {"TC": EventType.tropical_cyclone, "FL": EventType.flood, "EQ": EventType.earthquake,
              "DR": EventType.weather_other, "WF": EventType.fire_explosion, "VO": EventType.other,
              "TS": EventType.earthquake}
# GDACS alert levels measure humanitarian impact, not port disruption. Map them to our 1-5
# severity and to a confidence that the hazard actually disrupts cargo flows. Tropical storms
# get +1 severity at Green because ports suspend operations even for modest storms.
GDACS_SEVERITY = {"green": 1, "orange": 3, "red": 4}
GDACS_CONFIDENCE = {"green": 0.3, "orange": 0.6, "red": 0.85}
GDACS_DEFAULT_DURATION = {EventType.tropical_cyclone: 3, EventType.flood: 5, EventType.earthquake: 3,
                          EventType.weather_other: 30, EventType.fire_explosion: 3, EventType.other: 3}


def events_from_gdacs(art: dict) -> list[DisruptionEvent]:
    raw = json.loads(art["raw_json"] or "{}")
    etype = GDACS_TYPE.get(raw.get("eventtype", ""), EventType.other)
    level = (raw.get("alertlevel") or "green").lower()
    try:
        lat, lon = float(raw["lat"]), float(raw["long"])
    except (KeyError, TypeError, ValueError):
        return []
    duration = GDACS_DEFAULT_DURATION.get(etype, 3)
    try:   # if the alert gives a validity window, use it (at least the default)
        f, t = datetime.fromisoformat(_rfc(raw.get("fromdate"))), datetime.fromisoformat(_rfc(raw.get("todate")))
        duration = max(duration, (t - f).days)
    except (TypeError, ValueError):
        pass
    country = raw.get("country") or ""
    return [DisruptionEvent(
        event_type=etype, location_name=country or art["title"], lat=lat, lon=lon,
        affected_entities=[c.strip() for c in country.split(",") if c.strip()],
        severity=min(5, GDACS_SEVERITY.get(level, 1) + (1 if etype is EventType.tropical_cyclone else 0)),
        expected_duration_days=float(duration),
        confidence=GDACS_CONFIDENCE.get(level, 0.3), evidence=art["title"][:200], source_url=art["url"],
        published_at=art["published_at"], article_id=art["id"], extractor="gdacs-rules")]


def _rfc(s):
    from email.utils import parsedate_to_datetime
    return parsedate_to_datetime(s).astimezone(timezone.utc).isoformat() if s else None


# ============================================================================ pipeline
def pending_articles(conn, limit: int | None = None, source: str | None = None) -> list[dict]:
    q = """SELECT a.* FROM articles a LEFT JOIN extractions e ON e.article_id = a.id
           WHERE a.passed_prefilter = 1 AND a.dup_of IS NULL
             AND (e.article_id IS NULL                       -- never extracted, or failed in transit:
                  OR e.error LIKE 'ollama:%' OR e.error LIKE 'api %' OR e.error LIKE 'connection:%')"""
    args: list = []
    if source:
        q += " AND a.source = ?"
        args.append(source)
    q += " ORDER BY a.published_at DESC"
    if limit:
        q += " LIMIT ?"
        args.append(limit)
    return [dict(r) for r in conn.execute(q, args)]


def store_events(conn, events: list[DisruptionEvent], resolver: LocationResolver) -> None:
    now = db.utcnow_iso()
    for i, ev in enumerate(events):
        eid = f"{ev.article_id}:{i}"
        conn.execute(
            """INSERT OR REPLACE INTO events (id, article_id, event_type, location_name, lat, lon, affected_entities,
                   severity, expected_duration_days, confidence, evidence, source_url, published_at, extractor, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (eid, ev.article_id, ev.event_type.value, ev.location_name, ev.lat, ev.lon,
             json.dumps(ev.affected_entities), ev.severity, ev.expected_duration_days, ev.confidence,
             ev.evidence, ev.source_url, ev.published_at.isoformat() if ev.published_at else None,
             ev.extractor, now))
        conn.execute("DELETE FROM event_nodes WHERE event_id=?", (eid,))
        for m in resolve_event(ev, resolver):
            conn.execute("INSERT INTO event_nodes VALUES (?,?,?,?,?)",
                         (eid, m.node_id, m.method, m.score, m.distance_km))


def resolve_event(ev: ExtractedEvent, resolver: LocationResolver) -> list[NodeMatch]:
    matches = resolver.resolve(ev.location_name, ev.lat, ev.lon, ev.event_type.value)
    if not matches:   # fall back to named entities, e.g. location "India" but entity "JNPT"
        for ent in ev.affected_entities:
            m = resolver.by_name(ent)
            if m:
                return [m]
    return matches


def clear_llm_extractions(conn) -> None:
    """Forget previous LLM output for news articles (e.g. to compare models)."""
    ids = "SELECT id FROM articles WHERE source='gdelt'"
    conn.execute(f"DELETE FROM event_nodes WHERE event_id IN (SELECT id FROM events WHERE article_id IN ({ids}))")
    conn.execute(f"DELETE FROM events WHERE article_id IN ({ids})")
    conn.execute(f"DELETE FROM extractions WHERE article_id IN ({ids})")


def extract_pending(limit: int | None = None, provider: str = config.LLM_PROVIDER,
                    budget_usd: float | None = None, db_path=None, redo: bool = False) -> dict:
    net = load_network()
    resolver = LocationResolver(net)
    stats = {"gdacs_events": 0, "llm_articles": 0, "llm_events": 0, "llm_errors": 0, "cost_usd": 0.0}
    with db.session(db_path) as conn:
        if redo:
            clear_llm_extractions(conn)
        # 1) GDACS alerts: rule-based, free
        for art in pending_articles(conn, source="gdacs"):
            evs = events_from_gdacs(art)
            store_events(conn, evs, resolver)
            conn.execute("INSERT OR REPLACE INTO extractions (article_id, provider, model, extracted_at, latency_ms,"
                         " input_tokens, output_tokens, cost_usd, is_disruption, n_events, raw_output, error)"
                         " VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                         (art["id"], "rules", "gdacs-rules", db.utcnow_iso(), 0, 0, 0, 0.0, int(bool(evs)),
                          len(evs), None, None if evs else "no coordinates"))
            stats["gdacs_events"] += len(evs)
        conn.commit()
        # 2) news: LLM
        arts = pending_articles(conn, limit=limit, source="gdelt")
        extractor = get_extractor(provider) if arts else None
        for art in arts:
            if budget_usd is not None and stats["cost_usd"] >= budget_usd:
                log.warning("budget of $%.2f reached; stopping", budget_usd)
                break
            out = extractor.extract(art)
            stats["llm_articles"] += 1
            stats["cost_usd"] += out.cost_usd
            evs: list[DisruptionEvent] = []
            if out.result and out.result.is_supply_chain_disruption:
                evs = [DisruptionEvent(**e.model_dump(), source_url=art["url"], published_at=art["published_at"],
                                       article_id=art["id"], extractor=f"llm:{out.model}")
                       for e in out.result.events]
            if out.error:
                stats["llm_errors"] += 1
                log.warning("extraction error for %s: %s", art["id"], out.error)
            store_events(conn, evs, resolver)
            conn.execute(
                "INSERT OR REPLACE INTO extractions VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (art["id"], out.provider, out.model, db.utcnow_iso(), out.latency_ms, out.input_tokens,
                 out.output_tokens, out.cost_usd, None if out.result is None else int(out.result.is_supply_chain_disruption),
                 len(evs), out.raw, out.error))
            conn.commit()
            stats["llm_events"] += len(evs)
            log.info("[%s] %d event(s) %5dms $%.4f | %s", out.model, len(evs), out.latency_ms, out.cost_usd,
                     (art["title"] or "")[:90])
        stats["clusters"] = cluster_events(conn)
    return stats


# ============================================================================ de-duplication
def cluster_events(conn, window_hours: float = 72.0) -> int:
    """Merge events describing the same incident.

    Two events merge if they have the same event_type, share a resolved graph node (or, if
    neither resolved, have near-identical location names), and were published within
    `window_hours` of the cluster's latest report. Cluster severity = max; confidence =
    noisy-OR over distinct source domains (independent corroboration), capped at 0.99.
    """
    rows = [dict(r) for r in conn.execute(
        """SELECT e.*, a.domain, GROUP_CONCAT(n.node_id) AS node_ids FROM events e
           JOIN articles a ON a.id = e.article_id LEFT JOIN event_nodes n ON n.event_id = e.id
           GROUP BY e.id ORDER BY e.published_at""")]
    clusters: list[dict] = []
    win = timedelta(hours=window_hours)
    for r in rows:
        nodes = set(filter(None, (r["node_ids"] or "").split(",")))
        ts = _dt(r["published_at"])
        target = None
        for c in reversed(clusters):
            if c["event_type"] != r["event_type"] or (ts and c["last"] and ts - c["last"] > win):
                continue
            if nodes and c["nodes"] & nodes:
                target = c
                break
            if not nodes and not c["nodes"] and fuzz.token_set_ratio(c["location_name"], r["location_name"] or "") >= 85:
                target = c
                break
        if target is None:
            target = {"id": "K_" + r["id"].replace(":", "_"), "event_type": r["event_type"], "nodes": set(),
                      "location_name": r["location_name"] or "", "events": [], "first": ts, "last": ts}
            clusters.append(target)
        target["events"].append(r)
        target["nodes"] |= nodes
        if ts and (target["last"] is None or ts > target["last"]):
            target["last"] = ts
    conn.execute("DELETE FROM event_clusters")
    now = db.utcnow_iso()
    for c in clusters:
        evs = c["events"]
        per_domain: dict[str, float] = {}
        for e in evs:
            per_domain[e["domain"] or e["source_url"]] = max(per_domain.get(e["domain"] or e["source_url"], 0), e["confidence"])
        miss = 1.0
        for p in per_domain.values():
            miss *= (1 - p)
        durations = [e["expected_duration_days"] for e in evs if e["expected_duration_days"] is not None]
        lats = [e["lat"] for e in evs if e["lat"] is not None]
        lons = [e["lon"] for e in evs if e["lon"] is not None]
        conn.execute("INSERT INTO event_clusters VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
            c["id"], c["event_type"], json.dumps(sorted(c["nodes"])), c["location_name"],
            statistics.mean(lats) if lats else None, statistics.mean(lons) if lons else None,
            max(e["severity"] for e in evs), round(min(0.99, 1 - miss), 3),
            statistics.median(durations) if durations else None,
            min(e["published_at"] for e in evs if e["published_at"]) if any(e["published_at"] for e in evs) else None,
            max(e["published_at"] for e in evs if e["published_at"]) if any(e["published_at"] for e in evs) else None,
            len(per_domain), json.dumps(sorted({e["source_url"] for e in evs})), json.dumps([e["id"] for e in evs]), now))
        conn.executemany("UPDATE events SET cluster_id=? WHERE id=?", [(c["id"], e["id"]) for e in evs])
    conn.commit()
    return len(clusters)


def _dt(s: str | None) -> datetime | None:
    if not s:
        return None
    d = datetime.fromisoformat(s)
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


# ============================================================================ CLI
def show(conn, n: int = 25) -> None:
    rows = conn.execute(
        """SELECT e.published_at, e.event_type, e.location_name, e.severity, e.confidence, e.expected_duration_days,
                  e.extractor, a.title, e.source_url, GROUP_CONCAT(n.node_id || '(' || n.method || ')', ' ') AS nodes
           FROM events e JOIN articles a ON a.id = e.article_id LEFT JOIN event_nodes n ON n.event_id = e.id
           GROUP BY e.id ORDER BY e.published_at DESC LIMIT ?""", (n,)).fetchall()
    for r in rows:
        print(f"{(r['published_at'] or '')[:16]}  {r['event_type']:<22} sev={r['severity']} conf={r['confidence']:.2f} "
              f"dur={r['expected_duration_days']}d  loc='{r['location_name']}' -> {r['nodes'] or 'UNRESOLVED'}\n"
              f"    {r['title'][:110]}\n    {r['source_url']}  [{r['extractor']}]")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=None, help="max news articles to send to the LLM")
    ap.add_argument("--provider", default=config.LLM_PROVIDER, choices=["auto", "anthropic", "ollama"])
    ap.add_argument("--budget-usd", type=float, default=None, help="stop once LLM spend reaches this")
    ap.add_argument("--show", action="store_true", help="only print stored events")
    ap.add_argument("--redo", action="store_true", help="discard previous LLM extractions and re-run")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    if args.show:
        with db.session() as conn:
            show(conn)
        return
    st = extract_pending(args.limit, args.provider, args.budget_usd, redo=args.redo)
    print(json.dumps(st, indent=1))


if __name__ == "__main__":
    main()
