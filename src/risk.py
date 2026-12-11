"""Risk scoring and propagation over the supply network.

Model (all scores are in [0, 1]):

1. Event signal at a node
       r(event, node) = severity/5 x confidence x recency_decay x match_weight
   recency_decay = 0.5 ** (age_days / half_life), with half_life = the event's expected duration
   (clamped to 1-14 days, default 3) and age measured from the latest report of the event.
   match_weight = 1 when the location was resolved by name; for coordinate (radius) matches it
   falls linearly with distance, so a cyclone 350 km away counts less than one at the port.

2. Node risk (port / chokepoint): noisy-OR over events touching it
       R(node) = 1 - prod(1 - r_i)

3. Lane risk: noisy-OR over the lane's origin port, destination port and every chokepoint it
   passes through.

4. Product-line risk: share-weighted sum over its supply flows
       R(product) = sum_f share_f x R(lane_f)
   i.e. the expected fraction of that product's inbound volume on disrupted lanes.
   Supplier risk = max over the lanes it ships on; company risk = max over its product lines.

Every score keeps a list of `Driver`s (event -> node -> lane -> supplier flow) whose
contributions add up to the score, and every event keeps its source article URLs, so any
number on the dashboard can be traced back to the articles behind it.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

from . import config, db
from .graph import SupplyNetwork, load_network

LEVELS = config.RISK_LEVELS  # [(threshold, label), ...] highest first


def level_for(score: float) -> str:
    for thr, label in LEVELS:
        if score >= thr:
            return label
    return "NONE"


# ----------------------------------------------------------------------------- inputs
@dataclass
class Signal:
    """One de-duplicated event (cluster) with the graph nodes it touches."""
    cluster_id: str
    event_type: str
    location_name: str
    severity: int
    confidence: float
    expected_duration_days: float | None
    first_published_at: str | None
    last_published_at: str | None
    lat: float | None = None
    lon: float | None = None
    node_weights: dict[str, float] = field(default_factory=dict)   # node_id -> match weight
    match_info: dict[str, str] = field(default_factory=dict)       # node_id -> "alias_exact" / "geo 120 km"
    sources: list[dict] = field(default_factory=list)              # [{title, url, domain, published_at}]
    extractors: list[str] = field(default_factory=list)

    def half_life_days(self) -> float:
        d = self.expected_duration_days
        if d is None or d <= 0:
            return config.RISK_DEFAULT_HALF_LIFE_DAYS
        return min(max(d, 1.0), 14.0)

    def decay(self, as_of: datetime) -> float:
        ts = _dt(self.last_published_at) or _dt(self.first_published_at)
        if ts is None:
            return 1.0
        age = max(0.0, (as_of - ts).total_seconds() / 86400)
        return 0.5 ** (age / self.half_life_days())

    def base(self, as_of: datetime) -> float:
        return (self.severity / 5.0) * self.confidence * self.decay(as_of)


def match_weight(method: str, distance_km: float | None, reach_km: float) -> float:
    if method != "geo_radius" or distance_km is None or reach_km <= 0:
        return 1.0
    return max(0.25, 1.0 - distance_km / reach_km)


def load_signals(conn, net: SupplyNetwork | None = None) -> list[Signal]:
    net = net or load_network()
    extent = {n["id"]: n["extent_km"] for n in net.geo_nodes()}
    out = []
    for c in conn.execute("SELECT * FROM event_clusters ORDER BY first_published_at"):
        c = dict(c)
        ev_ids = json.loads(c["event_ids"])
        q = ",".join("?" * len(ev_ids))
        weights: dict[str, float] = {}
        info: dict[str, str] = {}
        for r in conn.execute(f"SELECT n.*, e.event_type FROM event_nodes n JOIN events e ON e.id = n.event_id "
                              f"WHERE n.event_id IN ({q})", ev_ids):
            reach = config.GEO_RADIUS_KM.get(r["event_type"], config.GEO_RADIUS_KM["default"]) + extent.get(r["node_id"], 0)
            w = match_weight(r["method"], r["distance_km"], reach)
            if w >= weights.get(r["node_id"], 0):
                weights[r["node_id"]] = w
                info[r["node_id"]] = (f"{r['distance_km']:.0f} km from event" if r["method"] == "geo_radius"
                                      else f"named ({r['method']})")
        sources = [dict(r) for r in conn.execute(
            f"SELECT a.title, a.url, a.domain, a.published_at, e.extractor FROM events e "
            f"JOIN articles a ON a.id = e.article_id WHERE e.id IN ({q}) ORDER BY a.published_at", ev_ids)]
        out.append(Signal(c["id"], c["event_type"], c["location_name"], c["severity"], c["confidence"],
                          c["expected_duration_days"], c["first_published_at"], c["last_published_at"],
                          c["lat"], c["lon"], weights, info,
                          [{k: s[k] for k in ("title", "url", "domain", "published_at")} for s in sources],
                          sorted({s["extractor"] for s in sources})))
    return out


# ----------------------------------------------------------------------------- outputs
@dataclass
class Driver:
    """One path by which an event contributes to a target's score."""
    cluster_id: str
    node_id: str
    node_role: str              # 'departs from' | 'arrives at' | 'passes through' | 'at'
    contribution: float
    lane_id: str | None = None
    supplier_id: str | None = None
    share: float | None = None


@dataclass
class TargetRisk:
    id: str
    type: str                   # port | chokepoint | lane | supplier | product | company
    name: str
    score: float
    level: str
    drivers: list[Driver] = field(default_factory=list)
    company_id: str | None = None


@dataclass
class RiskReport:
    as_of: str
    signals: dict[str, Signal]
    nodes: dict[str, TargetRisk]
    lanes: dict[str, TargetRisk]
    suppliers: dict[str, TargetRisk]
    products: dict[str, TargetRisk]
    companies: dict[str, TargetRisk]

    def all_targets(self) -> dict[str, TargetRisk]:
        return {**self.nodes, **self.lanes, **self.suppliers, **self.products, **self.companies}

    def ranked_products(self, min_level: str = "LOW") -> list[TargetRisk]:
        order = {"HIGH": 3, "MEDIUM": 2, "LOW": 1, "NONE": 0}
        return sorted((p for p in self.products.values() if order[p.level] >= order[min_level]),
                      key=lambda p: -p.score)


def _noisy_or(values) -> float:
    miss = 1.0
    for v in values:
        miss *= (1.0 - v)
    return 1.0 - miss


def _split(total: float, parts: list[tuple[Driver, float]]) -> list[Driver]:
    """Scale drivers so their contributions sum exactly to `total` (noisy-OR is not additive)."""
    s = sum(v for _, v in parts)
    if s <= 0:
        return []
    out = []
    for d, v in parts:
        d.contribution = total * v / s
        out.append(d)
    return sorted(out, key=lambda d: -d.contribution)


def compute(signals: list[Signal], net: SupplyNetwork, as_of: datetime | None = None,
            event_types: set[str] | None = None) -> RiskReport:
    as_of = as_of or datetime.now(timezone.utc)
    active: dict[str, Signal] = {}
    for s in signals:
        first = _dt(s.first_published_at)
        if first and first > as_of:
            continue                      # not yet reported at as_of
        if event_types and s.event_type not in event_types:
            continue
        if s.base(as_of) < config.RISK_MIN_SIGNAL:
            continue                      # decayed away
        active[s.cluster_id] = s

    # 1-2) node risk
    per_node: dict[str, list[tuple[str, float]]] = {}
    for s in active.values():
        b = s.base(as_of)
        for nid, w in s.node_weights.items():
            per_node.setdefault(nid, []).append((s.cluster_id, b * w))
    nodes: dict[str, TargetRisk] = {}
    for g in net.geo_nodes():
        contribs = per_node.get(g["id"], [])
        score = _noisy_or(v for _, v in contribs)
        drivers = _split(score, [(Driver(cid, g["id"], "at", 0.0), v) for cid, v in contribs])
        nodes[g["id"]] = TargetRisk(g["id"], g["type"], g["name"], score, level_for(score), drivers)

    # 3) lanes
    lanes: dict[str, TargetRisk] = {}
    for lane in net.lanes:
        members = [(lane["origin"], "departs from"), (lane["destination"], "arrives at"),
                   *[(c, "passes through") for c in lane["chokepoints"]]]
        parts = []
        for nid, role in members:
            for d in nodes[nid].drivers:
                parts.append((Driver(d.cluster_id, nid, role, 0.0, lane_id=lane["id"]), d.contribution))
        score = _noisy_or(nodes[nid].score for nid, _ in members)
        label = f'{net.node(lane["origin"])["name"]} -> {net.node(lane["destination"])["name"]}'
        lanes[lane["id"]] = TargetRisk(lane["id"], "lane", label, score, level_for(score), _split(score, parts))

    # 4) products, suppliers, companies
    products: dict[str, TargetRisk] = {}
    sup_parts: dict[str, list[TargetRisk]] = {}
    for pid, p in net.product_by_id.items():
        parts, score = [], 0.0
        for f in net.flows.loc[net.flows["product_id"] == pid].to_dict("records"):
            lr = lanes[f["lane_id"]]
            sup_parts.setdefault(f["supplier_id"], []).append(lr)
            score += f["share"] * lr.score
            for d in lr.drivers:
                parts.append((Driver(d.cluster_id, d.node_id, d.node_role, 0.0, lane_id=f["lane_id"],
                                     supplier_id=f["supplier_id"], share=f["share"]), f["share"] * d.contribution))
        products[pid] = TargetRisk(pid, "product", p["name"], score, level_for(score), _split(score, parts),
                                   company_id=p["company_id"])
    suppliers: dict[str, TargetRisk] = {}
    for sid, sup in net.supplier_by_id.items():
        lrs = sup_parts.get(sid, [])
        top = max(lrs, key=lambda l: l.score, default=None)
        score = top.score if top else 0.0
        drivers = [Driver(d.cluster_id, d.node_id, d.node_role, d.contribution, lane_id=d.lane_id, supplier_id=sid)
                   for d in (top.drivers if top else [])]
        suppliers[sid] = TargetRisk(sid, "supplier", sup["name"], score, level_for(score), drivers)
    companies: dict[str, TargetRisk] = {}
    for c in net.companies:
        prods = [products[p["id"]] for p in c["product_lines"]]
        top = max(prods, key=lambda p: p.score)
        companies[c["id"]] = TargetRisk(c["id"], "company", c["name"], top.score, top.level, top.drivers,
                                        company_id=c["id"])
    return RiskReport(as_of.isoformat(), active, nodes, lanes, suppliers, products, companies)


# ----------------------------------------------------------------------------- explanations
def _event_phrase(s: Signal) -> str:
    n = len(s.sources)
    first = s.sources[0] if s.sources else {}
    src = first.get("url", "")
    title = first.get("title") or ""
    return (f"{s.event_type.replace('_', ' ')} at {s.location_name or '?'}, severity {s.severity}/5, "
            f"confidence {s.confidence:.2f}, {n} source{'s' if n != 1 else ''}"
            + (f': "{title[:90]}" {src}' if src else ""))


def explain(t: TargetRisk, report: RiskReport, net: SupplyNetwork, max_drivers: int = 2) -> str:
    """One-line, human-readable reason for a target's risk score."""
    head = t.name
    if t.type == "product":
        head = f"{t.name} at {net.company_by_id[t.company_id]['name']}"
    if not t.drivers:
        return f"{head}: {t.level} risk (score {t.score:.2f}) - no active events on its routes"
    reasons = []
    seen = set()
    for d in t.drivers:
        key = (d.lane_id, d.node_id, d.cluster_id)
        if key in seen:
            continue
        seen.add(key)
        node_name = report.nodes[d.node_id].name
        s = report.signals[d.cluster_id]
        if d.lane_id:
            lane = net.lane_by_id[d.lane_id]
            o, de = net.node(lane["origin"])["name"], net.node(lane["destination"])["name"]
            share = f" ({d.share:.0%} of supply, from {net.supplier_by_id[d.supplier_id]['name']})" if d.share else ""
            reasons.append(f"lane {o}->{de}{share} {d.node_role} {node_name} (event: {_event_phrase(s)})")
        else:
            reasons.append(f"{node_name} (event: {_event_phrase(s)})")
        if len(reasons) >= max_drivers:
            break
    return f"{head}: {t.level} risk (score {t.score:.2f}) because " + "; and ".join(reasons)


def propagation_path(d: Driver, report: RiskReport, net: SupplyNetwork, target: TargetRisk) -> list[dict]:
    """Event -> node -> lane -> supplier -> product -> company, as display steps."""
    s = report.signals[d.cluster_id]
    steps = [{"kind": "event", "id": s.cluster_id,
              "label": f"{s.event_type.replace('_', ' ')} - {s.location_name}",
              "detail": f"severity {s.severity}/5 x confidence {s.confidence:.2f} x decay "
                        f"{s.decay(_dt(report.as_of)):.2f} = {s.base(_dt(report.as_of)):.2f}",
              "sources": s.sources},
             {"kind": "node", "id": d.node_id, "label": report.nodes[d.node_id].name,
              "detail": f"{s.match_info.get(d.node_id, '')}; node risk {report.nodes[d.node_id].score:.2f}"}]
    if d.lane_id:
        lr = report.lanes[d.lane_id]
        steps.append({"kind": "lane", "id": d.lane_id, "label": lr.name,
                      "detail": f"{d.node_role} {report.nodes[d.node_id].name}; lane risk {lr.score:.2f}"})
    if d.supplier_id:
        steps.append({"kind": "supplier", "id": d.supplier_id, "label": net.supplier_by_id[d.supplier_id]["name"],
                      "detail": f"{d.share:.0%} of the product's supply" if d.share else ""})
    if target.type == "product":
        steps.append({"kind": "product", "id": target.id, "label": target.name,
                      "detail": f"contribution {d.contribution:.3f} of total {target.score:.2f}"})
        steps.append({"kind": "company", "id": target.company_id,
                      "label": net.company_by_id[target.company_id]["name"], "detail": ""})
    return steps


# ----------------------------------------------------------------------------- pipeline hook
def score_and_alert(db_path=None, as_of: datetime | None = None) -> dict:
    """Score the current state and record new MEDIUM/HIGH alerts on lanes and product lines."""
    net = load_network()
    with db.session(db_path) as conn:
        report = compute(load_signals(conn, net), net, as_of)
        now = db.utcnow_iso()
        new = 0
        for t in [*report.lanes.values(), *report.products.values()]:
            if t.level not in ("MEDIUM", "HIGH") or not t.drivers:
                continue
            top = t.drivers[0]
            s = report.signals[top.cluster_id]
            cur = conn.execute("INSERT OR IGNORE INTO alerts (target_id, target_type, level, score, cluster_id,"
                               " first_published_at, alerted_at, explanation) VALUES (?,?,?,?,?,?,?,?)",
                               (t.id, t.type, t.level, round(t.score, 4), top.cluster_id, s.first_published_at,
                                now, explain(t, report, net)))
            new += cur.rowcount
    levels = {}
    for t in [*report.lanes.values(), *report.products.values()]:
        levels[f"{t.type}_{t.level}"] = levels.get(f"{t.type}_{t.level}", 0) + 1
    return {"active_events": len(report.signals), "new_alerts": new, **levels}


def report_to_json(report: RiskReport) -> dict:
    return {"as_of": report.as_of,
            "signals": {k: asdict(v) for k, v in report.signals.items()},
            **{k: {i: asdict(t) for i, t in getattr(report, k).items()}
               for k in ("nodes", "lanes", "suppliers", "products", "companies")}}


def _dt(s) -> datetime | None:
    if not s:
        return None
    if isinstance(s, datetime):
        return s
    d = datetime.fromisoformat(s)
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Print the ranked at-risk product lines.")
    ap.add_argument("--as-of", help="ISO timestamp to score at (default: now)")
    ap.add_argument("--min-level", default="LOW", choices=["LOW", "MEDIUM", "HIGH"])
    ap.add_argument("--json", help="also write the full report to this path")
    args = ap.parse_args(argv)
    net = load_network()
    with db.session() as conn:
        report = compute(load_signals(conn, net), net, _dt(args.as_of))
    print(f"Risk as of {report.as_of}: {len(report.signals)} active event(s)\n")
    ranked = report.ranked_products(args.min_level)
    for p in ranked:
        print("-", explain(p, report, net))
    if not ranked:
        print(f"No product line at {args.min_level} or above.")
    print("\nTop lanes:")
    for l in sorted(report.lanes.values(), key=lambda t: -t.score)[:8]:
        if l.score > 0:
            print(f"  {l.level:6} {l.score:.2f}  {l.name}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(report_to_json(report), f, indent=1, default=str)


if __name__ == "__main__":
    main()
