"""Supply-network knowledge graph.

Node types
----------
port, chokepoint                 geographic nodes (have lat/lon) - events attach here
lane                             a shipping service origin -> destination via chokepoints
supplier                         (fictional) supplier, exports through one port
product                          (fictional) company product line
company                          (fictional) importer / manufacturer

Edges (MultiDiGraph, attribute 'rel')
-------------------------------------
lane     -departs_from->   port
lane     -arrives_at->     port
lane     -passes_through-> chokepoint
supplier -ships_from->     port
supplier -ships_via->      lane
lane     -carries->        product      {supplier_id, share}
supplier -supplies->       product      {lane_id, share}
company  -owns->           product
company  -imports_via->    port

Run `python -m src.graph` to validate the data and print a summary.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import networkx as nx
import pandas as pd
from rapidfuzz import fuzz, process

from . import config

EARTH_RADIUS_KM = 6371.0


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = p2 - p1
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


@dataclass
class SupplyNetwork:
    ports: pd.DataFrame
    chokepoints: pd.DataFrame
    waypoints: pd.DataFrame
    lanes: list[dict]
    companies: list[dict]
    suppliers: pd.DataFrame
    flows: pd.DataFrame
    graph: nx.MultiDiGraph = field(repr=False)

    # ---------- lookups ----------
    @cached_property
    def lane_by_id(self) -> dict[str, dict]:
        return {l["id"]: l for l in self.lanes}

    @cached_property
    def product_by_id(self) -> dict[str, dict]:
        out = {}
        for c in self.companies:
            for p in c["product_lines"]:
                out[p["id"]] = {**p, "company_id": c["id"], "company_name": c["name"]}
        return out

    @cached_property
    def company_by_id(self) -> dict[str, dict]:
        return {c["id"]: c for c in self.companies}

    @cached_property
    def supplier_by_id(self) -> dict[str, dict]:
        return {r["id"]: r for r in self.suppliers.to_dict("records")}

    def node(self, node_id: str) -> dict:
        return self.graph.nodes[node_id]

    def coords(self, node_id: str) -> tuple[float, float]:
        """(lat, lon) for a port, chokepoint or waypoint id."""
        if node_id in self.graph and "lat" in self.graph.nodes[node_id]:
            n = self.graph.nodes[node_id]
            return n["lat"], n["lon"]
        row = self.waypoints.loc[self.waypoints["id"] == node_id]
        if row.empty:
            raise KeyError(node_id)
        return float(row.iloc[0]["lat"]), float(row.iloc[0]["lon"])

    def lane_path(self, lane_id: str) -> list[list[float]]:
        """Lane geometry as [[lon, lat], ...] with longitudes unwrapped so that
        Pacific crossings do not jump across the whole map (deck.gl friendly)."""
        lane = self.lane_by_id[lane_id]
        seq = [lane["origin"], *lane["route"], lane["destination"]]
        pts: list[list[float]] = []
        prev_lon = None
        for nid in seq:
            lat, lon = self.coords(nid)
            if prev_lon is not None:
                while lon - prev_lon > 180:
                    lon -= 360
                while lon - prev_lon < -180:
                    lon += 360
            pts.append([lon, lat])
            prev_lon = lon
        return pts

    def geo_nodes(self) -> list[dict]:
        """Ports and chokepoints with coordinates, aliases and spatial extent."""
        out = []
        for _, r in self.ports.iterrows():
            out.append({"id": r["id"], "type": "port", "name": r["name"], "lat": r["lat"], "lon": r["lon"],
                        "extent_km": 0.0, "aliases": _split_aliases(r.get("aliases"))})
        for _, r in self.chokepoints.iterrows():
            out.append({"id": r["id"], "type": "chokepoint", "name": r["name"], "lat": r["lat"], "lon": r["lon"],
                        "extent_km": float(r["extent_km"]), "aliases": _split_aliases(r.get("aliases"))})
        return out

    def lanes_through(self, node_id: str) -> list[str]:
        """Lanes that depart from, arrive at, or pass through a port/chokepoint."""
        return sorted({u for u, _, d in self.graph.in_edges(node_id, data=True)
                       if d["rel"] in ("departs_from", "arrives_at", "passes_through")})

    def flows_on_lane(self, lane_id: str) -> list[dict]:
        return self.flows.loc[self.flows["lane_id"] == lane_id].to_dict("records")


def _split_aliases(v) -> list[str]:
    if v is None or (isinstance(v, float) and math.isnan(v)) or v == "":
        return []
    return [a.strip() for a in str(v).split("|") if a.strip()]


def load_network(network_dir: Path | str | None = None) -> SupplyNetwork:
    d = Path(network_dir or config.NETWORK_DIR)
    ports = pd.read_csv(d / "ports.csv", keep_default_na=False)
    chokepoints = pd.read_csv(d / "chokepoints.csv", keep_default_na=False)
    waypoints = pd.read_csv(d / "waypoints.csv")
    lanes = json.loads((d / "lanes.json").read_text())["lanes"]
    companies = json.loads((d / "companies.json").read_text())["companies"]
    suppliers = pd.read_csv(d / "suppliers.csv")
    flows = pd.read_csv(d / "supply_flows.csv")
    g = build_graph(ports, chokepoints, lanes, companies, suppliers, flows)
    return SupplyNetwork(ports, chokepoints, waypoints, lanes, companies, suppliers, flows, g)


def build_graph(ports, chokepoints, lanes, companies, suppliers, flows) -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()
    for r in ports.to_dict("records"):
        g.add_node(r["id"], type="port", name=r["name"], country=r["country"], region=r["region"],
                   lat=float(r["lat"]), lon=float(r["lon"]))
    for r in chokepoints.to_dict("records"):
        g.add_node(r["id"], type="chokepoint", name=r["name"], lat=float(r["lat"]), lon=float(r["lon"]),
                   extent_km=float(r["extent_km"]))
    for l in lanes:
        g.add_node(l["id"], type="lane", name=l["name"], trade=l["trade"],
                   transit_days=l.get("transit_days_indicative"))
        g.add_edge(l["id"], l["origin"], rel="departs_from")
        g.add_edge(l["id"], l["destination"], rel="arrives_at")
        for c in l["chokepoints"]:
            g.add_edge(l["id"], c, rel="passes_through")
    for r in suppliers.to_dict("records"):
        g.add_node(r["id"], type="supplier", name=r["name"], city=r["city"], country=r["country"],
                   category=r["category"], synthetic=True)
        g.add_edge(r["id"], r["export_port"], rel="ships_from")
    for c in companies:
        g.add_node(c["id"], type="company", name=c["name"], hq_country=c["hq_country"], synthetic=True)
        for p in c["import_ports"]:
            g.add_edge(c["id"], p, rel="imports_via")
        for p in c["product_lines"]:
            g.add_node(p["id"], type="product", name=p["name"], company_id=c["id"], synthetic=True)
            g.add_edge(c["id"], p["id"], rel="owns")
    for r in flows.to_dict("records"):
        share = float(r["share"])
        g.add_edge(r["lane_id"], r["product_id"], rel="carries", supplier_id=r["supplier_id"], share=share)
        g.add_edge(r["supplier_id"], r["product_id"], rel="supplies", lane_id=r["lane_id"], share=share)
        if not any(d["rel"] == "ships_via" for d in g.get_edge_data(r["supplier_id"], r["lane_id"], default={}).values()):
            g.add_edge(r["supplier_id"], r["lane_id"], rel="ships_via")
    return g


def validate(net: SupplyNetwork) -> list[str]:
    """Return a list of data-integrity problems (empty list == OK)."""
    errs: list[str] = []
    port_ids = set(net.ports["id"])
    choke_ids = set(net.chokepoints["id"])
    wp_ids = set(net.waypoints["id"])
    for name, ids in [("ports", net.ports["id"]), ("chokepoints", net.chokepoints["id"]),
                      ("waypoints", net.waypoints["id"]), ("suppliers", net.suppliers["id"])]:
        dup = ids[ids.duplicated()].tolist()
        if dup:
            errs.append(f"duplicate ids in {name}: {dup}")
    for df, name in [(net.ports, "ports"), (net.chokepoints, "chokepoints"), (net.waypoints, "waypoints")]:
        bad = df[(df["lat"].abs() > 90) | (df["lon"].abs() > 180)]
        if not bad.empty:
            errs.append(f"bad coordinates in {name}: {bad['id'].tolist()}")
    for l in net.lanes:
        if l["origin"] not in port_ids or l["destination"] not in port_ids:
            errs.append(f"{l['id']}: unknown origin/destination port")
        for r in l["route"]:
            if r not in choke_ids and r not in wp_ids:
                errs.append(f"{l['id']}: unknown route node {r}")
        derived = [r for r in l["route"] if r in choke_ids]
        if derived != l["chokepoints"]:
            errs.append(f"{l['id']}: 'chokepoints' {l['chokepoints']} != chokepoints in route {derived}")
    for r in net.suppliers.to_dict("records"):
        if r["export_port"] not in port_ids:
            errs.append(f"supplier {r['id']}: unknown export port {r['export_port']}")
    lane_ids = {l["id"] for l in net.lanes}
    for r in net.flows.to_dict("records"):
        if r["lane_id"] not in lane_ids:
            errs.append(f"flow {r}: unknown lane")
            continue
        if r["product_id"] not in net.product_by_id:
            errs.append(f"flow {r}: unknown product")
        sup = net.supplier_by_id.get(r["supplier_id"])
        lane = net.lane_by_id[r["lane_id"]]
        if sup is None:
            errs.append(f"flow {r}: unknown supplier")
        elif sup["export_port"] != lane["origin"]:
            errs.append(f"flow {r}: supplier ships from {sup['export_port']} but lane departs {lane['origin']}")
        prod = net.product_by_id.get(r["product_id"])
        if prod:
            company = net.company_by_id[prod["company_id"]]
            if lane["destination"] not in company["import_ports"]:
                errs.append(f"flow {r}: lane arrives {lane['destination']}, not an import port of {company['id']}")
    shares = net.flows.groupby("product_id")["share"].sum()
    for pid, s in shares.items():
        if abs(s - 1.0) > 1e-6:
            errs.append(f"product {pid}: supply shares sum to {s:.2f}, expected 1.0")
    missing = set(net.product_by_id) - set(shares.index)
    if missing:
        errs.append(f"products with no supply flows: {sorted(missing)}")
    return errs


# ----------------------------------------------------------------------------------------
# Location resolution: free-text location name and/or coordinates -> graph node(s)
# ----------------------------------------------------------------------------------------
_STOP = re.compile(r"\b(the|port|of|harbou?r|terminal|seaport|container)\b")


def _norm(s: str) -> str:
    s = s.lower().replace("&", " and ")
    s = re.sub(r"[^a-z0-9/ ]+", " ", s)
    s = _STOP.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


@dataclass
class NodeMatch:
    node_id: str
    node_type: str
    method: str          # alias_exact | alias_fuzzy | alias_contained | geo_radius
    score: float         # 0-100 (name) or 100 * (1 - d/radius) (geo)
    distance_km: float | None


class LocationResolver:
    """Resolve an extracted location to port/chokepoint nodes.

    Order: (1) exact alias, (2) alias contained in the text as whole words,
    (3) fuzzy alias match >= FUZZY_THRESHOLD, (4) if coordinates are given, every node
    within radius(event_type) + node extent. Name matches win over coordinates because LLM
    coordinates can be hallucinated; the distance is still recorded for auditing.
    """

    def __init__(self, net: SupplyNetwork, fuzzy_threshold: int = config.FUZZY_THRESHOLD,
                 radius_km: dict[str, float] | None = None):
        self.nodes = {n["id"]: n for n in net.geo_nodes()}
        self.fuzzy_threshold = fuzzy_threshold
        self.radius_km = radius_km or config.GEO_RADIUS_KM
        self._alias_to_node: dict[str, str] = {}
        for n in self.nodes.values():
            for a in [n["name"], n["id"], *n["aliases"]]:
                key = _norm(a)
                if key and key not in self._alias_to_node:
                    self._alias_to_node[key] = n["id"]
        self._alias_keys = list(self._alias_to_node)

    def radius_for(self, event_type: str | None) -> float:
        return float(self.radius_km.get(event_type or "default", self.radius_km["default"]))

    def by_name(self, name: str | None) -> NodeMatch | None:
        if not name:
            return None
        q = _norm(name)
        if not q:
            return None
        if q in self._alias_to_node:
            nid = self._alias_to_node[q]
            return NodeMatch(nid, self.nodes[nid]["type"], "alias_exact", 100.0, None)
        # whole-word containment, e.g. "Yantian terminal, Shenzhen" contains "yantian".
        # Prefer ports over chokepoints ("Jeddah, Red Sea" -> Jeddah), then longer aliases.
        hits = [(k, self._alias_to_node[k]) for k in self._alias_keys
                if len(k) >= 4 and re.search(rf"(?<![a-z0-9]){re.escape(k)}(?![a-z0-9])", q)]
        if hits:
            hits.sort(key=lambda kv: (self.nodes[kv[1]]["type"] != "port", -len(kv[0])))
            nid = hits[0][1]
            return NodeMatch(nid, self.nodes[nid]["type"], "alias_contained", 95.0, None)
        best = process.extractOne(q, self._alias_keys, scorer=fuzz.ratio)
        if best and best[1] >= self.fuzzy_threshold:
            nid = self._alias_to_node[best[0]]
            return NodeMatch(nid, self.nodes[nid]["type"], "alias_fuzzy", float(best[1]), None)
        return None

    def by_coords(self, lat: float | None, lon: float | None, event_type: str | None = None,
                  nearest_only: bool = False) -> list[NodeMatch]:
        if lat is None or lon is None:
            return []
        r = self.radius_for(event_type)
        out = []
        for n in self.nodes.values():
            d = haversine_km(lat, lon, n["lat"], n["lon"])
            reach = r + n["extent_km"]
            if d <= reach:
                out.append(NodeMatch(n["id"], n["type"], "geo_radius", round(100 * (1 - d / reach), 1), round(d, 1)))
        out.sort(key=lambda m: -m.score)
        return out[:1] if (nearest_only and out) else out

    def resolve(self, name: str | None, lat: float | None, lon: float | None,
                event_type: str | None = None) -> list[NodeMatch]:
        m = self.by_name(name)
        if m:
            if lat is not None and lon is not None:
                n = self.nodes[m.node_id]
                m.distance_km = round(haversine_km(lat, lon, n["lat"], n["lon"]), 1)
            return [m]
        # Area hazards (cyclones, floods, quakes) can hit several ports; point events take the nearest.
        area = event_type in ("tropical_cyclone", "flood", "earthquake", "weather_other")
        return self.by_coords(lat, lon, event_type, nearest_only=not area)


def export_graph_json(net: SupplyNetwork, path: Path | str) -> None:
    data = nx.node_link_data(net.graph, edges="links")
    Path(path).write_text(json.dumps(data, indent=1, default=str))


def summary(net: SupplyNetwork) -> str:
    g = net.graph
    counts = pd.Series([d["type"] for _, d in g.nodes(data=True)]).value_counts().to_dict()
    lines = [f"nodes: {g.number_of_nodes()}  edges: {g.number_of_edges()}", f"node types: {counts}"]
    exposure = []
    for c in net.chokepoints["id"]:
        lanes = net.lanes_through(c)
        prods = {f["product_id"] for l in lanes for f in net.flows_on_lane(l)}
        exposure.append((c, len(lanes), len(prods)))
    lines.append("chokepoint exposure (lanes, product lines):")
    lines += [f"  {c:<15} lanes={nl:<3} products={np_}" for c, nl, np_ in sorted(exposure, key=lambda x: -x[1])]
    return "\n".join(lines)


if __name__ == "__main__":
    net = load_network()
    problems = validate(net)
    print(summary(net))
    if problems:
        print("\nVALIDATION ERRORS:")
        print("\n".join(" - " + p for p in problems))
        raise SystemExit(1)
    out = config.NETWORK_DIR / "graph.json"
    export_graph_json(net, out)
    print(f"\nvalidation OK - node-link graph written to {out.relative_to(config.ROOT)}")
