"""Disruption Radar dashboard.

    streamlit run app.py
"""
from __future__ import annotations

import json
from datetime import datetime, time, timedelta, timezone

import pandas as pd
import pydeck as pdk
import streamlit as st

from src import config, db, risk
from src.graph import load_network

st.set_page_config(page_title="Disruption Radar", page_icon=":ship:", layout="wide")

LEVEL_COLORS = {"HIGH": [215, 48, 39], "MEDIUM": [244, 140, 30], "LOW": [230, 200, 60], "NONE": [140, 150, 160]}
LEVEL_ORDER = {"HIGH": 3, "MEDIUM": 2, "LOW": 1, "NONE": 0}
# "Why" panel lists product lines first (full event -> company path), then lanes, then places
TYPE_ORDER = {"product": 0, "lane": 1, "chokepoint": 2, "port": 3, "supplier": 4, "company": 5}
LAND = config.DATA_DIR / "geo" / "ne_110m_land.geojson"


# ----------------------------------------------------------------------------- data
@st.cache_resource
def network():
    return load_network()


@st.cache_data(ttl=60)
def load_state(db_mtime: float):
    net = network()
    with db.session() as conn:
        signals = risk.load_signals(conn, net)
        n_articles = conn.execute("SELECT COUNT(*) FROM articles").fetchone()[0]
        n_passed = conn.execute("SELECT COUNT(*) FROM articles WHERE passed_prefilter=1 AND dup_of IS NULL").fetchone()[0]
        n_llm = conn.execute("SELECT COUNT(*) FROM extractions WHERE provider != 'rules'").fetchone()[0]
        last_run = conn.execute("SELECT MAX(finished_at) FROM pipeline_runs").fetchone()[0]
        events = pd.read_sql_query(
            """SELECT e.id, e.cluster_id, e.event_type, e.location_name, e.lat, e.lon, e.severity, e.confidence,
                      e.expected_duration_days, e.published_at, e.source_url, e.extractor, a.title, a.domain,
                      (SELECT GROUP_CONCAT(node_id) FROM event_nodes n WHERE n.event_id = e.id) AS nodes
               FROM events e JOIN articles a ON a.id = e.article_id ORDER BY e.published_at DESC""", conn)
    return signals, events, {"articles": n_articles, "passed": n_passed, "llm": n_llm, "last_run": last_run}


@st.cache_data
def land_geojson():
    return json.loads(LAND.read_text()) if LAND.exists() else None


def _d(s):
    return risk._dt(s)


# ----------------------------------------------------------------------------- page
st.title("Disruption Radar")
st.caption("LLM-extracted supply-chain disruptions from GDELT news and GDACS hazard alerts, mapped onto a "
           "sample shipping network. **Companies, suppliers and product lines are fictional.**")

if not config.DB_PATH.exists():
    st.warning("No data yet. Run `python -m src.pipeline` first.")
    st.stop()

net = network()
signals, events_df, counts = load_state(config.DB_PATH.stat().st_mtime)
all_types = sorted({s.event_type for s in signals})
pub = [d for d in (_d(s.first_published_at) for s in signals) if d]
min_day = min(pub).date() if pub else datetime.now(timezone.utc).date() - timedelta(days=7)
max_day = max(max(pub).date() if pub else min_day, datetime.now(timezone.utc).date())

# ----------------------------------------------------------------------------- filters
with st.sidebar:
    st.header("Filters")
    dr = st.date_input("Events published between", (min_day, max_day), min_value=min_day - timedelta(days=30),
                       max_value=max_day)
    start, end = (dr if isinstance(dr, tuple) and len(dr) == 2 else (min_day, max_day))
    types = st.multiselect("Event type", all_types, default=all_types)
    company_names = {c["name"]: c["id"] for c in net.companies}
    company = st.selectbox("Company", ["All companies", *company_names])
    company_id = company_names.get(company)
    only_company_lanes = st.checkbox("Only show this company's lanes", value=bool(company_id), disabled=not company_id)
    st.divider()
    st.caption(f"Articles cached: {counts['articles']} · passed keyword filter: {counts['passed']} · "
               f"sent to LLM: {counts['llm']}")
    st.caption(f"Last pipeline run: {counts['last_run'] or 'n/a'} (UTC)")
    st.caption("Scores: severity/5 × confidence × recency decay, propagated chokepoint → lane → supplier → "
               "product line. See README for the model.")

as_of = min(datetime.combine(end, time(23, 59, 59), tzinfo=timezone.utc), datetime.now(timezone.utc))
start_dt = datetime.combine(start, time(0), tzinfo=timezone.utc)
in_window = [s for s in signals if (_d(s.first_published_at) or as_of) >= start_dt]
report = risk.compute(in_window, net, as_of, set(types) if types else None)

company_lanes = None
company_products = None
if company_id:
    pids = [p["id"] for p in net.company_by_id[company_id]["product_lines"]]
    company_products = set(pids)
    company_lanes = set(net.flows.loc[net.flows["product_id"].isin(pids), "lane_id"])

# ----------------------------------------------------------------------------- headline metrics
prods = [p for p in report.products.values() if company_products is None or p.id in company_products]
m = st.columns(4)
m[0].metric("Active events", len(report.signals))
m[1].metric("Lanes at HIGH / MEDIUM", f"{sum(l.level == 'HIGH' for l in report.lanes.values())} / "
                                      f"{sum(l.level == 'MEDIUM' for l in report.lanes.values())}")
m[2].metric("Product lines at risk (≥ MEDIUM)", sum(LEVEL_ORDER[p.level] >= 2 for p in prods))
top_p = max(prods, key=lambda p: p.score, default=None)
m[3].metric("Most exposed product line", top_p.name if top_p and top_p.score > 0 else "none",
            f"{top_p.level} {top_p.score:.2f}" if top_p and top_p.score > 0 else None, delta_color="off")

# ----------------------------------------------------------------------------- map
lane_rows = []
for lane in net.lanes:
    if only_company_lanes and company_lanes is not None and lane["id"] not in company_lanes:
        continue
    lr = report.lanes[lane["id"]]
    lane_rows.append({"path": net.lane_path(lane["id"]), "name": lr.name, "level": lr.level,
                      "score": round(lr.score, 3), "color": LEVEL_COLORS[lr.level] + [230 if lr.score > 0 else 110],
                      "width": 2 + 10 * lr.score,
                      "info": "via " + (", ".join(net.node(c)["name"] for c in lane["chokepoints"]) or "open sea")})
node_rows = []
for g in net.geo_nodes():
    nr = report.nodes[g["id"]]
    node_rows.append({"lon": g["lon"], "lat": g["lat"], "name": g["name"], "info": g["type"],
                      "level": nr.level, "score": round(nr.score, 3),
                      "color": LEVEL_COLORS[nr.level] if nr.score > 0 else ([40, 80, 140] if g["type"] == "port" else [90, 60, 140]),
                      "radius": 45000 if g["type"] == "port" else 70000})
ev_rows = []
for s in report.signals.values():
    if s.lat is None and s.node_weights:
        lat, lon = net.coords(next(iter(s.node_weights)))
    else:
        lat, lon = s.lat, s.lon
    if lat is None:
        continue
    ev_rows.append({"lon": lon, "lat": lat, "name": f"{s.event_type.replace('_', ' ')}: {s.location_name}",
                    "level": f"severity {s.severity}/5", "score": round(s.base(as_of), 3),
                    "info": f"{len(s.sources)} source(s)", "radius": 60000 + 50000 * s.severity})

layers = [pdk.Layer("SolidPolygonLayer", [{"polygon": [[-180, -85], [180, -85], [180, 85], [-180, 85]]}],
                    get_polygon="polygon", get_fill_color=[204, 222, 236], pickable=False)]
land = land_geojson()
if land:
    layers.append(pdk.Layer("GeoJsonLayer", land, stroked=True, filled=True, get_fill_color=[226, 230, 234],
                            get_line_color=[190, 196, 204], line_width_min_pixels=0.5, pickable=False))
layers += [
    pdk.Layer("PathLayer", lane_rows, get_path="path", get_color="color", get_width="width",
              width_units="pixels", width_min_pixels=1.5, pickable=True, joint_rounded=True, cap_rounded=True),
    pdk.Layer("ScatterplotLayer", ev_rows, get_position=["lon", "lat"], get_radius="radius",
              get_fill_color=[215, 48, 39, 70], get_line_color=[215, 48, 39, 220], stroked=True,
              line_width_min_pixels=1.5, pickable=True),
    pdk.Layer("ScatterplotLayer", node_rows, get_position=["lon", "lat"], get_radius="radius",
              radius_min_pixels=3, radius_max_pixels=9, get_fill_color="color", get_line_color=[255, 255, 255],
              stroked=True, line_width_min_pixels=1, pickable=True),
]
deck = pdk.Deck(layers=layers, map_provider=None, map_style=None,
                initial_view_state=pdk.ViewState(latitude=22, longitude=55, zoom=1.15),
                views=[pdk.View(type="MapView", controller=True, repeat=True)],
                tooltip={"html": "<b>{name}</b><br/>{level} · score {score}<br/>{info}",
                         "style": {"fontSize": "12px"}})
st.pydeck_chart(deck, height=520)
st.caption("Lanes coloured by risk (grey = no active event, then yellow LOW, orange MEDIUM, red HIGH; width ∝ score). "
           "Red circles are events; dots are ports (blue) and chokepoints (purple), coloured when at risk.")

# ----------------------------------------------------------------------------- ranked product lines
st.subheader("At-risk product lines")
ranked = [p for p in report.ranked_products("LOW") if company_products is None or p.id in company_products]
if ranked:
    st.dataframe(pd.DataFrame([{"Level": p.level, "Score": round(p.score, 3),
                                "Company": net.company_by_id[p.company_id]["name"], "Product line": p.name,
                                "Why": risk.explain(p, report, net, max_drivers=1)} for p in ranked]),
                 hide_index=True, use_container_width=True,
                 column_config={"Why": st.column_config.TextColumn(width="large")})
else:
    st.info("No product line is at LOW risk or above for the selected filters.")

# ----------------------------------------------------------------------------- why panel
st.subheader("Why is this at risk?")
targets = sorted((t for t in report.all_targets().values() if t.score > 0 and t.drivers
                  and (company_products is None or t.type != "product" or t.id in company_products)),
                 key=lambda t: (TYPE_ORDER.get(t.type, 9), -t.score))
if not targets:
    st.info("Nothing is at risk for the selected filters.")
else:
    label = {f"[{t.type}] {t.name} ({t.level} {t.score:.2f})": t for t in targets}
    t = label[st.selectbox("Pick a product line, lane, port or chokepoint", list(label))]
    st.markdown(f"**{risk.explain(t, report, net)}**")
    seen = set()
    for i, d in enumerate(t.drivers[:4]):
        key = (d.cluster_id, d.node_id, d.lane_id, d.supplier_id)
        if key in seen:
            continue
        seen.add(key)
        with st.container(border=True):
            share = f"{d.contribution / t.score:.0%}" if t.score else ""
            st.markdown(f"**Path {i + 1}**: contributes {d.contribution:.3f} ({share} of the score)")
            steps = risk.propagation_path(d, report, net, t)
            st.markdown("  \n".join(
                f"{'→ ' if j else ''}**{s['kind']}**: {s['label']}" + (f" · _{s['detail']}_" if s.get("detail") else "")
                for j, s in enumerate(steps)))
            for src in steps[0]["sources"]:
                st.markdown(f"- [{src['title'] or src['url']}]({src['url']}) · {src['domain']} · {src['published_at']}")

# ----------------------------------------------------------------------------- events table
st.subheader("Extracted events")
ev = events_df.copy()
ev["published"] = pd.to_datetime(ev["published_at"], utc=True, errors="coerce")
ev = ev[(ev["published"] >= pd.Timestamp(start_dt)) & (ev["published"] <= pd.Timestamp(as_of))]
if types:
    ev = ev[ev["event_type"].isin(types)]
if company_id:
    company_nodes = {n for l in company_lanes for n in
                     [net.lane_by_id[l]["origin"], net.lane_by_id[l]["destination"], *net.lane_by_id[l]["chokepoints"]]}
    ev = ev[ev["nodes"].fillna("").map(lambda s: bool(set(filter(None, s.split(","))) & company_nodes))]
st.dataframe(ev[["published", "event_type", "location_name", "nodes", "severity", "confidence",
                 "expected_duration_days", "title", "source_url", "extractor", "cluster_id"]],
             hide_index=True, use_container_width=True,
             column_config={"source_url": st.column_config.LinkColumn("source", display_text="open"),
                            "nodes": "graph nodes", "expected_duration_days": "duration (d)",
                            "published": st.column_config.DatetimeColumn(format="YYYY-MM-DD HH:mm")})
st.caption("Events with no graph node were extracted but could not be placed on the network; they do not "
           "affect scores. Rows sharing a cluster_id are the same incident reported by several sources.")
