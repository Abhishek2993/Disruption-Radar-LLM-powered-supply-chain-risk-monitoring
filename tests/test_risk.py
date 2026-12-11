"""Risk scoring and propagation tests (synthetic events on the real sample network)."""
from datetime import datetime, timedelta, timezone

import pytest

from src import risk
from src.graph import load_network

NOW = datetime(2026, 12, 10, 12, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def net():
    return load_network()


def sig(cid="K1", node="SUEZ", sev=4, conf=0.5, age_h=0.0, dur=None, etype="blockade_or_attack", weight=1.0):
    ts = (NOW - timedelta(hours=age_h)).isoformat()
    return risk.Signal(cid, etype, node, sev, conf, dur, ts, ts, node_weights={node: weight},
                       match_info={node: "named (alias_exact)"},
                       sources=[{"title": f"headline {cid}", "url": f"https://example.org/{cid}",
                                 "domain": "example.org", "published_at": ts}])


def test_node_risk_is_severity_x_confidence_x_decay(net):
    rep = risk.compute([sig(sev=4, conf=0.5)], net, NOW)
    assert rep.nodes["SUEZ"].score == pytest.approx(0.8 * 0.5)


def test_recency_decay_halves_after_half_life(net):
    s = sig(age_h=24 * 4, dur=4)          # 4 days old, expected to last 4 days -> half-life 4 d
    assert s.decay(NOW) == pytest.approx(0.5)
    default = sig(age_h=24 * 3)           # no duration -> default half-life 3 d
    assert default.decay(NOW) == pytest.approx(0.5)


def test_events_after_as_of_are_ignored(net):
    future = sig(age_h=-5)
    assert risk.compute([future], net, NOW).nodes["SUEZ"].score == 0


def test_event_type_filter(net):
    rep = risk.compute([sig(etype="strike")], net, NOW, event_types={"tropical_cyclone"})
    assert rep.nodes["SUEZ"].score == 0


def test_chokepoint_risk_flows_to_exactly_the_lanes_through_it(net):
    rep = risk.compute([sig(node="SUEZ")], net, NOW)
    through = {l["id"] for l in net.lanes if "SUEZ" in l["chokepoints"]}
    assert through
    for lid, lr in rep.lanes.items():
        if lid in through:
            assert lr.score == pytest.approx(0.4)
            assert lr.drivers[0].node_role == "passes through"
        else:
            assert lr.score == 0


def test_port_risk_flows_to_departing_and_arriving_lanes(net):
    rep = risk.compute([sig(node="INNSA", etype="strike")], net, NOW)
    roles = {lid: lr.drivers[0].node_role for lid, lr in rep.lanes.items() if lr.score > 0}
    assert roles == {l["id"]: ("departs from" if l["origin"] == "INNSA" else "arrives at")
                     for l in net.lanes if "INNSA" in (l["origin"], l["destination"])}


def test_two_events_on_one_node_combine_by_noisy_or(net):
    rep = risk.compute([sig("K1", conf=0.5), sig("K2", conf=0.25)], net, NOW)
    a, b = 0.8 * 0.5, 0.8 * 0.25
    assert rep.nodes["SUEZ"].score == pytest.approx(1 - (1 - a) * (1 - b))


def test_lane_combines_its_nodes_by_noisy_or(net):
    lane = next(l for l in net.lanes if {"SUEZ", "MALACCA"} <= set(l["chokepoints"]))
    rep = risk.compute([sig("K1", node="SUEZ"), sig("K2", node="MALACCA", conf=0.25)], net, NOW)
    assert rep.lanes[lane["id"]].score == pytest.approx(1 - (1 - 0.4) * (1 - 0.2))


def test_product_risk_is_share_weighted_lane_risk(net):
    rep = risk.compute([sig(node="SUEZ")], net, NOW)
    for pid, pr in rep.products.items():
        flows = net.flows.loc[net.flows["product_id"] == pid].to_dict("records")
        expected = sum(f["share"] * rep.lanes[f["lane_id"]].score for f in flows)
        assert pr.score == pytest.approx(expected)
    assert any(p.score > 0 for p in rep.products.values())
    assert any(p.score == 0 for p in rep.products.values())   # trans-Pacific lines are unaffected


def test_drivers_add_up_to_the_score(net):
    rep = risk.compute([sig("K1", node="SUEZ"), sig("K2", node="CNSHA", etype="congestion", conf=0.9)], net, NOW)
    for t in rep.all_targets().values():
        if t.type in ("supplier", "company"):
            continue
        assert sum(d.contribution for d in t.drivers) == pytest.approx(t.score)


def test_company_risk_is_its_worst_product_line(net):
    rep = risk.compute([sig(node="SUEZ")], net, NOW)
    for c in net.companies:
        assert rep.companies[c["id"]].score == pytest.approx(
            max(rep.products[p["id"]].score for p in c["product_lines"]))


def test_geo_match_weight_falls_with_distance():
    assert risk.match_weight("alias_exact", None, 400) == 1.0
    assert risk.match_weight("geo_radius", 0, 400) == 1.0
    assert risk.match_weight("geo_radius", 200, 400) == pytest.approx(0.5)
    assert risk.match_weight("geo_radius", 399, 400) == 0.25     # floor


def test_explanation_traces_back_to_source_article(net):
    rep = risk.compute([sig(node="BAB_EL_MANDEB", sev=5, conf=0.9)], net, NOW)
    top = rep.ranked_products()[0]
    text = risk.explain(top, rep, net)
    assert text.startswith(f"{top.name} at ")
    assert "passes through Bab-el-Mandeb" in text
    assert "https://example.org/K1" in text
    path = risk.propagation_path(top.drivers[0], rep, net, top)
    assert [s["kind"] for s in path] == ["event", "node", "lane", "supplier", "product", "company"]
    assert path[0]["sources"][0]["url"] == "https://example.org/K1"


def test_levels():
    assert risk.level_for(0.5) == "HIGH"
    assert risk.level_for(0.2) == "MEDIUM"
    assert risk.level_for(0.05) == "LOW"
    assert risk.level_for(0.0) == "NONE"
