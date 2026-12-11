import pytest

from src.graph import LocationResolver, haversine_km, load_network, validate


@pytest.fixture(scope="module")
def net():
    return load_network()


@pytest.fixture(scope="module")
def resolver(net):
    return LocationResolver(net)


def test_network_data_is_consistent(net):
    assert validate(net) == []


def test_network_size(net):
    types = [d["type"] for _, d in net.graph.nodes(data=True)]
    assert types.count("port") >= 40
    assert types.count("chokepoint") >= 5
    assert types.count("lane") >= 25
    assert types.count("supplier") >= 15
    assert types.count("company") == 3


def test_required_chokepoints_present(net):
    assert {"SUEZ", "PANAMA", "MALACCA", "BAB_EL_MANDEB", "HORMUZ"} <= set(net.chokepoints["id"])


def test_suez_lanes(net):
    lanes = net.lanes_through("SUEZ")
    assert "L_SHA_RTM" in lanes and "L_NSA_RTM" in lanes
    assert "L_SHA_LAX" not in lanes


def test_haversine():
    # Rotterdam -> Hamburg is roughly 410 km
    assert 380 < haversine_km(51.95, 4.14, 53.54, 9.97) < 440


def test_lane_path_unwraps_pacific(net):
    path = net.lane_path("L_SHA_LAX")
    lons = [p[0] for p in path]
    assert all(abs(b - a) <= 180 for a, b in zip(lons, lons[1:]))


@pytest.mark.parametrize("name,expected", [
    ("Port of Rotterdam", "NLRTM"),
    ("JNPT", "INNSA"),
    ("Jawaharlal Nehru Port", "INNSA"),
    ("Nhava Shev", "INNSA"),                     # typo -> fuzzy
    ("Yantian terminal, Shenzhen", "CNSZX"),     # contained alias
    ("Jeddah, Red Sea", "SAJED"),                # port preferred over sea area
    ("Red Sea", "BAB_EL_MANDEB"),
    ("Strait of Hormuz", "HORMUZ"),
    ("Panama Canal", "PANAMA"),
    ("Los Angeles", "USLAX"),
])
def test_resolve_by_name(resolver, name, expected):
    m = resolver.by_name(name)
    assert m is not None and m.node_id == expected


@pytest.mark.parametrize("name", ["Kansas City", "Lake Geneva", "Ukraine", ""])
def test_unknown_names_do_not_match(resolver, name):
    assert resolver.by_name(name) is None


def test_resolve_by_coords_point_event_takes_nearest(resolver):
    # Bhiwandi warehouse hub (~40 km from JNPT), no alias match -> nearest port within 75 km
    ms = resolver.resolve("Bhiwandi warehouse hub", 19.30, 73.06, "fire_explosion")
    assert [m.node_id for m in ms] == ["INNSA"]
    assert ms[0].method == "geo_radius"


def test_resolve_by_coords_cyclone_hits_several_ports(resolver):
    ms = resolver.resolve(None, 22.1, 114.5, "tropical_cyclone")
    ids = {m.node_id for m in ms}
    assert {"HKHKG", "CNSZX", "CNCAN"} <= ids


def test_resolve_far_from_network(resolver):
    assert resolver.resolve(None, -60.5, -40.2, "earthquake") == []


def test_name_wins_over_coordinates_but_distance_recorded(resolver):
    ms = resolver.resolve("Port of Rotterdam", 40.0, -3.0, "strike")   # bogus coords
    assert ms[0].node_id == "NLRTM" and ms[0].distance_km > 1000
