"""The built-in Nordschleife: its data checks against the published figures and the survey it was measured from,
and it drives in the vehicle model; and roads with surveyed edges and kerbs in the physics."""
import numpy as np
import pytest

from veltr.vehicle import driver as DR
from veltr.vehicle import dynamics as D
from veltr.vehicle.lapsim import TRACKS
from veltr.vehicle.templates import from_template


@pytest.fixture(scope="module")
def ring():
    return TRACKS["nordschleife"]()


def test_layout_matches_published_length_and_direction(ring):
    assert ring.closed
    # the published lap is 20.832 km; the mapped centreline must be within 0.5 %
    assert ring.length == pytest.approx(20832.0, rel=0.005)
    x, y = ring.x, ring.y
    area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    assert area < 0, "the Nordschleife is driven clockwise"
    step = np.hypot(np.diff(x), np.diff(y))
    assert step.max() < 2.5 and step.min() > 1.5, "stations every 2 m"
    chk = ring.meta["checks"]
    assert chk["centreline_to_osm_nodes_max_m"] < 2.0
    # moved onto the middle of the surveyed road: the mapped line was off by up to a few metres
    assert chk["osm_line_off_road_middle_mean_m"] < 1.5 and chk["osm_line_off_road_middle_max_m"] < 8.0
    assert ring.meta["accuracy"]["layout"].startswith("Measured")


def test_sections_in_lap_order(ring):
    names = [s["name"] for s in ring.meta["sections"]]
    for a, b in [("Hatzenbach", "Flugplatz"), ("Flugplatz", "Fuchsröhre"), ("Fuchsröhre", "Bergwerk"),
                 ("Bergwerk", "Karussell"), ("Karussell", "Pflanzgarten"), ("Pflanzgarten", "Döttinger Höhe")]:
        assert names.index(a) < names.index(b)
    starts = [s["s_start"] for s in ring.meta["sections"]]
    assert starts == sorted(starts)


def test_elevation_is_measured_and_in_range(ring):
    z = ring.z
    # the published elevation difference is about 300 m
    assert 280 < z.max() - z.min() < 310
    chk, acc = ring.meta["checks"], ring.meta["accuracy"]
    assert acc["elevation"].startswith("Measured")
    assert any("OpenStreetMap" in a for a in ring.meta["attribution"])
    assert any("GeoBasis-DE / LVermGeoRP" in a and "dl-de/by-2-0" in a for a in ring.meta["attribution"])
    # lowest at Breidscheid, in the Ahr valley
    assert chk["lowest_at"] == "Breidscheid"
    # the climbs over 50 m are in the published range (17 % up at most, about 11 % down)
    assert 12 < chk["max_climb_50m_pct"] < 18 and 10 < chk["max_descent_50m_pct"] < 16
    # Pflanzgarten is one of the sharpest crests (cars go light there): a few hundred metres of radius
    crest = {c["at"]: c["radius_m"] for c in chk["sharpest_crests"]}
    assert "Pflanzgarten" in crest and 200 < crest["Pflanzgarten"] < 600
    # the five bridges (no decks in a bare-earth model) are bridged, each over less than 60 m
    spans = ring.meta["estimated"]["height_bridges"]
    assert len(spans) == 5 and all(0 < b - a < 60 for a, b in spans)
    # stored to the millimetre: rounding to centimetres at 2 m spacing would add 0.0025 /m of vertical curvature noise
    road = D.road_from_track(ring, roughness=None)
    kv = road.table[:, D.T_KV]
    straight = slice(18400, 19100)  # Döttinger Höhe
    assert np.std(kv[straight]) < 4e-4


def test_width_and_kerbs_are_measured(ring):
    el, er = ring.edge_left, ring.edge_right
    assert el is not None and er is not None and len(el) == len(ring.x)
    w = el + er
    chk = ring.meta["checks"]
    # the Nordschleife is about 8 to 12 m wide; between the painted edge lines
    assert 6.0 < w.min() and w.max() < 16.0
    assert 8.0 < np.median(w) < 10.0 and ring.width == pytest.approx(np.median(w), abs=0.1)
    assert chk["width_measured_both_edges_pct"] > 60 and chk["width_measured_both_edges_pct"] + chk["width_measured_one_edge_pct"] > 90
    assert ring.meta["accuracy"]["width"].startswith("Measured")
    est = ring.meta["estimated"]
    assert all(a <= b for a, b in est["edge_left"] + est["edge_right"])
    # kerbs: listed, matching the per-point widths, at the edge of the road and a plausible size
    kerbs = ring.meta["kerbs"]
    assert len(kerbs) > 80
    assert all(0.4 <= k["width_m"] <= 2.4 and k["s_end"] - k["s_start"] >= 8.0 for k in kerbs)
    kl, kr = ring.kerb_left, ring.kerb_right
    s = np.arange(len(kl)) * 2.0
    for k in kerbs[::7]:
        a = ring.kerb_left if k["side"] == "left" else ring.kerb_right
        mid = 0.5 * (k["s_start"] + k["s_end"]) % ring.length
        assert a[int(round(mid / 2.0)) % len(a)] > 0, k
    assert (kl > 0).mean() > 0.1 and (kr > 0).mean() > 0.1
    # none along the Döttinger Höhe straight
    dh = next(x for x in ring.meta["sections"] if x["name"] == "Döttinger Höhe")
    m = (s > dh["s_start"] + 100) & (s < dh["s_end"] - 100)
    assert m.any() and not (kl[m] > 0).any() and not (kr[m] > 0).any()


def test_karussell_is_banked_into_the_turn(ring):
    s = np.arange(len(ring.x)) * 2.0
    kar = next(x for x in ring.meta["sections"] if x["name"] == "Karussell")
    m = (s >= kar["s_start"]) & (s <= kar["s_end"])
    # a left turn: banked into it is the right edge raised (positive in the vehicle model)
    assert np.degrees(ring.bank[m]).mean() > 5.0
    assert ring.meta["checks"]["max_banking_at"] == "Karussell"
    assert np.percentile(np.abs(np.degrees(ring.bank)), 50) < 4.0


def test_road_and_named_corners(ring):
    v = from_template("coupe")
    road = D.road_from_track(ring, roughness=None)
    assert road.length == pytest.approx(ring.length, rel=1e-3)
    assert road.kerb_map
    hl, hr = road.edges
    assert np.median(hl + hr) == pytest.approx(ring.width, abs=0.1) and road.half_width == pytest.approx(0.5 * np.median(hl + hr), abs=0.3)
    cw = max(v.track_front, v.track_rear) + 0.25
    line = DR.racing_line(road, car_width=cw)
    # the line keeps the car on the road at every station, on the measured width there
    assert np.all(line.n <= hl - 0.5 * cw - 0.4 + 1e-6) and np.all(-line.n <= hr - 0.5 * cw - 0.4 + 1e-6)
    corners = DR.find_corners(road, line)
    assert len(corners) > 40
    named = [c["name"] for c in corners if c.get("name")]
    assert len(named) == len(corners)
    assert "Karussell" in named and "Wehrseifen" in named
    kar = next(c for c in corners if c["name"] == "Karussell")
    assert kar["direction"] == "left"


def test_terrain_never_rises_through_the_road(ring):
    """The ground grid of the 3D view is drawn as flat triangles: every cell that the road ribbon (asphalt and its
    grass strips, 16.5 m either side) crosses must lie wholly below the road there."""
    import json
    import os
    from veltr.vehicle import lapsim
    path = os.path.join(os.path.dirname(lapsim.__file__), "tracks", ring.meta["terrain_file"])
    T = json.load(open(path))
    Z = np.array(T["z_dm"], float).reshape(T["ny"], T["nx"]) / 10.0
    x, y, z = ring.x, ring.y, ring.z
    tx, ty = np.gradient(x), np.gradient(y)
    h = np.hypot(tx, ty)
    nx, ny = -ty / h, tx / h
    for off in np.arange(-16.5, 16.6, 1.5):
        i = np.floor((x + off * nx - T["x0"]) / T["dx"]).astype(int)
        j = np.floor((y + off * ny - T["y0"]) / T["dx"]).astype(int)
        top = np.max([Z[j, i], Z[j, i + 1], Z[j + 1, i], Z[j + 1, i + 1]], axis=0)
        assert (top < z - 0.2).all(), f"ground above the road {off:+.1f} m off the centreline"


@pytest.mark.slow
def test_optimal_driver_holds_its_line_through_the_first_kilometres(ring):
    """On a 9 m road an excursion of a metre or two puts wheels on the grass: the ideal driver keeps to its line
    (aiming along the direction the car travels, not where its nose points) and gets through Hatzenbach,
    Flugplatz and Schwedenkreuz without an incident."""
    road = D.road_from_track(ring)
    v = from_template("coupe")
    weather = D.Weather()
    line = DR.racing_line(road, car_width=max(v.track_front, v.track_rear) + 0.25)
    corners = DR.find_corners(road, line)
    sim = D.VehicleSim(v, road, weather, D.Options())
    drv = DR.Driver(sim, DR.SKILLS["optimal"], line, corners, DR.envelope(v, weather), seed=1)
    L = road.length
    sim.reset(s=L - 150.0, n=float(line.n[drv.station(L - 150.0)]), speed=0.0, gear=1)
    drv.replan()
    fixed = {"auto_clutch": 1, "rev_match": 1, "abs": 1, "tc": 0}
    nsub = max(int(round(drv.dt / sim.dt)), 1)
    err = []
    while sim.t < 200 and float(sim.S[D.S_S]) < L + 4000.0:
        sim.step(nsub, **fixed, **drv.control())
        s = float(sim.S[D.S_S])
        if s > L:
            err.append(float(sim.S[D.S_N]) - float(line.n[drv.station(s - L)]))
    assert float(sim.S[D.S_S]) >= L + 4000.0
    assert drv.incidents == 0, drv.events
    e = np.abs(np.array(err))
    assert np.sqrt(np.mean(e ** 2)) < 1.5 and np.percentile(e, 95) < 3.0


def _surfaces(road, n, v=None):
    v = v or from_template("coupe")
    sim = D.VehicleSim(v, road, D.Weather(), D.Options())
    sim.reset(s=40.0, n=n, speed=5.0, gear=1)
    sim.step(1, steer=0.0, throttle=0.0, brake=0.0, gear=1)
    return [int(x) for x in sim.OUT[D.O_SURF:D.O_SURF + 4]], v


def test_surveyed_edges_and_kerbs_in_the_physics():
    """A straight road 3 m to the left and 5 m to the right of its centreline with a 1 m kerb on the left only: the
    wheels are on the kerb, the road or the grass by where they are against those edges."""
    from veltr.vehicle.lapsim import Track
    s = np.arange(0.0, 200.0, 2.0)
    tr = Track("asym", s, np.zeros_like(s), width=8.0, closed=False, edge_left=np.full_like(s, 3.0),
               edge_right=np.full_like(s, 5.0), kerb_left=np.full_like(s, 1.0), kerb_right=np.zeros_like(s))
    road = D.road_from_track(tr, roughness=None)
    assert road.kerb_map and road.half_width == pytest.approx(4.0)
    v = from_template("coupe")
    half = 0.5 * v.track_front
    # wheels FL, FR, RL, RR: left wheels at n + half
    surf, _ = _surfaces(road, 3.0 + 0.5 - half, v)  # left wheels 0.5 m onto the 1 m kerb
    assert surf[0] == D.SURF_KERB and surf[1] == D.SURF_ROAD
    surf, _ = _surfaces(road, 4.0 + 0.3 - half, v)  # left wheels beyond the kerb
    assert surf[0] == D.SURF_GRASS
    surf, _ = _surfaces(road, -5.0 + 0.3 + half, v)  # right wheels just inside the wider right edge
    assert surf[1] == D.SURF_ROAD and surf[0] == D.SURF_ROAD
    surf, _ = _surfaces(road, -5.0 - 0.3 + half, v)  # right wheels past it: no kerb on that side
    assert surf[1] == D.SURF_GRASS
    # without kerbs the left edge is grass at once
    plain = D.road_from_track(tr, roughness=None, kerbs=False)
    surf, _ = _surfaces(plain, 3.0 + 0.5 - half, v)
    assert surf[0] == D.SURF_GRASS


def test_rule_kerbs_keep_their_width_option():
    """Tracks without surveyed kerbs keep the rule kerbs, their width from the options."""
    from veltr.vehicle.lapsim import handling_circuit
    road = D.road_from_track(handling_circuit(), roughness=None)
    assert not road.kerb_map
    kl, kr = road.kerb_widths(1.2)
    assert set(np.unique(kl)) <= {0.0, 1.2} and (kl > 0).any()
    hl, hr = road.edges
    assert np.allclose(hl, road.half_width) and np.allclose(hr, road.half_width)
