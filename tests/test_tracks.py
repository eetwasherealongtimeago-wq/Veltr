"""The built-in Nordschleife: its data checks against the published figures, and it drives in the vehicle model."""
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


def test_sections_in_lap_order(ring):
    names = [s["name"] for s in ring.meta["sections"]]
    for a, b in [("Hatzenbach", "Flugplatz"), ("Flugplatz", "Fuchsröhre"), ("Fuchsröhre", "Bergwerk"),
                 ("Bergwerk", "Karussell"), ("Karussell", "Pflanzgarten"), ("Pflanzgarten", "Döttinger Höhe")]:
        assert names.index(a) < names.index(b)
    starts = [s["s_start"] for s in ring.meta["sections"]]
    assert starts == sorted(starts)


def test_elevation_is_labelled_approximate_and_in_range(ring):
    z = ring.z
    # the published elevation difference is about 300 m
    assert 260 < z.max() - z.min() < 330
    acc = ring.meta["accuracy"]
    assert "Approximate" in acc["elevation"] and "Calculated" in acc["layout"]
    assert any("OpenStreetMap" in a for a in ring.meta["attribution"])
    # lowest at Breidscheid, in the Ahr valley
    assert ring.meta["checks"]["lowest_at"] in ("Breidscheid", "")


def test_road_and_named_corners(ring):
    v = from_template("coupe")
    road = D.road_from_track(ring, roughness=None)
    assert road.length == pytest.approx(ring.length, rel=1e-3)
    line = DR.racing_line(road, car_width=max(v.track_front, v.track_rear) + 0.25)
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
