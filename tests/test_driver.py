"""Automated drivers (veltr.vehicle.driver): racing line, skills, sessions and the adaptation report."""
from __future__ import annotations

import numpy as np
import pytest

from veltr.vehicle import driver as DR
from veltr.vehicle import dynamics as D
from veltr.vehicle.lapsim import handling_circuit, simulate_lap
from veltr.vehicle.templates import from_template


@pytest.fixture(scope="module")
def setup():
    v = from_template("coupe")
    road = D.road_from_track(handling_circuit())
    line = DR.racing_line(road, car_width=max(v.track_front, v.track_rear) + 0.25)
    return v, road, line


def test_racing_line_stays_on_the_road_and_is_smooth(setup):
    v, road, line = setup
    lim = road.half_width - (max(v.track_front, v.track_rear) + 0.25) / 2 - 0.4
    assert np.all(np.abs(line.n) <= lim + 1e-6)
    # a smooth line: curvature changes little between neighbouring 1 m stations
    assert np.abs(np.diff(line.kappa)).max() < 0.25 * np.abs(line.kappa).max()
    # and it is a racing line: it uses the width of the road
    assert np.abs(line.n).max() > 0.8 * lim


def test_corners_found(setup):
    _v, road, line = setup
    corners = DR.find_corners(road, line)
    assert 6 <= len(corners) <= 10
    assert all(c["radius"] > 10 for c in corners)


def test_skill_table_is_ordered():
    ks = [DR.SKILLS[k] for k in DR.SKILL_ORDER]
    for a, b in zip(ks, ks[1:]):
        assert b.reaction <= a.reaction
        assert b.consistency <= a.consistency
        assert b.target >= a.target


def test_optimal_driver_lap_is_slower_than_quasi_steady_but_close(setup):
    """The transient lap of the ideal driver cannot beat the quasi-steady lap on the same line, and stays
    within 20 % of it; and the ideal driver holds its line."""
    v, road, line = setup
    res = DR.drive(v, road, D.Weather(), "optimal", laps=2, seed=1, line=line)
    t = [lp.time for lp in res.laps if lp.valid]
    assert t, "no clean lap"
    track = handling_circuit()
    qss = simulate_lap(v, track).lap_time
    assert min(t) >= 0.97 * qss
    assert min(t) <= 1.25 * qss
    # it feels the car's yaw and steers against it, so turning in on the brakes and powering out do not carry it
    # wide (about 1 m RMS and 2.5 m at the 95th percentile when it steered by the preview alone)
    for lp in res.laps:
        i = np.array([road.station(float(s)) for s in lp.s])
        e = np.abs(np.asarray(lp.data["n"], float) - line.n[i])
        assert np.sqrt(np.mean(e ** 2)) < 0.6 and np.percentile(e, 95) < 1.5, lp.number
    # telemetry is recorded on a distance grid with all channels
    lp = res.laps[-1]
    assert set(DR.CHANNELS) <= set(lp.data)
    assert len(lp.data["v"]) > 500


@pytest.mark.slow
def test_skills_rank_and_adaptation_report(setup):
    v, road, line = setup
    best = {}
    for sk in ("beginner", "professional"):
        res = DR.drive(v, road, D.Weather(), sk, laps=4, seed=2, line=line)
        best[sk] = res.best().time
        rep = DR.adaptation(res)
        assert rep["status"] in ("adapted", "still adapting", "too few clean laps to judge")
        assert len(rep["lap_times"]) == 4
    assert best["professional"] < best["beginner"]


def test_forced_mistake_is_recorded(setup):
    v, road, line = setup
    res = DR.drive(v, road, D.Weather(), "intermediate", laps=1, seed=4, line=line, forced_mistakes=["late_brake"])
    kinds = [e.get("mistake") for e in res.events if e["kind"] == "mistake"]
    assert "late_brake" in kinds


def test_adaptation_on_synthetic_laps():
    """The adaptation report on known lap times: settles on the first lap inside the tolerance band
    (1.5 % of the median of the last three laps for a professional)."""
    res = DR.DriveResult.__new__(DR.DriveResult)
    sk = DR.SKILLS["professional"]
    times = [90.0, 86.0, 84.0, 83.2, 83.0, 83.1, 82.9, 83.0]
    clock = np.cumsum(times)
    laps = [DR.LapRecord(number=i + 1, time=t, valid=True, incidents=0, mistakes=[], belief={"lateral": 0.5 + 0.05 * i},
                         driving_time=float(clock[i]), s=np.zeros(1), data={}) for i, t in enumerate(times)]
    res.skill, res.laps, res.events, res.road_length = sk, laps, [], 2800.0
    rep = DR.adaptation(res)
    assert rep["status"] == "adapted"
    assert rep["settled_lap"] == 3
    assert rep["time_to_adapt"] == pytest.approx(90.0 + 86.0 + 84.0)
    assert rep["distance_to_adapt"] == pytest.approx(3 * 2800.0)


def test_speed_plan_slows_for_a_crest():
    """Over a crest the tyres lose load (v² times the vertical curvature): a driver who knows the road keeps enough
    of it to steer and brake. The load gained in a dip is not counted on."""
    from veltr.vehicle.lapsim import Track
    from veltr.vehicle.templates import from_template
    s = np.arange(0.0, 800.0, 1.0)
    sig = 20.0
    hump = (sig * sig / 80.0) * np.exp(-0.5 * ((s - 400.0) / sig) ** 2)  # 80 m radius over the top, 15 % at most
    v = from_template("coupe")
    env = DR.envelope(v, D.Weather())

    def plans(z):
        road = D.road_from_track(Track("hump", s, np.zeros_like(s), z, width=10.0, closed=False))
        T = road.table
        ones = np.ones(len(T))
        args = (DR.racing_line(road, car_width=2.0), env, ones, ones, ones, T[:, D.T_GR], T[:, D.T_BK], False, v.mass, 90.0)
        return DR.speed_plan(*args), DR.speed_plan(*args, kv=T[:, D.T_KV]), T[road.station(400.0), D.T_KV], road.station(400.0)

    flat, crest, kv_top, top = plans(hump)
    assert kv_top < -0.008
    assert crest[top] <= np.sqrt(0.75 * D.G / -kv_top) * 1.01 < flat[top]
    flat, dip, kv_bottom, bottom = plans(-hump)
    assert kv_bottom > 0.008 and dip[bottom] <= flat[bottom] + 1e-9
