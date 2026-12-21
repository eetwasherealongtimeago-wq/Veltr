"""Road scenarios checked against closed-form vehicle-dynamics results."""
import numpy as np
import pytest

from veltr.vehicle import scenarios as S
from veltr.vehicle.model import G, Vehicle


def plain(**kw) -> Vehicle:
    """A car with no aero and no rolling resistance, and tyres whose friction does not fall with load."""
    v = Vehicle(**kw)
    v.aero.Cd = v.aero.Cl_front = v.aero.Cl_rear = 0.0
    v.drag_rolling_coeff = 0.0
    for t in (v.tire_front, v.tire_rear):
        t.pDx2 = 0.0
    v.max_brake_torque = 1e6
    return v


def test_understeer_gradient_matches_bicycle_model():
    v = plain(weight_front=0.60)
    sw = S.cornering_sweep(v, 60.0)
    K, Kb = sw["understeer_gradient"], S.bicycle_understeer_gradient(v)
    assert Kb > 0  # nose-heavy car on equal tyres understeers
    assert K == pytest.approx(Kb, rel=0.03)
    assert sw["reason"].startswith("front axle")
    # steer angle = L/R + K ay in the linear range
    st = S.corner_state(v, 60.0, 8.0)
    assert np.degrees(st.steer) == pytest.approx(np.degrees(v.wheelbase / 60 + Kb * st.ay), rel=0.01)


def test_corner_limit_matches_steady_state_lateral_limit():
    v = plain()
    for R in (25.0, 80.0):
        v_lim, st = S.corner_limit(v, R)
        assert v_lim ** 2 / R == pytest.approx(v.max_lateral_accel(v_lim), rel=0.01)
        assert max(st.util_f, st.util_r) == pytest.approx(1.0, abs=0.01)


def test_banked_turn_neutral_speed_needs_no_tyre_force():
    v = plain()
    R, bank = 100.0, 15.0
    V = np.sqrt(G * R * np.tan(np.radians(bank)))
    st = S.corner_state(v, R, V, bank_deg=bank)
    assert abs(st.ay) < 1e-9
    assert abs(st.alpha_f) < 1e-6 and abs(st.alpha_r) < 1e-6
    assert st.gz == pytest.approx(G / np.cos(np.radians(bank)), rel=1e-9)
    # banking raises the limit speed, an adverse camber lowers it
    flat = S.corner_limit(v, R)[0]
    assert S.corner_limit(v, R, bank_deg=bank)[0] > flat > S.corner_limit(v, R, bank_deg=-5)[0]


def test_braking_or_power_mid_corner_lowers_the_limit():
    v = Vehicle()
    base = S.corner_limit(v, 50.0)[0]
    assert S.corner_limit(v, 50.0, ax=-5.0)[0] < base
    assert S.corner_limit(v, 50.0, ax=3.0)[0] < base


@pytest.mark.parametrize("axle", ["rear", "front", "awd"])
def test_traction_limited_gradeability(axle):
    v = plain()
    v.powertrain.driven_axle = axle
    mu = v.tire_front.pDx1
    L, h, a, b = v.wheelbase, v.cg_height, v.a, v.b
    expect = {"rear": mu * a / (L - mu * h), "front": mu * b / (L + mu * h), "awd": mu}[axle]
    assert S.traction_limit_grade(v) == pytest.approx(expect, rel=1e-4)


def test_parking_brake_on_rear_wheels():
    v = plain()
    mu, L, h, a = v.tire_rear.pDx1, v.wheelbase, v.cg_height, v.a
    assert S.parking_grade(v, facing_uphill=True) == pytest.approx(mu * a / (L - mu * h), rel=1e-4)
    assert S.parking_grade(v, facing_uphill=False) == pytest.approx(mu * a / (L + mu * h), rel=1e-4)


def test_braking_distance_with_ideal_bias_and_on_a_slope():
    v = plain()
    mu = v.tire_front.pDx1
    v.brake_bias_front = (v.b + mu * v.cg_height) / v.wheelbase  # ideal distribution for mu g
    V = 27.0
    r = S.stopping_distance(v, V, 0.0)
    assert r["distance"] == pytest.approx(V * V / (2 * mu * G), rel=1e-3)
    assert r["time"] == pytest.approx(V / (mu * G), rel=1e-3)
    # downhill is longer, uphill shorter
    assert S.stopping_distance(v, V, -0.1)["distance"] > r["distance"] > S.stopping_distance(v, V, 0.1)["distance"]


def test_side_slope_thresholds():
    v = plain()
    s = S.side_slope(v)
    t = 0.5 * (v.track_front + v.track_rear)
    assert s["rollover_deg"] == pytest.approx(np.degrees(np.arctan(t / (2 * v.cg_height))))
    assert s["first"] in ("slides", "rolls over")


def test_descent_brake_power_balance():
    v = plain()
    grade, V = -0.08, 20.0
    d = S.descent(v, grade, V, 2000.0)
    assert d["brake_power"] == pytest.approx(v.mass * G * np.sin(np.arctan(0.08)) * V, rel=1e-9)
    assert d["discs"]["front"]["peak"] > d["discs"]["rear"]["peak"]  # front bias above one half


def test_surfaces_scale_grip():
    v = plain()
    wet, s = S.with_surface(v, "wet_asphalt")
    assert v.tire_front.lambda_mu == 1.0  # the original is untouched
    assert wet.tire_front.lambda_mu == pytest.approx(s["mu"])
    assert S.traction_limit_grade(wet) < S.traction_limit_grade(v)
    assert S.corner_limit(wet, 50.0)[0] == pytest.approx(S.corner_limit(v, 50.0)[0] * np.sqrt(0.7), rel=0.02)
    with pytest.raises(ValueError):
        S.with_surface(v, "lava")


def test_quarter_car_frequencies_are_exact():
    q = S.QuarterCar(ms=300.0, mu=40.0, ks=30000.0, cs=0.0, kt=200000.0, ct=0.0)
    f = q.natural_frequencies()
    A, _ = q.state_space()
    ev = sorted(abs(np.linalg.eigvals(A).imag) / (2 * np.pi))
    assert f["body_hz"] == pytest.approx(ev[0], rel=1e-9)
    assert f["wheel_hop_hz"] == pytest.approx(ev[-1], rel=1e-9)
    # very stiff tyre: the body mode tends to sqrt(ks/ms)
    stiff = S.QuarterCar(ms=300.0, mu=40.0, ks=30000.0, cs=0.0, kt=1e10, ct=0.0)
    assert stiff.natural_frequencies()["body_hz"] == pytest.approx(np.sqrt(30000 / 300) / (2 * np.pi), rel=1e-4)


def test_wk_weighting_matches_iso_2631_table():
    f = [1.0, 4.0, 8.0, 16.0]
    table = [0.482, 0.967, 1.036, 0.768]  # ISO 2631-1 Table 3, Wk
    assert np.allclose(S.wk_weighting(f), table, rtol=0.02)


def test_road_class_psd_and_spectral_vs_time_rms():
    assert S.road_psd("B", 0.1) == pytest.approx(64e-6)
    assert S.road_psd("C", 0.2) == pytest.approx(256e-6 / 4)
    q = S.QuarterCar.from_vehicle(Vehicle())
    V = 20.0
    spec = q.spectral_rms("C", V)
    x, z = S.random_road("C", 1418.0, dx=0.05, seed=3, n_waves=4000)
    # the road's variance is the PSD's integral over the band
    n = np.linspace(S.N_MIN, S.N_MAX, 20001)
    assert np.var(z) == pytest.approx(np.trapezoid(S.road_psd("C", n), n), rel=0.07)
    r = q.simulate_linear(x / V, z)
    keep = r["t"] > 3.0
    assert np.sqrt(np.mean(r["accel"][keep] ** 2)) == pytest.approx(spec["accel_rms"], rel=0.07)
    assert np.sqrt(np.mean(r["travel"][keep] ** 2)) == pytest.approx(spec["travel_rms"], rel=0.07)
    # rougher roads scale linearly in RMS: each class quadruples the PSD
    assert q.spectral_rms("D", V)["accel_rms"] == pytest.approx(2 * spec["accel_rms"], rel=1e-9)


def test_bump_response_returns_to_rest():
    q = S.QuarterCar.from_vehicle(Vehicle())
    t, z = S.bump_profile(0.02, 1.5, 8.0, tail=3.0)
    r = q.simulate(t, z)
    assert abs(r["zs"][-1]) < 1e-3 and abs(r["travel"][-1]) < 1e-3
    assert r["travel"].max() > 0.0  # wheel moves up towards the body on the bump
    # a gentle bump keeps the tyre loaded and off the stop: the nonlinear and linear responses agree
    assert r["airborne_s"] == 0.0 and r["on_stop_s"] == 0.0
    lin = q.simulate_linear(t, z)
    assert np.max(np.abs(r["travel"] - lin["travel"])) < 1e-3 * np.max(np.abs(lin["travel"]))
    assert np.max(np.abs(r["accel"] - lin["accel"])) < 1e-3 * np.max(np.abs(lin["accel"]))
    assert S.comfort_label(0.2) == "not uncomfortable" and S.comfort_label(3.0) == "extremely uncomfortable"


def test_harsh_bump_lifts_the_wheel_and_hits_the_stop():
    q = S.QuarterCar.from_vehicle(Vehicle())
    t, z = S.bump_profile(0.15, 1.0, 8.0, tail=2.0)
    r = q.simulate(t, z)
    lin = q.simulate_linear(t, z)
    assert lin["contact"].min() < 0  # the linear model would pull the road
    assert r["contact"].min() == pytest.approx(0.0, abs=1e-9) and r["airborne_s"] > 0
    assert r["on_stop_s"] > 0 and r["travel"].max() > q.travel
    assert np.max(np.abs(r["zs"][-200:])) < 5e-3  # settles again


# ------------------------------------------------------------------ tracks with hills and banking
def test_track_segments_with_grade_and_bank():
    from veltr.vehicle.lapsim import Track, closed_circuit, simulate_lap
    t = Track.from_segments("Hill", [("straight", 100, 5.0), {"type": "corner", "radius": 50, "angle": 90, "bank": 8},
                                     ("straight", 100, -5.0), ("corner", 50, -90, 0, 8)], closed=False)
    assert t.z[-1] == pytest.approx(0.0, abs=1e-9) and t.z.max() == pytest.approx(5.0, rel=1e-6)
    # into-the-turn banking: + on the left corner, - (right edge down) on the right corner
    assert np.degrees(t.bank).max() == pytest.approx(8.0) and np.degrees(t.bank).min() == pytest.approx(-8.0)
    s, kappa, grade, bank, _ = t.resampled(1.0)
    assert grade[10] == pytest.approx(0.05, rel=1e-3)
    # a closed loop that climbs without descending gets a warning and an even correction
    loop = Track.from_segments("Up", [("straight", 200, 2.0), ("corner", 50, 180), ("straight", 200), ("corner", 50, 180)])
    assert loop.meta["warnings"] and abs(loop.z[0]) < 1e-9
    with pytest.raises(ValueError):
        Track.from_segments("Bad", [("hairpin", 10)])
    # closing a circuit keeps the grades of the fixed segments
    sq = [("straight", 300), ("corner", 60, 90), ("straight", 200, 3.0), ("corner", 60, 90), ("straight", 300), ("corner", 60, 90),
          ("straight", 200), ("corner", 60, 90)]
    closed = closed_circuit("Square", sq, free=(0, 6))
    assert closed.meta["segments"][2] == ["straight", 200.0, 3.0, 0.0] and closed.meta.get("warnings")
    # climbing and descending costs lap time against the same loop on the flat
    flat = Track.from_segments("Flat", [("straight", 400), ("corner", 80, 180), ("straight", 400), ("corner", 80, 180)])
    hilly = Track.from_segments("Hilly", [("straight", 400, 4.0), ("corner", 80, 180), ("straight", 400, -4.0), ("corner", 80, 180)])
    assert not hilly.meta.get("warnings")
    v = Vehicle()
    assert simulate_lap(v, hilly).lap_time > simulate_lap(v, flat).lap_time


# ------------------------------------------------------------------ through the app
def test_scenario_sims_run_in_a_project(tmp_path, monkeypatch):
    monkeypatch.setenv("VELTR_HOME", str(tmp_path / "home"))
    from veltr.app.reporting import run_report
    from veltr.app.state import AppState
    from veltr.examples import create_example
    state = AppState(autosave=False)
    try:
        p = state.open_project(create_example("concept-gt", str(tmp_path / "projects")))
        vid = next(iter(p.data["vehicles"]))
        out = {}
        for typ, params in (("vehicle.cornering", {"radius_m": 40.0, "accel_g": -0.3}), ("vehicle.hills", {}),
                            ("vehicle.ride", {"road_class": "D"})):
            s = p.add("setups", {"name": typ, "type": typ, "vehicle": vid, "preset": "preview", "params": params})
            out[typ] = state.run_sync(s["id"], timeout=120)
            assert out[typ]["status"] == "done", out[typ].get("error")
            assert "<svg" in run_report(p, out[typ]["id"])
        c = out["vehicle.cornering"]["metrics"]
        assert 30 < c["corner_limit_kmh"]["value"] < 120
        h = out["vehicle.hills"]["metrics"]
        assert h["stop_downhill_m"]["value"] > h["stop_flat_m"]["value"] > h["stop_uphill_m"]["value"]
        assert h["park_uphill_pct"]["value"] > h["park_downhill_pct"]["value"]
        r = out["vehicle.ride"]["metrics"]
        assert 0.5 < r["front_body_hz"]["value"] < 3 and r["front_comfort_rms"]["value"] > 0
        # a wet road slows the lap
        lap = next(s for s in p.data["setups"].values() if s["type"] == "vehicle.lapsim")
        dry = state.run_sync(lap["id"], timeout=120)["metrics"]["lap_time_s"]["value"]
        wet = p.add("setups", {**{k: x for k, x in lap.items() if k not in ("id", "created", "modified")}, "name": "Wet",
                               "params": {**(lap.get("params") or {}), "surface": "wet_asphalt"}})
        assert state.run_sync(wet["id"], timeout=120)["metrics"]["lap_time_s"]["value"] > dry * 1.05
    finally:
        state.shutdown()


def test_vehicle_templates_and_track_endpoints(tmp_path, monkeypatch):
    monkeypatch.setenv("VELTR_HOME", str(tmp_path / "home"))
    from fastapi.testclient import TestClient
    from veltr.app.server import create_app
    from veltr.app.state import AppState
    from veltr.vehicle.templates import TEMPLATES, characteristics, from_template
    for k in TEMPLATES:
        c = characteristics(from_template(k))
        assert 0.5 < c["front_body_hz"] < 6 and c["peak_power_kw"] > 50 and c["lateral_g_60kmh"] > 0.7
    state = AppState(autosave=False)
    try:
        c = TestClient(create_app(state, require_token=False))
        assert c.post("/api/projects", json={"name": "Roads", "folder": str(tmp_path / "p")}).status_code == 200
        assert len(c.get("/api/vehicles/templates").json()["templates"]) == len(TEMPLATES)
        v = c.post("/api/vehicles", json={"template": "ev", "name": "My EV"}).json()
        assert v["name"] == "My EV" and v["powertrain"]["driven_axle"] == "awd"
        ch = c.get(f"/api/vehicles/{v['id']}/characteristics").json()
        assert ch["top_speed_by_gearing_kmh"] > 150
        t = c.post("/api/entities/tracks", json={"name": "Hill loop", "kind": "segments", "closed": True, "auto_close": True, "segments": [
            {"type": "straight", "length": 300, "grade": 4}, {"type": "corner", "radius": 60, "angle": 90},
            {"type": "straight", "length": 200}, {"type": "corner", "radius": 60, "angle": 90, "bank": 6},
            {"type": "straight", "length": 280, "grade": -4}, {"type": "corner", "radius": 60, "angle": 90},
            {"type": "straight", "length": 180}, {"type": "corner", "radius": 60, "angle": 90}]}).json()
        g = c.get(f"/api/tracks/{t['id']}/geometry").json()
        assert g["closure_error_m"] < 1e-6 and max(g["bank_deg"]) == pytest.approx(6.0)
        climb = g["segments"][0][1] * 0.04  # the first straight may be one of the two lengthened to close the loop
        assert max(g["z"]) == pytest.approx(climb, rel=0.02) and g["climb_m"] == pytest.approx(climb, rel=0.02)
        assert c.get("/api/tracks/handling/geometry").json()["length_m"] > 1000
        s = c.post("/api/entities/setups", json={"name": "Lap", "type": "vehicle.lapsim", "vehicle": v["id"], "track": t["id"],
                                                 "preset": "preview"}).json()
        assert state.run_sync(s["id"], timeout=120)["status"] == "done"
    finally:
        state.shutdown()
