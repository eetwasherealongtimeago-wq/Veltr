"""Automated driver testing: evaluation, suggested changes and the batch simulation type."""
import os

import numpy as np
import pytest

from veltr.vehicle import driver as DR
from veltr.vehicle import dynamics as D
from veltr.vehicle import evaluation as E
from veltr.vehicle.lapsim import handling_circuit
from veltr.vehicle.templates import from_template


@pytest.fixture(scope="module")
def case():
    v = from_template("coupe")
    road = D.road_from_track(handling_circuit())
    line = DR.racing_line(road, car_width=max(v.track_front, v.track_rear) + 0.25)
    runs = {sk: [DR.drive(v, road, D.Weather(), sk, laps=3, seed=5, line=line)] for sk in ("intermediate", "optimal")}
    return E.CaseResult(v, road, D.Weather(), runs, qss_time=E.qss_on_line(v, road, line), label="coupe")


def test_evaluation_scores_and_bases(case):
    ev = E.evaluate(case)
    for k in ("stability", "drivability", "pace", "overall"):
        assert k in ev["scores"], k
        assert 0.0 <= ev["scores"][k]["value"] <= 100.0
        assert ev["scores"][k]["basis"] == "judgement"
    assert set(ev["rules"]) >= {"stability", "predictability", "drivability", "difficulty", "mistake_recovery", "overall"}
    # measures say where they come from
    assert all(m["basis"] in E.BASIS for m in ev["measures"].values())
    # the optimal driver is near, not beyond, the quasi-steady limit on the same line
    pot = ev["measures"]["usable_potential"]["value"]
    assert 80.0 < pot <= 103.0
    assert ev["adaptation"]["optimal"]["runs"] == 1
    assert len(ev["corner_times"]["optimal"]) == len(case.runs["optimal"][0].corners)
    for f in ev["findings"]:
        assert 0.0 <= f["severity"] <= 1.0 and f["basis"] == "calculated"
        assert all(s in E.CHANGES for s in f["suggest"])


def test_lap_measures_and_delta(case):
    r = case.runs["optimal"][0]
    zone, phase = DR.zones(case.road, r.corners)
    m = E.lap_measures(r.laps[-1], case.vehicle, case.road, zone, phase)
    assert 0.5 < m["max_lat_g"] < 1.6 and 0.5 < m["max_decel_g"] < 1.6
    assert len(m["tyre_mean_c"]) == 4 and all(20 < t < 140 for t in m["tyre_mean_c"])
    d = E.delta_time(r.laps[-1], case.runs["intermediate"][0].laps[-1])
    # the slower lap ends behind by the lap time difference
    gap = case.runs["intermediate"][0].laps[-1].time - r.laps[-1].time
    assert abs(d["delta"][-1] - gap) < 0.05 * abs(gap) + 0.5


def test_suggestions_apply_and_never_contradict():
    fs = [{"title": "a", "corner": 1, "severity": 0.8, "suggest": ["front_arb_soft", "rear_arb_stiff"]},
          {"title": "b", "corner": 2, "severity": 0.5, "suggest": ["front_arb_stiff"]},
          {"title": "c", "corner": None, "severity": 0.4, "suggest": ["brake_bias_fwd"]}]
    sug = E.suggestions(fs)
    keys = [s["key"] for s in sug]
    assert keys[0] == "front_arb_soft" and "front_arb_stiff" not in keys
    v = from_template("coupe")
    v2, aids = E.apply_changes(v, E.suggestions([{"title": "x", "corner": None, "severity": 1, "suggest": ["lsd"]}])[0]["changes"])
    assert v2.powertrain.differential.kind == "lsd" and v.powertrain.differential.kind != "lsd"  # the original is untouched
    v3, _ = E.apply_changes(v, [{"path": "brake_bias_front", "op": "add", "value": 0.5}])
    assert v3.brake_bias_front == 0.9  # clamped
    _, a = E.apply_changes(v, [{"path": "@aids.tc", "op": "set", "value": True}], {"abs": True})
    assert a == {"abs": True, "tc": True}


def test_verdicts():
    base = {"mean_last": 80.0, "incidents": 0, "rear_slide_s": 1.0}
    c = {"key": "k", "title": "t", "changes": []}
    assert E.verdict(base, c, {"mean_last": 79.5, "incidents": 0, "rear_slide_s": 1.0})["verified"]["verdict"] == "faster"
    assert E.verdict(base, c, {"mean_last": 80.5, "incidents": 0, "rear_slide_s": 1.0})["verified"]["verdict"] == "slower"
    assert E.verdict(base, c, {"mean_last": 79.0, "incidents": 1, "rear_slide_s": 1.0})["verified"]["verdict"].startswith("worse")
    assert E.verdict(base, c, {"mean_last": 80.05, "incidents": 0, "rear_slide_s": 0.2})["verified"]["verdict"] == "same pace, more stable"


@pytest.fixture()
def state(tmp_path, monkeypatch):
    monkeypatch.setenv("VELTR_HOME", str(tmp_path / "home"))
    from veltr.app.state import AppState
    st = AppState(autosave=False)
    yield st
    st.shutdown()


def _setup(state, tmp_path, params):
    from veltr.examples import create_example
    p = state.open_project(create_example("concept-gt", str(tmp_path / "projects")))
    lap = next(s for s in p.data["setups"].values() if s["type"] == "vehicle.lapsim")
    return p, p.add("setups", {"name": "Driver test", "type": "vehicle.drivertest", "vehicle": lap["vehicle"],
                               "track": lap.get("track") or "handling", "params": params}, prefix="s")


def test_drivertest_sim_type(state, tmp_path):
    from veltr.app import sims
    st = sims.get_type("vehicle.drivertest")
    assert st.needs == ("vehicle", "track") and st.status == "experimental"
    p, s = _setup(state, tmp_path, {"laps": 3, "skill_beginner": False, "skill_intermediate": False, "skill_professional": False,
                                    "verify": False, "workers": 1})
    r = state.run_sync(s["id"], timeout=600)
    assert r["status"] == "done"
    m = r["metrics"]
    assert 60 < m["best_lap_optimal"]["value"] < 110
    assert m["adapt_laps_optimal"]["value"] >= 1 and m["adapt_km_optimal"]["unit"] == "km"
    assert m["score_overall"]["verified"] is False  # judgement, not a measurement
    assert {"lap_times", "confidence", "speed", "gg", "tyres", "inputs"} <= set(r["charts"])
    c = r["summary"]["cases"][0]
    assert c["drivers"]["optimal"]["repeats"][0]["laps"][0]["time"] > 0
    assert any("not a safety assessment" in a for a in r["assumptions"])
    tel = os.path.join(p.run_dir(r["id"]), c["drivers"]["optimal"]["repeats"][0]["telemetry"])
    import json
    with open(tel) as f:
        t = json.load(f)
    lap1 = t["laps"]["1"]
    assert set(DR.CHANNELS) <= set(lap1) and len(lap1["v"]) == len(t["s"])


@pytest.mark.slow
def test_drivertest_across_conditions_in_worker_processes(state, tmp_path):
    p, s = _setup(state, tmp_path, {"laps": 2, "skill_beginner": False, "skill_intermediate": False, "also_weather": "wet",
                                    "verify": True, "verify_count": 1, "verify_laps": 2, "workers": 2})
    r = state.run_sync(s["id"], timeout=1200)
    assert r["status"] == "done"
    cases = r["summary"]["cases"]
    assert [c["weather"] for c in cases] == ["dry", "wet"]
    dry = cases[0]["drivers"]["optimal"]["best_lap"]
    wet = cases[1]["drivers"]["optimal"]["best_lap"]
    assert wet > dry * 1.05  # less grip in the wet
    assert "cases" in r["charts"]
    sug = cases[0]["evaluation"]["suggestions"]
    if sug:
        assert sug[0]["verified"] and "verdict" in sug[0]["verified"]
