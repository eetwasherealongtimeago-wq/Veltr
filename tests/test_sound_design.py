"""The physical sound model's settings: defaults from the vehicle, validation, storage and the TypeScript twin."""
import os
import re

import pytest

from veltr.app.project import Project
from veltr.vehicle import sound_design as sd
from veltr.vehicle.templates import from_template

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_keys_match_the_typescript_model():
    src = open(os.path.join(ROOT, "frontend", "src", "sound", "synth", "types.ts"), encoding="utf8").read()
    body = src[src.index("export interface SoundDesign {"):]
    body = body[:body.index("\n}")]
    ts_keys = set(re.findall(r"^\s+(\w+):", body, re.M))
    assert ts_keys == set(sd.SPEC)
    # the TypeScript defaults are the Python ones
    dflt = src[src.index("export const DEFAULT_DESIGN"):]
    dflt = dflt[:dflt.index("};")]
    for k, s in sd.SPEC.items():
        m = re.search(rf"\b{k}: ([^,\n]+)", dflt)
        assert m, k
        v = m.group(1).strip().strip('"')
        if isinstance(s.default, bool):
            assert v == str(s.default).lower(), k
        elif isinstance(s.default, (int, float)):
            assert float(v) == pytest.approx(float(s.default)), k
        else:
            assert v == s.default, k


def test_defaults_follow_the_vehicle():
    coupe = from_template("coupe").to_dict()
    d = sd.default_design(coupe)
    assert d["displacement_l"] == pytest.approx(3.9)  # 390 N·m peak at about 100 N·m per litre
    assert d["layout"] == "v8cross" or d["layout"] == "i6"
    coupe["sound"] = {"cylinders": 4, "displacement_l": 2.0}
    d = sd.default_design(coupe)
    assert d["layout"] == "i4" and d["displacement_l"] == 2.0
    race = sd.default_design(from_template("race").to_dict())
    assert race["gearbox"] == "sequential" and race["intake"] == "itb"
    ev = from_template("ev").to_dict()
    info = sd.vehicle_info(ev)
    assert info["ev"] and info["redline_rpm"] == 16000 and sd.default_design(ev)["listener"] == "cabin"
    info = sd.vehicle_info(coupe)
    assert not info["ev"] and info["gear_ratios"][0] == pytest.approx(3.1) and info["torque_curve"]["rpm"][0] == 1000
    assert info["cd_a"] == pytest.approx(0.32 * 2.0)


def test_clean_design_refuses_bad_values():
    assert sd.clean_design({"displacement_l": "3.0", "outlets": 2.4, "cat": False}) == {"displacement_l": 3.0, "outlets": 2, "cat": False}
    for bad in ({"nope": 1}, {"displacement_l": 50}, {"layout": "w16"}, {"cat": "yes"}, {"boost_bar": "x"}):
        with pytest.raises(ValueError):
            sd.clean_design(bad)
    assert sd.clean_design({"muffler": None}) == {"muffler": None}


def test_store_change_reset(tmp_path):
    p = Project.create(str(tmp_path / "p"), "t")
    v = p.add("vehicles", from_template("coupe").to_dict(), prefix="v")
    r = p.sound_design(v["id"])
    assert r["mode"] == "physical" and r["changed"] == [] and r["spec"]["sections"][0]["title"] == "Engine"
    r = p.update_sound_design(v["id"], {"design": {"muffler": "none", "layout": "v8flat"}, "mode": "physical", "volume": 0.5})
    assert r["design"]["muffler"] == "none" and r["design"]["layout"] == "v8flat" and r["changed"] == ["layout", "muffler"]
    assert r["volume"] == 0.5
    r = p.update_sound_design(v["id"], {"design": {"muffler": None}})
    assert r["design"]["muffler"] == "chambered" and r["changed"] == ["layout"]
    r = p.update_sound_design(v["id"], {"reset": True})
    assert r["changed"] == [] and r["design"]["layout"] == r["defaults"]["layout"]
    with pytest.raises(ValueError):
        p.update_sound_design(v["id"], {"mode": "loud"})
    with pytest.raises(ValueError):
        p.update_sound_design(v["id"], {"colour": 1})
    with pytest.raises(KeyError):
        p.sound_design("v_missing")


def test_stats_name_the_sound_model(tmp_path):
    from veltr.app.stats import vehicle_rows
    p = Project.create(str(tmp_path / "p"), "t")
    v = p.add("vehicles", from_template("coupe").to_dict(), prefix="v")
    p.update_sound_design(v["id"], {"design": {"layout": "v8cross", "muffler": "straight", "outlets": 2}})
    rows = vehicle_rows("coupe", p.get("vehicles", v["id"]), None)
    text = "\n".join(" ".join(str(c) for c in r) for r in rows)
    assert "physical model" in text and "V8 cross-plane" in text and "straight-through (packed) muffler" in text and "2 outlets" in text


def test_routes(tmp_path, monkeypatch):
    monkeypatch.setenv("VELTR_HOME", str(tmp_path / "home"))
    from fastapi.testclient import TestClient

    from veltr.app.server import create_app
    from veltr.app.state import AppState
    st = AppState(autosave=False)
    st.create_project("Sound", str(tmp_path / "projects"))
    try:
        c = TestClient(create_app(st, require_token=False))
        vid = c.post("/api/vehicles", json={"template": "hatchback"}).json()["id"]
        r = c.get(f"/api/vehicles/{vid}/sound-design")
        assert r.status_code == 200 and "design" in r.json() and r.json()["info"]["idle_rpm"] > 0
        r = c.patch(f"/api/vehicles/{vid}/sound-design", json={"design": {"turbo_size": "small", "induction": "turbo"}})
        assert r.status_code == 200 and r.json()["design"]["induction"] == "turbo"
        assert c.patch(f"/api/vehicles/{vid}/sound-design", json={"design": {"boost_bar": 9}}).status_code == 400
        assert c.get("/api/vehicles/v_nope/sound-design").status_code == 404
        assert c.get(f"/api/vehicles/{vid}/sound-design").json()["changed"] == ["induction", "turbo_size"]
    finally:
        st.shutdown()
