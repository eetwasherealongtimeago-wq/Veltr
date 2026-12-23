"""Wing (vortex lattice) setups analyse the wings in the setup's Wings list, the list the Wings editor and the
optimiser change; settings that hold lists or objects cannot be overwritten with text that is not JSON."""
import pytest

from veltr.app import sims


@pytest.fixture()
def gt(tmp_path, monkeypatch):
    monkeypatch.setenv("VELTR_HOME", str(tmp_path / "home"))
    from veltr.app.state import AppState
    from veltr.examples import create_example
    st = AppState(autosave=False)
    p = st.open_project(create_example("concept-gt", str(tmp_path / "projects")))
    yield st, p
    st.shutdown()


def _wing_setup(p):
    return next(s for s in p.data["setups"].values() if s["type"] == "aero.vlm")


def _downforce(st, sid):
    rec = st.run_sync(sid, timeout=120, use_cache=False)
    assert rec["status"] == "done", rec.get("error")
    return rec["metrics"]["downforce"]["value"]


def test_the_wings_editor_changes_what_is_analysed(gt):
    st, p = gt
    s = _wing_setup(p)
    assert s["wings"] and "wings" not in (s.get("params") or {})
    base = _downforce(st, s["id"])
    wings = [dict(w) for w in s["wings"]]
    wings[0]["incidence_deg"] = 12.0  # more incidence on an inverted wing: more downforce
    p.update("setups", s["id"], {"wings": wings})
    more = _downforce(st, s["id"])
    assert more > 1.1 * base
    wings.append({"name": "beam wing", "span": 1.0, "chord": 0.15, "airfoil": "4412", "incidence_deg": 4.0,
                  "height": 0.45, "x_le": 3.8, "inverted": True})
    p.update("setups", s["id"], {"wings": wings})
    assert _downforce(st, s["id"]) > more


def test_older_setups_keep_their_wings_setting(gt):
    """Before the Wings list, the wings were the 'wings' setting; such setups still run on them."""
    st, p = gt
    s = _wing_setup(p)
    wings = s["wings"]
    old = p.add("setups", {"name": "Old wing", "type": "aero.vlm", "params": {"speed_kmh": 200.0, "wings": wings}})
    new = _downforce(st, s["id"])
    assert _downforce(st, old["id"]) == pytest.approx(new, rel=1e-12)


def test_a_setup_with_no_wings_says_so(gt):
    st, p = gt
    s = _wing_setup(p)
    p.update("setups", s["id"], {"wings": []})
    assert sims.problems(p, p.get("setups", s["id"])) == ["There are no wing elements: add one in the Wings section."]
    with pytest.raises(ValueError, match="cannot start yet: There are no wing elements"):
        st.submit_setup(s["id"])


def test_the_wings_setting_is_not_in_the_settings_form():
    sims._load()
    spec = {p.name: p for p in sims.get_type("aero.vlm").params}
    assert spec["wings"].hidden and spec["wings"].to_dict()["hidden"] is True
    assert not spec["speed_kmh"].hidden


def test_list_settings_reject_text_that_is_not_json():
    """The settings form once saved '[object Object]' over a list when a field lost focus."""
    st = sims.get_type("structural.static")
    with pytest.raises(ValueError, match="Local refinements: '\\[object Object\\]' is not valid JSON"):
        sims.resolve_params(st, {"params": {"refinements": "[object Object]"}})
    with pytest.raises(ValueError, match="must be a list or an object"):
        sims.resolve_params(st, {"params": {"refinements": "3"}})
    got = sims.resolve_params(st, {"params": {"refinements": '[{"type": "sphere", "center": [0, 0, 0], "radius": 0.01, "size": 0.001}]'}})
    assert got["refinements"][0]["radius"] == 0.01
