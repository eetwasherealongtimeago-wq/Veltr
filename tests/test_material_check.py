"""A part without a material stops the run before it is queued (and before any meshing), with a message saying
which part and where to fix it, instead of failing after the mesh is built."""
import pytest

from veltr.app import sims


@pytest.fixture()
def beam(tmp_path, monkeypatch):
    monkeypatch.setenv("VELTR_HOME", str(tmp_path / "home"))
    from veltr.app.state import AppState
    from veltr.examples import create_example
    st = AppState(autosave=False)
    p = st.open_project(create_example("beam", str(tmp_path / "projects")))
    yield st, p
    st.shutdown()


def _strip_material(p):
    m = next(iter(p.data["models"].values()))
    for c in m["components"]:
        c["material"] = None
    return m


def _static(p):
    return next(s for s in p.data["setups"].values() if s["type"] == "structural.static")


def test_a_part_without_material_is_reported_before_the_run(beam):
    st, p = beam
    s = _static(p)
    assert sims.problems(p, s) == []
    m = _strip_material(p)
    out = sims.problems(p, s)
    assert len(out) == 1 and m["components"][0]["name"] in out[0] and "Model > Materials" in out[0]
    runs_before = len(p.data["runs"])
    meshed = []
    import veltr.meshing.tet as tet
    orig = tet.gmsh_mesh
    tet.gmsh_mesh = lambda *a, **k: meshed.append(1) or orig(*a, **k)
    try:
        with pytest.raises(ValueError, match="cannot start yet: No material is assigned"):
            st.submit_setup(s["id"])
    finally:
        tet.gmsh_mesh = orig
    assert len(p.data["runs"]) == runs_before  # nothing queued
    assert not meshed  # and nothing meshed


def test_every_solid_type_checks_materials(beam):
    _, p = beam
    _strip_material(p)
    for s in p.data["setups"].values():
        assert sims.problems(p, s), s["type"]
    sims._load()
    ids = [t.id for t in sims.REGISTRY.values() if t.check is not None]
    assert {"structural.static", "structural.modal", "structural.buckling", "thermal.conduction",
            "multiphysics.thermal_stress"} <= set(ids)


def test_the_setup_default_material_counts(beam):
    _, p = beam
    s = _static(p)
    _strip_material(p)
    p.update("setups", s["id"], {"params": {"default_material": "al_6061_t6"}})
    assert sims.problems(p, p.get("setups", s["id"])) == []


def test_an_unknown_material_is_reported(beam):
    _, p = beam
    s = _static(p)
    m = next(iter(p.data["models"].values()))
    m["components"][0]["material"] = "unobtainium"
    out = sims.problems(p, s)
    assert len(out) == 1 and "Unknown material" in out[0] and "unobtainium" in out[0]


def test_parts_left_out_of_the_analysis_do_not_count(beam):
    _, p = beam
    s = _static(p)
    m = next(iter(p.data["models"].values()))
    c = m["components"][0]
    p.update("setups", s["id"], {"components": ["no-such-part"]})
    c["material"] = None
    assert sims.problems(p, p.get("setups", s["id"])) == []


def test_the_api_reports_problems_before_a_run(beam, tmp_path):
    from fastapi.testclient import TestClient
    from veltr.app.server import create_app
    st, p = beam
    s = _static(p)
    _strip_material(p)
    with TestClient(create_app(st)) as c:
        c.headers.update({"x-veltr-token": st.token})
        _api_checks(c, s)


def _api_checks(c, s):
    r = c.get(f"/api/setups/{s['id']}/problems")
    assert r.status_code == 200, r.text
    assert "No material is assigned" in r.json()["problems"][0]
    r = c.get(f"/api/setups/{s['id']}/estimate")
    assert "No material is assigned" in r.json()["problems"][0]
    r = c.post(f"/api/setups/{s['id']}/run", json={})
    assert r.status_code >= 400 and "No material is assigned" in r.text
