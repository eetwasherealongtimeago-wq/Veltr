"""Application layer: project store, revisions, model updates, cache, jobs, simulations through the
registry, reports, and the local server's security and endpoints."""
import os
import threading
import time

import numpy as np
import pytest

from veltr.geometry import primitives as P


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("VELTR_HOME", str(tmp_path / "home"))
    return tmp_path


@pytest.fixture()
def state(home):
    from veltr.app.state import AppState
    st = AppState(autosave=False)
    yield st
    st.shutdown()


# ------------------------------------------------------------------ project store
def test_project_entities_revisions_and_restore(state, home):
    p = state.create_project("Store test", str(home / "projects"))
    v = p.add("vehicles", {"name": "Car", "mass": 1300.0, "tire_front": {"Fz0": 4000.0}}, prefix="v")
    p.update("vehicles", v["id"], {"mass": 1250.0, "tire_front": {"R0": 0.31}})
    got = p.get("vehicles", v["id"])
    assert got["mass"] == 1250.0 and got["tire_front"] == {"Fz0": 4000.0, "R0": 0.31}  # deep merge keeps siblings
    r1 = p.commit("baseline")
    p.update("vehicles", v["id"], {"mass": 1400.0})
    p.commit("heavier")
    d = p.diff_revisions(r1["revision"])
    assert d["vehicles"]["changed"] == [v["id"]]
    assert {"path": "mass", "before": 1250.0, "after": 1400.0} in d["vehicles"]["fields"][v["id"]]
    p.restore(r1["revision"])
    assert p.get("vehicles", v["id"])["mass"] == 1250.0
    dup = p.duplicate("vehicles", v["id"], "Car copy")
    assert dup["id"] != v["id"] and dup["mass"] == 1250.0
    p.save()
    path = p.path
    state.close_project()
    from veltr.app.project import Project
    q = Project.open(path)
    assert q.get("vehicles", v["id"])["mass"] == 1250.0
    q.close()


def test_project_lock_blocks_second_open(state, home):
    from veltr.app.project import Project, ProjectLocked
    p = state.create_project("Locked", str(home / "projects"))
    with pytest.raises(ProjectLocked):
        Project.open(p.path)


def test_model_reimport_keeps_assignments_and_marks_runs_stale(state, home):
    p = state.create_project("Models", str(home / "projects"))
    m = p.add_model_meshes("Bracket", [("plate", P.box((0.2, 0.1, 0.01))), ("rib", P.box((0.2, 0.01, 0.05), center=(0, 0, 0.03)))],
                           materials={"plate": "al_6061_t6"})
    assert m["revision"] == 1
    from veltr.geometry.io import write_obj
    fn = str(home / "bracket_v2.obj")
    write_obj(fn, [P.box((0.25, 0.1, 0.01), name="plate"), P.box((0.25, 0.01, 0.05), center=(0, 0, 0.03), name="rib")])
    from veltr.app import sims
    s = p.add("setups", {"name": "Static", "type": "structural.static", "model": m["id"]})
    run = p.new_run(s, sims.inputs_hash(p, s))
    p.finish_run(run["id"], "done", {"metrics": {}})
    p.refresh_staleness()
    assert not p.data["runs"][run["id"]].get("stale")
    m2 = p.import_model(fn, model_id=m["id"], unit="m", repair=False)
    assert m2["revision"] == 2
    plate = next(c for c in m2["components"] if c["name"] == "plate")
    assert plate["material"] == "al_6061_t6"  # carried over by component name
    p.refresh_staleness()
    assert p.data["runs"][run["id"]]["stale"]  # the geometry changed under this result
    # the earlier revision is still there for comparisons
    assert p.model_meshes(m["id"], rev=1)[0][1].bounds[1][0] == pytest.approx(0.1)


def test_archive_roundtrip(state, home):
    from veltr.app.project import Project
    p = state.create_project("Archive me", str(home / "projects"))
    p.add_model_meshes("Box", [("box", P.box((0.1, 0.1, 0.1)))])
    p.add("notes", {"name": "n", "text": "hello"})
    arc = p.export_archive(str(home / "a.veltrz"))
    path = Project.import_archive(arc, str(home / "imported"))
    q = Project.open(path)
    assert len(q.data["models"]) == 1 and q.model_meshes(next(iter(q.data["models"])))[0][1].n_faces == 12
    q.close()


# ------------------------------------------------------------------ cache and jobs
def test_result_cache_roundtrip(home):
    from veltr.app.cache import ResultCache, make_key
    c = ResultCache(str(home / "cache"), max_bytes=10_000)
    src = home / "run"
    src.mkdir()
    (src / "a.bin").write_bytes(b"x" * 3000)
    k = make_key({"a": 1}, "v1")
    assert make_key({"a": 1}, "v1") == k and make_key({"a": 2}, "v1") != k
    c.put(k, str(src), ["a.bin"], {"metrics": {"x": 1}})
    dest = home / "restored"
    dest.mkdir()
    got = c.restore(k, str(dest))
    assert got["metrics"] == {"x": 1} and (dest / "a.bin").read_bytes() == b"x" * 3000
    for i in range(5):  # exceed the budget: least recently used entries go
        c.put(make_key(i), str(src), ["a.bin"], {})
        time.sleep(0.01)
    assert c.usage()["bytes"] <= 10_000 and c.get(make_key(4)) is not None


def test_job_queue_priority_cancel_and_events():
    from veltr.app.jobs import JobManager
    jm = JobManager(heavy_slots=1, light_slots=1)
    q = jm.subscribe()
    started = threading.Event()

    def slow(ctx):
        started.set()
        for i in range(200):
            ctx.check()
            ctx.progress(i / 200, f"step {i}")
            time.sleep(0.01)
        return "finished"

    j1 = jm.submit(slow, "slow", resource="heavy")
    j2 = jm.submit(lambda ctx: 42, "quick", resource="heavy")
    started.wait(5)
    assert jm.get(j2.id).status == "queued"  # one heavy slot
    assert jm.cancel(j1.id)
    assert jm.wait(j1.id, 10).status == "cancelled"
    assert jm.wait(j2.id, 10).result == 42
    types = set()
    while not q.empty():
        ev = q.get_nowait()
        types.add(ev["type"])
    assert {"job.queued", "job.started", "job.finished"} <= types
    jm.shutdown()


# ------------------------------------------------------------------ simulations through the registry
def test_registry_schema_and_params():
    from veltr.app import sims
    schemas = {t["id"]: t for t in sims.all_types()}
    assert {"aero.lbm", "aero.openfoam", "aero.vlm", "structural.static", "thermal.conduction", "vehicle.lapsim"} <= set(schemas)
    assert schemas["aero.vlm"]["params"] and schemas["vehicle.brakes"]["status"] == "experimental"
    with pytest.raises(ValueError):
        sims.validate_params(sims.get_type("aero.lbm"), {"cells_per_length": 1})


def test_examples_build_and_light_setups_run(state, home):
    from veltr.app.reporting import run_report
    from veltr.examples import EXAMPLES, create_example
    for eid in EXAMPLES:
        path = create_example(eid, str(home / "projects"))
        assert os.path.exists(os.path.join(path, "project.json"))
    p = state.open_project(create_example("concept-gt", str(home / "projects")))
    by_type = {s["type"]: s for s in p.data["setups"].values()}
    lap = state.run_sync(by_type["vehicle.lapsim"]["id"], timeout=120)
    assert 60 < lap["metrics"]["lap_time_s"]["value"] < 100
    again = state.run_sync(by_type["vehicle.lapsim"]["id"], timeout=60)
    assert again.get("cached_from") == lap["id"]
    assert again["metrics"]["lap_time_s"]["value"] == lap["metrics"]["lap_time_s"]["value"]
    perf = state.run_sync(by_type["vehicle.performance"]["id"], timeout=120)
    top = perf["metrics"]["top_speed_kmh"]["value"]
    assert top > 200  # power vs drag; must not be cut short by gear chatter
    assert perf["metrics"]["t_0_100"]["value"] < perf["metrics"]["quarter_mile_s"]["value"] < 16
    vlm = state.run_sync(by_type["aero.vlm"]["id"], timeout=60)
    assert vlm["metrics"]["downforce"]["value"] > 0
    html = run_report(p, lap["id"])
    assert "<svg" in html and "Provenance" in html and "Limitations" in html
    html2 = run_report(p, again["id"], compare_to=lap["id"])
    assert "Change from baseline" in html2


def test_beam_example_matches_beam_theory(state, home):
    from veltr.examples import create_example
    from veltr.materials import get
    p = state.open_project(create_example("beam", str(home / "projects")))
    s = next(s for s in p.data["setups"].values() if s["type"] == "structural.static")
    rec = state.run_sync(s["id"], timeout=300)
    E, I = get("steel_s355")["E"], 0.05 * 0.1 ** 3 / 12
    assert rec["metrics"]["max_displacement_mm"]["value"] == pytest.approx(1000 / (3 * E * I) * 1e3, rel=0.03)


def test_changing_loads_or_supports_reruns_instead_of_reusing_the_cache(state, home):
    """Loads, supports and the parts analysed are inputs: changing one marks earlier runs out of date and a new run
    computes instead of returning the stored result. Renaming a load changes nothing."""
    from veltr.app import sims
    from veltr.examples import create_example
    p = state.open_project(create_example("beam", str(home / "projects")))
    s = next(s for s in p.data["setups"].values() if s["type"] == "structural.static")
    h0 = sims.inputs_hash(p, s)
    renamed = {**s, "loads": [{**s["loads"][0], "name": "Renamed"}]}
    assert sims.inputs_hash(p, renamed) == h0
    for change in ({"loads": [{**s["loads"][0], "value": [0, 0, -2000.0]}]},
                   {"supports": [{**s["supports"][0], "dofs": [1, 1, 0]}]},
                   {"components": ["not-a-part"]}):
        assert sims.inputs_hash(p, {**s, **change}) != h0, change
    bare = {k: v for k, v in s.items() if k not in sims.SETUP_INPUTS}
    assert sims.inputs_hash(p, {**bare, "loads": [], "probes": None}) == sims.inputs_hash(p, bare)  # absent or empty: as before

    first = state.run_sync(s["id"], timeout=300)
    p.update("setups", s["id"], {"loads": [{**s["loads"][0], "value": [0, 0, -2000.0]}]})
    p.refresh_staleness()
    assert p.data["runs"][first["id"]]["stale"]
    second = state.run_sync(s["id"], timeout=300)
    assert not second.get("cached_from")
    d1, d2 = first["metrics"]["max_displacement_mm"]["value"], second["metrics"]["max_displacement_mm"]["value"]
    assert d2 == pytest.approx(2 * d1, rel=1e-6)  # linear: twice the load, twice the deflection


def test_thermal_setup_temperatures_are_celsius(state, home):
    p = state.create_project("Rod", str(home / "projects"))
    m = p.add_model_meshes("Rod", [("rod", P.box((0.2, 0.02, 0.02), center=(0.1, 0, 0)))], materials={"rod": "al_6061_t6"})
    s = p.add("setups", {"name": "Rod", "type": "thermal.conduction", "model": m["id"], "preset": "preview",
                         "params": {"element_size": 0.01},
                         "thermal_bcs": [
                             {"type": "temperature", "value": 100.0, "selection": {"kind": "plane", "point": [0, 0, 0], "normal": [1, 0, 0], "tol": 1e-5}},
                             {"type": "temperature", "value": 0.0, "selection": {"kind": "plane", "point": [0.2, 0, 0], "normal": [1, 0, 0], "tol": 1e-5}}]})
    rec = state.run_sync(s["id"], timeout=120)
    assert rec["metrics"]["max_temperature_C"]["value"] == pytest.approx(100.0, abs=1e-6)
    assert rec["metrics"]["min_temperature_C"]["value"] == pytest.approx(0.0, abs=1e-6)
    T = np.load(os.path.join(p.run_dir(rec["id"]), "temperature.npy")) - 273.15
    assert T.min() >= -1e-6 and T.max() <= 100 + 1e-6


def test_patch_selection_survives_remeshing():
    from veltr.app.sims.solid import patch_table, remap_selection
    from veltr.meshing.tet import gmsh_mesh
    beam = P.cantilever_box(1.0, 0.05, 0.1)
    coarse = gmsh_mesh([("beam", beam)], size=0.04, order=1)
    fine = gmsh_mesh([("beam", beam)], size=0.02, order=1)
    t0, t1 = patch_table(coarse), patch_table(fine)
    tip = next(t for t in t0 if t["centroid"][0] > 0.999)
    sel = {"kind": "patch", "ids": [tip["id"]], "signatures": [{k: tip[k] for k in ("centroid", "normal", "area")}]}
    new = remap_selection(sel, t1)
    match = next(t for t in t1 if t["id"] == new["ids"][0])
    assert match["centroid"][0] > 0.999
    with pytest.raises(ValueError):
        remap_selection({"kind": "patch", "ids": [0], "signatures": [{"centroid": [5, 5, 5], "normal": [0, 0, 1], "area": 9.0}]}, t1)


def test_revolve_volume():
    ri, ro, h = 0.1, 0.2, 0.05
    m = P.revolve([(ri, 0), (ro, 0), (ro, h), (ri, h)], segments=256, axis="y")
    exact = np.pi * (ro ** 2 - ri ** 2) * h
    assert m.signed_volume == pytest.approx(exact, rel=1e-3)
    assert m.is_closed() if hasattr(m, "is_closed") else True


# ------------------------------------------------------------------ server
@pytest.fixture()
def client(state):
    from fastapi.testclient import TestClient

    from veltr.app.server import create_app
    app = create_app(state)
    with TestClient(app) as c:
        c.headers.update({"x-veltr-token": state.token})
        yield c


def test_server_security(client, state):
    assert client.get("/api/health").status_code == 200
    r = client.get("/api/system", headers={"x-veltr-token": "wrong"})
    assert r.status_code == 401
    assert client.get("/api/system").status_code == 200
    assert client.get("/api/system", headers={"host": "evil.example.com"}).status_code == 403  # DNS rebinding
    assert client.get("/api/system", headers={"host": "[::1]:8000"}).status_code == 200
    r = client.get(f"/?token={state.token}")
    assert "veltr_token" in r.headers.get("set-cookie", "")


def test_server_project_flow(client, home):
    r = client.post("/api/projects", json={"name": "Via API", "folder": str(home / "projects")})
    assert r.status_code == 200, r.text
    assert r.json()["overview"]["name"] == "Via API"
    assert any(e["id"] == "beam" for e in client.get("/api/examples").json())
    r = client.post("/api/entities/vehicles", json={"name": "Car"})
    vid = r.json()["id"]
    r = client.post("/api/entities/setups", json={"name": "Kin", "type": "vehicle.kinematics", "vehicle": vid})
    assert r.status_code == 200
    sid = r.json()["id"]
    assert client.post("/api/entities/setups", json={"name": "Bad", "type": "no.such.type"}).status_code == 404
    est = client.get(f"/api/setups/{sid}/estimate").json()
    assert "estimate" in est or "seconds" in str(est)
    r = client.post(f"/api/setups/{sid}/run", json={})
    jid, rid = r.json()["job"]["id"], r.json()["run"]["id"]
    for _ in range(200):
        j = client.get(f"/api/jobs/{jid}").json()
        if j["status"] in ("done", "failed", "cancelled"):
            break
        time.sleep(0.05)
    assert j["status"] == "done", j
    run = client.get(f"/api/runs/{rid}").json()
    assert run["metrics"]["camber_gain"]["unit"]
    rep = client.get(f"/api/runs/{rid}/report")
    assert rep.status_code == 200 and rep.text.startswith("<!DOCTYPE html>")
    assert client.get("/api/runs/nope").status_code == 404


def test_server_flow_arrows_and_streamline_density(client, state, home):
    """Arrows round the body and on a plane, and streamlines from a rake of the asked density, served from a run's field."""
    import base64

    from veltr.cfd.fields import FieldGrid

    def dec(s, dt=np.float32):
        return np.frombuffer(base64.b64decode(s), dt)

    assert client.post("/api/projects", json={"name": "Flow", "folder": str(home / "projects")}).status_code == 200
    shape, dx = (48, 24, 16), 0.05
    origin = np.array([-0.6, -0.6, 0.0])
    X, Y, Z = np.meshgrid(*(origin[i] + np.arange(shape[i]) * dx for i in range(3)), indexing="ij")
    solid = (np.abs(X) < 0.2) & (np.abs(Y) < 0.15) & (Z < 0.25)
    wake = (X > 0.2) & (np.abs(Y) < 0.25) & (Z < 0.35)
    ux = np.where(wake, 0.4, 1.0)
    uy, uz = np.zeros(shape), np.where(wake, 0.05, 0.0)
    fields = {k: np.where(solid, np.nan, v) for k, v in {"ux": ux, "uy": uy, "uz": uz, "speed": np.sqrt(ux ** 2 + uz ** 2)}.items()}
    g = FieldGrid(origin=origin, dx=dx, shape=shape, fields=fields, solid=solid, L=0.4, speed=30.0)
    state.grids[(state.require_project().path, "r_flow")] = g

    d = client.get("/api/runs/r_flow/arrows", params={"count": 300}).json()
    n = d["n"]
    pts, vec = dec(d["points"]).reshape(-1, 3), dec(d["vectors"]).reshape(-1, 3)
    assert 50 <= n <= 300 and pts.shape == vec.shape == (n, 3)
    assert np.allclose(vec[:, 0], 0.4, atol=1e-6)  # only the disturbed (wake) air, pointing downstream
    assert (pts[:, 0] > 0.2 - dx).all()
    d = client.get("/api/runs/r_flow/arrows", params={"axis": 1, "position": 0.4, "count": 200}).json()
    assert d["n"] > 20 and np.allclose(dec(d["points"]).reshape(-1, 3)[:, 1], 0.4, atol=1e-5)
    assert client.get("/api/runs/r_flow/arrows", params={"count": 10}).json()["n"] <= 50  # count clamped, never below 50 asked

    sparse = client.get("/api/runs/r_flow/streamlines", params={"ny": 4, "nz": 3}).json()
    dense = client.get("/api/runs/r_flow/streamlines", params={"ny": 8, "nz": 5}).json()
    assert 0 < sparse["n_lines"] <= 12 and sparse["n_lines"] < dense["n_lines"] <= 40
    p = dec(dense["points"]).reshape(-1, 3)
    # seeded 0.3 body lengths upstream and carried downstream (this made-up flow does not go round the body, so they stop at it)
    assert p[:, 0].min() < -0.2 - 0.25 * 0.35 and p[:, 0].max() > p[:, 0].min() + dx


def test_server_events_websocket(client, state):
    with client.websocket_connect(f"/api/events?token={state.token}") as ws:
        hello = ws.receive_json()
        assert hello["type"] == "hello"
    from starlette.websockets import WebSocketDisconnect
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/api/events?token=bad") as ws:
            ws.receive_json()
