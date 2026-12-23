"""Tube-frame simulation (structural.frame): the solver against hand calculations, the frame description and its
CSV import/export, the app run, the server endpoints and the MCP tools."""
import json
import math
import os

import numpy as np
import pytest

from veltr import materials as M
from veltr.structural import tubeframe as TF

STEEL = "steel_4130_n"
OD, WALL = 0.0254, 0.0016


def mats(*ids):
    return {m: M.get(m) for m in (ids or (STEEL,))}


def tube_props(od=OD, wall=WALL):
    di = od - 2 * wall
    A = math.pi / 4 * (od ** 2 - di ** 2)
    I = math.pi / 64 * (od ** 4 - di ** 4)
    return A, I, 2 * I


def cantilever(L=1.2, P=500.0, direction=(0, 0, -1)):
    return {"joints": [{"name": "root", "x": 0, "y": 0, "z": 0}, {"name": "tip", "x": L, "y": 0, "z": 0}],
            "tubes": [{"name": "arm", "a": "root", "b": "tip", "od": OD, "wall": WALL, "material": STEEL}],
            "supports": [{"joint": "root", "dofs": [1, 1, 1, 1, 1, 1]}],
            "loads": [{"joint": "tip", "force": [P * d for d in direction], "moment": [0, 0, 0]}],
            "torsion_test": None}


# ------------------------------------------------------------------ solver vs hand calculations
@pytest.mark.parametrize("n_sub", [1, 4, 8])
def test_cantilever_tube_matches_PL3_over_3EI(n_sub):
    """Tip deflection of a clamped round tube under an end load: PL^3/3EI within 1 % (the user's acceptance test),
    and exactly the Timoshenko value (bending plus shear), whatever the subdivision. Root stress M c / I."""
    L, P = 1.2, 500.0
    E, G = M.get(STEEL)["E"], M.get(STEEL)["G"] if "G" in M.get(STEEL) else None
    A, I, _ = tube_props()
    r = TF.analyse(cantilever(L, P), mats(), n_sub=n_sub, buckling_modes=0)
    tip = r["_disp"][r["_map"]["joint_node"]["tip"]]
    euler_bernoulli = P * L ** 3 / (3 * E * I)
    assert abs(tip[2]) == pytest.approx(euler_bernoulli, rel=0.01)
    assert tip[2] < 0 and abs(tip[0]) < 1e-12 and abs(tip[1]) < 1e-12
    nu = M.get(STEEL).get("nu", 0.29)
    G = G or E / (2 * (1 + nu))
    timoshenko = euler_bernoulli + P * L / (0.5 * G * A)  # thin round tube: shear area = A / 2
    assert abs(tip[2]) == pytest.approx(timoshenko, rel=1e-6)
    row = r["tubes"][0]
    assert row["von_mises_MPa"] == pytest.approx(P * L * OD / 2 / I / 1e6, rel=1e-6)
    assert row["max_displacement_mm"] == pytest.approx(abs(tip[2]) * 1e3, rel=1e-9)
    assert row["safety_factor"] == pytest.approx(M.get(STEEL)["yield"] / (row["von_mises_MPa"] * 1e6), rel=1e-9)
    assert row["axial_force_N"] == 0 and math.copysign(1, row["axial_force_N"]) == 1  # no "-0"
    assert row["buckling_factor"] is None  # nothing in compression
    st = r["static"]
    assert np.allclose(np.add(st["applied_force_N"], st["reaction_force_N"]), 0, atol=1e-9 * P)
    (root,) = st["reactions"]
    assert root["joint"] == "root" and root["force_N"][2] == pytest.approx(P)
    assert root["moment_Nm"][1] == pytest.approx(-P * L)  # the clamp holds P L about y


def test_pinned_column_buckles_at_the_euler_load():
    """Pinned-pinned tube under compression: the tube's Euler factor is pi^2 E I / L^2 over the load, and the global
    eigen-buckling solve agrees with it (a few elements resolve the half sine)."""
    L, P = 1.0, 1000.0
    E = M.get(STEEL)["E"]
    _, I, _ = tube_props()
    d = {"joints": [{"name": "a", "x": 0, "y": 0, "z": 0}, {"name": "b", "x": 0, "y": 0, "z": L}],
         "tubes": [{"name": "col", "a": "a", "b": "b", "od": OD, "wall": WALL, "material": STEEL}],
         "supports": [{"joint": "a", "dofs": [1, 1, 1, 0, 0, 1]}, {"joint": "b", "dofs": [1, 1, 0, 0, 0, 0]}],
         "loads": [{"joint": "b", "force": [0, 0, -P], "moment": [0, 0, 0]}], "torsion_test": None}
    r = TF.analyse(d, mats(), n_sub=8, buckling_modes=2)
    euler = math.pi ** 2 * E * I / L ** 2
    row = r["tubes"][0]
    assert row["axial_force_N"] == pytest.approx(-P, rel=1e-9)
    assert row["euler_load_N"] == pytest.approx(euler, rel=1e-9)
    assert row["buckling_factor"] == pytest.approx(euler / P, rel=1e-9)
    assert r["buckling"]["load_factors"][0] == pytest.approx(euler / P, rel=0.01)
    # the effective-length factor is the user's choice: K = 2 (flagpole) quarters the Euler load
    r2 = TF.analyse(d, mats(), n_sub=2, buckling_modes=0, k_factor=2.0)
    assert r2["tubes"][0]["buckling_factor"] == pytest.approx(euler / P / 4, rel=1e-9)
    assert any("K = 2" in a for a in r2["assumptions"])


def h_frame(track=0.8, length=2.0, torque=1000.0):
    """Front and rear cross tubes joined by a centre spine; the torsion test at the four cross-tube ends."""
    h = track / 2
    j = [{"name": n, "x": x, "y": y, "z": 0.0} for n, x, y in
         (("FL", 0, -h), ("FC", 0, 0), ("FR", 0, h), ("RL", length, -h), ("RC", length, 0), ("RR", length, h))]
    t = [{"name": n, "a": a, "b": b, "od": OD, "wall": WALL, "material": STEEL} for n, a, b in
         (("front_l", "FL", "FC"), ("front_r", "FC", "FR"), ("rear_l", "RL", "RC"), ("rear_r", "RC", "RR"), ("spine", "FC", "RC"))]
    return {"joints": j, "tubes": t, "supports": [], "loads": [],
            "torsion_test": {"front_left": "FL", "front_right": "FR", "rear_left": "RL", "rear_right": "RR", "torque_Nm": torque}}


def test_torsion_test_matches_the_closed_form():
    """H frame: the spine twists by T L / G J and each cross-tube arm bends as a cantilever (with shear) under
    F = T / track, so twist = atan(T L / G J + 4 delta / track). The spine's share of the stored energy is
    (T L / G J) / (that sum)."""
    track, length, T = 0.8, 2.0, 1000.0
    m = M.get(STEEL)
    E = m["E"]
    G = m.get("G") or E / (2 * (1 + m.get("nu", 0.29)))
    A, I, J = tube_props()
    a, F = track / 2, T / track
    delta = F * a ** 3 / (3 * E * I) + F * a / (0.5 * G * A)
    phi = T * length / (G * J)
    twist = math.degrees(math.atan(phi + 4 * delta / track))
    r = TF.analyse(h_frame(track, length, T), mats(), n_sub=4)
    tor = r["torsion"]
    assert tor["twist_deg"] == pytest.approx(twist, rel=1e-4)
    assert tor["stiffness_Nm_per_deg"] == pytest.approx(T / twist, rel=1e-4)
    assert tor["specific_stiffness"] == pytest.approx(tor["stiffness_Nm_per_deg"] / r["model"]["mass_kg"], rel=1e-9)
    rows = {t["name"]: t for t in r["tubes"]}
    assert rows["spine"]["torsion_share_pct"] == pytest.approx(100 * phi / (phi + 4 * delta / track), rel=1e-3)
    assert sum(t["torsion_share_pct"] for t in r["tubes"]) == pytest.approx(100, rel=1e-9)
    for n in ("front_l", "front_r", "rear_l", "rear_r"):  # the four arms carry the same bending (the front pivot
        # is a penalty constraint in frame.solve_static, good to about 1e-5)
        assert rows[n]["torsion_share_pct"] == pytest.approx(rows["front_l"]["torsion_share_pct"], rel=1e-4)
    # a tube's own G J / L
    assert rows["spine"]["torsional_stiffness_Nm_per_deg"] == pytest.approx(G * J / length * math.pi / 180, rel=1e-9)
    assert "static" not in r and r["display_case"] == "torsion"


def test_mass_and_self_weight():
    """Mass is density x tube area x length; with self-weight on, the reactions carry it."""
    d = cantilever(L=1.0, P=0.0)
    d["loads"] = [{"joint": "tip", "force": [0, 0, -1.0], "moment": [0, 0, 0]}]
    A, _, _ = tube_props()
    mass = M.get(STEEL)["density"] * A * 1.0
    r = TF.analyse(d, mats(), n_sub=4, self_weight=True, buckling_modes=0)
    assert r["model"]["mass_kg"] == pytest.approx(mass, rel=1e-9)
    assert r["static"]["reaction_force_N"][2] == pytest.approx(1.0 + mass * 9.81, rel=1e-6)


# ------------------------------------------------------------------ checks: clear messages, nothing that looks like a result
@pytest.mark.parametrize("change, message", [
    (lambda d: d["tubes"][0].update(b="nowhere"), "no joint named"),
    (lambda d: d["tubes"][0].update(b="root"), "starts and ends at joint root"),
    (lambda d: d["tubes"][0].update(wall=0.02), "wall"),
    (lambda d: d["tubes"][0].update(od=-1), "diameter"),
    (lambda d: d["joints"].append({"name": "root", "x": 1, "y": 1, "z": 1}), "two joints are named"),
    (lambda d: d["joints"][1].update(x=float("nan")), "number"),
    (lambda d: d.update(supports=[]), "fixed"),
    (lambda d: d.update(loads=[]), "load"),
    (lambda d: d["supports"][0].update(dofs=[0] * 6), "direction"),
])
def test_bad_frames_are_refused_with_the_reason(change, message):
    d = cantilever()
    change(d)
    with pytest.raises(TF.FrameError, match=message):
        TF.check(d)


def test_unsupported_piece_and_mechanism_are_refused():
    d = cantilever()
    d["joints"] += [{"name": "c", "x": 0, "y": 1, "z": 0}, {"name": "e", "x": 1, "y": 1, "z": 0}]
    d["tubes"].append({"name": "loose", "a": "c", "b": "e", "od": OD, "wall": WALL, "material": STEEL})
    with pytest.raises(TF.FrameError, match="fixed joint"):
        TF.check(d)
    # a pin at each end of a straight tube leaves it free to spin about its own axis: a twisting moment there is a
    # mechanism, not a result (the sparse solve returns a huge, finite rotation with a small residual)
    d = cantilever()
    d["supports"] = [{"joint": "root", "dofs": [1, 1, 1, 0, 0, 0]}, {"joint": "tip", "dofs": [0, 1, 1, 0, 0, 0]}]
    d["loads"][0].update(force=[0, 0, -1.0], moment=[1.0, 0, 0])
    with pytest.raises(TF.FrameError, match="mechanism"):
        TF.analyse(d, mats(), buckling_modes=0)
    d["loads"][0]["moment"] = [0, 0, 0]  # the same supports with only a force the pins take: a valid result
    assert TF.analyse(d, mats(), buckling_modes=0)["static"]["reaction_force_N"][2] == pytest.approx(1.0)
    d = cantilever()  # free to slide along x under an axial load
    d["supports"][0]["dofs"] = [0, 1, 1, 1, 1, 1]
    d["loads"][0]["force"] = [5.0, 0, 0]
    with pytest.raises(TF.FrameError, match="mechanism"):
        TF.analyse(d, mats(), buckling_modes=0)
    with pytest.raises(TF.FrameError, match="material"):
        TF.analyse({**cantilever(), "tubes": [{**cantilever()["tubes"][0], "material": "unobtainium"}]}, mats())


# ------------------------------------------------------------------ CSV
def test_csv_round_trip_units_and_delimiters():
    d = TF.check(h_frame(), need_analysis=False)
    d["tubes"][4]["group"] = "Spine"
    for what in ("joints", "tubes"):
        text = TF.to_csv(d, what)
        rows, _ = TF.parse_csv(text, what, unit="in")  # the header's _mm wins over the default unit
        for got, want in zip(rows, d[what]):
            for k, v in want.items():
                if isinstance(v, float):
                    assert got[k] == pytest.approx(v, abs=1e-12)
                elif v:
                    assert got[k] == v
    # inches in the header, semicolons with decimal commas, a BOM, comments and blank lines
    j, _ = TF.parse_csv("\ufeff# exported\nName;X_in;Y_in;Z_in\nA;1,5;0;0\n\nB;3;0;2\n", "joints")
    assert j[0]["x"] == pytest.approx(1.5 * 0.0254) and j[1]["z"] == pytest.approx(2 * 0.0254)
    t, _ = TF.parse_csv("tube,from,to,diameter,thickness\nt1,A,B,1.0,0.065\n", "tubes", unit="in")
    assert t[0]["a"] == "A" and t[0]["b"] == "B" and t[0]["od"] == pytest.approx(0.0254) and t[0]["wall"] == pytest.approx(0.065 * 0.0254)
    t, _ = TF.parse_csv("joint_a\tjoint_b\tod_mm\twall_mm\nA\tB\t25\t2\n", "tubes")
    assert t[0]["name"] and t[0]["od"] == pytest.approx(0.025)


@pytest.mark.parametrize("text, what, message", [
    ("name,x,y\nA,0,0\n", "joints", "z"),
    ("name,x,y,z\nA,0,0,zero\n", "joints", "row 2 z"),
    ("a,b,od\nA,B,25\n", "tubes", "wall"),
    ("", "joints", "empty|no rows"),
])
def test_csv_errors_name_the_line_or_column(text, what, message):
    with pytest.raises(TF.FrameError, match=message):
        TF.parse_csv(text, what)


def test_tube_surface_colours_every_tube():
    r = TF.analyse(h_frame(), mats(), n_sub=4)
    parts = TF.tube_surface(r, segments=12)
    assert [p["name"] for p in parts] == [t["name"] for t in r["tubes"]]
    for p in parts:
        assert p["faces"].max() < len(p["vertices"])
        assert set(p["scalars"]) == {"displacement_magnitude", "torsion_share"}  # no static case: no stress fields
        assert p["vectors"]["displacement"].shape == p["vertices"].shape
    # vertices sit on the tube's outside surface (undeformed)
    v = parts[4]["vertices"]  # the spine along x at y = z = 0
    assert np.allclose(np.hypot(v[:, 1], v[:, 2]), OD / 2, rtol=1e-6)


# ------------------------------------------------------------------ the app
@pytest.fixture()
def state(tmp_path, monkeypatch):
    monkeypatch.setenv("VELTR_HOME", str(tmp_path / "home"))
    from veltr.app.state import AppState
    st = AppState(autosave=False)
    yield st
    st.shutdown()


@pytest.fixture()
def client(state):
    from fastapi.testclient import TestClient

    from veltr.app.server import create_app
    with TestClient(create_app(state)) as c:
        c.headers.update({"x-veltr-token": state.token})
        yield c


def test_frame_run_in_the_app(state, tmp_path):
    """The example frame runs through the app: per-tube rows, metrics from the solver, a coloured 3D surface,
    balanced reactions; changing a tube re-runs."""
    from veltr.app import results
    from veltr.examples import create_example
    p = state.open_project(create_example("tube-frame", str(tmp_path / "projects")))
    sid = next(s["id"] for s in p.data["setups"].values() if s["type"] == "structural.frame")
    from veltr.app import sims
    est = sims.estimate(p, p.get("setups", sid))
    assert not est.get("error") and est["elements"] == 52 * 4, est
    rec = state.run_sync(sid, timeout=300)
    assert rec["status"] == "done", rec.get("error")
    mt = rec["metrics"]
    assert {"mass_kg", "max_displacement_mm", "max_von_mises_MPa", "min_safety_factor", "torsional_stiffness",
            "min_tube_buckling_factor"} <= set(mt)
    summ = rec["summary"]
    assert len(summ["tubes"]) == 52 and summ["torsion"]["stiffness_Nm_per_deg"] > 0
    assert mt["torsional_stiffness"]["value"] == pytest.approx(summ["torsion"]["stiffness_Nm_per_deg"], rel=1e-9)
    assert mt["min_safety_factor"]["value"] == pytest.approx(min(t["safety_factor"] for t in summ["tubes"]), rel=1e-9)
    st = summ["static"]
    assert np.allclose(np.add(st["applied_force_N"], st["reaction_force_N"]), 0, atol=1e-6 * abs(st["applied_force_N"][2]))
    assert rec["viewport"]["tubes"] and rec["viewport"]["default_field"] == "safety_factor"
    surf = results.surface_payload(os.path.join(p.run_dir(rec["id"]), rec["viewport"]["surface"]))
    assert len(surf["parts"]) == 52 and {"safety_factor", "von_mises", "buckling_factor", "torsion_share"} <= set(surf["fields"])
    assert surf["ranges"]["safety_factor"][2] == pytest.approx(mt["min_safety_factor"]["value"], rel=1e-6)  # [p1, p99, min, max]
    # changing a tube's wall makes the earlier run stale and the next run is not served from the cache
    frame = p.get("setups", sid)["frame"]
    frame["tubes"][0]["wall"] = 0.0021
    p.update("setups", sid, {"frame": {**frame, "__replace__": True}})
    assert p.run_record(rec["id"]).get("stale")
    rec2 = state.run_sync(sid, timeout=300)
    assert rec2["status"] == "done" and not rec2.get("cached_from")
    assert rec2["metrics"]["mass_kg"]["value"] > mt["mass_kg"]["value"]


def test_incomplete_frame_is_refused_before_the_run(state, tmp_path):
    p = state.create_project("Frames", str(tmp_path / "projects"))
    s = p.add("setups", {"name": "Empty", "type": "structural.frame", "frame": TF.empty()})
    with pytest.raises(ValueError, match="setup is incomplete"):
        state.submit_setup(s["id"])


def test_server_frame_and_csv_endpoints(client, state, tmp_path):
    p = state.create_project("Frames", str(tmp_path / "projects"))
    sid = p.add("setups", {"name": "Frame", "type": "structural.frame"})["id"]
    # joints and tubes in millimetres; a material by its name
    joints = [{"name": "root", "x": 0, "y": 0, "z": 0}, {"name": "tip", "x": 1200, "y": 0, "z": 0}]
    tubes = [{"name": "arm", "a": "root", "b": "tip", "od": 25.4, "wall": 1.6, "material": M.get(STEEL)["name"].upper()}]
    r = client.post(f"/api/setups/{sid}/frame", json={"joints": joints, "tubes": tubes, "unit": "mm"})
    assert r.status_code == 200, r.text
    body = r.json()
    t = body["setup"]["frame"]["tubes"][0]
    assert t["material"] == STEEL and t["od"] == pytest.approx(0.0254)
    assert not body["check"]["ok"] and "fixed" in body["check"]["problem"] + "load"
    r = client.post(f"/api/setups/{sid}/frame", json={"supports": [{"joint": "root", "dofs": [1] * 6}],
                                                       "loads": [{"joint": "tip", "force": [0, 0, -500], "moment": [0, 0, 0]}]})
    assert r.status_code == 200 and r.json()["check"]["ok"], r.text
    assert r.json()["check"]["mass_kg"] == pytest.approx(M.get(STEEL)["density"] * tube_props()[0] * 1.2, rel=1e-9)
    assert client.post(f"/api/setups/{sid}/frame", json={"tubes": [{**tubes[0], "b": "moon"}], "unit": "mm"}).status_code == 400
    # export, then import the same text: the frame is unchanged
    jt = client.get(f"/api/setups/{sid}/frame/csv", params={"what": "joints"})
    tt = client.get(f"/api/setups/{sid}/frame/csv", params={"what": "tubes", "download": True})
    assert jt.status_code == 200 and jt.text.startswith("name,x_mm,y_mm,z_mm") and "1200" in jt.text
    assert "attachment" in tt.headers["content-disposition"] and "arm,root,tip,25.4,1.6" in tt.text
    before = p.get("setups", sid)["frame"]
    r = client.post(f"/api/setups/{sid}/frame/csv", json={"joints": jt.text, "tubes": tt.text})
    assert r.status_code == 200 and r.json()["counts"] == {"joints": 2, "tubes": 1}
    after = state.project.get("setups", sid)["frame"]
    assert json.dumps(after, sort_keys=True) == json.dumps(before, sort_keys=True)
    # renamed joints without matching tubes: refused, nothing changed
    r = client.post(f"/api/setups/{sid}/frame/csv", json={"joints": "name,x,y,z\nA,0,0,0\nB,1,0,0\n"})
    assert r.status_code == 400 and "together" in r.json()["detail"]
    # both files together: the fixed joint and load on the old joints go, and the notes say so
    r = client.post(f"/api/setups/{sid}/frame/csv", json={"joints": "name,x,y,z\nA,0,0,0\nB,1000,0,0\n",
                                                           "tubes": "name,a,b,od,wall\nT,A,B,30,2\n"})
    assert r.status_code == 200, r.text
    notes = " ".join(r.json()["notes"])
    assert "fixed joint" in notes and "load" in notes
    f = state.project.get("setups", sid)["frame"]
    assert f["supports"] == [] and f["loads"] == [] and f["tubes"][0]["od"] == pytest.approx(0.03)
    assert client.get("/api/frame-template").json()["tubes"]


# ------------------------------------------------------------------ MCP
def test_mcp_frame_tools(tmp_path, monkeypatch):
    monkeypatch.setenv("VELTR_HOME", str(tmp_path / "home"))
    from tests.test_mcp import Session
    s = Session()
    try:
        proj, err = s("create_project", name="Frames", folder=str(tmp_path / "projects"))
        assert not err, proj
        setup, err = s("create_entity", kind="setups", data={"name": "Cantilever", "type": "structural.frame"})
        assert not err, setup
        sid = setup["id"]
        r, err = s("set_tube_frame", setup=sid, unit="mm",
                   joints=[{"name": "root", "x": 0, "y": 0, "z": 0}, {"name": "tip", "x": 1200, "y": 0, "z": 0}],
                   tubes=[{"name": "arm", "a": "root", "b": "tip", "od": 25.4, "wall": 1.6, "material": STEEL}])
        assert not err and not r["ready_to_run"] and r["to_fix"], r
        r, err = s("set_tube_frame", setup=sid, supports=[{"joint": "root", "dofs": [1, 1, 1, 1, 1, 1]}],
                   loads=[{"joint": "tip", "force": [0, 0, -500], "moment": [0, 0, 0]}])
        assert not err and r["ready_to_run"], r
        out = tmp_path / "csv"
        out.mkdir()
        r, err = s("export_frame_csv", setup=sid, folder=str(out))
        assert not err and r["joints"]["rows"] == 2 and r["tubes"]["rows"] == 1
        msg, err = s("export_frame_csv", setup=sid, folder=str(out))
        assert err and "overwrite" in msg
        r, err = s("import_frame_csv", setup=sid, joints_file=str(out / "joints.csv"), tubes_file=str(out / "tubes.csv"))
        assert not err and r["read"] == {"joints": 2, "tubes": 1} and r["ready_to_run"], r
        run, err = s("run_setup", setup=sid, wait_seconds=300)
        assert not err and run["status"] == "done", run
        got, err = s("get_run", run=run["id"])
        assert not err and got["tubes"]["count"] == 1
        worst = got["tubes"]["lowest_safety_factor"][0]
        E = M.get(STEEL)["E"]
        _, I, _ = tube_props()
        assert worst["name"] == "arm" and worst["von_mises_MPa"] == pytest.approx(500 * 1.2 * OD / 2 / I / 1e6, rel=1e-4)
        assert worst["max_displacement_mm"] == pytest.approx(500 * 1.2 ** 3 / (3 * E * I) * 1e3, rel=0.01)
        assert "tubes" not in got.get("summary", {})
    finally:
        s.close()
