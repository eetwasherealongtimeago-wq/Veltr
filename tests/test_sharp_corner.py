"""Peak stress on a sharp inside corner: flagged as a possible mesh effect, with the stress a short distance away.

An L-bracket (10 x 10 mm legs, 100 mm long) clamped at the top of its upright leg, with 100 N down at the end of
its foot. Linear elasticity has no finite stress at the sharp inside corner, so the computed peak there keeps
rising as the mesh is refined; a short distance up the upright the stress is plain beam theory and does not move:
M / Z + F / A with M = F (L - T/2).
"""
import numpy as np
import pytest

from veltr.meshing.tet import box_mesh, gmsh_mesh
from veltr.structural.corners import corner_note, sharp_corner_at_peak
from veltr.structural.solid import SolidModel

STEEL = {"E": 200e9, "nu": 0.3, "density": 7850, "alpha": 12e-6, "yield": 250e6, "uts": 400e6, "k": 50, "cp": 480}
T, L, W, F = 0.010, 0.100, 0.010, 100.0  # m, m, m, N
FIX = [{"selection": {"kind": "plane", "point": [0, 0, L], "normal": [0, 0, 1]}}]
LOAD = [{"type": "force", "selection": {"kind": "plane", "point": [L, 0, 0], "normal": [1, 0, 0]}, "value": [0, 0, -F]}]
UPRIGHT = F * (L - T / 2) / (W * T ** 2 / 6) + F / (W * T)  # 58.0 MPa: bending plus axial in the upright leg


def _l_bracket(path, fillet_mm=0.0):
    """The L-bracket as STEP (written in mm by Gmsh's OpenCASCADE kernel), optionally with a fillet in the corner."""
    import gmsh
    t, l, w = T * 1e3, L * 1e3, W * 1e3
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
        o = gmsh.model.occ
        out, _ = o.fuse([(3, o.addBox(0, 0, 0, l, w, t))], [(3, o.addBox(0, 0, 0, t, w, l))])
        o.synchronize()
        if fillet_mm:
            edge = [e for _, e in gmsh.model.getEntities(1) if np.allclose(o.getCenterOfMass(1, e), [t, w / 2, t], atol=1e-6)]
            assert len(edge) == 1
            o.fillet([out[0][1]], edge, [fillet_mm])
            o.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()


def _solve(path, size):
    m = gmsh_mesh([("bracket", str(path))], size=size, order=2)
    return m, SolidModel(m, [STEEL]).solve_static(FIX, LOAD)


def test_a_peak_on_a_sharp_inside_corner_is_flagged_and_read_nearby(tmp_path):
    path = tmp_path / "sharp.step"
    _l_bracket(path)
    found = []
    for size in (0.004, 0.0025):
        m, r = _solve(path, size)
        c = sharp_corner_at_peak(m, r.von_mises)
        assert c is not None, size
        assert c["opening_deg"] == pytest.approx(90.0, abs=2.0)
        assert c["peak"] == pytest.approx(r.von_mises.max())
        assert abs(c["point"][0] - T) < 0.6 * c["element_size"] and abs(c["point"][2] - T) < 0.6 * c["element_size"]
        # half the wall away (or two element sizes, if more): beam theory, well below the corner's peak
        assert c["wall_thickness"] == pytest.approx(T, rel=1e-6)
        assert c["read_distance"] == pytest.approx(max(0.5 * T, 2 * c["element_size"]))
        assert c["stress_at_distance"] == pytest.approx(UPRIGHT, rel=0.03)
        # at a fixed 10 mm, the reading is the same on both meshes
        fixed = sharp_corner_at_peak(m, r.von_mises, read_distance=0.010)
        assert fixed["stress_at_distance"] == pytest.approx(UPRIGHT, rel=0.02)
        found.append((c["peak"], fixed["stress_at_distance"]))
        note = corner_note(c)
        assert "sharp inside corner" in note and "mesh effect" in note and "MPa" in note
    (peak_coarse, near_coarse), (peak_fine, near_fine) = found
    assert peak_fine > 1.05 * peak_coarse  # the corner's peak keeps rising with refinement...
    assert near_fine == pytest.approx(near_coarse, rel=0.01)  # ...the stress 10 mm away does not


def test_a_filleted_corner_is_left_alone(tmp_path):
    """A 4 mm fillet gives a finite peak that converges with refinement: no corner note."""
    path = tmp_path / "fillet.step"
    _l_bracket(path, fillet_mm=4.0)
    peaks = []
    for size in (0.004, 0.0025):
        m, r = _solve(path, size)
        assert sharp_corner_at_peak(m, r.von_mises) is None
        peaks.append(r.von_mises.max())
    assert peaks[1] == pytest.approx(peaks[0], rel=0.03)
    assert peaks[1] > UPRIGHT  # a real stress concentration, Kt above 1


def test_a_peak_away_from_inside_corners_is_not_flagged():
    """A straight cantilever peaks at its clamped root, on convex edges: not an inside corner."""
    m = box_mesh((1.0, 0.05, 0.1), (40, 4, 6))
    r = SolidModel(m, [STEEL]).solve_static(
        [{"selection": {"kind": "plane", "point": [0, 0, 0], "normal": [1, 0, 0]}}],
        [{"type": "force", "selection": {"kind": "plane", "point": [1, 0, 0], "normal": [1, 0, 0]}, "value": [0, 0, -1000.0]}])
    assert sharp_corner_at_peak(m, r.von_mises) is None


def test_inside_and_outside_corners_are_told_apart():
    """The same L, meshed by hand: the peak moved onto the outside corner is not flagged, on the inside it is."""
    b = box_mesh((L, W, L), (20, 2, 20))
    g = b.nodes[b.elements[:, :4]].mean(axis=1)
    keep = (g[:, 0] < T) | (g[:, 2] < T)
    from veltr.meshing.tet import SolidMesh
    E = b.elements[keep]
    used, inv = np.unique(E.ravel(), return_inverse=True)
    m = SolidMesh(b.nodes[used], inv.reshape(E.shape), np.zeros(len(E), int), ["L"])
    X = m.nodes
    inside = np.exp(-np.linalg.norm(X[:, [0, 2]] - [T, T], axis=1) / 0.002)
    outside = np.exp(-np.linalg.norm(X[:, [0, 2]] - [0, 0], axis=1) / 0.002)
    assert sharp_corner_at_peak(m, inside) is not None
    assert sharp_corner_at_peak(m, outside) is None


def test_a_static_run_reports_the_corner(tmp_path, monkeypatch):
    monkeypatch.setenv("VELTR_HOME", str(tmp_path / "home"))
    from veltr.app.state import AppState
    path = tmp_path / "sharp.step"
    _l_bracket(path)
    st = AppState(autosave=False)
    try:
        p = st.create_project("Bracket", str(tmp_path / "projects"))
        m = p.import_model(str(path), unit="mm")
        p.patch_components(m["id"], [c["key"] for c in p.get("models", m["id"])["components"]], {"material": "steel_1020"})
        s = p.add("setups", {"name": "Bracket", "type": "structural.static", "model": m["id"], "params": {"element_size": 0.004, "size_min_fraction": 0.6},
                             "supports": FIX, "loads": LOAD})
        rec = st.run_sync(s["id"], timeout=600, use_cache=False)
        assert rec["status"] == "done"
        c = rec["summary"]["sharp_corner"]
        assert c["opening_deg"] == pytest.approx(90.0, abs=2.0)
        assert any("sharp inside corner" in n and "mesh effect" in n for n in rec["notes"])
        near = rec["metrics"]["von_mises_near_corner_MPa"]
        assert near["value"] == pytest.approx(UPRIGHT / 1e6, rel=0.05)
        assert "from the corner" in near["basis"]
        # the solver's own peak is reported as before
        assert rec["metrics"]["max_von_mises_MPa"]["value"] == pytest.approx(c["peak"] / 1e6)
        ins = [i for i in rec["insights"] if i["id"] == "struct.concentration"]
        assert ins and ins[0]["title"] == "Peak stress on a sharp inside corner"
    finally:
        st.shutdown()


def test_claude_sees_the_run_notes():
    """get_run passes the run's notes through (the corner note among them), next to the checks and metrics."""
    from veltr.app import mcp as vmcp
    note = "The peak stress (83.7 MPa) sits on a sharp inside corner ..."
    out = vmcp._run_summary({"id": "r1", "status": "done", "notes": [note], "metrics": {}, "checks": []})
    assert out["notes"] == [note]
    assert "notes" not in vmcp._run_summary({"id": "r2", "status": "done", "metrics": {}})
