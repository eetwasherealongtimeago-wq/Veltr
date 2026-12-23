"""Remote force: a force acting at a point (off the part or on it), carried by the selected faces as the same force
plus its moment about them, spread like a rigid connection (bolt, bracket, wheel centre)."""
import numpy as np
import pytest

from veltr.meshing.tet import box_mesh
from veltr.structural.solid import SolidModel

L, B, H, E, NU = 1.0, 0.05, 0.1, 200e9, 0.3
STEEL = {"E": E, "nu": NU, "density": 7850, "alpha": 12e-6, "yield": 250e6, "uts": 400e6, "k": 50, "cp": 480}
FIX = [{"selection": {"kind": "plane", "point": [0, 0, 0], "normal": [1, 0, 0]}}]
TIP = {"kind": "plane", "point": [L, 0, 0], "normal": [1, 0, 0]}


@pytest.fixture(scope="module")
def beam():
    m = box_mesh((L, B, H), (20, 2, 4))
    return m, SolidModel(m, [STEEL])


def _tip(m, r):
    return -r.displacement[np.isclose(m.nodes[:, 0], L)][:, 2].mean()


def test_at_the_face_centre_it_is_the_plain_force(beam):
    _, model = beam
    plain = model.load_vector([{"type": "force", "selection": TIP, "value": [0, 0, -1000.0]}])
    remote = model.load_vector([{"type": "remote_force", "selection": TIP, "value": [0, 0, -1000.0], "point": [L, B / 2, H / 2]}])
    assert np.abs(remote - plain).max() <= 1e-9 * np.abs(plain).max()


def test_a_force_off_the_end_adds_its_moment(beam):
    """1 kN down at a point 0.2 m beyond the tip: the tip carries 1 kN and 200 N·m, so the deflection is the
    Timoshenko end-load value plus M L^2 / 2EI."""
    m, model = beam
    F, d = 1000.0, 0.2
    r = model.solve_static(FIX, [{"type": "remote_force", "selection": TIP, "value": [0, 0, -F], "point": [L + d, B / 2, H / 2]}])
    I = B * H ** 3 / 12
    G = E / (2 * (1 + NU))
    expected = F * L ** 3 / (3 * E * I) + F * L / (5 / 6 * G * B * H) + F * d * L ** 2 / (2 * E * I)
    assert _tip(m, r) == pytest.approx(expected, rel=0.01)
    eq = r.summary["equilibrium"]
    assert eq["ok"] and eq["relative_moment"] < 1e-6  # the support carries the force and the moment
    assert r.summary["reaction_force"][2] == pytest.approx(F, rel=1e-6)


def test_a_force_beside_the_part_twists_it(beam):
    """Sideways offset: 1 kN down at 0.1 m to the side of the tip adds a 100 N·m torque about the beam's axis."""
    m, model = beam
    r = model.solve_static(FIX, [{"type": "remote_force", "selection": TIP, "value": [0, 0, -1000.0], "point": [L, B / 2 + 0.1, H / 2]}])
    tip = np.isclose(m.nodes[:, 0], L)
    uz = r.displacement[tip][:, 2]
    y = m.nodes[tip][:, 1]
    twist = np.polyfit(y, uz, 1)[0]  # rotation about x (rad), from the tip section's tilt
    # Saint-Venant torsion of a 2:1 rectangle: J = beta b^3 h with beta = 0.229 (b = short side, h = long side)
    J = 0.229 * B ** 3 * H
    G = E / (2 * (1 + NU))
    assert -twist == pytest.approx(100.0 * L / (G * J), rel=0.1)
    assert r.summary["equilibrium"]["ok"]


def test_a_remote_force_needs_its_point(beam):
    _, model = beam
    with pytest.raises(ValueError, match="needs the point it acts at"):
        model.load_vector([{"type": "remote_force", "name": "Bolt", "selection": TIP, "value": [0, 0, -1.0]}])


def test_a_static_run_with_a_remote_force(tmp_path, monkeypatch):
    monkeypatch.setenv("VELTR_HOME", str(tmp_path / "home"))
    from veltr.app.state import AppState
    from veltr.examples import create_example
    st = AppState(autosave=False)
    try:
        p = st.open_project(create_example("beam", str(tmp_path / "projects")))
        s = next(s for s in p.data["setups"].values() if s["type"] == "structural.static")
        ld = dict(s["loads"][0])
        ld.update({"type": "remote_force", "name": "Through a bracket", "point": [1.2, 0.025, 0.05]})
        p.update("setups", s["id"], {"loads": [ld]})
        rec = st.run_sync(s["id"], timeout=600, use_cache=False)
        assert rec["status"] == "done"
        assert all(c["ok"] for c in rec["checks"])
        assert rec["metrics"]
    finally:
        st.shutdown()
