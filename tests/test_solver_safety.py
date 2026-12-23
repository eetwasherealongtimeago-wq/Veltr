"""A solve that did not finish, or whose answer does not satisfy the equations, must fail with a clear message instead
of producing numbers that look like a result; and every static result shows that its reactions balance its loads."""
import numpy as np
import pytest

from veltr.meshing.tet import box_mesh
from veltr.structural import solid as S

STEEL = {"E": 200e9, "nu": 0.3, "density": 7850, "alpha": 12e-6, "yield": 250e6, "uts": 400e6, "k": 50, "cp": 480}
L, B, H = 1.0, 0.05, 0.1
FIX = [{"selection": {"kind": "plane", "point": [0, 0, 0], "normal": [1, 0, 0]}}]
TIP = {"kind": "plane", "point": [L, 0, 0], "normal": [1, 0, 0]}
LOAD = [{"type": "force", "selection": TIP, "value": [0, 0, -1000.0]}]


@pytest.fixture(scope="module")
def model():
    return S.SolidModel(box_mesh((L, B, H), (20, 2, 3)), [STEEL])


@pytest.fixture(scope="module")
def direct(model):
    return model.solve_static(FIX, LOAD)


def test_iterative_solves_agree_with_the_direct_solve(model, direct):
    """Converged CG and AMG answers are the direct answer; each reports its residual, under the limit."""
    assert direct.summary["solver"]["relative_residual"] < 1e-9
    for method in ("cg", "amg"):
        r = model.solve_static(FIX, LOAD, solver=method)
        info = r.summary["solver"]
        assert info["relative_residual"] <= S.RESIDUAL_LIMIT and info["iterations"] > 0
        assert np.abs(r.displacement - direct.displacement).max() <= 1e-6 * np.abs(direct.displacement).max()


@pytest.mark.parametrize("method, limit", [("cg", "CG_MAXITER"), ("amg", "AMG_MAXITER")])
def test_unfinished_iterative_solve_fails_with_a_clear_message(model, monkeypatch, method, limit):
    """The case in question: an iterative solve that stops at its iteration limit. Before, the CG path returned its
    unfinished answer (info ignored), which looked like a result."""
    monkeypatch.setattr(S, limit, 3)
    with pytest.raises(S.SolveError, match=r"(stopped after 3 iterations without converging|did not converge: after 3 "
                                           r"iterations).*relative residual\) is .*no result was kept"):
        model.solve_static(FIX, LOAD, solver=method)


@pytest.mark.parametrize("method", ["direct", "cg", "amg"])
def test_a_part_free_to_move_is_refused_by_every_solver(model, method):
    """Supports that only hold x leave the beam free to slide and turn: no solver may return a result. (Before, the
    direct solver returned one with a relative residual of about 2.)"""
    import warnings
    held_in_x_only = [{"selection": FIX[0]["selection"], "dofs": [1, 0, 0]}]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # pyamg warns about the indefinite matrix before giving up
        with pytest.raises(S.SolveError, match="no result was kept"):
            model.solve_static(held_in_x_only, LOAD, solver=method)


def test_a_thin_sheet_is_solved_although_rounding_leaves_a_residual():
    """400 x 200 x 1.5 mm steel sheet clamped at one end, 1 N at the other. Its stiffness equations are so
    ill-conditioned that the exact answer rounded to double precision leaves a relative residual of about 7e-6, and
    every solver was refused on it; the backward error shows that what is left is rounding."""
    import scipy.sparse.linalg as spla

    from veltr.app.sims import solver_check
    from veltr.geometry import primitives as P
    from veltr.meshing.tet import gmsh_mesh
    sheet = P.box((0.4, 0.2, 0.0015), center=(0.2, 0, 0))
    h = sheet.diagonal / 30
    m = gmsh_mesh([("sheet", sheet)], size=h, size_min=0.2 * h, order=2, wall_layers=0)
    model = S.SolidModel(m, [STEEL])
    fix = [{"selection": {"kind": "plane", "point": [0, 0, 0], "normal": [1, 0, 0]}}]
    load = [{"type": "force", "selection": {"kind": "plane", "point": [0.4, 0, 0], "normal": [1, 0, 0]},
             "value": [0, 0, -1.0]}]
    r = model.solve_static(fix, load)
    info = r.summary["solver"]
    assert info["relative_residual"] > S.RESIDUAL_LIMIT and info["backward_error"] < S.BACKWARD_LIMIT
    assert solver_check(info)[0]["ok"] and r.summary["equilibrium"]["ok"]
    # exact to rounding: a step of iterative refinement changes the answer by far less than it would need to matter
    K, f = model.stiffness(), model.load_vector(load, None, 293.15)
    cd, _ = model.constrained_dofs(fix)
    free = np.setdiff1d(np.arange(model.ndof), cd)
    A, u = K[free][:, free].tocsc(), r.displacement.ravel()[free]
    du = spla.spsolve(A, f[free] - A @ u)
    assert np.abs(du).max() < 1e-5 * np.abs(u).max()
    # and physical: between beam bending (PL^3/3EI, 1.896 mm) and plate bending (that times 1 - nu^2, 1.726 mm)
    tip = -r.displacement.reshape(-1, 3)[np.abs(m.nodes[:, 0] - 0.4) < 1e-6, 2].mean()
    beam = 1.0 * 0.4**3 / (3 * 200e9 * 0.2 * 0.0015**3 / 12)
    assert (1 - 0.3**2) * beam < tip < beam


def test_reactions_balance_the_loads(direct):
    eq = direct.summary["equilibrium"]
    assert eq["ok"] and eq["tolerance"] == 0.01
    assert eq["relative"] < 1e-8
    assert eq["reaction_force_N"][2] == pytest.approx(1000.0, rel=1e-8)
    assert np.allclose(eq["force_imbalance_N"], 0, atol=1e-6)
    # the root carries the tip load's moment about the centroid: P (L - L/2) about y
    assert eq["applied_moment_Nm"][1] == pytest.approx(1000.0 * L / 2, rel=1e-6)
    assert eq["reaction_moment_Nm"][1] == pytest.approx(-eq["applied_moment_Nm"][1], rel=1e-8)


def test_equilibrium_check_on_hand_cases():
    nodes = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    F = np.zeros((4, 3))
    R = np.zeros((4, 3))
    F[1] = [0, 0, -100]
    R[0] = [0, 0, 100]
    eq = S.equilibrium(nodes, F, R)
    # forces balance but the moments do not (the reaction is 1 m away from the load)
    assert eq["relative_force"] == 0 and not eq["ok"] and eq["relative_moment"] > 0.5
    R[0], R[1] = [0, 0, 0], [0, 0, 100]
    assert S.equilibrium(nodes, F, R)["ok"]
    R[1] = [0, 0, 98.5]  # 1.5 % short
    eq = S.equilibrium(nodes, F, R)
    assert not eq["ok"] and eq["relative_force"] == pytest.approx(0.015)
    R[1] = [0, 0, 99.5]  # 0.5 % short: within 1 %
    assert S.equilibrium(nodes, F, R)["ok"]
    # loads that cancel (a couple): the moment is the basis, and an unbalanced reaction moment shows
    F[:] = 0
    F[1], F[2] = [0, 0, -100], [0, 0, 100]
    R[:] = 0
    eq = S.equilibrium(nodes, F, R)
    assert eq["relative_force"] == 0 and eq["relative_moment"] == pytest.approx(1.0) and not eq["ok"]
    R[0], R[3] = [0, 0, 100], [0, 0, -100]
    assert S.equilibrium(nodes, F, R)["ok"]
    # no load at all
    assert S.equilibrium(nodes, np.zeros((4, 3)), np.zeros((4, 3)))["ok"]
    # beam models: nodal moments count
    M = np.zeros((4, 3))
    M[1] = [0, 50, 0]
    assert not S.equilibrium(nodes, np.zeros((4, 3)), np.zeros((4, 3)), M, np.zeros((4, 3)))["ok"]
    assert S.equilibrium(nodes, np.zeros((4, 3)), np.zeros((4, 3)), M, -M)["ok"]
    assert "do not balance" in S.equilibrium_error(eq)


# ------------------------------------------------------------------ the app shows the checks
@pytest.fixture()
def state(tmp_path, monkeypatch):
    monkeypatch.setenv("VELTR_HOME", str(tmp_path / "home"))
    from veltr.app.state import AppState
    st = AppState(autosave=False)
    yield st
    st.shutdown()


def _beam_project(state, tmp_path):
    from veltr.examples import create_example
    p = state.open_project(create_example("beam", str(tmp_path / "projects")))
    sid = next(s["id"] for s in p.data["setups"].values() if s["type"] == "structural.static")
    p.update("setups", sid, {"params": {"element_size": 0.025}})
    return p, sid


def test_static_run_shows_its_checks(state, tmp_path):
    from veltr.app import reporting
    p, sid = _beam_project(state, tmp_path)
    rec = state.run_sync(sid, timeout=600)
    assert rec["status"] == "done", rec.get("error")
    names = [c["name"] for c in rec["checks"]]
    assert names == ["Equations solved", "Reactions balance the loads"]
    assert all(c["ok"] for c in rec["checks"])
    bal = rec["checks"][1]
    assert "out of balance" in bal["value"] and bal["limit"] == "at most 1 %" and "Applied force" in bal["detail"]
    assert rec["summary"]["equilibrium"]["relative"] < 1e-6
    html = reporting.run_report(p, rec["id"])
    assert "Checks of this solve" in html and "Reactions balance the loads" in html


def test_unconverged_run_fails_instead_of_showing_numbers(state, tmp_path, monkeypatch):
    """Force the iterative path (as for a large bulky part, too large for the direct solver to take over) and stop it
    early: the run fails with the solver's message, and no result is stored."""
    import sys
    p, sid = _beam_project(state, tmp_path)
    monkeypatch.setattr(S, "DIRECT_MAX_DOFS", 0)
    monkeypatch.setattr(S, "THIN_SHARE", 2.0)  # a bulky part...
    monkeypatch.setattr(S, "FALLBACK_MEMORY_SHARE", 0.0)  # ...too large to factorise instead
    monkeypatch.setitem(sys.modules, "pyamg", None)  # as when pyamg is not installed: Jacobi-CG
    monkeypatch.setattr(S, "CG_MAXITER", 10)
    with pytest.raises(RuntimeError, match="without converging.*no result was kept"):
        state.run_sync(sid, timeout=600, use_cache=False)
    (run,) = [r for r in p.data["runs"].values() if r["setup"] == sid]
    rec = p.run_record(run["id"])
    assert rec["status"] == "failed" and "without converging" in rec["error"] and not rec.get("metrics")


def test_frame_runs_show_the_balance_of_both_cases(state, tmp_path):
    from veltr.examples import create_example
    p = state.open_project(create_example("tube-frame", str(tmp_path / "projects")))
    sid = next(iter(p.data["setups"]))
    rec = state.run_sync(sid, timeout=300)
    assert [c["name"] for c in rec["checks"]] == ["Reactions balance the loads (load case)",
                                                  "Reactions balance the loads (torsion test)"]
    assert all(c["ok"] for c in rec["checks"])
    assert abs(rec["summary"]["torsion"]["equilibrium"]["applied_moment_Nm"][0]) == pytest.approx(1000.0, rel=1e-9)
