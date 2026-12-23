"""Large structural models: multigrid (pyamg) ships with the app and is used above the direct-solver limit, the
fallback without it says so, and every solver reports progress while it runs."""
import os
import sys
import time

import numpy as np
import pytest

from veltr.meshing.tet import box_mesh
from veltr.structural import solid as S

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEEL = {"E": 200e9, "nu": 0.3, "density": 7850, "alpha": 12e-6, "yield": 250e6, "uts": 400e6, "k": 50, "cp": 480}
FIX = [{"selection": {"kind": "plane", "point": [0, 0, 0], "normal": [1, 0, 0]}}]
LOAD = [{"type": "force", "selection": {"kind": "plane", "point": [1.0, 0, 0], "normal": [1, 0, 0]}, "value": [0, 0, -1000.0]}]


@pytest.fixture(scope="module")
def model():
    return S.SolidModel(box_mesh((1.0, 0.05, 0.1), (20, 2, 3)), [STEEL])


@pytest.fixture(scope="module")
def direct(model):
    return model.solve_static(FIX, LOAD)


def test_the_app_bundles_pyamg_with_its_metadata():
    """pyamg's __init__ reads its version from its package metadata; PyInstaller leaves that out unless asked, and
    then `import pyamg` fails in the app (the 0.3.x apps reported pyamg: false and used Jacobi-CG)."""
    spec = open(os.path.join(ROOT, "packaging", "veltr.spec"), encoding="utf-8").read()
    assert 'copy_metadata("pyamg")' in spec and 'collect_submodules("pyamg")' in spec
    import tomllib
    with open(os.path.join(ROOT, "pyproject.toml"), "rb") as f:
        extras = tomllib.load(f)["project"]["optional-dependencies"]
    assert any(d.startswith("pyamg") for d in extras["all"])  # the package build installs .[all]
    wf = open(os.path.join(ROOT, ".github", "workflows", "package.yml"), encoding="utf-8").read()
    assert ".[all" in wf


def test_self_test_runs_a_multigrid_solve_and_requires_it_in_the_app():
    from veltr import selftest
    out = selftest._multigrid()
    assert out["difference_from_direct"] < 1e-6 and out["iterations"] > 0
    src = open(selftest.__file__, encoding="utf-8").read()
    assert 'rep.run("multigrid solver (large models)", _multigrid, required=frozen)' in src


def test_auto_uses_multigrid_above_the_direct_limit(model, direct, monkeypatch):
    monkeypatch.setattr(S, "DIRECT_MAX_DOFS", 1000)
    monkeypatch.setattr(S, "THIN_SHARE", 2.0)  # as for a bulky part (this coarse beam has most nodes on its surface)
    r = model.solve_static(FIX, LOAD)
    info = r.summary["solver"]
    assert info["method"].startswith("pyamg") and "note" not in info
    assert np.abs(r.displacement - direct.displacement).max() <= 1e-6 * np.abs(direct.displacement).max()


def test_below_the_limit_the_direct_solver_is_unchanged(model, direct):
    assert model.ndof < S.DIRECT_MAX_DOFS == 20_000
    assert direct.summary["solver"]["method"] in ("SuperLU direct", "PARDISO (MKL)")


def test_without_pyamg_the_fallback_says_so(model, direct, monkeypatch):
    monkeypatch.setattr(S, "DIRECT_MAX_DOFS", 1000)
    monkeypatch.setattr(S, "THIN_SHARE", 2.0)
    monkeypatch.setitem(sys.modules, "pyamg", None)
    r = model.solve_static(FIX, LOAD)
    info = r.summary["solver"]
    assert info["method"] == "Jacobi-PCG" and "pyamg is not installed" in info["note"]
    assert np.abs(r.displacement - direct.displacement).max() <= 1e-6 * np.abs(direct.displacement).max()


@pytest.mark.parametrize("method", ["amg", "cg"])
def test_iterative_solves_report_iterations_and_residual(model, method):
    seen = []
    model.solve_static(FIX, LOAD, solver=method, progress=lambda f, m: seen.append((f, m)))
    solving = [(f, m) for f, m in seen if m.startswith("Solving")]
    assert solving, seen
    assert any("iteration" in m and "residual" in m for _, m in solving)
    fr = [f for f, _ in solving]
    assert all(0.25 <= f <= 0.8 for f in fr)  # the solve's share of solve_static's progress


def test_direct_solves_report_the_time_spent():
    seen = []
    S._with_heartbeat(lambda: time.sleep(2.3), lambda f, m: seen.append((f, m)), 200_000, "direct")
    assert len(seen) >= 2 and all("200,000 equations (direct)" in m and m.endswith(" s") for _, m in seen)
    assert 0 < seen[0][0] < seen[-1][0] <= 0.9


def test_a_progress_callback_can_stop_a_long_solve(model):
    class Stop(Exception):
        pass

    def cb(f, m):
        if "iteration" in m:
            raise Stop()
    with pytest.raises(Stop):
        model.solve_static(FIX, LOAD, solver="cg", progress=cb)


def test_run_notes_name_the_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("VELTR_HOME", str(tmp_path / "home"))
    from veltr.app.state import AppState
    from veltr.examples import create_example
    st = AppState(autosave=False)
    try:
        p = st.open_project(create_example("beam", str(tmp_path / "projects")))
        sid = next(s["id"] for s in p.data["setups"].values() if s["type"] == "structural.static")
        p.update("setups", sid, {"params": {"element_size": 0.025}})
        monkeypatch.setattr(S, "DIRECT_MAX_DOFS", 1000)
        monkeypatch.setattr(S, "THIN_SHARE", 2.0)
        monkeypatch.setitem(sys.modules, "pyamg", None)
        rec = st.run_sync(sid, timeout=600, use_cache=False)
        assert rec["status"] == "done"
        assert any("pyamg is not installed" in n for n in rec["notes"])
        assert rec["checks"][0]["ok"] and "Jacobi-PCG" in rec["checks"][0]["detail"]
    finally:
        st.shutdown()


def _part(mesh, size, **kw):
    from veltr.meshing.tet import gmsh_mesh
    m = gmsh_mesh([("p", mesh)], size=size, size_min=0.2 * size, order=2, **kw)
    lx = float(mesh.bounds[1][0])
    fix = [{"selection": {"kind": "plane", "point": [0, 0, 0], "normal": [1, 0, 0]}}]
    load = [{"type": "force", "selection": {"kind": "plane", "point": [lx, 0, 0], "normal": [1, 0, 0]},
             "value": [0, 1000.0, -1000.0]}]
    return S.SolidModel(m, [STEEL]), fix, load


def test_auto_picks_the_solver_by_the_shape_of_the_part():
    """Measured on 4 cores (each solver on the same mesh; multigrid answers within 1e-8 of direct):

    =====================  =========  ======================  ======================
    part                   unknowns   multigrid               direct (factorize_spd)
    =====================  =========  ======================  ======================
    block 200x50x50        20k / 72k  1.6 s / 8.2 s           2.0 s / 27 s
    block                  124k       17.5 s, 1.0 GB          85 s, 2.9 GB
    cube 100 mm            141k                               245 s, 4.9 GB
    round bar 40x250       135k       16 s, 0.7 GB            88 s, 3.1 GB
    round bar              208k       28 s, 1.1 GB            177 s, 5.5 GB
    sheet 300x150x3        14.5k      did not converge        0.8 s
    sheet                  101k       35 s                    9.1 s, 0.9 GB
    sheet, default mesh    217k       73 s, 0.9 GB            25 s, 2.1 GB
    tube joint 25.4x1.6    63k / 141k 14 s / 43 s             3.8 s / 12 s, 1.1 GB
    sheet 6 mm, 2 elements 300k       92 s, 1.4 GB            136 s, 5.0 GB
    =====================  =========  ======================  ======================

    Above 20,000 unknowns multigrid, except for walls one element thick (all corner nodes on the surface; bulky parts
    40-70 %, the two-element sheet 78 %) while the direct solver needs at most a quarter of the RAM."""
    from veltr.geometry import primitives as P
    sheet, fix, load = _part(P.box((0.3, 0.15, 0.003), center=(0.15, 0, 0)), 0.008, wall_layers=0)
    assert sheet.ndof > S.DIRECT_MAX_DOFS and sheet.thin_walled
    assert sheet.solve_static(fix, load).summary["solver"]["method"] == "SuperLU direct"
    block, fix, load = _part(P.box((0.2, 0.05, 0.05), center=(0.1, 0, 0)), 0.008)
    assert block.ndof > 1.2 * S.DIRECT_MAX_DOFS and not block.thin_walled  # also counting only the unfixed ones
    assert block.solve_static(fix, load).summary["solver"]["method"].startswith("pyamg")


@pytest.mark.parametrize("shape", ["block", "sheet"])
def test_direct_solves_are_ordered_as_symmetric_matrices(shape):
    """factorize_spd orders the stiffness matrix as a symmetric one (minimum degree on A + A^T, pivoting on the
    diagonal): on a block it fills in 40 % less than SuperLU's default ordering and is twice as fast (71k unknowns:
    24 s against 49 s), on a sheet one element thick half as much (a 400 x 200 x 1.5 mm sheet, 94k unknowns: 6.5 s
    and 56 M entries against 18 s and 116 M). Symmetric mode needs the small pivot threshold: without it, it pivots
    off the diagonal on thin elements and fills in more than the default (278 M entries, 209 s). The answers agree
    to rounding. Modal, buckling, thermal and static solves use it."""
    from pathlib import Path

    import scipy.sparse.linalg as spla

    from veltr.geometry import primitives as P
    from veltr.thermal import conduction as C
    if shape == "block":
        part, fix, load = _part(P.box((0.2, 0.05, 0.05), center=(0.1, 0, 0)), 0.009)
    else:  # 20k unknowns, thin elements four times as wide as the wall
        part, fix, load = _part(P.box((0.1, 0.05, 0.001), center=(0.05, 0, 0)), 0.1 / 30, wall_layers=0.25)
    A, b = _free_system(part, fix, load)
    lu, default = S.factorize_spd(A), spla.splu(A)
    assert lu.L.nnz + lu.U.nnz < 0.7 * (default.L.nnz + default.U.nnz)
    x, y = lu.solve(b), default.solve(b)
    # as accurate: residuals measured 2.0e-11 / 2.7e-11 (block), 7.3e-8 / 1.0e-7 (sheet, ill-conditioned as sheets are;
    # a step of iterative refinement changes either answer by about 5e-9, so they differ by 1.7e-8)
    assert np.linalg.norm(A @ x - b) <= 1.5 * np.linalg.norm(A @ y - b)
    assert np.abs(x - y).max() <= (1e-9 if shape == "block" else 1e-7) * np.abs(y).max()
    src = Path(S.__file__).read_text(encoding="utf-8")
    assert src.count("factorize_spd(") >= 4 and "spla.splu(" not in src.replace("spla.splu(sp.csc_matrix(A), permc_spec", "")
    assert "factorize_spd(A)" in Path(C.__file__).read_text(encoding="utf-8")


def _free_system(part, fix, load):
    cd, _ = part.constrained_dofs(fix)
    free = np.setdiff1d(np.arange(part.ndof), cd)
    return part.stiffness()[free][:, free].tocsc(), part.load_vector(load)[free]


def test_the_symmetric_factorisation_pivots_on_the_diagonal(monkeypatch):
    import scipy.sparse.linalg as spla
    seen = {}
    monkeypatch.setattr(spla, "splu", lambda A, **kw: seen.update(kw))
    S.factorize_spd(np.eye(3))
    assert seen["permc_spec"] == "MMD_AT_PLUS_A" and seen["options"] == {"SymmetricMode": True}
    assert 0 < seen["diag_pivot_thresh"] <= 0.01


@pytest.mark.slow
def test_without_diagonal_pivoting_a_thin_sheet_fills_in_more():
    """Why factorize_spd sets a small pivot threshold: on a sheet one element thick (200 x 100 x 1 mm, 53k unknowns),
    symmetric mode with SuperLU's default threshold pivots off the diagonal: measured 92 M entries in 31 s, against
    28.5 M in 2.6 s with it and 56 M in 6 s with the default ordering."""
    import scipy.sparse.linalg as spla

    from veltr.geometry import primitives as P
    sheet = P.box((0.2, 0.1, 0.001), center=(0.1, 0, 0))
    A, b = _free_system(*_part(sheet, sheet.diagonal / 30, wall_layers=0.25))
    fill = [lu.L.nnz + lu.U.nnz for lu in (S.factorize_spd(A), spla.splu(A),
                                           spla.splu(A, permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True}))]
    assert fill[0] < 0.7 * fill[1] and fill[0] < 0.5 * fill[2]


def test_when_multigrid_fails_the_direct_solver_takes_over(monkeypatch):
    """Multigrid does not converge on this sheet; asked for automatically, the direct solver answers instead and the
    run says so. Asked for explicitly, multigrid still fails."""
    from veltr.geometry import primitives as P
    sheet, fix, load = _part(P.box((0.3, 0.15, 0.003), center=(0.15, 0, 0)), 0.012, wall_layers=0)
    monkeypatch.setattr(S, "auto_method", lambda n, thin: "amg")
    monkeypatch.setattr(S, "AMG_MAXITER", 30)
    info = sheet.solve_static(fix, load).summary["solver"]
    assert info["method"] == "SuperLU direct" and "multigrid solver (pyamg AMG-CG) did not converge" in info["note"]
    with pytest.raises(S.SolveError, match="did not converge"):
        sheet.solve_static(fix, load, solver="amg")


# ------------------------------------------------------------------ rounding floor
def _system(model):
    K = model.stiffness()
    f = model.load_vector(LOAD)
    cd, _ = model.constrained_dofs(FIX)
    free = np.setdiff1d(np.arange(model.ndof), cd)
    return K[free][:, free].tocsr(), f[free], free


def test_a_solve_that_reaches_its_target_is_unchanged(model):
    """Following the solve only watches it: a multigrid solve that converges returns pyamg's own answer."""
    import pyamg
    A, b, free = _system(model)
    np.random.seed(7)  # pyamg estimates spectral radii from a random start vector
    x, info = S.linear_solve(A, b, method="amg", coords=model.mesh.nodes, free=free)
    assert info["stopped"] == "converged"
    np.random.seed(7)
    ml = pyamg.smoothed_aggregation_solver(A, B=S.rigid_body_modes(model.mesh.nodes)[free], max_coarse=500)
    x0 = ml.solve(b, tol=1e-9, accel="cg", maxiter=S.AMG_MAXITER)
    assert np.abs(x - x0).max() <= 1e-12 * np.abs(x0).max()


def test_the_best_iterate_is_kept_when_the_residual_drifts_back_up():
    """CG can reach a rounding floor above its target and drift up from it (a thin-walled tube joint went from 1e-8
    to 1e-4 by iteration 400); the best iterate is the answer, and the solve stops once it stops improving."""
    import scipy.sparse as sp
    A, b = sp.identity(4, format="csr"), np.ones(4)
    best = S._Best(A, b, every=1, stall=3)
    seq = [1e-1, 1e-3, 1e-7, 1e-8, 2e-8, 1e-7, 1e-5]
    with pytest.raises(S._Stalled):
        for r in seq:
            best.step((1 - r) * b)
    assert best.k == 7  # stopped three iterations after the last halving
    x, rr, _, k, how = best.result(None, converged=False)
    assert how == "best iterate" and k == 4 and rr == pytest.approx(1e-8, rel=1e-6)
    assert np.allclose(x, (1 - 1e-8) * b)


def test_a_drift_above_the_limit_does_not_stop_the_solve_early():
    import scipy.sparse as sp
    best = S._Best(sp.identity(2, format="csr"), np.ones(2), every=1, stall=2)
    for r in [1e-1, 1e-3, 1e-3, 1e-3, 1e-3]:  # stalled, but nothing acceptable yet: keep iterating
        best.step((1 - r) * np.ones(2))
    assert best.rr > S.RESIDUAL_LIMIT


@pytest.mark.parametrize("method", ["amg", "cg"])
def test_a_target_below_rounding_still_gives_an_accepted_answer(model, direct, method):
    A, b, free = _system(model)
    x, info = S.linear_solve(A, b, method=method, coords=model.mesh.nodes, free=free, tol=1e-18)
    assert info["stopped"] != "converged" and info["relative_residual"] <= S.RESIDUAL_LIMIT
    u = np.zeros(model.ndof)
    u[free] = x
    assert np.abs(u.reshape(-1, 3) - direct.displacement).max() <= 1e-6 * np.abs(direct.displacement).max()


def _tube_tee(path, od=0.0254, wall=0.0016, length=0.3, branch=0.15):
    """A sealed-off thin-walled tube T-joint (25.4 x 1.6 mm), written as STL by Gmsh's OpenCASCADE kernel."""
    import gmsh
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        o = gmsh.model.occ
        a = o.addCylinder(-length / 2, 0, 0, length, 0, 0, od / 2)
        c = o.addCylinder(0, 0, 0, 0, 0, branch, od / 2)
        ai = o.addCylinder(-length / 2 - 0.01, 0, 0, length + 0.02, 0, 0, od / 2 - wall)
        ci = o.addCylinder(0, 0, 0, 0, 0, branch + 0.01, od / 2 - wall)
        outer, _ = o.fuse([(3, a)], [(3, c)])
        inner, _ = o.fuse([(3, ai)], [(3, ci)])
        o.cut(outer, inner)
        o.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMax", 0.004)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 36)
        gmsh.model.mesh.generate(2)
        gmsh.write(str(path))
    finally:
        gmsh.finalize()


@pytest.mark.slow
def test_a_thin_walled_tube_joint_solves_with_multigrid(tmp_path):
    """The case that failed: 290k unknowns, multigrid reaches about 1e-8 and drifted back up to 1e-4."""
    from veltr.geometry import io
    from veltr.meshing.tet import gmsh_mesh
    _tube_tee(tmp_path / "tee.stl")
    mesh = io.load(str(tmp_path / "tee.stl"), unit="m").components[0].mesh
    h = mesh.diagonal / 30
    m = gmsh_mesh([("tee", mesh)], size=h, order=2, size_min=0.2 * h, sizing="gmsh")  # the mesh it failed on
    model = S.SolidModel(m, [STEEL])
    assert model.ndof > S.DIRECT_MAX_DOFS
    # "auto" factorises a joint this thin (test_auto_picks_the_solver_by_the_shape_of_the_part); multigrid is what
    # it uses once the joint is too large for that, so ask for multigrid here
    r = model.solve_static([{"selection": {"kind": "plane", "point": [-0.15, 0, 0], "normal": [1, 0, 0]}},
                            {"selection": {"kind": "plane", "point": [0.15, 0, 0], "normal": [1, 0, 0]}}],
                           [{"type": "force", "selection": {"kind": "plane", "point": [0, 0, 0.15], "normal": [0, 0, 1]},
                             "value": [500.0, 0, 0]}], solver="amg")
    info = r.summary["solver"]
    assert info["method"].startswith("pyamg") and info["relative_residual"] <= 1e-7
    assert r.summary["equilibrium"]["ok"]
