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
    r = model.solve_static(FIX, LOAD)
    info = r.summary["solver"]
    assert info["method"].startswith("pyamg") and "note" not in info
    assert np.abs(r.displacement - direct.displacement).max() <= 1e-6 * np.abs(direct.displacement).max()


def test_below_the_limit_the_direct_solver_is_unchanged(model, direct):
    assert model.ndof < S.DIRECT_MAX_DOFS == 150_000
    assert direct.summary["solver"]["method"] in ("SuperLU direct", "PARDISO (MKL)")


def test_without_pyamg_the_fallback_says_so(model, direct, monkeypatch):
    monkeypatch.setattr(S, "DIRECT_MAX_DOFS", 1000)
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
        monkeypatch.setitem(sys.modules, "pyamg", None)
        rec = st.run_sync(sid, timeout=600, use_cache=False)
        assert rec["status"] == "done"
        assert any("pyamg is not installed" in n for n in rec["notes"])
        assert rec["checks"][0]["ok"] and "Jacobi-PCG" in rec["checks"][0]["detail"]
    finally:
        st.shutdown()
