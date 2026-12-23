"""Run estimate before a structural run: element count, unknowns, solver, time and memory, thin walls included.

A thin-walled tube joint was estimated at 1,000 elements and 5 s; its mesh had 53,431 elements. The old rule
divided the volume by the volume of one element of the maximum size; a thin wall's mesh follows its surfaces."""
import threading

import numpy as np
import pytest

from veltr.app import sims
from veltr.geometry import io, primitives as P
from veltr.geometry.io import GMSH_LOCK

from test_solver_speed import _tube_tee


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("VELTR_HOME", str(tmp_path / "home"))
    from veltr.app.sims import solid as SS
    SS._probes.clear()
    from veltr.app.state import AppState
    st = AppState(autosave=False)
    yield st, tmp_path
    st.shutdown()


def _setup(st, tmp_path, name, meshes, **params):
    p = st.create_project(name, folder=str(tmp_path / name))
    m = p.add_model_meshes(name, meshes, materials={n: "steel_1020" for n, _ in meshes})
    s = p.add("setups", {"type": "structural.static", "name": "s", "model": m["id"], "params": params})
    return p, s


def _real(p, s):
    from veltr.app.sims.solid import prepare_mesh
    m, _ = prepare_mesh(p, s, sims.resolve_params(sims.get_type(s["type"]), s))
    return m.n_elements, 3 * len(m.nodes)


def _tee_mesh(tmp_path):
    _tube_tee(tmp_path / "tee.stl", length=0.2, branch=0.1)
    return io.load(str(tmp_path / "tee.stl"), unit="m").components[0].mesh


@pytest.mark.parametrize("layers", [None, 1.0])  # the default thin-wall rule, and elements no larger than the wall
def test_thin_walled_tube_joint(app, layers):
    st, tmp = app
    p, s = _setup(st, tmp, "tee", [("tee", _tee_mesh(tmp))], **({} if layers is None else {"wall_layers": layers}))
    est = sims.estimate(p, s)
    n_el, dofs = _real(p, s)
    assert n_el > (20_000 if layers else 4_000)  # the old rule said 1,000
    assert est["elements"] == pytest.approx(n_el, rel=0.25)
    assert est["dofs"] == pytest.approx(dofs, rel=0.25)
    assert "surface mesh" in est["basis"] and "Thin walls (about 1.6 mm" in est["basis"]
    assert est["seconds"] > (20 if layers else 5) and est["solver"]  # the old rule said 5 s for the fine mesh
    # once meshed, the estimate is the mesh's own count
    again = sims.estimate(p, s)
    assert again["elements"] == n_el and again["dofs"] == dofs and "this setup's mesh" in again["basis"]


@pytest.mark.parametrize("shape", ["plate", "block"])
def test_plates_and_solid_parts(app, shape):
    st, tmp = app
    mesh = P.box((0.2, 0.1, 0.002)) if shape == "plate" else P.cylinder(0.03, 0.2, segments=96)
    p, s = _setup(st, tmp, shape, [(shape, mesh)])
    est = sims.estimate(p, s)
    n_el, _ = _real(p, s)
    assert est["elements"] == pytest.approx(n_el, rel=0.25)
    assert ("Thin walls" in est["basis"]) == (shape == "plate")


def test_the_estimate_follows_the_element_size(app):
    st, tmp = app
    p, s = _setup(st, tmp, "rod", [("rod", P.cylinder(0.03, 0.2, segments=96))], element_size=0.004)
    fine = sims.estimate(p, s)["elements"]
    assert fine == pytest.approx(_real(p, s)[0], rel=0.25)
    p.update("setups", s["id"], {"params": {"element_size": 0.012}})
    s = p.get("setups", s["id"])
    coarse = sims.estimate(p, s)["elements"]
    assert coarse == pytest.approx(_real(p, s)[0], rel=0.25)
    assert fine > 5 * coarse


@pytest.mark.parametrize("shape", ["tee", "plate", "rod"])
def test_a_busy_mesher_gives_a_rough_estimate_without_waiting(app, shape):
    """Gmsh is one session per process: while a run meshes, the estimate does not wait for it. The rough rule is
    within a factor of 2 on solid parts, plates, and the tube joint with elements no larger than its wall; with the
    default thin-wall rule the joint gets twice the surface elements the rule counts (Gmsh refines along the edges of
    the pieces it remeshes a curved surface in), which the CHANGELOG states."""
    st, tmp = app
    mesh, params = {"tee": (_tee_mesh(tmp), {"wall_layers": 1.0}), "plate": (P.box((0.2, 0.1, 0.002)), {}),
                    "rod": (P.cylinder(0.03, 0.2, segments=96), {})}[shape]
    p, s = _setup(st, tmp, shape, [(shape, mesh)], **params)
    held, release = threading.Event(), threading.Event()

    def hold():
        with GMSH_LOCK:
            held.set()
            release.wait(30)
    th = threading.Thread(target=hold)
    th.start()
    try:
        held.wait(5)
        est = sims.estimate(p, s)
    finally:
        release.set()
        th.join()
    assert "rough" in est["basis"]
    n_el, _ = _real(p, s)
    assert n_el / 2 <= est["elements"] <= 2 * n_el  # the geometric rule: within a factor of 2
    assert "surface mesh" in sims.estimate(p, s)["basis"] or "this setup's mesh" in sims.estimate(p, s)["basis"]


def test_solver_choice_time_and_memory_follow_the_size():
    from veltr.app.sims.solid import _direct_cost, _solve_cost
    from veltr.structural.solid import DIRECT_MAX_DOFS
    assert _solve_cost(DIRECT_MAX_DOFS - 1, False)[2].startswith("direct")
    assert _solve_cost(DIRECT_MAX_DOFS, False)[2].startswith("multigrid")
    assert _solve_cost(141_000, True)[2].startswith("direct")  # thin-walled: direct while it fits in memory
    assert _solve_cost(5_000_000, True)[2].startswith("multigrid")
    # measured (tests/test_solver_speed.py): a 1.6 mm tube joint, 141k unknowns, SuperLU 12 s and 1.1 GB; a
    # 200 x 50 x 50 block, 124k unknowns, 85 s and 2.9 GB, and a cube, 141k, 245 s and 4.9 GB (memory follows the cube)
    sec, mem = _direct_cost(141_000, thin=True)
    assert 8 < sec < 25 and 1.0e9 < mem < 2.5e9
    sec, mem = _direct_cost(124_000, thin=False)
    assert 60 < sec < 250 and 3.5e9 < mem < 6e9
    sec, mem = _direct_cost(141_000, thin=False)
    assert 120 < sec < 300 and 4.5e9 < mem < 7e9
    # a 1.6 mm tube joint, 287k unknowns, multigrid 86 s (with a wall more than one element thick; at one element the
    # run factorises it, as a 217k-unknown sheet: 25 s and 2.1 GB)
    assert _solve_cost(287_000, True, one_layer=False)[2].startswith("multigrid")
    assert 60 < _solve_cost(287_000, True, one_layer=False)[0] < 120
    sec, mem, solver = _solve_cost(217_000, True, one_layer=True)
    assert solver.startswith("direct") and 15 < sec < 40 and 1.5e9 < mem < 3.5e9


def test_modal_and_thermal_estimates_name_their_solver(app):
    st, tmp = app
    p, s = _setup(st, tmp, "plate", [("plate", P.box((0.2, 0.1, 0.01)))])
    for kind, word in [("structural.modal", "Lanczos"), ("thermal.conduction", "direct")]:
        s2 = p.add("setups", {"type": kind, "name": kind, "model": s["model"]})
        est = sims.estimate(p, s2)
        assert word in est["solver"] and est["elements"] > 0
        if kind == "thermal.conduction":
            assert est["dofs"] < sims.estimate(p, s)["dofs"] / 2  # one unknown per node, not three


def test_heat_transfer_cost_follows_the_solver_the_run_uses():
    """The thermal estimate has its own cost model (it used three times the elasticity one: 14 s for the brake-disc
    example's 30 s transient), and names the solver SPDSolver picks. Measured on 4 cores, a 120 s brake-disc stop:
    26k first-order nodes, multigrid 12-16 s; 55k second-order nodes 44 s; 5.6k nodes direct 3.1-5.0 s; steady, 79k
    nodes 4.5 s."""
    from veltr.thermal import conduction as C
    from veltr.thermal.conduction import solve_cost
    sec, _, solver = solve_cost(25_751, True, 1)
    assert "multigrid" in solver and 10 < sec < 25
    assert 30 < solve_cost(55_497, True, 2)[0] < 70
    assert "direct" in solve_cost(C.TRANSIENT_DIRECT_MAX, True)[2] and "direct" in solve_cost(C.DIRECT_MAX, False)[2]
    assert "multigrid" in solve_cost(C.DIRECT_MAX + 1, False)[2] and 2.5 < solve_cost(78_776, False)[0] < 7
    assert 2.5 < solve_cost(5_577, True, 1)[0] < 7.5
    assert 0.03e9 < solve_cost(11_946, False)[1] < 0.1e9
