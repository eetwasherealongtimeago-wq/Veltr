import numpy as np
import pytest

from veltr.meshing.tet import box_mesh
from veltr.thermal.conduction import ThermalModel

AL = {"k": 200.0, "density": 2700, "cp": 900, "E": 70e9, "nu": 0.33, "alpha": 23e-6}


def _plane(n, p):
    return {"kind": "plane", "point": p, "normal": n, "tol": 1e-9}


def test_fin_with_adiabatic_tip():
    L, a = 0.2, 0.01
    m = box_mesh((L, a, a), (40, 2, 2))
    tm = ThermalModel(m, [AL])
    bcs = [{"type": "temperature", "selection": _plane([1, 0, 0], [0, 0, 0]), "value": 373.15}]
    for n, p in [([0, 1, 0], [0, 0, 0]), ([0, 1, 0], [0, a, 0]), ([0, 0, 1], [0, 0, 0]), ([0, 0, 1], [0, 0, a])]:
        bcs.append({"type": "convection", "selection": _plane(n, p), "h": 25.0, "t_inf": 293.15})
    r = tm.solve_steady(bcs)
    mm = np.sqrt(25 * 4 * a / (200 * a * a))
    x = m.nodes[:, 0]
    th = 80 * np.cosh(mm * (L - x)) / np.cosh(mm * L) + 293.15
    assert np.abs(r.temperature - th).max() < 0.1
    q = np.sqrt(25 * 4 * a * 200 * a * a) * 80 * np.tanh(mm * L)
    assert sum(r.summary["heat_balance"].values()) == pytest.approx(q, rel=1e-3)


def test_lumped_capacitance_transient():
    c = box_mesh((0.02, 0.02, 0.02), (3, 3, 3))
    tc = ThermalModel(c, [AL])
    r = tc.solve_transient([{"type": "convection", "selection": {"kind": "all"}, "h": 10.0, "t_inf": 293.15}], 600.0, 373.15)
    tau = 2700 * 900 * 8e-6 / (10 * 24e-4)
    assert r.temperature.mean() == pytest.approx(293.15 + 80 * np.exp(-600 / tau), abs=0.05)


def test_radiation_equilibrium_with_generation():
    # cube with internal power radiating to 0 K-ish sky: P = eps*sigma*A*T^4
    c = box_mesh((0.1, 0.1, 0.1), (3, 3, 3))
    hi = {"k": 400.0, "density": 8900, "cp": 385}
    tm = ThermalModel(c, [hi])
    P = 50.0
    bcs = [{"type": "generation", "selection": {"ids": [0]}, "power": P},
           {"type": "radiation", "selection": {"kind": "all"}, "emissivity": 0.9, "t_amb": 3.0}]
    r = tm.solve_steady(bcs, t_init=400.0)
    T_an = (P / (0.9 * 5.670374419e-8 * 0.06)) ** 0.25
    assert r.temperature.mean() == pytest.approx(T_an, rel=2e-3)


def test_transient_radiative_cooling_matches_ode():
    """Lumped copper cube cooling by radiation and convection (nonlinear transient path) vs an ODE reference."""
    from scipy.integrate import solve_ivp
    a = 0.02
    c = box_mesh((a, a, a), (3, 3, 3))
    cu = {"k": 400.0, "density": 8900, "cp": 385}
    tm = ThermalModel(c, [cu])
    eps, h, Ta, T0, t_end = 0.8, 15.0, 300.0, 1000.0, 600.0
    bcs = [{"type": "radiation", "selection": {"kind": "all"}, "emissivity": eps, "t_amb": Ta},
           {"type": "convection", "selection": {"kind": "all"}, "h": h, "t_inf": Ta}]
    r = tm.solve_transient(bcs, t_end, T0, tol=0.05, probes={"centre": [a / 2] * 3})
    A, mc = 6 * a * a, 8900 * 385 * a ** 3
    sol = solve_ivp(lambda t, T: [-(eps * 5.670374419e-8 * A * (T[0] ** 4 - Ta ** 4) + h * A * (T[0] - Ta)) / mc],
                    (0, t_end), [T0], rtol=1e-10, atol=1e-8, dense_output=True)
    assert r.temperature.mean() == pytest.approx(sol.y[0, -1], abs=0.5)
    pt = np.asarray(r.probes["t"])
    ref = sol.sol(pt)[0]
    assert np.abs(np.asarray(r.probes["centre"]) - ref).max() < 1.5
    assert r.summary["linear_solver"] == "direct" and r.summary["cg_iterations"] > 0  # radiation went through the matrix-free path


def test_large_models_use_multigrid_with_the_same_answer(monkeypatch):
    """Above DIRECT_MAX unknowns (20,000; 8,000 in a transient) heat transfer uses multigrid-CG: the same transient,
    radiating, as with the direct solver, to well within the step tolerance."""
    import veltr.thermal.conduction as C
    c = box_mesh((0.02, 0.02, 0.02), (6, 6, 6))
    cu = {"k": 400.0, "density": 8900, "cp": 385}
    bcs = [{"type": "radiation", "selection": {"kind": "all"}, "emissivity": 0.8, "t_amb": 300.0},
           {"type": "flux", "selection": {"kind": "plane", "point": [0, 0, 0], "normal": [1, 0, 0]}, "value": 2e5}]
    direct = ThermalModel(c, [cu]).solve_transient(bcs, 60.0, 400.0, tol=0.05)
    monkeypatch.setattr(C, "DIRECT_MAX", 10)
    amg = ThermalModel(c, [cu]).solve_transient(bcs, 60.0, 400.0, tol=0.05)
    assert direct.summary["linear_solver"] == "direct" and amg.summary["linear_solver"] in ("amg-cg", "jacobi-cg")
    assert np.abs(amg.temperature - direct.temperature).max() < 0.01
    monkeypatch.undo()
    assert C.DIRECT_MAX == 20_000 and C.TRANSIENT_DIRECT_MAX == 8_000
    small = ThermalModel(c, [cu])  # 2,197 nodes: direct in a transient too
    assert small.solve_transient(bcs, 5.0, 400.0, tol=0.05).summary["linear_solver"] == "direct"
    monkeypatch.setattr(C, "TRANSIENT_DIRECT_MAX", 1000)  # above the transient limit, below the steady one
    assert ThermalModel(c, [cu]).solve_transient(bcs, 5.0, 400.0, tol=0.05).summary["linear_solver"] == "amg-cg"
    assert ThermalModel(c, [cu]).solve_steady(bcs, t_init=400.0).summary["linear_solver"] == "direct"
