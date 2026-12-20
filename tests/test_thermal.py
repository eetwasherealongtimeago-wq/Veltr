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
