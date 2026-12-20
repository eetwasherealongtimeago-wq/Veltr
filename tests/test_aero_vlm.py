"""Vortex-lattice and atmosphere benchmarks."""
import numpy as np
import pytest

from veltr.cfd import atmosphere as atm, vlm


def test_isa_standard_values():
    s = atm.isa(0)
    assert s.density == pytest.approx(1.225, rel=1e-3)
    assert s.speed_of_sound == pytest.approx(340.29, rel=1e-3)
    assert s.viscosity == pytest.approx(1.789e-5, rel=1e-2)
    s11 = atm.isa(11000)
    assert s11.temperature == pytest.approx(216.65, abs=0.01)
    assert s11.pressure == pytest.approx(22632, rel=1e-3)


def test_wind_triangle():
    w = atm.wind_triangle(30.0, 10.0, 90.0)
    assert w["airspeed"] == pytest.approx(np.hypot(30, 10))
    assert w["yaw_deg"] == pytest.approx(np.degrees(np.arctan2(10, 30)))


@pytest.mark.parametrize("AR,ref", [(1, 1.46), (2, 2.475)])
def test_rectangular_wing_lift_slope_vs_lifting_surface(AR, ref):
    # reference: Lan (1974) quasi-vortex-lattice lifting-surface results
    w = vlm.rectangular_wing(float(AR), 1.0, "0012", 0.0, n_chord=20, n_span=80)
    r = vlm.solve([w], 30, 2.0)
    assert r.CL / np.radians(2) == pytest.approx(ref, rel=0.02)


def test_elliptic_wing_span_efficiency():
    r = vlm.solve([vlm.elliptic_wing(8.0, 1.0)], 30, 4.0)
    assert r.span_efficiency == pytest.approx(1.0, abs=0.01)
    AR = 64 / (np.pi * 8 / 4)
    assert r.CL / np.radians(4) == pytest.approx(2 * np.pi / (1 + 2 / AR), rel=0.03)


def test_high_aspect_ratio_limit():
    w = vlm.rectangular_wing(200.0, 1.0, "0012", 0, n_chord=4, n_span=60)
    assert vlm.solve([w], 30, 2.0).CL / np.radians(2) == pytest.approx(2 * np.pi / (1 + 2 / 200), rel=0.01)


def test_camber_zero_lift_angle():
    # thin-aerofoil theory: NACA 4412 alpha_L0 = -4.15 deg
    w = vlm.rectangular_wing(200.0, 1.0, "4412", 0.0, n_chord=40, n_span=30)
    w.spacing = "uniform"
    r0, r1 = vlm.solve([w], 30, 0.0), vlm.solve([w], 30, 2.0)
    a0 = -r0.CL / ((r1.CL - r0.CL) / 2.0)
    assert a0 == pytest.approx(-4.15, abs=0.25)


def test_ground_effect_increases_lift():
    cl = []
    for h in [5.0, 1.0, 0.5]:
        w = vlm.rectangular_wing(5.0, 1.0, "0012", 0.0, height=h, n_chord=6, n_span=30)
        cl.append(vlm.solve([w], 30, 4.0, ground=True).CL)
    assert cl[0] < cl[1] < cl[2]
