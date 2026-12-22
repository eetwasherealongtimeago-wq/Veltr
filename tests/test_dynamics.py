"""Transient vehicle model (veltr.vehicle.dynamics): checks against independent calculations."""
from __future__ import annotations

import math

import numpy as np
import pytest

from veltr.vehicle import dynamics as D
from veltr.vehicle.lapsim import handling_circuit, oval, skidpad
from veltr.vehicle.templates import from_template
from veltr.vehicle.tire import MagicFormulaTire, racing_slick

G = 9.80665


@pytest.fixture(scope="module")
def coupe():
    return from_template("coupe")


@pytest.fixture(scope="module")
def flat_oval():
    return D.road_from_track(oval(), roughness=None, kerbs=False)


@pytest.mark.parametrize("tyre", [MagicFormulaTire(), racing_slick()])
def test_tyre_kernel_matches_reference(tyre):
    """The compiled Magic Formula gives the same combined-slip forces as the reference implementation."""
    p = D.tyre_vector(tyre)
    rng = np.random.default_rng(1)
    for _ in range(200):
        k = rng.uniform(-0.4, 0.4)
        a = rng.uniform(-0.25, 0.25)
        fz = rng.uniform(500, 9000)
        fx, fy, _mz = D.mf_forces(p, k, a, fz, 0.0, tyre.lambda_mu)
        rx, ry, _ = tyre.forces(k, a, fz)
        assert fx == pytest.approx(float(rx), abs=1e-6)
        assert fy == pytest.approx(float(ry), abs=1e-6)


def test_static_loads(coupe, flat_oval):
    """At rest the four wheel loads carry the weight with the template's front share."""
    sim = D.VehicleSim(coupe, flat_oval, D.Weather())
    sim.reset(s=10.0, speed=0.0, gear=0)
    out = sim.step(2000, brake=0.3)
    fz = out[D.O_FZ:D.O_FZ + 4]
    weight = coupe.mass * G
    assert fz.sum() == pytest.approx(weight, rel=0.01)
    assert (fz[0] + fz[1]) / fz.sum() == pytest.approx(coupe.weight_front, abs=0.01)


def test_straight_line_braking_close_to_quasi_steady(coupe, flat_oval):
    """Full braking with ABS decelerates within 15 % of the quasi-steady limit at the same speed."""
    sim = D.VehicleSim(coupe, flat_oval, D.Weather())
    sim.reset(s=10.0, speed=30.0)
    ax = []
    for _ in range(80):
        out = sim.step(10, throttle=0.0, brake=1.0, abs=1)
        if 15.0 < sim.speed < 27.0:
            ax.append(-out[D.O_AX])
    qss = coupe.max_longitudinal_accel(20.0, braking=True, rho=1.204)
    assert np.mean(ax) == pytest.approx(qss, rel=0.15)


def test_skidpad_lateral_limit_below_quasi_steady(coupe):
    """On a 40 m skidpad, the steady lateral acceleration reached by raising speed stays at or below the
    quasi-steady limit and within 15 % of it (transient losses, load transfer on a real suspension)."""
    road = D.road_from_track(skidpad(40.0), roughness=None, kerbs=False)
    sim = D.VehicleSim(coupe, road, D.Weather(), D.Options(tyre_temperature=False))
    v0 = 12.0
    sim.reset(s=5.0, speed=v0)
    best = 0.0
    # a simple steering controller holds the radius while the speed creeps up
    for k in range(4000):
        n = float(sim.S[D.S_N])
        kap = 1.0 / 40.0
        steer = math.atan(coupe.wheelbase * kap) - 0.08 * n + 0.004 * sim.speed ** 2 * kap
        out = sim.step(10, steer=steer, throttle=0.2 + 0.0002 * k, brake=0.0, gear=sim.gear_for_speed(sim.speed))
        if abs(n) < 1.0 and abs(out[D.O_YAWACC]) < 0.5:
            best = max(best, abs(out[D.O_AY]))
        if abs(n) > 6.0 or abs(out[D.O_BETA]) > 0.3:
            break
    qss = coupe.max_lateral_accel(15.0, rho=1.204) if hasattr(coupe, "max_lateral_accel") else None
    assert qss is not None
    assert best <= qss * 1.03
    assert best >= qss * 0.85


def test_time_step_convergence(coupe):
    """A lap segment at half the time step ends within 0.3 % of the same distance and speed."""
    road = D.road_from_track(handling_circuit(), roughness=None)
    res = []
    for dt in (0.001, 0.0005):
        sim = D.VehicleSim(coupe, road, D.Weather(), D.Options(dt=dt))
        sim.reset(s=10.0, speed=20.0)
        n = int(round(4.0 / dt))
        sim.step(n, throttle=0.6, steer=0.01, gear=2)
        res.append((float(sim.S[D.S_S]), sim.speed))
    assert res[1][0] == pytest.approx(res[0][0], rel=3e-3)
    assert res[1][1] == pytest.approx(res[0][1], rel=3e-3)


def test_weather_lowers_grip():
    assert D.Weather(kind="wet").spec()["mu"] < D.Weather().spec()["mu"]
    assert D.Weather(kind="ice").spec()["mu"] < D.Weather(kind="snow").spec()["mu"] < D.Weather(kind="wet").spec()["mu"]
