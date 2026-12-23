"""Vehicle models against analytic references."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from veltr.vehicle.lapsim import Track, closed_circuit, handling_circuit, simulate_lap, skidpad
from veltr.vehicle.model import G, AeroMap, Vehicle
from veltr.vehicle.powertrain import ElectricMotor, Powertrain
from veltr.vehicle.suspension import CornerKinematics, Hardpoints
from veltr.vehicle.thermal_roms import BrakeDisc, Radiator, crossflow_effectiveness
from veltr.vehicle.tire import MagicFormulaTire, racing_slick, read_tir


# ------------------------------------------------------------------ tyre
def test_tire_symmetry_and_cornering_stiffness():
    t = MagicFormulaTire(pEy3=0.0)  # pEy3 is the MF's deliberate curvature asymmetry
    a = np.linspace(0.01, 0.3, 20)
    assert np.allclose(t.fy_pure(-a, 4000), -t.fy_pure(a, 4000), rtol=1e-12)
    h = 1e-6
    dfy = (t.fy_pure(h, 4000) - t.fy_pure(-h, 4000)) / (2 * h)
    assert dfy == pytest.approx(t.cornering_stiffness(4000), rel=1e-6)  # B*C*D = K by construction
    dfx = (t.fx_pure(h, 4000) - t.fx_pure(-h, 4000)) / (2 * h)
    assert dfx == pytest.approx(t.slip_stiffness(4000), rel=1e-6)


def test_tire_load_sensitivity_and_combined_slip():
    t = MagicFormulaTire()
    mu = [t.peak_lateral(Fz)[0] / Fz for Fz in (2000, 4000, 6000)]
    assert mu[0] > mu[1] > mu[2]  # grip coefficient falls with load
    fx_pure = t.fx_pure(0.08, 4000)
    fx_comb, fy_comb, _ = t.forces(0.08, 0.08, 4000)
    assert fx_comb < fx_pure and fy_comb < t.fy_pure(0.08, 4000)
    env = t.friction_ellipse(4000)
    # MF weighting functions let the combined resultant exceed the pure peak only slightly
    assert np.hypot(env[:, 0], env[:, 1]).max() <= t.peak_longitudinal(4000)[0] * 1.03
    assert racing_slick().peak_lateral(3000)[0] / 3000 > 1.4


def test_read_tir(tmp_path):
    p = tmp_path / "t.tir"
    p.write_text("[VERTICAL]\nFNOMIN = 4500 $ nominal\nUNLOADED_RADIUS = 0.33\n[LATERAL_COEFFICIENTS]\nPCY1 = 1.4\nPDY1 = -1.1\nPKY1 = -20.0\nQSY1 = 0.01\n")
    d = read_tir(str(p))
    t = MagicFormulaTire.from_iso(d)
    assert t.Fz0 == 4500 and t.R0 == 0.33 and t.pCy1 == 1.4 and t.pDy1 == 1.1 and t.pKy1 == 20.0 and t.qsy1 == 0.01


# ------------------------------------------------------------------ suspension
def _planar_sla():
    # all pivots at x-extent symmetric -> planar mechanism in the y-z plane
    return Hardpoints(lca_front=(-0.1, 0.30, 0.15), lca_rear=(0.1, 0.30, 0.15), lca_outer=(0.0, 0.72, 0.13),
                      uca_front=(-0.1, 0.40, 0.42), uca_rear=(0.1, 0.40, 0.42), uca_outer=(0.0, 0.68, 0.45),
                      # tie rod parallel to the lower arm: zero bump steer, so the motion is exactly planar
                      tie_inner=(0.12, 0.30, 0.15), tie_outer=(0.12, 0.72, 0.13),
                      wheel_center=(0.0, 0.80, 0.30), spindle=(0.0, 0.72, 0.30),
                      spring_arm=(0.0, 0.51, 0.14), spring_body=(0.0, 0.51, 0.60))


def _analytic_planar_camber(hp, travel):
    """Independent 2D four-bar solution: camber change of the upright at a given wheel-centre rise."""
    P = hp.arrays()
    L0 = P["lca_front"][1:]
    U0 = P["uca_front"][1:]
    lo0, uo0, wc0 = P["lca_outer"][1:], P["uca_outer"][1:], P["wheel_center"][1:]
    rl, ru, kp = np.linalg.norm(lo0 - L0), np.linalg.norm(uo0 - U0), np.linalg.norm(uo0 - lo0)

    def pose(th):
        a0 = np.arctan2(*(lo0 - L0)[::-1])
        lo = L0 + rl * np.array([np.cos(a0 + th), np.sin(a0 + th)])
        # upper ball joint: intersection of circles (U0, ru) and (lo, kp) nearest the static point
        d = np.linalg.norm(lo - U0)
        a = (ru ** 2 - kp ** 2 + d ** 2) / (2 * d)
        h = np.sqrt(ru ** 2 - a ** 2)
        e = (lo - U0) / d
        base = U0 + a * e
        cands = [base + h * np.array([-e[1], e[0]]), base - h * np.array([-e[1], e[0]])]
        uo = min(cands, key=lambda c: np.linalg.norm(c - uo0))
        ang0 = np.arctan2(*(uo0 - lo0)[::-1])
        ang = np.arctan2(*(uo - lo)[::-1])
        dphi = ang - ang0
        R = np.array([[np.cos(dphi), -np.sin(dphi)], [np.sin(dphi), np.cos(dphi)]])
        wc = lo + R @ (wc0 - lo0)
        return wc, dphi

    th = brentq(lambda th: pose(th)[0][1] - (wc0[1] + travel), -0.6, 0.6)
    # spin axis rotates with the upright; camber = -asin(n_z), static n = +y
    dphi = pose(th)[1]
    return -np.degrees(np.arcsin(np.sin(dphi)))


def test_planar_sla_matches_analytic_four_bar():
    hp = _planar_sla()
    travels = np.array([-0.05, -0.02, 0.0, 0.03, 0.06])
    res = CornerKinematics(hp).sweep(travels)
    assert np.allclose(res.series("toe_deg"), 0.0, atol=1e-8)
    for s in res.states:
        assert s.camber_deg == pytest.approx(_analytic_planar_camber(hp, s.travel), abs=1e-7)


def test_parallelogram_and_motion_ratio():
    hp = Hardpoints(lca_front=(-0.1, 0.3, 0.15), lca_rear=(0.1, 0.3, 0.15), lca_outer=(0, 0.7, 0.15),
                    uca_front=(-0.1, 0.3, 0.45), uca_rear=(0.1, 0.3, 0.45), uca_outer=(0, 0.7, 0.45),
                    tie_inner=(0.12, 0.3, 0.20), tie_outer=(0.12, 0.7, 0.20), wheel_center=(0, 0.78, 0.31),
                    spindle=(0, 0.7, 0.31), spring_arm=(0, 0.5, 0.15), spring_body=(0, 0.5, 0.6), tire_radius=0.31)
    res = CornerKinematics(hp).sweep(np.linspace(-0.05, 0.05, 11))
    assert np.allclose(res.series("camber_deg"), 0.0, atol=1e-8)
    assert res.summary["motion_ratio"] == pytest.approx(0.5, rel=1e-6)  # spring at mid-arm, vertical
    assert res.summary["roll_center_height"] == pytest.approx(0.0, abs=1e-6)  # parallel arms: RC at ground


@pytest.mark.parametrize("kind", ["double_wishbone", "macpherson"])
def test_mirror_symmetry(kind):
    hp = Hardpoints(kind=kind)
    tr = np.linspace(-0.05, 0.05, 5)
    L = CornerKinematics(hp).sweep(tr)
    R = CornerKinematics(hp.mirrored()).sweep(tr)
    for key in ("camber_deg", "toe_deg", "caster_deg", "kpi_deg", "scrub_radius", "roll_center_height"):
        assert np.allclose(L.series(key), R.series(key), atol=1e-7), key
    # steering: rack +r on the left corner mirrors rack -r on the right
    sl = CornerKinematics(hp).steer_sweep([0.02])[0]
    sr = CornerKinematics(hp.mirrored()).steer_sweep([-0.02])[0]
    assert sl.toe_deg == pytest.approx(sr.toe_deg, abs=1e-7)


# ------------------------------------------------------------------ powertrain
def test_powertrain_envelopes():
    pt = Powertrain()
    sp = pt.shift_points(0.32)
    speeds = [s["speed"] for s in sp]
    assert all(b > a for a, b in zip(speeds, speeds[1:]))
    ev = ElectricMotor(peak_torque=400, peak_power=200e3)
    assert ev.base_rpm == pytest.approx(200e3 / 400 / (2 * np.pi / 60))
    assert ev.max_torque(ev.base_rpm * 2) == pytest.approx(200.0, rel=1e-9)  # constant power region


def test_the_gear_envelope_is_each_gear_at_its_engine_speed():
    pt = Powertrain()
    v = np.array([0.5, 12.0, 31.0, 55.0, 70.0])
    env = pt.wheel_force_envelope(v, 0.32)
    for k, g in enumerate(pt.ratios()):
        rpm = v / 0.32 * g * 60 / (2 * np.pi)
        T = np.where(rpm <= pt.unit.redline_rpm, pt.unit.max_torque(np.maximum(rpm, pt.unit.idle_rpm)), 0.0)
        assert np.allclose(env["per_gear"][k], T * g * pt.efficiency / 0.32, rtol=1e-12)
    assert np.array_equal(env["max_force"], env["per_gear"].max(0))


def test_the_performance_runs_grip_table_matches_the_tyre_limit():
    """The straight-line performance run reads the tyre limits from a table; between its points it must match the
    limit found directly, also with strong downforce (where the limit changes fastest with speed)."""
    from veltr.app.sims.vehicle import grip_table
    for cl in (0.0, -3.5):
        v = Vehicle()
        v.aero = AeroMap(ref_area=2.0, Cd=0.4, Cl_front=cl * v.weight_front, Cl_rear=cl * (1 - v.weight_front))
        vt, grip = grip_table(v, 1.204)
        assert vt[-1] > v.powertrain.top_speed_by_gearing(v.wheel_radius())
        for braking in (False, True):
            mid = 0.5 * (vt[:-1] + vt[1:])[::7]
            exact = np.array([v.max_longitudinal_accel(x, braking) for x in mid])
            assert np.abs(np.interp(mid, vt, grip[braking]) - exact).max() <= 1.5e-4


# ------------------------------------------------------------------ lap simulation
def _const_mu_vehicle(cl_total=0.0, mu=1.2):
    v = Vehicle()
    for t in (v.tire_front, v.tire_rear):
        t.pDy1, t.pDy2, t.pDy3, t.pDx1, t.pDx2 = mu, 0.0, 0.0, mu, 0.0
    v.aero = AeroMap(ref_area=2.0, Cd=0.0, Cl_front=cl_total * v.weight_front, Cl_rear=cl_total * (1 - v.weight_front))
    v.drag_rolling_coeff = 0.0
    return v


def test_skidpad_constant_mu_exact():
    v = _const_mu_vehicle()
    R = 40.0
    r = simulate_lap(v, skidpad(R), ds=0.5)
    exact = np.sqrt(1.2 * G * R)
    # curvature of the polygonal centreline is exact to the discretisation; speed agrees to 0.2%
    assert r.summary["v_max"] == pytest.approx(exact, rel=2e-3)
    assert r.lap_time == pytest.approx(2 * np.pi * R / exact, rel=3e-3)


def test_skidpad_with_downforce_exact():
    cl = -2.0
    v = _const_mu_vehicle(cl_total=cl)
    R, mu, rho, A = 60.0, 1.2, 1.204, 2.0
    exact = np.sqrt(mu * G * R / (1 - mu * rho * (-cl) * A * R / (2 * v.mass)))
    r = simulate_lap(v, skidpad(R), ds=0.5)
    assert r.summary["v_max"] == pytest.approx(exact, rel=3e-3)


def test_braking_at_ideal_bias_reaches_mu_g():
    v = _const_mu_vehicle()
    mu = 1.2
    v.brake_bias_front = v.weight_front + mu * v.cg_height / v.wheelbase  # ideal bias at mu*g
    assert v.max_longitudinal_accel(20.0, braking=True) == pytest.approx(mu * G, rel=1e-3)
    v.brake_bias_front = 0.8  # front-heavy bias locks the fronts first
    assert v.max_longitudinal_accel(20.0, braking=True) < mu * G * 0.95


def test_straight_line_acceleration_matches_ode():
    v = Vehicle()
    L = 800.0
    track = Track("drag strip", np.array([0.0, L]), np.array([0.0, 0.0]), closed=False)
    r = simulate_lap(v, track, ds=1.0, v_start=2.0)
    Rw = v.wheel_radius()

    def a_of(vel):
        F = min(v.mass * v.max_longitudinal_accel(vel, False), v.powertrain.max_tractive_force(vel, Rw)[0])
        return (F - v.resistive_force(vel)) / v.mass

    sol = solve_ivp(lambda s, y: [1.0 / y[1], a_of(y[1]) / y[1]], (0, L), [0.0, 2.0], max_step=1.0, rtol=1e-8)
    t_ode, v_ode = sol.y[0, -1], sol.y[1, -1]
    assert r.v[-1] == pytest.approx(v_ode, rel=0.01)
    assert r.lap_time == pytest.approx(t_ode, rel=0.01)


def test_closed_circuit_construction():
    t = handling_circuit()
    assert t.meta["closure_error_m"] < 1e-9
    with pytest.raises(ValueError):
        closed_circuit("bad", [("straight", 100), ("corner", 50, 180), ("straight", 100)])
    r = simulate_lap(Vehicle(), t)
    assert 40 < r.lap_time < 200 and r.summary["ay_max_g"] < 1.3


# ------------------------------------------------------------------ thermal ROMs
def test_effectiveness_limits_and_radiator_balance():
    assert crossflow_effectiveness(2.0, 0.0) == pytest.approx(1 - np.exp(-2.0))
    rad = Radiator()
    lo, hi = rad.heat_rejection(10.0, 100.0, 30.0, 1.2), rad.heat_rejection(40.0, 100.0, 30.0, 1.2)
    assert hi["Q"] > lo["Q"] > 0
    assert hi["Q"] == pytest.approx(hi["mass_flow"] * 1006.0 * (hi["T_air_out"] - 30.0), rel=1e-9)
    assert hi["Q"] == pytest.approx(1.2 * rad.coolant_cp * (100.0 - hi["T_coolant_out"]), rel=1e-9)


def test_brake_disc_cooling_analytic():
    d = BrakeDisc(emissivity=0.0)
    speed = 25.0
    hA = d.h(speed) * d.area
    t = np.linspace(0, 120, 241)
    T = d.simulate(t, np.zeros_like(t), np.full_like(t, speed), T0=400.0, T_amb=25.0)
    exact = 25.0 + 375.0 * np.exp(-hA * t / (d.mass * d.cp))
    assert np.allclose(T, exact, rtol=2e-3)


def test_aero_map_interpolates_and_clamps():
    m = AeroMap(samples=[{"rh_front": f, "rh_rear": r, "yaw": 0.0, "Cd": 0.30 + f, "Cl_front": -0.1 - f, "Cl_rear": -0.2 + r}
                         for f in (0.05, 0.10) for r in (0.08, 0.14)])
    c = m.coefficients(0.075, 0.11)
    assert c["Cd"] == pytest.approx(0.375, abs=1e-9) and not c["clamped"]
    c = m.coefficients(0.30, 0.11)
    assert c["clamped"] and c["Cd"] == pytest.approx(0.40, abs=1e-9)
