"""Road scenarios: road surfaces, steady-state cornering (mid-corner), hills and slopes, ride over road roughness.

Everything here is quasi-static or linear and is checked against closed-form results in
``tests/test_scenarios.py``. Limits are stated with every result:

* Surfaces scale the tyre's grip and rolling resistance by typical published ranges. Real grip depends on the
  tyre, temperature, water depth, speed and the road's texture, so surface results are indicative.
* Cornering is steady state on a constant radius (no yaw or roll transients), with the Magic Formula lateral
  force per wheel, quasi-static load transfer, a friction-ellipse reduction where the tyre also carries
  drive or brake force, and no camber or steering compliance.
* Hills use rigid-body load transfer on the slope; side-slope rollover uses the static stability factor
  (no suspension or tyre compliance, which lower the real threshold).
* Ride uses a quarter car with a point-contact tyre on ISO 8608 road classes, with ISO 2631-1 Wk frequency weighting:
  linear in the frequency domain; in time the tyre may leave the road and the suspension may reach a bump stop.
  Point contact overstates sharp edges and potholes (real tyres envelop them).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

from ..core.jit import njit
from .model import G, Vehicle

# --------------------------------------------------------------------------- surfaces
# Peak friction relative to the tyre data (taken as dry asphalt) and rolling-resistance factor. The ranges are
# typical values quoted in vehicle-dynamics references; they are indicative, not measured for a given tyre.
SURFACES: dict[str, dict] = {
    "dry_asphalt": {"name": "Dry asphalt", "mu": 1.0, "mu_range": (0.8, 1.0), "rr": 1.0},
    "dry_concrete": {"name": "Dry concrete", "mu": 0.95, "mu_range": (0.8, 1.0), "rr": 0.95},
    "wet_asphalt": {"name": "Wet asphalt", "mu": 0.7, "mu_range": (0.5, 0.8), "rr": 1.15},
    "gravel": {"name": "Loose gravel", "mu": 0.6, "mu_range": (0.4, 0.7), "rr": 2.0},
    "packed_snow": {"name": "Packed snow", "mu": 0.3, "mu_range": (0.2, 0.35), "rr": 2.0},
    "ice": {"name": "Ice", "mu": 0.1, "mu_range": (0.05, 0.15), "rr": 1.0},
}


def with_surface(v: Vehicle, surface: str = "dry_asphalt", mu_scale: float | None = None) -> tuple[Vehicle, dict]:
    """A copy of the vehicle on another surface: tyre grip and rolling resistance scaled."""
    if surface not in SURFACES:
        raise ValueError(f"unknown road surface {surface!r}; choose from {', '.join(SURFACES)}")
    s = dict(SURFACES[surface])
    k = float(mu_scale) if mu_scale else s["mu"]
    s["mu_used"] = k
    out = copy.deepcopy(v)
    for t in (out.tire_front, out.tire_rear):
        t.lambda_mu *= k
        t.qsy1 *= s["rr"]
    if out.drag_rolling_coeff is not None:
        out.drag_rolling_coeff *= s["rr"]
    return out, s


def surface_note(s: dict) -> str:
    lo, hi = s["mu_range"]
    return (f"Road surface: {s['name']}, tyre grip x{s['mu_used']:.2f} of dry asphalt (typical range {lo:.2f} to {hi:.2f}); "
            "real grip depends on the tyre, temperature, water depth and speed.")


# --------------------------------------------------------------------------- helpers
def _split_fx(v: Vehicle, Fx: float) -> np.ndarray:
    """Total tyre longitudinal force (+ drive, - brake) to the four wheels [FL, FR, RL, RR]: open differentials."""
    if Fx >= 0:
        ax = v.powertrain.driven_axle
        f = 1.0 if ax == "front" else 0.0 if ax == "rear" else v.powertrain.awd_front_fraction
    else:
        f = v.brake_bias_front
    return np.array([f / 2, f / 2, (1 - f) / 2, (1 - f) / 2]) * Fx


def _derate(Fx_w, Fz, tire) -> np.ndarray:
    """Friction ellipse: share of the lateral grip left when a wheel also carries longitudinal force."""
    cap = np.maximum(tire.mu_x(Fz) * Fz, 1e-9)
    r = np.clip(np.abs(Fx_w) / cap, 0.0, 1.0)
    return np.sqrt(1.0 - r * r)


def _axle_solve(tire, Fz2, der2, need: float, n_scan: int = 241) -> tuple[float, float, float]:
    """Slip angle at which two wheels of an axle give ``need`` lateral force. Returns (alpha, utilisation, peak)."""
    a = np.linspace(-0.45, 0.45, 2 * n_scan - 1)

    def force(x):
        return sum(tire.fy_pure(x, Fz2[i]) * der2[i] for i in range(2))
    F = force(a)
    i_lo, i_hi = int(np.argmin(F)), int(np.argmax(F))
    peak = float(F[i_hi]) if need >= 0 else float(-F[i_lo])
    u = abs(need) / max(peak, 1e-9)
    if u > 1.0:
        return float(a[i_hi] if need >= 0 else a[i_lo]), u, peak
    lo, hi = float(a[i_lo]), float(a[i_hi])  # the force rises monotonically between the two peaks
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if float(force(mid)) < need else (lo, mid)
    return 0.5 * (lo + hi), u, peak


def roll_stiffness(v: Vehicle) -> tuple[float, float]:
    """Front and rear roll stiffness (N m/rad) from wheel rates and anti-roll bars."""
    kf = v.wheel_rate_front * v.track_front ** 2 / 2 + v.arb_front * 180 / np.pi
    kr = v.wheel_rate_rear * v.track_rear ** 2 / 2 + v.arb_rear * 180 / np.pi
    return kf, kr


# --------------------------------------------------------------------------- cornering
@dataclass
class CornerState:
    speed: float
    ay_centripetal: float  # V^2/R (m/s^2), horizontal
    ay: float  # lateral acceleration the tyres provide, in the road plane
    gz: float  # acceleration pressing the car onto the road
    steer: float  # road-wheel angle (rad), + to the inside of the turn
    alpha_f: float
    alpha_r: float
    beta: float  # body slip angle (rad)
    roll: float  # rad, body leans to the outside
    Fz: np.ndarray  # [inner front, outer front, inner rear, outer rear] for this turn
    Fx: np.ndarray
    util_f: float
    util_r: float
    drive_ok: bool  # the powertrain can supply the longitudinal force asked for

    @property
    def ok(self) -> bool:
        return self.util_f <= 1.0 and self.util_r <= 1.0 and self.drive_ok and bool(np.all(self.Fz > 0))


def corner_state(v: Vehicle, radius: float, speed: float, ax: float = 0.0, grade: float = 0.0, bank_deg: float = 0.0,
                 rho: float = 1.204) -> CornerState:
    """Steady state at ``speed`` on a turn of ``radius`` with longitudinal acceleration ``ax`` (+ throttle, - braking),
    road ``grade`` (rise/run, + uphill) and ``bank_deg`` (+ = the road tilts towards the inside of the turn)."""
    th = np.arctan(grade)
    ph = np.radians(bank_deg)
    ac = speed * speed / radius
    ay = ac * np.cos(ph) - G * np.cos(th) * np.sin(ph)
    gz = G * np.cos(th) * np.cos(ph) + ac * np.sin(ph)
    Fx_total = v.mass * ax + v.mass * G * np.sin(th) + _resist(v, speed, rho)
    Fz = v.wheel_loads(ax + G * np.sin(th), ay, speed, rho, gz=gz)  # left turn: [FL in, FR out, RL in, RR out]
    Fz = np.maximum(Fz, 0.0)
    Fxw = _split_fx(v, Fx_total)
    drive_ok = True
    if Fx_total > 0:
        F_pt = float(v.powertrain.wheel_force_envelope([max(speed, 0.5)], v.wheel_radius())["max_force"][0])
        drive_ok = Fx_total <= F_pt
    L = v.wheelbase
    need_f = v.mass * ay * v.b / L
    need_r = v.mass * ay * v.a / L
    af, uf, _ = _axle_solve(v.tire_front, Fz[:2], _derate(Fxw[:2], Fz[:2], v.tire_front), need_f)
    ar, ur, _ = _axle_solve(v.tire_rear, Fz[2:], _derate(Fxw[2:], Fz[2:], v.tire_rear), need_r)
    steer = L / radius + af - ar
    beta = v.b / radius - ar
    kf, kr = roll_stiffness(v)
    h_rc = v.roll_center_front * v.b / L + v.roll_center_rear * v.a / L
    hp = v.cg_height - h_rc
    denom = kf + kr - v.mass * gz * hp
    roll = v.mass * ay * hp / denom if denom > 0 else np.inf
    return CornerState(speed, ac, ay, gz, steer, af, ar, beta, roll, Fz, Fxw, uf, ur, drive_ok)


def _resist(v: Vehicle, speed: float, rho: float) -> float:
    return v.resistive_force(speed, rho, 0.0)


def corner_limit(v: Vehicle, radius: float, ax: float = 0.0, grade: float = 0.0, bank_deg: float = 0.0, rho: float = 1.204,
                 vmax: float = 120.0) -> tuple[float, CornerState]:
    """Highest steady speed on the radius, and the state just below it."""
    if not corner_state(v, radius, 0.5, ax, grade, bank_deg, rho).ok:
        st = corner_state(v, radius, 0.5, ax, grade, bank_deg, rho)
        return 0.0, st
    lo, hi = 0.5, vmax
    if corner_state(v, radius, hi, ax, grade, bank_deg, rho).ok:
        return hi, corner_state(v, radius, hi, ax, grade, bank_deg, rho)
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if corner_state(v, radius, mid, ax, grade, bank_deg, rho).ok else (lo, mid)
    return lo, corner_state(v, radius, lo, ax, grade, bank_deg, rho)


def limit_reason(st: CornerState, v: Vehicle) -> str:
    if not st.drive_ok:
        return "power"
    if np.any(st.Fz <= 1.0):
        return "inside wheel lifts"
    return "front axle (understeer)" if st.util_f >= st.util_r else "rear axle (oversteer)"


def cornering_sweep(v: Vehicle, radius: float, ax: float = 0.0, grade: float = 0.0, bank_deg: float = 0.0, rho: float = 1.204,
                    n: int = 60, vmax: float = 120.0) -> dict:
    """Constant-radius test: speed raised in steps up to the limit (a steady-state handling diagram)."""
    v_lim, st_lim = corner_limit(v, radius, ax, grade, bank_deg, rho, vmax)
    if v_lim <= 0.5:  # cannot hold the radius even at walking pace
        return {"limit_speed": 0.0, "states": [], "limit_state": st_lim, "reason": limit_reason(st_lim, v)}
    speeds = np.linspace(min(1.0, 0.5 * v_lim), v_lim, n)
    states = [corner_state(v, radius, x, ax, grade, bank_deg, rho) for x in speeds]
    # understeer gradient and roll gradient in the linear range: tyre-provided ay from 0.05 g to 0.2 g
    ac0 = G * np.cos(np.arctan(grade)) * np.tan(np.radians(bank_deg))  # centripetal acceleration that needs no tyre force
    lin = [corner_state(v, radius, np.sqrt(max(ac0 + k * G / np.cos(np.radians(bank_deg)), 0.0) * radius), ax, grade, bank_deg, rho)
           for k in (0.05, 0.1, 0.15, 0.2)]
    lin = [s for s in lin if s.ok and s.speed <= v_lim]
    if len(lin) < 3:
        lin = states[: max(3, len(states) // 4)]
    ays = np.array([s.ay for s in lin])
    K = roll_grad = float("nan")
    if np.ptp(ays) > 1e-9:
        K = float(np.polyfit(ays, [s.alpha_f - s.alpha_r for s in lin], 1)[0])  # rad per m/s^2
        roll_grad = float(np.polyfit(ays, [s.roll for s in lin], 1)[0])
    return {"limit_speed": v_lim, "states": states, "limit_state": st_lim, "reason": limit_reason(st_lim, v),
            "understeer_gradient": K, "roll_gradient": roll_grad}


def bicycle_understeer_gradient(v: Vehicle) -> float:
    """Linear bicycle-model understeer gradient (rad per m/s^2) from static axle loads and cornering stiffness."""
    W = v.mass * G
    Fzf, Fzr = W * v.weight_front / 2, W * (1 - v.weight_front) / 2
    Cf = 2 * float(v.tire_front.cornering_stiffness(Fzf))
    Cr = 2 * float(v.tire_rear.cornering_stiffness(Fzr))
    return v.mass / v.wheelbase * (v.b / Cf - v.a / Cr)


# --------------------------------------------------------------------------- hills
def _axle_mu_force(v: Vehicle, Fz4: np.ndarray, front: bool) -> float:
    t = v.tire_front if front else v.tire_rear
    idx = (0, 1) if front else (2, 3)
    return float(sum(t.mu_x(Fz4[i]) * Fz4[i] for i in idx))


def _traction_cap(v: Vehicle, Fz4: np.ndarray) -> float:
    """Drive force the driven wheels can transmit (AWD shares torque ideally between the axles, as in the lap model)."""
    ax = v.powertrain.driven_axle
    if ax == "front":
        return _axle_mu_force(v, Fz4, True)
    if ax == "rear":
        return _axle_mu_force(v, Fz4, False)
    return _axle_mu_force(v, Fz4, True) + _axle_mu_force(v, Fz4, False)


def traction_on_grade(v: Vehicle, theta: float, speed: float = 2.0, rho: float = 1.204) -> float:
    """Largest drive force the tyres can transmit while holding speed on a slope of angle theta (rad, + uphill)."""
    Fx = v.mass * G * np.sin(theta) + _rolling(v, theta)
    Fz = np.maximum(v.wheel_loads(Fx / v.mass, 0.0, speed, rho, gz=G * np.cos(theta)), 0.0)
    return _traction_cap(v, Fz)


def _rolling(v: Vehicle, theta: float) -> float:
    W = v.mass * G * np.cos(theta)
    if v.drag_rolling_coeff is not None:
        return v.drag_rolling_coeff * W
    return W * 0.5 * (v.tire_front.qsy1 + v.tire_rear.qsy1)


def _bisect_angle(ok, hi: float = np.radians(60.0)) -> float:
    if not ok(1e-6):
        return 0.0
    lo = 0.0
    if ok(hi):
        return hi
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return lo


def gradeability(v: Vehicle, rho: float = 1.204) -> dict:
    """Steepest slope the car can climb at a steady crawl in each gear, and what limits it."""
    R = v.wheel_radius()
    out = []
    vs = np.linspace(0.5, v.powertrain.top_speed_by_gearing(R), 600)
    env = v.powertrain.wheel_force_envelope(vs, R)
    for gi in range(len(v.powertrain.gear_ratios)):
        f = env["per_gear"][gi]
        k = int(np.argmax(f))
        F_eng, spd = float(f[k]), float(vs[k])
        drag = v.aero.forces(spd, rho)["drag"]

        def climbs(th, F_eng=F_eng, spd=spd, drag=drag):
            return min(F_eng, traction_on_grade(v, th, spd, rho)) >= v.mass * G * np.sin(th) + _rolling(v, th) + drag
        th = _bisect_angle(climbs)
        trac = traction_on_grade(v, th, spd, rho)
        out.append({"gear": gi + 1, "speed": spd, "grade": float(np.tan(th)), "angle_deg": float(np.degrees(th)),
                    "limit": "traction" if trac < F_eng else "engine"})
    return {"per_gear": out, "max_grade": max(g["grade"] for g in out) if out else 0.0}


def traction_limit_grade(v: Vehicle) -> float:
    """Steepest slope the driven wheels can climb, whatever the engine (rise/run)."""
    return float(np.tan(_bisect_angle(lambda th: traction_on_grade(v, th) >= v.mass * G * np.sin(th) + _rolling(v, th))))


def parking_grade(v: Vehicle, facing_uphill: bool, braked: str = "rear", torque: float = 0.0) -> float:
    """Steepest slope (rise/run) the parking brake holds. ``braked``: rear, front or all wheels.

    ``torque`` is the brake's own holding torque summed over the braked wheels (N m); 0 means only tyre grip limits.
    """
    R = v.wheel_radius()

    def holds(th):
        # facing uphill the slope pulls the car backwards: load moves to the rear axle (as when accelerating)
        sgn = 1.0 if facing_uphill else -1.0
        Fz = np.maximum(v.wheel_loads(sgn * G * np.sin(th), 0.0, 0.0, gz=G * np.cos(th)), 0.0)
        cap = (_axle_mu_force(v, Fz, True) if braked in ("front", "all") else 0.0) + \
              (_axle_mu_force(v, Fz, False) if braked in ("rear", "all") else 0.0)
        if torque > 0:
            cap = min(cap, torque / R)
        return cap >= v.mass * G * np.sin(th)
    return float(np.tan(_bisect_angle(holds, np.radians(75.0))))


def braking_decel(v: Vehicle, speed: float, grade: float, rho: float = 1.204) -> float:
    """Steady deceleration (m/s^2, positive) at the tyre/brake limit with the fixed brake bias, on a slope."""
    th = np.arctan(grade)
    R = v.wheel_radius()
    bf = max(v.brake_bias_front, 1e-6)
    br = max(1 - v.brake_bias_front, 1e-6)
    res = v.resistive_force(speed, rho, 0.0)

    def ok(d):
        # tyre brake force needed for deceleration d: m d = F_b + F_resist + m g sin(theta)
        Fb = v.mass * d - res - v.mass * G * np.sin(th)
        if Fb <= 0:
            return True
        Fz = np.maximum(v.wheel_loads(-d + G * np.sin(th), 0.0, speed, rho, gz=G * np.cos(th)), 0.0)
        cap = min(_axle_mu_force(v, Fz, True) / bf, _axle_mu_force(v, Fz, False) / br, v.max_brake_torque / R)
        return cap >= Fb
    lo, hi = 0.0, 4.0 * G
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return lo


def stopping_distance(v: Vehicle, speed: float, grade: float = 0.0, rho: float = 1.204, reaction_s: float = 0.0,
                      steps: int = 120) -> dict:
    """Distance and time to stop from ``speed`` on a slope (grade + uphill, - downhill)."""
    s, t = speed * reaction_s, reaction_s
    spd = speed
    dv = speed / steps
    while spd > 1e-9:
        step = min(dv, spd)
        d = braking_decel(v, spd - 0.5 * step, grade, rho)
        if d <= 1e-6:
            return {"distance": float("inf"), "time": float("inf")}
        s += (spd * spd - (spd - step) ** 2) / (2 * d)
        t += step / d
        spd -= step
    return {"distance": float(s), "time": float(t)}


def descent(v: Vehicle, grade: float, speed: float, length: float, disc_front=None, disc_rear=None, engine_gear: int = 0,
            T0: float = 40.0, T_amb: float = 25.0, rho: float = 1.204) -> dict:
    """Holding ``speed`` down a long slope (grade < 0) with the service brakes, optionally helped by engine braking.

    Returns the brake power and the disc temperature at the bottom (lumped disc model).
    """
    from .thermal_roms import BrakeDisc
    th = np.arctan(abs(grade))
    R = v.wheel_radius()
    pull = v.mass * G * np.sin(th) - v.resistive_force(speed, rho, 0.0)  # force to be absorbed
    eng = 0.0
    if engine_gear:
        g = v.powertrain.ratios()[engine_gear - 1]
        rpm = speed / R * g * 60 / (2 * np.pi)
        if rpm <= v.powertrain.unit.redline_rpm:
            eng = float(v.powertrain.unit.drag_torque(rpm)) * g / R
    Fb = max(pull - eng, 0.0)
    P = Fb * speed
    t_end = length / speed
    tt = np.linspace(0, t_end, 400)
    out = {"brake_force": Fb, "brake_power": P, "engine_brake_force": min(eng, max(pull, 0.0)), "time": t_end, "discs": {}}
    for axle, disc, share in (("front", disc_front, v.brake_bias_front), ("rear", disc_rear, 1 - v.brake_bias_front)):
        d = disc or BrakeDisc(wheel_radius=R)
        T = d.simulate(tt, np.full(len(tt), P * share / 2), np.full(len(tt), speed), T0=T0, T_amb=T_amb)
        out["discs"][axle] = {"t": tt, "T": T, "peak": float(T.max()), "limit": d.max_temp}
    return out


def side_slope(v: Vehicle) -> dict:
    """Static tilt thresholds on a side slope: rollover (static stability factor) and sliding."""
    t = 0.5 * (v.track_front + v.track_rear)
    ssf = t / (2 * v.cg_height)
    W = v.mass * G
    mu_y = 0.5 * (float(v.tire_front.mu_y(W / 4)) + float(v.tire_rear.mu_y(W / 4)))
    roll = float(np.degrees(np.arctan(ssf)))
    slide = float(np.degrees(np.arctan(mu_y)))
    return {"ssf": ssf, "rollover_deg": roll, "slide_deg": slide, "first": "slides" if slide < roll else "rolls over"}


def accel_time(v: Vehicle, grade: float, target: float, rho: float = 1.204, dt: float = 0.02, max_t: float = 120.0) -> float | None:
    """Time from rest to ``target`` m/s on a slope (traction, power and gearing limited; no shift pauses).

    None when the car cannot reach the speed on this slope.
    """
    th = np.arctan(grade)
    R = v.wheel_radius()
    spd, t = 0.0, 0.0
    while spd < target and t < max_t:
        F_pt = float(v.powertrain.wheel_force_envelope([max(spd, 0.5)], R)["max_force"][0])
        need = v.mass * G * np.sin(th) + v.resistive_force(spd, rho, 0.0)
        F = F_pt
        for _ in range(3):  # traction with the load transfer of the acceleration it gives
            a = (F - need) / v.mass
            Fz = np.maximum(v.wheel_loads(a + G * np.sin(th), 0.0, spd, rho, gz=G * np.cos(th)), 0.0)
            F = min(F_pt, _traction_cap(v, Fz))
        a = (F - need) / v.mass
        if a <= 1e-4:
            return None
        spd += a * dt
        t += dt
    return t if spd >= target else None


# --------------------------------------------------------------------------- ride
# ISO 8608 road classes: displacement PSD Gd(n0) at n0 = 0.1 cycles/m (geometric mean of each class), m^3
ISO8608 = {"A": 16e-6, "B": 64e-6, "C": 256e-6, "D": 1024e-6, "E": 4096e-6, "F": 16384e-6, "G": 65536e-6, "H": 262144e-6}
ISO8608_DESC = {"A": "very good (new motorway)", "B": "good (motorway, main road)", "C": "average (worn road)",
                "D": "poor (damaged road)", "E": "very poor (unpaved track)", "F": "rough track", "G": "very rough track",
                "H": "extremely rough"}
N0, N_MIN, N_MAX = 0.1, 0.011, 2.83


def road_psd(road_class: str, n) -> np.ndarray:
    """ISO 8608 displacement PSD (m^3) at spatial frequency n (cycles/m), waviness w = 2, zero outside 0.011-2.83."""
    n = np.asarray(n, float)
    g = ISO8608[road_class] * (n / N0) ** -2.0
    return np.where((n >= N_MIN) & (n <= N_MAX), g, 0.0)


def wk_weighting(f) -> np.ndarray:
    """|Wk(f)|: ISO 2631-1 frequency weighting for vertical whole-body vibration (seated, z axis)."""
    s = 2j * np.pi * np.asarray(f, float)
    w = lambda hz: 2 * np.pi * hz  # noqa: E731
    w1, w2, w3, w4, w5, w6 = w(0.4), w(100.0), w(12.5), w(12.5), w(2.37), w(3.35)
    q4, q5, q6 = 0.63, 0.91, 0.91
    hh = 1 / (1 + np.sqrt(2) * w1 / s + (w1 / s) ** 2)
    hl = 1 / (1 + np.sqrt(2) * s / w2 + (s / w2) ** 2)
    ht = (1 + s / w3) / (1 + s / (q4 * w4) + (s / w4) ** 2)
    hs = (1 + s / (q5 * w5) + (s / w5) ** 2) / (1 + s / (q6 * w6) + (s / w6) ** 2) * (w5 / w6) ** 2
    return np.abs(hh * hl * ht * hs)


COMFORT = [(0.315, "not uncomfortable"), (0.63, "a little uncomfortable"), (1.0, "fairly uncomfortable"),
           (1.6, "uncomfortable"), (2.5, "very uncomfortable"), (np.inf, "extremely uncomfortable")]


def comfort_label(a_w: float) -> str:
    """ISO 2631-1 Annex C guidance for public transport. The standard's bands overlap; the first band whose upper end
    is above the value is used."""
    for lim, lab in COMFORT:
        if a_w < lim:
            return lab
    return COMFORT[-1][1]


@dataclass
class QuarterCar:
    ms: float  # sprung mass on the corner (kg)
    mu: float  # unsprung mass (kg)
    ks: float  # wheel rate (N/m)
    cs: float  # damping at the wheel (N s/m)
    kt: float  # tyre vertical stiffness (N/m)
    ct: float  # tyre damping (N s/m)
    travel: float = 0.08  # bump travel to the stop (m)

    @classmethod
    def from_vehicle(cls, v: Vehicle, axle: str = "front") -> "QuarterCar":
        f = axle == "front"
        corner = v.mass * (v.weight_front if f else 1 - v.weight_front) / 2
        mu = v.unsprung_mass_front if f else v.unsprung_mass_rear
        ms = max(corner - mu, 1.0)
        ks = v.wheel_rate_front if f else v.wheel_rate_rear
        tire = v.tire_front if f else v.tire_rear
        return cls(ms, mu, ks, 2 * v.damping_ratio * np.sqrt(ks * ms), tire.kz, tire.cz,
                   v.bump_travel_front if f else v.bump_travel_rear)

    @property
    def static_tyre_load(self) -> float:
        return (self.ms + self.mu) * G

    def state_space(self):
        """x = [z_s, v_s, z_u, v_u]; inputs u = [z_r, dz_r/dt]."""
        ms, mu, ks, cs, kt, ct = self.ms, self.mu, self.ks, self.cs, self.kt, self.ct
        A = np.array([[0, 1, 0, 0],
                      [-ks / ms, -cs / ms, ks / ms, cs / ms],
                      [0, 0, 0, 1],
                      [ks / mu, cs / mu, -(ks + kt) / mu, -(cs + ct) / mu]], float)
        B = np.array([[0, 0], [0, 0], [0, 0], [kt / mu, ct / mu]], float)
        return A, B

    def natural_frequencies(self) -> dict:
        """Undamped body and wheel-hop frequencies (Hz), exact for the 2-DOF system, and the damped ones."""
        ms, mu, ks, kt = self.ms, self.mu, self.ks, self.kt
        a, b, c = ms * mu, -(ms * (ks + kt) + mu * ks), ks * kt
        disc = np.sqrt(b * b - 4 * a * c)
        w2 = sorted([(-b - disc) / (2 * a), (-b + disc) / (2 * a)])
        A, _ = self.state_space()
        ev = np.linalg.eigvals(A)
        damped = sorted({round(abs(e.imag) / (2 * np.pi), 9) for e in ev if abs(e.imag) > 1e-9})
        return {"body_hz": float(np.sqrt(w2[0]) / (2 * np.pi)), "wheel_hop_hz": float(np.sqrt(w2[1]) / (2 * np.pi)),
                "damped_hz": [float(x) for x in damped]}

    def response(self, f) -> dict:
        """Transfer functions from road displacement: body acceleration, suspension travel, dynamic tyre load."""
        w = 2 * np.pi * np.asarray(f, float)
        ms, mu, ks, cs, kt, ct = self.ms, self.mu, self.ks, self.cs, self.kt, self.ct
        jw = 1j * w
        a11 = -w * w * ms + jw * cs + ks
        a12 = -(jw * cs + ks)
        a22 = -w * w * mu + jw * (cs + ct) + ks + kt
        rhs = kt + jw * ct
        det = a11 * a22 - a12 * a12
        Zs = -a12 * rhs / det
        Zu = a11 * rhs / det
        return {"accel": -w * w * Zs, "travel": Zu - Zs, "tyre": (kt + jw * ct) * (1 - Zu)}

    def spectral_rms(self, road_class: str, speed: float, n_freq: int = 4000) -> dict:
        """RMS responses on an ISO 8608 road at constant speed (frequency domain)."""
        f = np.geomspace(N_MIN * speed, N_MAX * speed, n_freq)
        Gz = road_psd(road_class, f / speed) / speed  # temporal displacement PSD, m^2/Hz
        H = self.response(f)
        wk = wk_weighting(f)

        def rms(x):
            return float(np.sqrt(np.sum(0.5 * (x[1:] + x[:-1]) * np.diff(f))))
        acc = np.abs(H["accel"]) ** 2 * Gz
        return {"f": f, "accel_rms": rms(acc), "accel_wk_rms": rms(acc * wk ** 2),
                "travel_rms": rms(np.abs(H["travel"]) ** 2 * Gz), "tyre_rms": rms(np.abs(H["tyre"]) ** 2 * Gz),
                "accel_psd": acc, "accel_wk_psd": acc * wk ** 2}

    def simulate_linear(self, t: np.ndarray, zr: np.ndarray) -> dict:
        """Linear time response (tyre always in contact, no bump stop), from static equilibrium on the road's start height."""
        from scipy.signal import lsim
        A, B = self.state_space()
        dzr = np.gradient(zr, t)
        C = np.array([[1, 0, 0, 0], [0, 0, 1, 0]], float)
        _, _, x = lsim((A, B, C, np.zeros((2, 2))), np.stack([zr, dzr], 1), t, X0=[zr[0], 0.0, zr[0], 0.0])
        zs, zu = x[:, 0], x[:, 2]
        tyre_dyn = self.kt * (zr - zu) + self.ct * (dzr - x[:, 3])
        return {"t": t, "zs": zs, "zu": zu, "accel": A[1] @ x.T, "travel": zu - zs, "tyre_dyn": tyre_dyn,
                "contact": self.static_tyre_load + tyre_dyn}

    def simulate(self, t: np.ndarray, zr: np.ndarray, bump_stop_rate: float | None = None) -> dict:
        """Time response with the tyre free to leave the road and a bump stop at ``travel`` (RK4 on the sample times).

        The bump stop is a linear spring of ``bump_stop_rate`` (default 5 x the wheel rate) once the wheel has moved
        ``travel`` up from static. Matches ``simulate_linear`` while the tyre stays loaded and the stop is not reached.
        """
        t = np.asarray(t, float)
        zr = np.asarray(zr, float)
        dzr = np.gradient(zr, t)
        k_stop = 5.0 * self.ks if bump_stop_rate is None else float(bump_stop_rate)
        out = _quarter_car_rk4(t, zr, dzr, self.ms, self.mu, self.ks, self.cs, self.kt, self.ct, self.travel, k_stop,
                               self.static_tyre_load)
        zs, zu = out[:, 0], out[:, 2]
        contact = out[:, 5]
        dt = np.diff(t, append=t[-1])
        return {"t": t, "zs": zs, "zu": zu, "accel": out[:, 4], "travel": zu - zs, "contact": contact,
                "tyre_dyn": contact - self.static_tyre_load, "airborne_s": float(dt[contact <= 0.0].sum()),
                "on_stop_s": float(dt[(zu - zs) > self.travel].sum())}


@njit
def _qc_forces(zs, vs, zu, vu, zr, dzr, ms, mu, ks, cs, kt, ct, travel, k_stop, W):
    tr = zu - zs
    fs = ks * tr + cs * (vu - vs)
    if tr > travel:
        fs += k_stop * (tr - travel)
    ft = kt * (zr - zu) + ct * (dzr - vu)
    if ft < -W:  # the tyre cannot pull the wheel down: it leaves the road
        ft = -W
    return fs / ms, (ft - fs) / mu, ft


@njit
def _quarter_car_rk4(t, zr, dzr, ms, mu, ks, cs, kt, ct, travel, k_stop, W):
    n = t.shape[0]
    out = np.zeros((n, 6))
    zs, vs, zu, vu = zr[0], 0.0, zr[0], 0.0
    for i in range(n):
        a_s, a_u, ft = _qc_forces(zs, vs, zu, vu, zr[i], dzr[i], ms, mu, ks, cs, kt, ct, travel, k_stop, W)
        out[i, 0], out[i, 1], out[i, 2], out[i, 3], out[i, 4], out[i, 5] = zs, vs, zu, vu, a_s, W + ft
        if i == n - 1:
            break
        h = t[i + 1] - t[i]
        zm, dm = 0.5 * (zr[i] + zr[i + 1]), 0.5 * (dzr[i] + dzr[i + 1])
        k1 = (vs, a_s, vu, a_u)
        a2s, a2u, _ = _qc_forces(zs + 0.5 * h * k1[0], vs + 0.5 * h * k1[1], zu + 0.5 * h * k1[2], vu + 0.5 * h * k1[3],
                                 zm, dm, ms, mu, ks, cs, kt, ct, travel, k_stop, W)
        k2 = (vs + 0.5 * h * k1[1], a2s, vu + 0.5 * h * k1[3], a2u)
        a3s, a3u, _ = _qc_forces(zs + 0.5 * h * k2[0], vs + 0.5 * h * k2[1], zu + 0.5 * h * k2[2], vu + 0.5 * h * k2[3],
                                 zm, dm, ms, mu, ks, cs, kt, ct, travel, k_stop, W)
        k3 = (vs + 0.5 * h * k2[1], a3s, vu + 0.5 * h * k2[3], a3u)
        a4s, a4u, _ = _qc_forces(zs + h * k3[0], vs + h * k3[1], zu + h * k3[2], vu + h * k3[3],
                                 zr[i + 1], dzr[i + 1], ms, mu, ks, cs, kt, ct, travel, k_stop, W)
        k4 = (vs + h * k3[1], a4s, vu + h * k3[3], a4u)
        zs += h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        vs += h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        zu += h / 6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
        vu += h / 6 * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3])
    return out


def random_road(road_class: str, length: float, dx: float = 0.05, seed: int = 1, n_waves: int = 2000) -> tuple[np.ndarray, np.ndarray]:
    """A road profile with the ISO 8608 PSD (sum of cosines with random phase), sampled every ``dx``."""
    rng = np.random.default_rng(seed)
    n = np.linspace(N_MIN, N_MAX, n_waves)
    dn = n[1] - n[0]
    amp = np.sqrt(2 * road_psd(road_class, n) * dn)
    ph = rng.uniform(0, 2 * np.pi, n_waves)
    x = np.arange(0.0, length, dx)
    z = np.zeros_like(x)
    for k in range(0, n_waves, 200):  # in chunks to bound memory
        z += (amp[k:k + 200, None] * np.cos(2 * np.pi * n[k:k + 200, None] * x[None, :] + ph[k:k + 200, None])).sum(0)
    return x, z


def bump_profile(height: float, length: float, speed: float, lead: float = 2.0, tail: float = 1.5, dt: float = 5e-4):
    """Road under the tyre for one obstacle: a cosine bump (``height`` > 0) or dip/pothole (``height`` < 0)."""
    t = np.arange(0.0, (lead + length) / speed + tail, dt)
    x = speed * t - lead
    z = np.where((x >= 0) & (x <= length), 0.5 * height * (1 - np.cos(2 * np.pi * x / length)), 0.0)
    return t, z
