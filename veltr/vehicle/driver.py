"""Automated drivers for the transient vehicle model: racing line, speed planning, control and learning the car.

A driver steers with a preview (pure-pursuit) controller, follows a speed plan with throttle and brake, shifts gears
and catches slides. It perceives the car with a reaction delay, moves the controls through a neuromuscular lag and
with some noise, and plans its speeds from what it *believes* the car can do. That belief starts from a generic
expectation of grip and is corrected corner by corner from what the driver feels: how much of the tyres' grip it
used in the corner, under braking and on the exit, slides and running wide. So the automated driver takes time to
get used to a car the way a person does, and how long that takes is measured and reported.

Skill levels set the delay, lag, noise, preview, line choice, how close to the limit the driver aims, how quickly
it learns, how well it modulates the pedals and how it reacts to a slide. These are representative of the
driver-model literature (reaction delays of 0.1 to 0.3 s, neuromuscular time constants near 0.1 s), not
measurements of particular people: an approximation, reported as such with every result. The car it drives is
the full transient model in :mod:`veltr.vehicle.dynamics`, the same one a person drives in real time.
"""
from __future__ import annotations

import copy
import math
import time
from collections import deque
from dataclasses import asdict, dataclass, field

import numpy as np

from . import dynamics as D
from .model import G, Vehicle


# ------------------------------------------------------------------ skill levels
@dataclass
class Skill:
    key: str
    name: str
    reaction: float  # s, delay between seeing and acting
    lag: float  # s, neuromuscular time constant of the hands and feet
    steer_noise: float  # deg of road-wheel angle, random wandering
    pedal_noise: float  # fraction of travel
    preview: float  # s of look-ahead for steering
    line: float  # 0 = stays near the middle of the road, 1 = uses the full minimum-curvature line
    target: float  # share of the tyres' grip the driver aims to use once used to the car
    prior: float  # lateral grip (g) the driver expects from an unknown car (0: knows the car's limits)
    learn: float  # 0-1: share of the gap to the target closed after each corner
    consistency: float  # lap-to-lap spread of corner speeds (fraction)
    pedal_skill: float  # 0-1: how quickly and finely wheelspin and lock-ups are caught
    recovery: float  # 0-1: how well a slide is caught
    mistakes: float  # chance per corner of a driving error
    rev_match: bool
    trail_brake: float  # 0-1: how much braking is carried into the corner
    shift_point: float  # share of the best upshift speed at which the driver changes up
    perception: float  # spread of the driver's sense of how much grip was used (fraction)

    def to_dict(self) -> dict:
        return asdict(self)


SKILLS: dict[str, Skill] = {
    "beginner": Skill("beginner", "Beginner", 0.30, 0.16, 0.25, 0.04, 0.75, 0.25, 0.76, 0.70, 0.22, 0.035, 0.30, 0.25,
                      0.06, False, 0.0, 0.82, 0.12),
    "intermediate": Skill("intermediate", "Intermediate", 0.24, 0.13, 0.15, 0.03, 0.78, 0.55, 0.85, 0.80, 0.32, 0.022,
                          0.55, 0.5, 0.035, False, 0.3, 0.9, 0.08),
    "advanced": Skill("advanced", "Advanced", 0.19, 0.11, 0.09, 0.02, 0.8, 0.8, 0.92, 0.85, 0.42, 0.013, 0.75, 0.7, 0.02,
                      True, 0.6, 0.97, 0.05),
    "professional": Skill("professional", "Professional", 0.15, 0.09, 0.05, 0.01, 0.85, 0.95, 0.965, 0.9, 0.55, 0.006, 0.9,
                          0.88, 0.008, True, 0.85, 1.0, 0.03),
    "optimal": Skill("optimal", "Optimal (ideal driver)", 0.02, 0.03, 0.0, 0.0, 0.9, 1.0, 0.99, 0.0, 0.75, 0.0, 1.0, 1.0,
                     0.0, True, 1.0, 1.0, 0.0),
}
SKILL_ORDER = ["beginner", "intermediate", "advanced", "professional", "optimal"]

ASSUMPTIONS = [
    "Driver behaviour (reaction delay, neuromuscular lag, noise, line choice, how close to the limit and how fast it "
    "learns) uses representative values per skill level, not measurements of real drivers.",
    "Drivers start from a generic expectation of grip, scaled by what they can see (road tyres or slicks, a wet or "
    "icy road), and learn the car corner by corner from how much of the tyres' grip they used, slides and running "
    "wide; downforce and balance are found by driving. The 'optimal' driver knows the car's limits from the start, "
    "has almost no delay or noise and aims for the tyres' peak.",
    "The racing line is the minimum-curvature line inside the track edges (close to, but not exactly, the fastest "
    "line).",
    "After a spin or a long excursion the car is stopped and put back on the line at the same place (counted as an "
    "incident; the lap is not valid).",
]


# ------------------------------------------------------------------ racing line
@dataclass
class Line:
    """A path along the road: lateral offset per road station, with its own curvature."""
    n: np.ndarray  # offset (m, left +) at each road station
    x: np.ndarray
    y: np.ndarray
    kappa: np.ndarray  # path curvature at each station
    ds: np.ndarray  # path length from each station to the next
    s: np.ndarray  # cumulative path length


def _path(road: D.Road, n: np.ndarray) -> Line:
    T = road.table
    x = T[:, D.T_X] - n * T[:, D.T_SH]
    y = T[:, D.T_Y] + n * T[:, D.T_CH]
    if road.closed:
        dx = np.roll(x, -1) - x
        dy = np.roll(y, -1) - y
    else:
        dx = np.append(np.diff(x), 0.0)
        dy = np.append(np.diff(y), 0.0)
    ds = np.hypot(dx, dy)
    s = np.concatenate([[0.0], np.cumsum(ds[:-1])])
    # curvature from three points about 2 m apart (Menger)
    kk = max(int(round(2.0 / max(float(np.median(ds[ds > 0])) if np.any(ds > 0) else 1.0, 1e-3))), 1)
    if road.closed:
        xm, xp = np.roll(x, kk), np.roll(x, -kk)
        ym, yp = np.roll(y, kk), np.roll(y, -kk)
    else:
        pad = lambda a: np.concatenate([np.full(kk, a[0]), a, np.full(kk, a[-1])])
        xm, xp = pad(x)[:-2 * kk], pad(x)[2 * kk:]
        ym, yp = pad(y)[:-2 * kk], pad(y)[2 * kk:]
    a = np.hypot(x - xm, y - ym)
    b = np.hypot(xp - x, yp - y)
    c = np.hypot(xp - xm, yp - ym)
    cross = (x - xm) * (yp - y) - (y - ym) * (xp - x)
    kap = 2 * cross / np.maximum(a * b * c, 1e-9)
    if not road.closed:
        kap[0], kap[-1] = kap[1], kap[-2]
    k = np.ones(5) / 5
    kap = np.convolve(np.concatenate([kap[-2:], kap, kap[:2]]) if road.closed else
                      np.concatenate([np.full(2, kap[0]), kap, np.full(2, kap[-1])]), k, "valid")
    return Line(n, x, y, kap, ds, s)


def _box_qp(H, g, lo, hi, fixed_zero=None, max_iter: int = 300) -> np.ndarray:
    """min 1/2 x'Hx + g'x with lo <= x <= hi (scalars or one bound per variable, lo <= 0 <= hi): primal active set
    with a sparse direct solve per iteration."""
    from scipy.sparse.linalg import spsolve
    m = H.shape[0]
    state = np.zeros(m, int)  # 0 free, -1 at lo, +1 at hi, 2 fixed at zero
    if fixed_zero:
        state[list(fixed_zero)] = 2
    Hc = H.tocsc()
    x = np.zeros(m)
    for _ in range(max_iter):
        x = np.where(state == 1, hi, np.where(state == -1, lo, 0.0))
        F = state == 0
        if F.any():
            fi = np.flatnonzero(F)
            bi = np.flatnonzero(~F)
            rhs = -(g[fi] + (Hc[fi][:, bi] @ x[bi] if bi.size else 0.0))
            x[fi] = spsolve(Hc[fi][:, fi].tocsc(), rhs)
        grad = Hc @ x + g
        tol = 1e-12 * max(float(np.abs(g).max()), 1.0)
        up = F & (x > hi + 1e-9)
        dn = F & (x < lo - 1e-9)
        rel = ((state == 1) & (grad > tol)) | ((state == -1) & (grad < -tol))
        if not (up.any() or dn.any() or rel.any()):
            break
        state[up] = 1
        state[dn] = -1
        if not (up.any() or dn.any()):
            state[rel] = 0  # release only once the bounds hold, to avoid cycling
    return np.clip(x, lo, hi)


def racing_line(road: D.Road, car_width: float = 1.9, margin: float = 0.4) -> Line:
    """Minimum-curvature line inside the track edges: the sum of squared second differences of the path points,
    which are linear in the lateral offsets, minimised with the offsets bounded by the track edges."""
    from scipy.sparse import coo_matrix, identity
    T = road.table
    N = len(T)
    step = max(int(round(3.0 / (road.length / N))), 1)  # optimise every ~3 m, interpolate between
    idx = np.arange(0, N, step)
    m = len(idx)
    hl, hr = road.edges
    lim_l = np.maximum(hl - 0.5 * car_width - margin, 0.0)
    lim_r = np.maximum(hr - 0.5 * car_width - margin, 0.0)
    if float(np.max(np.minimum(lim_l, lim_r))) < 0.05 or m < 8:
        return _path(road, np.zeros(N))
    nx, ny = -T[idx, D.T_SH], T[idx, D.T_CH]
    cx, cy = T[idx, D.T_X], T[idx, D.T_Y]
    rows = np.arange(m) if road.closed else np.arange(1, m - 1)
    im, ip = (rows - 1) % m, (rows + 1) % m
    r2 = np.concatenate([2 * rows, 2 * rows, 2 * rows, 2 * rows + 1, 2 * rows + 1, 2 * rows + 1])
    c2 = np.concatenate([im, rows, ip, im, rows, ip])
    v2 = np.concatenate([nx[im], -2 * nx[rows], nx[ip], ny[im], -2 * ny[rows], ny[ip]])
    A = coo_matrix((v2, (r2, c2)), shape=(2 * m, m)).tocsr()
    bvec = np.zeros(2 * m)
    bvec[2 * rows] = cx[im] - 2 * cx[rows] + cx[ip]
    bvec[2 * rows + 1] = cy[im] - 2 * cy[rows] + cy[ip]
    H = (A.T @ A).tocsc()
    H = H + 1e-9 * float(H.diagonal().max()) * identity(m, format="csc")
    g = A.T @ bvec
    n = _box_qp(H, g, -lim_r[idx], lim_l[idx], fixed_zero=None if road.closed else [0])
    s_opt = T[idx, D.T_S]
    s_all = T[:, D.T_S]
    # a cubic spline between the optimised stations: a piecewise-linear offset would put kinks (curvature spikes)
    # at every station
    from scipy.interpolate import CubicSpline
    if road.closed:
        full = CubicSpline(np.append(s_opt, road.length), np.append(n, n[0]), bc_type="periodic")(s_all)
    else:
        full = CubicSpline(s_opt, n, bc_type="natural")(s_all)
    return _path(road, np.clip(full, -lim_r, lim_l))


def blended_line(road: D.Road, best: Line, quality: float) -> Line:
    return _path(road, best.n * float(np.clip(quality, 0.0, 1.0)))


# ------------------------------------------------------------------ what the car can do (from the vehicle model)
@dataclass
class Envelope:
    v: np.ndarray
    ay: np.ndarray  # steady-state lateral limit (m/s^2)
    ax_brake: np.ndarray  # braking limit (m/s^2, positive)
    ax_drive: np.ndarray  # traction limit with all the driven tyres' grip
    F_drive: np.ndarray  # powertrain-limited wheel force (best gear)
    F_resist: np.ndarray  # drag and rolling resistance
    u: np.ndarray  # lateral demand as a share of the lateral limit, for the traction table
    traction: np.ndarray  # [v, u]: share of the driven tyres' grip the differential(s) can use

    def at(self, v: float, key: str) -> float:
        return float(np.interp(v, self.v, getattr(self, key)))

    def traction_share(self, v: float, u: float) -> float:
        i = float(np.interp(v, self.v, np.arange(len(self.v))))
        j = float(np.interp(u, self.u, np.arange(len(self.u))))
        i0, j0 = min(int(i), len(self.v) - 2), min(int(j), len(self.u) - 2)
        fi, fj = i - i0, j - j0
        T = self.traction
        return float((1 - fi) * ((1 - fj) * T[i0, j0] + fj * T[i0, j0 + 1]) + fi * ((1 - fj) * T[i0 + 1, j0] + fj * T[i0 + 1, j0 + 1]))


def _bias_ratio(diff) -> float:
    """Torque bias ratio of a differential: how many times the slower wheel's torque the faster one can get."""
    if diff.kind == "locked":
        return 1e6
    if diff.kind == "lsd":
        lk = min(max(diff.locking_power, 0.0), 0.95)
        return (1 + lk) / (1 - lk)
    return 1.0


def envelope(vehicle: Vehicle, weather: D.Weather, vmax: float | None = None) -> Envelope:
    """The car's quasi-steady performance envelope on this weather's road (the lap simulation's GGV), with the share
    of the driven tyres' grip the differential can use in a corner (an open differential is limited by the inside
    wheel)."""
    from .lapsim import _ggv
    v2 = copy.deepcopy(vehicle)
    mu = weather.spec()["mu"]
    v2.tire_front.lambda_mu *= mu
    v2.tire_rear.lambda_mu *= mu
    vt = vmax or vehicle.powertrain.top_speed_by_gearing(vehicle.wheel_radius()) * 1.02
    rho = weather.density()
    T = _ggv(v2, max(vt, 20.0), rho, n=36)
    pt = vehicle.powertrain
    tbr = _bias_ratio(pt.differential)
    shares = {"front": [(0, 1.0)], "rear": [(1, 1.0)]}.get(pt.driven_axle, [(0, pt.awd_front_fraction),
                                                                            (1, 1 - pt.awd_front_fraction)])
    u = np.linspace(0.0, 1.0, 11)
    tr = np.ones((len(T["v"]), len(u)))
    for i, vv in enumerate(T["v"]):
        for j, uu in enumerate(u):
            Fz = np.maximum(vehicle.wheel_loads(0.0, uu * T["ay"][i], float(vv), rho), 1.0)
            ideal = sum(Fz[2 * ax] + Fz[2 * ax + 1] for ax, _ in shares)
            # each driven axle carries its fixed share of the drive; it can pass at most (1 + bias ratio) times
            # its lighter wheel's grip, and never more than both wheels' grip
            limit = min(min(min(Fz[2 * ax], Fz[2 * ax + 1]) * (1 + tbr), Fz[2 * ax] + Fz[2 * ax + 1]) / max(sh, 1e-6)
                        for ax, sh in shares)
            tr[i, j] = min(limit / max(ideal, 1e-6), 1.0)
    return Envelope(T["v"], T["ay"], T["ax_brake"], T["ax_traction"], T["F_drive"], T["F_resist"], u, tr)


# ------------------------------------------------------------------ corners
def find_corners(road: D.Road, line: Line, min_kappa: float = 1 / 250.0, merge_m: float = 40.0) -> list[dict]:
    """Corners as station ranges where the path curvature exceeds ``min_kappa`` (merged when close)."""
    k = np.abs(line.kappa)
    on = k > min_kappa
    N = len(k)
    segs = []
    i = 0
    while i < N:
        if on[i]:
            j = i
            while j + 1 < N and on[j + 1]:
                j += 1
            segs.append([i, j])
            i = j + 1
        else:
            i += 1
    if road.closed and len(segs) > 1 and segs[0][0] == 0 and segs[-1][1] == N - 1:
        segs[0][0] = segs[-1][0] - N
        segs.pop()
    step = road.length / N
    merged = []
    for a, b in segs:
        same = merged and np.sign(line.kappa[(merged[-1][1]) % N]) == np.sign(line.kappa[a % N])
        if merged and same and (a - merged[-1][1]) * step < merge_m:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    out = []
    for ci, (a, b) in enumerate(merged):
        rng = np.arange(a, b + 1) % N
        apex = int(rng[np.argmax(k[rng])])
        out.append({"id": ci + 1, "start": int(a % N), "end": int(b % N), "apex": apex,
                    "s_start": float(road.table[a % N, D.T_S]), "s_end": float(road.table[b % N, D.T_S]),
                    "s_apex": float(road.table[apex, D.T_S]), "radius": float(1 / max(k[apex], 1e-6)),
                    "direction": "left" if line.kappa[apex] > 0 else "right"})
    sections = (road.meta or {}).get("sections") or []
    for c in out:
        # the named section the apex is in (a track's own corner names, where its data has them)
        here = [sc for sc in sections if sc["s_start"] <= c["s_apex"] <= sc["s_end"]]
        before = [sc for sc in sections if sc["s_start"] <= c["s_apex"]]
        if here or before:
            c["name"] = (here or before)[-1]["name"]
    return out


def zones(road: D.Road, corners: list[dict], approach_m: float = 250.0, exit_m: float = 150.0) -> tuple[np.ndarray, np.ndarray]:
    """For every road station: which corner it belongs to and the phase (0 none, 1 approach, 2 corner, 3 exit).
    The gap between two corners is split between the first one's exit and the next one's approach."""
    N = len(road.table)
    step = road.length / N
    zone = np.full(N, -1, int)
    phase = np.zeros(N, int)
    nc = len(corners)
    for ci, c in enumerate(corners):
        a, b = c["start"], c["end"]
        idx = np.arange(a, b + 1 if b >= a else b + 1 + N) % N
        zone[idx] = ci
        phase[idx] = 2
    for ci, c in enumerate(corners):
        nxt = corners[(ci + 1) % nc] if (road.closed or ci + 1 < nc) else None
        end = c["end"]
        if nxt is not None:
            gap = (nxt["start"] - end) % N if road.closed else nxt["start"] - end
        else:
            gap = N - 1 - end
        n_exit = int(min(exit_m / step, 0.45 * gap)) if nxt is not None else int(min(exit_m / step, gap))
        for j in range(1, n_exit + 1):
            k = end + j
            if road.closed:
                k %= N
            elif k >= N:
                break
            if phase[k] == 0:
                zone[k], phase[k] = ci, 3
    for ci, c in enumerate(corners):
        for j in range(1, int(approach_m / step) + 1):
            k = c["start"] - j
            if road.closed:
                k %= N
            elif k < 0:
                break
            if phase[k] != 0:
                break
            zone[k], phase[k] = ci, 1
    return zone, phase


# ------------------------------------------------------------------ speed plan
def speed_plan(line: Line, env: Envelope, lat_conf: np.ndarray, brake_conf: np.ndarray, exit_conf: np.ndarray,
               grade: np.ndarray, bank: np.ndarray, closed: bool, mass: float, v_cap: float, trail=1.0,
               kv: np.ndarray | None = None) -> np.ndarray:
    """Quasi-steady speed along the line with the driver's belief of the grip (forward and backward passes).
    ``trail`` (scalar or per station) is how much braking is carried into the turn: 1 uses the whole friction
    ellipse, 0 finishes braking before turning in. ``kv`` is the road's vertical curvature (1/m, positive in a dip):
    the tyres' load scales with cos(grade) + v² kv / g, so a driver who knows the road slows for the load lost over
    crests. The load gained in dips is not counted on: tyre grip rises less than in proportion to load, and the
    extra load goes mostly to the outer and front wheels."""
    N = len(line.kappa)
    trail = np.broadcast_to(np.asarray(trail, float), (N,))
    p_ell = 1.0 + 2.0 * (1.0 - trail)
    ak = np.abs(line.kappa)
    vg = env.v
    vc = np.full(N, v_cap)
    bank_ay = G * np.sin(bank) * np.sign(line.kappa)
    cosg = np.cos(grade)
    kv = np.zeros(N) if kv is None else np.asarray(kv, float)

    def load(v, i):
        return max(cosg[i] + min(v * v * kv[i] / G, 0.0), 0.2)

    for i in range(N):
        if ak[i] < 1e-5:
            continue
        lo, hi = 1.0, v_cap
        for _ in range(26):
            mid = 0.5 * (lo + hi)
            cap = lat_conf[i] * np.interp(mid, vg, env.ay) * load(mid, i) + bank_ay[i]
            lo, hi = (mid, hi) if mid * mid * ak[i] <= cap else (lo, mid)
        vc[i] = lo
    # over a sharp crest the load can go so low that the car must slow even on a straight
    for i in range(N):
        if kv[i] < -1e-5:
            vc[i] = min(vc[i], math.sqrt(max(cosg[i] - 0.25, 0.05) * G / -kv[i]))
    slope = np.sin(grade)

    def usage(v, i, conf):
        need = max(v * v * ak[i] - bank_ay[i], 0.0)
        return min(need / max(conf * np.interp(v, vg, env.ay) * load(v, i), 1e-6), 1.0)

    order = np.arange(N)
    i0 = int(np.argmin(vc)) if closed else 0
    if closed:
        order = (order + i0) % N
    vf = vc.copy()
    v = vc[i0] if closed else 0.5
    for _rep in range(2 if closed else 1):
        for i in order:
            v = min(v, vc[i])
            vf[i] = v
            r = usage(v, i, lat_conf[i])
            grip = mass * np.interp(v, vg, env.ax_drive) * load(v, i) * math.sqrt(max(1.0 - r * r, 0.0)) * env.traction_share(v, r)
            F = min(exit_conf[i] * grip, np.interp(v, vg, env.F_drive))
            a = (F - np.interp(v, vg, env.F_resist)) / mass - G * slope[i]
            v = math.sqrt(max(v * v + 2 * a * line.ds[i], 0.25))
    vb = vf.copy()
    v = vb[order[-1]]
    for _rep in range(2 if closed else 1):
        for i in order[::-1]:
            v = min(v, vf[i])
            vb[i] = v
            r = usage(v, i, lat_conf[i])
            e = math.sqrt(max(1.0 - r * r, 0.0))
            e = e ** p_ell[i]  # drivers who do not trail-brake finish braking before turning in
            d = brake_conf[i] * np.interp(v, vg, env.ax_brake) * load(v, i) * e + np.interp(v, vg, env.F_resist) / mass + G * slope[i]
            ip = i - 1 if (i > 0 or closed) else 0
            v = math.sqrt(max(v * v + 2 * max(d, 0.3) * line.ds[ip], 0.0))
    return np.minimum(vf, vb)


# ------------------------------------------------------------------ the driver
@dataclass
class Belief:
    lat: np.ndarray  # per corner: share of the car's quasi-steady lateral limit the driver believes it has
    brake: np.ndarray  # per corner: share of the braking limit
    exit: np.ndarray  # per corner: share of the traction limit on the exit
    glob_lat: float
    glob_brake: float
    glob_exit: float
    understeer: float = 0.0  # learned understeer gradient (rad of steer per m/s^2 of lateral acceleration)
    seen: np.ndarray | None = None  # corners driven at least once
    entry: np.ndarray | None = None  # per corner: how much of their usual trail braking the driver dares here

    def __post_init__(self):
        if self.entry is None:
            self.entry = np.ones(len(self.lat))

    def copy(self) -> "Belief":
        return Belief(self.lat.copy(), self.brake.copy(), self.exit.copy(), self.glob_lat, self.glob_brake, self.glob_exit,
                      self.understeer, None if self.seen is None else self.seen.copy(), self.entry.copy())

    def summary(self) -> dict:
        return {"lateral": float(np.mean(self.lat)), "braking": float(np.mean(self.brake)), "traction": float(np.mean(self.exit)),
                "entry": float(np.mean(self.entry)), "understeer_deg_per_g": math.degrees(self.understeer) * G}


class Driver:
    """One automated driver on one car. ``control`` is called every ``dt_ctrl`` seconds of simulated time."""

    FIRST_LOOK = 0.85  # share of the expected grip used before the car is known

    def __init__(self, sim: D.VehicleSim, skill: Skill, line: Line, corners: list[dict], env: Envelope, seed: int = 0,
                 dt_ctrl: float = 0.01, belief: Belief | None = None):
        self.sim = sim
        self.skill = skill
        self.road = sim.road
        self.best_line = line
        self.line = blended_line(self.road, line, skill.line)
        self.corners = corners
        self.env = env
        self.rng = np.random.default_rng(seed)
        self.dt = dt_ctrl
        v = sim.vehicle
        self.mass = v.mass
        self.L = v.wheelbase
        self.R = v.wheel_radius()
        self.max_steer = math.radians(v.max_steer_deg)
        self.N = len(self.road.table)
        self.step_m = self.road.length / self.N
        self.vmax = v.powertrain.top_speed_by_gearing(self.R) * 1.02
        self.zone, self.phase = zones(self.road, corners)
        nc = max(len(corners), 1)
        if belief is None:
            # a first look at an unknown car: the grip the driver expects, with a margin while it is unknown
            if skill.prior <= 0:
                # the ideal driver knows the car's limits from the start: the quasi-steady envelope less the few
                # per cent a real (transient) lap cannot use
                conf0 = bconf0 = 0.93
            else:
                # what can be seen before driving: the kind of tyre (a slick against a road tyre) and a wet or icy
                # road scale the expectation; downforce and the car's balance have to be found out by driving
                t_f, t_r = v.tire_front, v.tire_rear
                mu_seen = 0.5 * (float(t_f.mu_y(t_f.Fz0)) + float(t_r.mu_y(t_r.Fz0))) / 0.99
                expect = skill.prior * max(mu_seen, 0.5) * float(sim.weather.spec()["mu"])
                ay_ref = float(np.interp(25.0, env.v, env.ay))
                conf0 = float(np.clip(expect * G / max(ay_ref, 1e-6), 0.4, 1.0)) * self.FIRST_LOOK
                bref = float(np.interp(25.0, env.v, env.ax_brake))
                bconf0 = float(np.clip(expect * 1.05 * G / max(bref, 1e-6), 0.4, 1.0)) * self.FIRST_LOOK
            belief = Belief(np.full(nc, conf0), np.full(nc, bconf0), np.full(nc, conf0), conf0, bconf0, conf0,
                            seen=np.zeros(nc, bool))
        self.belief = belief
        if self.belief.seen is None:
            self.belief.seen = np.ones(nc, bool)
        # what the driver feels: the share of each tyre's grip in use (force over the peak force at that load)
        mu = sim.weather.spec()["mu"]
        self.fz_grid = np.linspace(0.0, 4.0, 17) * v.mass * G / 4
        self.mu_f = np.array([v.tire_front.mu_y(max(f, 50.0)) for f in self.fz_grid]) * mu
        self.mu_r = np.array([v.tire_rear.mu_y(max(f, 50.0)) for f in self.fz_grid]) * mu
        tf, tr = v.tire_front, v.tire_rear
        W = v.mass * G
        self.a_pk = (tf.peak_lateral(W * v.weight_front / 2)[1], tr.peak_lateral(W * (1 - v.weight_front) / 2)[1])
        self.k_pk = (tf.peak_longitudinal(W * v.weight_front / 2)[1], tr.peak_longitudinal(W * (1 - v.weight_front) / 2)[1])
        fz0 = W * (1 - v.weight_front) / 2
        kk = np.linspace(0.0, 3.0, 61)
        fx = v.tire_rear.fx_pure(kk * self.k_pk[1], fz0)
        self.kx_grid = kk
        self.kx_share = np.where(kk <= 1.0, fx / max(float(fx[20]), 1.0), 1.0 + 0.3 * (kk - 1.0))
        drv = v.powertrain.driven_axle
        self.driven = [0, 1] if drv == "front" else [2, 3] if drv == "rear" else [0, 1, 2, 3]
        delay = max(int(round(skill.reaction / dt_ctrl)), 0)
        self.queue: deque | None = deque([(0.0, 0.0, 0.0)] * delay, maxlen=delay + 1) if delay else None
        self.steer = 0.0
        self.thr = 0.0
        self.brk = 0.0
        self.ou_steer = 0.0
        self.ou_line = 0.0
        self.thr_cap = 1.0
        self.brk_cap = 1.0
        self.rear_sat = 0.0
        self.beta_seen = 0.0  # the car's sideslip as the driver reads it from the scene: its steady part (rad)
        self.k_lead = 1.0  # how much of its own delay the driver anticipates
        self.k_prev = 1.0
        # yaw-rate feedback gain (steer per unit of path-curvature error, over the wheelbase). Felt through the
        # driver's reaction time and lag (tau), it arrives late against the car's yaw mode (about 1 Hz at speed) and
        # above about 0.05/tau^2 it feeds a weave instead of damping it (found by driving each skill level: the
        # weave starts between 0.63 and 1.2 for a professional and between 0.2 and 0.33 for a beginner). Drivers
        # use half that, so a beginner hardly steers against the yaw. The ideal driver, with almost no delay, is
        # limited by the car instead: from 3 to 6 it holds the coupe to its line on the Nordschleife (at 2.5 it runs
        # wide at Aremberg), and above about 4 the steering of heavier cars grows busy.
        tau = max(skill.reaction + skill.lag, 0.05)
        self.k_yaw = min(3.5, 0.025 / (tau * tau))
        self.lap_scale = 1.0
        self.smooth = [0.0, 0.0, 0.0]
        self.plan = np.zeros(self.N)
        self.replan()
        self.cur_zone = -1
        self.obs: dict = {}
        self.events: list[dict] = []
        self.mistake: dict | None = None
        self.forced_mistakes: list[str] = []
        self.incident_until = -1.0
        self.slow_since = -1.0
        self.incidents = 0

    # ---------------------------------------------------------------- planning
    def replan(self):
        b = self.belief
        lat = np.full(self.N, b.glob_lat)
        brk = np.full(self.N, b.glob_brake)
        ext = np.full(self.N, b.glob_exit)
        trail = np.full(self.N, self.skill.trail_brake)
        for ci in range(len(self.corners)):
            z = self.zone == ci
            lat[z] = b.lat[ci] if b.seen[ci] else b.glob_lat
            brk[z] = b.brake[ci] if b.seen[ci] else b.glob_brake
            ext[z] = b.exit[ci] if b.seen[ci] else b.glob_exit
            trail[z] *= b.entry[ci]
        # the tyres as they feel now (cold on an out-lap, past their best when overheated)
        g = self.tyre_feel()
        lat, brk, ext = lat * g, brk * g, ext * g
        T = self.road.table
        self.plan = speed_plan(self.line, self.env, lat * self.lap_scale, brk, ext, T[:, D.T_GR], T[:, D.T_BK],
                               self.road.closed, self.mass, self.vmax, trail, kv=T[:, D.T_KV])
        self.trail_now = trail

    def tyre_feel(self) -> float:
        """Mean grip factor of the four tyres at their present temperature (1 = in their window)."""
        sim = self.sim
        if not sim.opts.tyre_temperature:
            return 1.0
        f = 0.0
        for i in range(4):
            tp = sim.TF if i < 2 else sim.TR
            x = (float(sim.S[D.S_TT + i]) - tp[D.TP_TOPT]) / tp[D.TP_TWIN]
            f += max(1.0 - tp[D.TP_TLOSS] * x * x, 0.35)
        return f / 4.0

    def new_lap(self):
        """Lap-to-lap inconsistency: a small random change of the whole plan."""
        if self.skill.consistency > 0:
            self.lap_scale = float(np.clip(1.0 + self.rng.normal(0.0, self.skill.consistency), 0.9, 1.04))
        self.replan()

    # ---------------------------------------------------------------- helpers
    def station(self, s: float) -> int:
        if self.road.closed:
            return int(round((s % self.road.length) / self.step_m)) % self.N
        return int(min(max(round(s / self.step_m), 0), self.N - 1))

    def _ahead(self, i: int, k: int) -> int:
        return (i + k) % self.N if self.road.closed else int(min(max(i + k, 0), self.N - 1))

    def _outside(self, i: int, n: float) -> float:
        """How far lateral offset ``n`` at station ``i`` is beyond the edge of the road (m, negative on the road)."""
        row = self.road.table[i]
        return float(n - row[D.T_HL]) if n > 0 else float(-n - row[D.T_HR])

    def grip_used(self, O) -> tuple[float, float, float, float]:
        """What the driver feels: the share of the grip in use on the front and rear axles, and how close the driven
        tyres are to wheelspin and any tyre to locking."""
        u = [0.0, 0.0, 0.0, 0.0]
        tx = 0.0
        bx = 0.0
        for i in range(4):
            fz = float(O[D.O_FZ + i])
            kap = float(O[D.O_KAPPA + i])
            if fz < 50.0:
                u[i] = 1.2 if abs(kap) > 0.3 else 0.0
                continue
            # relative to the tyre in its temperature window: the beliefs describe the car, and the tyres' present
            # state enters the plan separately (tyre_feel)
            cap = float(np.interp(fz, self.fz_grid, self.mu_f if i < 2 else self.mu_r)) * fz
            fx, fy = float(O[D.O_FX + i]), float(O[D.O_FY + i])
            u[i] = math.hypot(fx, fy) / cap
            ax = 0 if i < 2 else 1
            over = abs(O[D.O_ALPHA + i]) / self.a_pk[ax]
            if over > 1.15:  # beyond the peak the force falls while the slide grows: feels like more than full grip
                u[i] = max(u[i], 1.0 + 0.3 * (over - 1.15))
            # traction and braking are felt as wheelspin and locking: slip ratio against the tyre's peak slip,
            # expressed as the share of the peak force that slip gives (rising past 1 beyond the peak)
            x = kap / self.k_pk[ax]
            if x > 0 and i in self.driven:
                tx = max(tx, float(np.interp(x, self.kx_grid, self.kx_share)))
            elif x < 0:
                bx = max(bx, float(np.interp(-x, self.kx_grid, self.kx_share)))
        return 0.5 * (u[0] + u[1]), 0.5 * (u[2] + u[3]), tx, bx

    # ---------------------------------------------------------------- control
    def control(self) -> dict:
        sim, sk = self.sim, self.skill
        S, O = sim.S, sim.OUT
        v = max(sim.speed, 0.1)
        s = float(S[D.S_S])
        i = self.station(s)
        t = sim.t
        beta = float(O[D.O_BETA])
        n_now = float(S[D.S_N])
        # ------------- incidents: spin or long excursion -> stop, then get put back on the line
        if self.incident_until > 0:
            if t >= self.incident_until:
                self.incident_until = -1.0
                sim.place(float(self.road.table[i, D.T_S]), float(self.line.n[i]), 0.0, gear=1)
                self.thr = self.brk = self.steer = 0.0
                self.thr_cap = self.brk_cap = 1.0
                self.beta_seen = 0.0
                self.mistake = None  # the mistake ended with the incident
                self.slow_since = -1.0
                if self.queue is not None:
                    self.queue = deque([(0.0, 0.0, 0.0)] * (self.queue.maxlen - 1), maxlen=self.queue.maxlen)
                return {"steer": 0.0, "throttle": 0.0, "brake": 0.0, "gear": 1}
            return {"steer": 0.0, "throttle": 0.0, "brake": 1.0, "gear": max(sim.gear, 1)}
        spun = S[D.S_SPIN] > 0.5 or (v > 2 and abs(beta) > math.radians(70))
        far = self._outside(i, n_now) > 12.0
        # stopped and not moving off (beached, stalled on a slope): treated like an incident
        if v < 0.5 and float(self.plan[i]) > 3.0:
            if self.slow_since < 0:
                self.slow_since = t
        else:
            self.slow_since = -1.0
        stuck = self.slow_since >= 0 and t - self.slow_since > 8.0
        if spun or far or stuck:
            self.events.append({"t": t, "s": s, "kind": "spin" if spun else ("off" if far else "stuck"), "corner": self.cur_zone,
                                "mistake": self.mistake["kind"] if self.mistake else None})
            S[D.S_SPIN] = 0.0
            self.incidents += 1
            self.incident_until = t + 3.0
            if self.cur_zone >= 0:
                ob = self.obs.setdefault(self.cur_zone, self._new_obs())
                ob["incident"] = True
                # what led up to it often started in the corner before (braking for this one while still turning
                # out of that one): the driver goes over the run-up too
                if int(self.phase[i]) in (1, 2) and len(self.corners) > 1 and (self.road.closed or self.cur_zone > 0):
                    pz = (self.cur_zone - 1) % len(self.corners)
                    b = self.belief
                    b.brake[pz] *= 0.95
                    b.exit[pz] *= 0.95
                    b.lat[pz] *= 0.97
                    b.entry[pz] *= 0.7
                    self.replan()
            return {"steer": 0.0, "throttle": 0.0, "brake": 1.0, "gear": max(sim.gear, 1)}
        zi = int(self.zone[i])
        ph = int(self.phase[i])
        if zi != self.cur_zone:
            self._zone_change(zi)
        mk = self.mistake["kind"] if self.mistake else None
        # ------------- lateral: preview point on the line, seen from where the car will be after the driver's delay
        tp = (sk.reaction + sk.lag) * self.k_lead
        c0, s0 = math.cos(S[D.S_PSI]), math.sin(S[D.S_PSI])
        px = S[D.S_X] + tp * (S[D.S_VX] * c0 - S[D.S_VY] * s0)
        py = S[D.S_Y] + tp * (S[D.S_VX] * s0 + S[D.S_VY] * c0)
        # aimed along the direction the car is travelling, as drivers judge it from the scene flowing past: their
        # heading differs from it by the body sideslip, several degrees at speed, which over a preview of tens of
        # metres would hold the car metres wide of its line. Only the steady part of the sideslip is read that way
        # (about 0.6 s to take it in); a sudden slide still turns the view and is steered against.
        b_now = math.atan2(float(S[D.S_VY]), max(float(S[D.S_VX]), 1.0)) if v > 3.0 else 0.0
        self.beta_seen += (b_now - self.beta_seen) * min(self.dt / 0.6, 1.0)
        ppsi = S[D.S_PSI] + float(np.clip(self.beta_seen, -0.1, 0.1)) + tp * S[D.S_R]
        # drivers with slower reactions look further ahead (a shorter preview with a long delay weaves)
        Lp = max(5.0, max(sk.preview, 2.2 * (sk.reaction + sk.lag)) * self.k_prev * v + 2.5)
        i_pred = self.station(s + tp * v)
        n_prev = max(int(Lp / self.step_m), 1)
        j = self._ahead(i_pred, n_prev)
        n_t = self.line.n[j] + self.ou_line
        if mk == "line" and ph >= 2:
            n_t += self.mistake["offset"]
        row = self.road.table[j]
        n_t = float(np.clip(n_t, -row[D.T_HR] + 0.6, row[D.T_HL] - 0.6))
        tx, ty = row[D.T_X] - n_t * row[D.T_SH], row[D.T_Y] + n_t * row[D.T_CH]
        dx, dy = tx - px, ty - py
        c, sn_ = math.cos(ppsi), math.sin(ppsi)
        xt = dx * c + dy * sn_
        yt = -dx * sn_ + dy * c
        kap = 2.0 * yt / max(xt * xt + yt * yt, 1.0)
        # the same pursuit curvature for a car sitting exactly on the line: what is left over is the correction of
        # the car's own position and heading error (the preview keeps that feedback loop stable with the delay)
        jl, il = j, i_pred
        hx = self.line.x[self._ahead(il, 1)] - self.line.x[self._ahead(il, -1)]
        hy = self.line.y[self._ahead(il, 1)] - self.line.y[self._ahead(il, -1)]
        hn = math.hypot(hx, hy) or 1.0
        lx, ly = self.line.x[jl] - self.line.x[il], self.line.y[jl] - self.line.y[il]
        xl = (lx * hx + ly * hy) / hn
        yl = (-lx * hy + ly * hx) / hn
        kap_ref = 2.0 * yl / max(xl * xl + yl * yl, 1.0)
        # feed-forward: the line's own curvature where the car will be when the steering takes effect (the driver's
        # delay and about a tenth of a second of the car's yaw response). A pursuit point far ahead alone cuts the
        # transitions into and out of corners by metres.
        a0 = self._ahead(i_pred, int(0.03 * v / self.step_m))
        nff = max(int(0.2 * v / self.step_m), 1)
        idx = (a0 + np.arange(nff + 1)) % self.N if self.road.closed else np.minimum(a0 + np.arange(nff + 1), self.N - 1)
        kap_ff = float(np.mean(self.line.kappa[idx]))
        # understeer is allowed for on the bend ahead (feed-forward), not on the correction of path errors: a
        # correction scaled by K v^2 would make the loop several times stiffer at speed than the car's response
        kap_cmd = kap_ff + kap - kap_ref
        delta = math.atan(self.L * kap_cmd) + self.belief.understeer * v * v * kap_ff
        # the car turning faster or slower than the path the driver steers for is felt (yaw) and steered against.
        # The understeer allowed for above is learned from the last second or so of cornering and is wrong for a
        # moment whenever the car's response changes: trail-braking into a fast bend over a crest the coupe turns in
        # about as a neutral car would, about twice as much for the same steer at 180 km/h, and on the power out of
        # it less. The preview alone corrects that metres late, on a 9 m road with wheels on the grass. How hard
        # the yaw can be steered against is bounded by the driver's delay (see k_yaw).
        delta += self.k_yaw * min(max((v - 2.0) / 6.0, 0.0), 1.0) * self.L * (kap_cmd - float(S[D.S_R]) / v)
        # oversteer as a driver perceives it: the rear working harder than the front and nearing its peak slip angle,
        # or the car rotating faster than the line asks for. (Road tyres carry several degrees of body sideslip in
        # ordinary limit cornering; that alone is not a slide.) Better drivers sense it sooner.
        ar = 0.5 * (abs(float(O[D.O_ALPHA + 2])) + abs(float(O[D.O_ALPHA + 3]))) / self.a_pk[1]
        af = 0.5 * (abs(float(O[D.O_ALPHA])) + abs(float(O[D.O_ALPHA + 1]))) / self.a_pk[0]
        r_th = 0.85 + 0.35 * (1 - sk.recovery)
        r_line = v * float(self.line.kappa[i])
        yaw_x = (float(S[D.S_R]) - r_line) * (1.0 if r_line >= 0 else -1.0)  # rotation beyond the line's (rad/s)
        rot = yaw_x > 0.12 + 0.15 * (1 - sk.recovery) and abs(beta) > math.radians(3.0)
        big = abs(beta) > math.radians(12.0) and beta * float(S[D.S_R]) < 0
        rear_lead = ar > r_th and ar > af + 0.05
        oversteer = v > 3.0 and (rear_lead or rot or big)
        slide = oversteer or (v > 3.0 and af > 1.3)
        self.rear_sat = ar
        if oversteer:
            # catch the slide: steer the front wheels towards where the front of the car is going (front slip near
            # zero), blending in as the slide grows; better drivers do it sooner and more completely
            a_cg = self.L * (1.0 - sim.vehicle.weight_front)
            d_neutral = math.atan2(float(S[D.S_VY]) + a_cg * float(S[D.S_R]), max(float(S[D.S_VX]), 1.0))
            g_r = (ar - r_th) / 0.35 if rear_lead else 0.0
            g_y = (yaw_x - 0.12) / 0.2 if rot else 0.0
            w = sk.recovery * min(max(g_r, g_y, 1.0 if big else 0.0), 1.0)
            # unwind as the slide is caught: once the rotation is slowing (the rear gripping again), hold less
            # opposite lock, or the returning grip throws the car the other way
            r_dir = 1.0 if float(S[D.S_R]) - r_line >= 0 else -1.0
            slowing = -float(O[D.O_YAWACC]) * r_dir
            if slowing > 0:
                w *= float(np.clip(1.0 - sk.recovery * slowing / 2.0, 0.25, 1.0))
            delta = (1.0 - w) * delta + w * d_neutral
        # learned understeer: in steady cornering, steer beyond the geometric angle grows with lateral acceleration
        ay_m = float(O[D.O_AY])
        if abs(ay_m) > 3.0 and abs(float(O[D.O_YAWACC])) < 0.3 and abs(beta) < math.radians(3) and v > 8:
            k_obs = (float(O[D.O_STEER]) - self.L * float(S[D.S_R]) / v) / ay_m
            self.belief.understeer += 0.02 * sk.learn * (float(np.clip(k_obs, -0.004, 0.012)) - self.belief.understeer)
        # hand wander: drivers feel it as lateral acceleration, so at speed the hands move less (the same wander in
        # road-wheel angle at 50 m/s as at 20 m/s would be six times the sideways push)
        delta += math.radians(self.ou_steer) * min(1.0, (20.0 / max(v, 1.0)) ** 2)
        delta = float(np.clip(delta, -self.max_steer, self.max_steer))
        # ------------- longitudinal: follow the speed plan, looking a little ahead
        look = self._ahead(i, int(max(v * (0.25 + sk.reaction), 2.0) / self.step_m))
        v_t = float(self.plan[look])
        if mk == "late_brake" and ph == 1:
            v_t = max(v_t, float(self.plan[self._ahead(look, -int(self.mistake["metres"] / self.step_m))]))
        if mk == "fast_entry" and ph in (1, 2):
            v_t *= self.mistake["factor"]
        v_next = float(self.plan[self._ahead(look, 5)])
        a_ff = (v_next ** 2 - v_t ** 2) / (2 * 5 * self.step_m)
        a_des = a_ff + 1.8 * (v_t - v)
        if a_des > 0:
            # no harder than the driver believes the driven tyres can take at this speed and cornering load
            ci = zi if zi >= 0 else -1
            lat_b = self.belief.lat[ci] if ci >= 0 and self.belief.seen[ci] else self.belief.glob_lat
            ext_b = self.belief.exit[ci] if ci >= 0 and self.belief.seen[ci] else self.belief.glob_exit
            r_now = min(abs(float(O[D.O_AY])) / max(lat_b * self.env.at(v, "ay"), 1e-6), 1.0)
            a_max = ext_b * self.env.at(v, "ax_drive") * self.env.traction_share(v, r_now) * math.sqrt(1.0 - r_now * r_now)
            a_des = min(a_des, max(a_max, 0.5))
        F_res = float(np.interp(v, self.env.v, self.env.F_resist))
        thr, brk = 0.0, 0.0
        if a_des > -0.3:
            F_max = max(float(np.interp(v, self.env.v, self.env.F_drive)), 1.0)
            grade = math.sin(self.road.table[i, D.T_GR])
            thr = float(np.clip((self.mass * a_des + F_res + self.mass * G * grade) / F_max, 0.0, 1.0))
        else:
            F_bmax = max(sim.vehicle.max_brake_torque / self.R, 1.0)
            brk = float(np.clip((self.mass * -a_des - F_res) / F_bmax, 0.0, 1.0))
        tr_here = float(self.trail_now[i])
        if brk > 0 and tr_here < 1.0:
            # drivers who do not trail-brake come off the brakes as they turn in
            ci = zi if zi >= 0 else -1
            lat_b = self.belief.lat[ci] if ci >= 0 and self.belief.seen[ci] else self.belief.glob_lat
            r_now = min(abs(float(O[D.O_AY])) / max(lat_b * self.env.at(v, "ay"), 1e-6), 1.0)
            brk *= 1.0 - (1.0 - tr_here) * r_now
        if mk == "lift" and ph == 2:
            thr, brk = 0.0, 0.0
        if mk == "early_throttle" and ph == 2:
            thr, brk = max(thr, 0.9), 0.0
        # ------------- pedal modulation: a throttle and a brake limit the driver lowers when the tyres spin or lock
        # and raises again slowly; better drivers react sooner and more finely
        kd = [float(O[D.O_KAPPA + w]) for w in range(4)]
        spin = max(kd[w] for w in self.driven)
        kp = max(self.k_pk[0], self.k_pk[1])
        lock = -min(kd)
        ps = sk.pedal_skill
        if spin > kp * (1.0 + 1.2 * (1 - ps)) and thr > 0.05:
            self.thr_cap = max(self.thr_cap - (1.5 + 4.0 * ps) * self.dt * min(spin / kp, 4.0), 0.1)
        else:
            self.thr_cap = min(self.thr_cap + (0.3 + 0.7 * ps) * self.dt, 1.0)
        if lock > kp * (1.0 + 1.5 * (1 - ps)) and brk > 0.05:
            self.brk_cap = max(self.brk_cap - (1.5 + 5.0 * ps) * self.dt * min(lock / kp, 4.0), 0.15)
        else:
            self.brk_cap = min(self.brk_cap + (0.4 + 0.8 * ps) * self.dt, 1.0)
        thr = min(thr, self.thr_cap)
        brk = min(brk, self.brk_cap)
        if slide:
            if sk.recovery < 0.4 and self.rng.random() < 0.02:
                brk, thr = max(brk, 0.8), 0.0  # panic braking in a slide
            elif oversteer:
                # oversteer: off the brakes, a steady part throttle (not more) to settle the rear
                brk *= 1.0 - sk.recovery
                thr = min(max(thr, 0.15 * sk.recovery), 0.2 + 0.3 * sk.recovery)
        if self._outside(i, n_now) > 1.0:
            thr = min(thr, 0.3)  # off the road: come back gently
        if sk.pedal_noise > 0:
            thr = float(np.clip(thr + self.rng.normal(0, sk.pedal_noise) * (thr > 0), 0.0, 1.0))
            brk = float(np.clip(brk + self.rng.normal(0, sk.pedal_noise) * (brk > 0), 0.0, 1.0))
        # ------------- delay, lag and how fast hands and feet move
        if self.queue is not None:
            self.queue.append((delta, thr, brk))
            delta, thr, brk = self.queue.popleft()
        a = 1.0 - math.exp(-self.dt / max(sk.lag, 1e-3))
        rate = math.radians(350.0 + 550.0 * sk.recovery) / max(sim.vehicle.steering_ratio, 1.0) * self.dt
        self.steer += float(np.clip(a * (delta - self.steer), -rate, rate))
        up_t = (1.5 + 3.0 * ps) * self.dt
        self.thr += float(np.clip(min(a * 1.5, 1.0) * (thr - self.thr), -8.0 * self.dt, up_t))
        self.brk += float(np.clip(min(a * 1.5, 1.0) * (brk - self.brk), -6.0 * self.dt, (3.0 + 5.0 * ps) * self.dt))
        th = self.dt / 1.5
        self.ou_steer += -th * self.ou_steer + sk.steer_noise * math.sqrt(2 * th) * self.rng.normal()
        self.ou_line += -self.dt / 4.0 * self.ou_line + 4.0 * sk.consistency * math.sqrt(2 * self.dt / 4.0) * self.rng.normal()
        gear = sim.auto_gear(self.thr, self.brk, sk.shift_point)
        # ------------- what the driver feels in this corner (smoothed over a quarter of a second)
        if zi >= 0:
            uf, ur, tx, bx = self.grip_used(O)
            ob = self.obs.setdefault(zi, self._new_obs())
            aw = 1.0 - math.exp(-self.dt / 0.25)
            sm = self.smooth
            sm[0] += aw * (max(uf, ur) - sm[0])
            # on the power the driven axle's whole grip counts (power understeer or oversteer), not only wheelspin
            ud = uf if self.driven == [0, 1] else ur if self.driven == [2, 3] else max(uf, ur)
            sm[1] += aw * ((max(tx, ud) if self.thr > 0.3 else 0.0) - sm[1])
            # under braking the driver also feels the rear going light and moving (entry stability)
            # ABS working means the driver is at the braking limit (threshold braking)
            if float(O[D.O_ABSACT]) > 0.5:
                bx = max(bx, 1.05)
            sm[2] += aw * ((max(bx, ur) if self.brk > 0.1 else 0.0) - sm[2])
            # cornering grip is judged off the brakes and at part throttle (drive force would add to the feel)
            if ph == 2 and self.brk < 0.1 and self.thr < 0.4:
                ob["lat"] = max(ob["lat"], sm[0])
                ob["lat_t"] += self.dt
            if ph in (2, 3) and self.thr > 0.3:
                ob["exit"] = max(ob["exit"], sm[1])
            if ph in (1, 2) and self.brk > 0.1:
                ob["brake"] = max(ob["brake"], sm[2])
                ob["pedal"] = max(ob["pedal"], self.brk)
            if ph >= 2:
                # running wide: off the line towards the outside of the corner
                out_sign = -1.0 if self.corners[zi]["direction"] == "left" else 1.0
                ob["wide"] = max(ob["wide"], out_sign * (n_now - self.line.n[i]) - 0.5)
            ob["beta"] = max(ob["beta"], abs(beta))
            ob["rear"] = max(ob["rear"], self.rear_sat)
            if ph in (1, 2) and self.brk > 0.1 and oversteer:
                ob["entry_slide"] = True  # the rear stepped out under braking
        return {"steer": self.steer, "throttle": self.thr, "brake": self.brk, "gear": gear}

    @staticmethod
    def _new_obs() -> dict:
        return {"lat": 0.0, "lat_t": 0.0, "brake": 0.0, "pedal": 0.0, "exit": 0.0, "wide": 0.0, "beta": 0.0, "rear": 0.0, "incident": False,
                "entry_slide": False}

    def _zone_change(self, zi: int):
        """Leaving a corner's zone: learn from it. Entering one: maybe make a mistake."""
        prev = self.cur_zone
        if prev >= 0 and prev in self.obs:
            self._learn(prev, self.obs.pop(prev))
        self.cur_zone = zi
        self.mistake = None
        if zi >= 0:
            kind = None
            if self.forced_mistakes:
                kind = self.forced_mistakes.pop(0)
            elif self.skill.mistakes > 0 and self.rng.random() < self.skill.mistakes:
                kind = str(self.rng.choice(["late_brake", "fast_entry", "line", "lift", "early_throttle"]))
            if kind:
                self.mistake = {"kind": kind, "corner": zi, "t": self.sim.t, "s": float(self.sim.S[D.S_S]),
                                "metres": 15.0 + 15.0 * self.rng.random(), "factor": 1.06 + 0.06 * self.rng.random(),
                                "offset": float(self.rng.choice([-1.0, 1.0]) * (1.0 + self.rng.random()))}
                self.events.append({"t": self.sim.t, "s": float(self.sim.S[D.S_S]), "kind": "mistake", "mistake": kind,
                                    "corner": zi})

    def _learn(self, ci: int, ob: dict):
        """Move the belief of this corner towards the grip the driver aims to use (multiplicative: the grip used
        scales with the belief), more cautiously after a fright."""
        sk = self.skill
        b = self.belief
        mistake = self.mistake is not None and self.mistake.get("corner") == ci

        def perceive(u):
            return u * (1.0 + self.rng.normal(0.0, sk.perception)) if sk.perception > 0 else u

        def update(val, u):
            if u <= 0.05:
                return val
            ratio = sk.target / max(perceive(u), 0.3)
            return val * min(max(ratio, 0.8), 1.25) ** sk.learn

        if ob["incident"]:
            # a spin or an off makes any driver markedly more careful at that corner for a while
            b.lat[ci] *= 0.9
            b.exit[ci] *= 0.93
            b.brake[ci] *= 0.93
        elif not mistake:
            fright = ob["wide"] > 1.5 or ob["rear"] > 1.35 or ob["beta"] > math.radians(12)
            if fright:
                b.lat[ci] *= 0.97
            elif ob["lat_t"] >= 0.5:  # judged only with enough steady cornering off the pedals to go by
                b.lat[ci] = update(b.lat[ci], ob["lat"])
            # light braking says little about how hard the car can brake: only lower the belief on it
            nb = update(b.brake[ci], ob["brake"])
            b.brake[ci] = nb if (ob["pedal"] > 0.6 or nb < b.brake[ci]) else b.brake[ci]
            b.exit[ci] = update(b.exit[ci], ob["exit"])
        # the rear stepped out on the brakes: brake earlier and straighter here next time; clean entries restore it
        if ob.get("entry_slide"):
            b.entry[ci] *= 0.6 if ob["incident"] else 0.8
        elif not mistake:
            b.entry[ci] = min(b.entry[ci] + 0.05 * sk.learn, 1.0)
        b.lat[ci] = float(np.clip(b.lat[ci], 0.3, 1.05))
        b.brake[ci] = float(np.clip(b.brake[ci], 0.3, 1.05))
        b.exit[ci] = float(np.clip(b.exit[ci], 0.3, 1.1))
        b.seen[ci] = True
        # what was learned here carries over to corners not driven yet (and a little to the others)
        k = 0.5
        b.glob_lat += k * (float(np.mean(b.lat[b.seen])) - b.glob_lat)
        b.glob_brake += k * (float(np.mean(b.brake[b.seen])) - b.glob_brake)
        b.glob_exit += k * (float(np.mean(b.exit[b.seen])) - b.glob_exit)
        self.replan()


# ------------------------------------------------------------------ sessions: laps, telemetry and adaptation
CHANNELS = ["t", "v", "ax", "ay", "r", "beta", "steer", "swa", "swtq", "throttle", "brake", "gear", "rpm", "n", "x", "y",
            "fz_fl", "fz_fr", "fz_rl", "fz_rr", "alpha_fl", "alpha_fr", "alpha_rl", "alpha_rr",
            "kappa_fl", "kappa_fr", "kappa_rl", "kappa_rr", "tyre_fl", "tyre_fr", "tyre_rl", "tyre_rr",
            "rh_f", "rh_r", "roll", "pitch", "grip_f", "grip_r", "target_v", "abs", "tc"]
UNITS = {"t": "s", "v": "m/s", "ax": "m/s²", "ay": "m/s²", "r": "deg/s", "beta": "deg", "steer": "deg", "swa": "deg",
         "swtq": "N·m", "throttle": "", "brake": "", "gear": "", "rpm": "rpm", "n": "m", "x": "m", "y": "m",
         "rh_f": "mm", "rh_r": "mm", "roll": "deg", "pitch": "deg", "grip_f": "", "grip_r": "", "target_v": "m/s",
         **{f"fz_{w}": "N" for w in ("fl", "fr", "rl", "rr")}, **{f"alpha_{w}": "deg" for w in ("fl", "fr", "rl", "rr")},
         **{f"kappa_{w}": "" for w in ("fl", "fr", "rl", "rr")}, **{f"tyre_{w}": "°C" for w in ("fl", "fr", "rl", "rr")},
         "abs": "", "tc": ""}


def _sample(drv: Driver, u: dict) -> list:
    S, O = drv.sim.S, drv.sim.OUT
    uf, ur, _, _ = drv.grip_used(O)
    st = float(O[D.O_STEER])
    i = drv.station(float(S[D.S_S]))
    return [drv.sim.t, float(O[D.O_V]), float(O[D.O_AX]), float(O[D.O_AY]), math.degrees(S[D.S_R]), math.degrees(O[D.O_BETA]),
            math.degrees(st), math.degrees(st) * drv.sim.vehicle.steering_ratio, float(O[D.O_SWTQ]), u["throttle"], u["brake"],
            int(S[D.S_GEAR]), float(O[D.O_RPM]), float(S[D.S_N]), float(S[D.S_X]), float(S[D.S_Y]),
            *O[D.O_FZ:D.O_FZ + 4], *np.degrees(O[D.O_ALPHA:D.O_ALPHA + 4]), *O[D.O_KAPPA:D.O_KAPPA + 4], *O[D.O_TT:D.O_TT + 4],
            1000 * float(O[D.O_RHF]), 1000 * float(O[D.O_RHR]), math.degrees(S[D.S_PHI]), math.degrees(S[D.S_TH]), uf, ur,
            float(drv.plan[i]), float(O[D.O_ABSACT]), float(O[D.O_TCACT])]


@dataclass
class LapRecord:
    number: int
    time: float
    valid: bool
    incidents: int
    mistakes: list
    belief: dict
    driving_time: float  # session clock when the lap ended (s)
    s: np.ndarray  # distance grid (m)
    data: dict  # channel -> values on the distance grid (float32)
    zone_times: list = field(default_factory=list)

    def to_dict(self, channels: bool = False) -> dict:
        d = {"lap": self.number, "time": self.time, "valid": self.valid, "incidents": self.incidents,
             "mistakes": self.mistakes, "belief": self.belief, "driving_time": self.driving_time,
             "zone_times": self.zone_times}
        if channels:
            d["s"] = self.s.tolist()
            d["channels"] = {k: v.tolist() for k, v in self.data.items()}
        return d


@dataclass
class DriveResult:
    skill: Skill
    laps: list
    events: list
    belief: Belief
    corners: list
    line: Line
    road_length: float
    closed: bool
    wall_time: float
    sim_time: float
    adaptation: dict = field(default_factory=dict)

    def lap_times(self) -> np.ndarray:
        return np.array([lp.time for lp in self.laps])

    def best(self) -> LapRecord | None:
        ok = [lp for lp in self.laps if lp.valid] or self.laps
        return min(ok, key=lambda lp: lp.time) if ok else None


def _resample(rows: list, road_len: float, closed: bool, ds: float) -> tuple[np.ndarray, dict]:
    A = np.array(rows, dtype=float)
    s = A[:, 0]
    s = np.maximum.accumulate(s)
    keep = np.concatenate([[True], np.diff(s) > 1e-6])
    A, s = A[keep], s[keep]
    grid = np.arange(0.0, road_len, ds)
    out = {}
    for k, name in enumerate(CHANNELS):
        col = A[:, k + 1]
        out[name] = np.interp(grid, s, col).astype(np.float32)
    return grid, out


def drive(vehicle: Vehicle, road: D.Road, weather: D.Weather | None = None, skill: str | Skill = "professional",
          laps: int = 8, seed: int = 0, options: D.Options | None = None, line: Line | None = None,
          corners: list | None = None, env: Envelope | None = None, belief: Belief | None = None,
          forced_mistakes: list | None = None, record_ds: float = 2.0, max_sim_time: float | None = None,
          progress=None, sim: D.VehicleSim | None = None, stop=None, aids: dict | None = None,
          tyres: str = "warm") -> DriveResult:
    """Run one automated driver for ``laps`` laps (or runs of an open road) and record every lap.

    ``tyres``: "warm" starts on tyres already in their temperature window (blankets, or after an out-lap), so
    the first laps measure getting used to the car rather than tyre warm-up; "cold" starts them at the track
    temperature."""
    weather = weather or D.Weather()
    sk = SKILLS[skill] if isinstance(skill, str) else skill
    t_wall = time.time()
    if line is None:
        line = racing_line(road, car_width=max(vehicle.track_front, vehicle.track_rear) + 0.25)
    corners = corners if corners is not None else find_corners(road, line)
    env = env or envelope(vehicle, weather)
    sim = sim or D.VehicleSim(vehicle, road, weather, options)
    L = road.length
    start_s = (L - 150.0) if road.closed else 0.0
    drv = Driver(sim, sk, line, corners, env, seed=seed, belief=belief)
    i0 = drv.station(start_s)
    sim.reset(s=start_s, n=float(drv.line.n[i0]), speed=0.0, gear=1)
    if tyres == "warm" and sim.opts.tyre_temperature:
        for w in range(4):
            tp = sim.TF if w < 2 else sim.TR
            sim.S[D.S_TT + w] = max(float(tp[D.TP_TOPT]) - 5.0, float(sim.S[D.S_TT + w]))
    drv.replan()
    drv.forced_mistakes = list(forced_mistakes or [])
    aids = {"abs": True, "tc": False, **(aids or {})}
    fixed = {"auto_clutch": 1, "rev_match": 1 if sk.rev_match else 0, "abs": 1 if aids["abs"] else 0,
             "tc": 1 if aids["tc"] else 0}
    nsub = max(int(round(drv.dt / sim.dt)), 1)
    max_t = max_sim_time or laps * (L / 8.0 + 60.0) + 120.0
    records: list[LapRecord] = []
    rows: list = []
    lap_t0 = None if road.closed else 0.0
    lap_inc0 = 0
    ev0 = 0
    seen_laps = int(sim.S[D.S_LAPS])
    k = 0
    while len(records) < laps and sim.t < max_t:
        if stop is not None and stop():
            break
        u = drv.control()
        sim.step(nsub, **fixed, **u)
        k += 1
        s_now = float(sim.S[D.S_S]) % L if road.closed else float(sim.S[D.S_S])
        done_lap = False
        if road.closed:
            nl = int(sim.S[D.S_LAPS])
            if nl > seen_laps:  # (going back over the line in a spin and forward again is not a lap)
                seen_laps = nl
                cross = float(sim.S[D.S_LAPT])
                if lap_t0 is not None and rows:
                    done_lap = True
                    lap_time = cross - lap_t0
                else:
                    lap_t0 = cross
                    rows = []
                    lap_inc0 = drv.incidents
                    ev0 = len(drv.events)
        elif s_now >= L - 3.0 * drv.step_m:
            done_lap = True
            lap_time = sim.t - lap_t0
        if done_lap:
            evs = drv.events[ev0:]
            inc = drv.incidents - lap_inc0
            if len(rows) > 10:
                grid, data = _resample(rows, L, road.closed, record_ds)
                zt = []
                for ci, c in enumerate(corners):
                    idx = np.flatnonzero(drv.zone == ci)
                    if idx.size == 0:
                        continue
                    sa, sb = road.table[idx, D.T_S].min(), road.table[idx, D.T_S].max()
                    if road.closed and sb - sa > 0.5 * L:  # zone wraps over the line
                        zt.append(None)
                        continue
                    ta, tb = np.interp([sa, sb], grid, data["t"])
                    zt.append(float(tb - ta))
                records.append(LapRecord(len(records) + 1, float(lap_time), inc == 0, inc,
                                         [e for e in evs if e["kind"] == "mistake"], drv.belief.summary(), sim.t, grid, data, zt))
            rows = []
            lap_inc0 = drv.incidents
            ev0 = len(drv.events)
            drv.new_lap()
            if progress:
                progress(len(records) / laps, f"{sk.name}: lap {len(records)} of {laps}")
            if road.closed:
                lap_t0 = float(sim.S[D.S_LAPT])
            else:
                sim.place(0.0, float(drv.line.n[0]), 0.0, gear=1)
                lap_t0 = sim.t
        if lap_t0 is not None and k % 2 == 0:
            rows.append([s_now] + _sample(drv, u))
    res = DriveResult(sk, records, drv.events, drv.belief, corners, line, L, road.closed, time.time() - t_wall, sim.t)
    res.adaptation = adaptation(res)
    return res


def adaptation(res: DriveResult, tol: float | None = None) -> dict:
    """How long the driver took to get used to the car: the lap from which its lap times stay within ``tol`` of the
    pace it settled at, the driving time and distance until then, and an exponential fit of the learning curve."""
    times = res.lap_times()
    valid = np.array([lp.valid for lp in res.laps], bool)
    n = len(times)
    out: dict = {"laps": n, "lap_times": times.tolist(), "valid": valid.tolist(),
                 "basis": "calculated from the simulated lap times; the learning model itself is an "
                 "approximation of how drivers get used to a car"}
    if n < 3 or valid.sum() < 3:
        out["status"] = "too few clean laps to judge"
        return out
    tol = tol if tol is not None else max(0.015, 2.5 * res.skill.consistency)
    vt = times[valid]
    ref = float(np.median(vt[-min(3, len(vt)):]))
    within = (times <= ref * (1 + tol)) | ~valid
    settled = None
    for k in range(n):
        if valid[k] and within[k:].all():
            settled = k
            break
    # still getting quicker lap by lap at the end: not settled yet
    last = vt[-min(3, len(vt)):]
    if len(last) >= 3 and (last[0] - last[-1]) / 2 > tol * ref * 0.5:
        settled = None
    out["tolerance"] = tol
    out["settled_pace"] = ref
    out["first_lap"] = float(times[0])
    out["best_lap"] = float(vt.min())
    out["improvement"] = float(times[0] - ref)
    out["improvement_pct"] = float(100 * (times[0] - ref) / ref)
    out["confidence_by_lap"] = [lp.belief["lateral"] for lp in res.laps]
    out["lap_times"] = times.tolist()
    if settled is None or settled >= n - 1:
        out["status"] = "still adapting"
        out["settled_lap"] = None
        out["note"] = f"lap times had not settled within {100 * tol:.1f} % after {n} laps: run more laps"
    else:
        out["status"] = "adapted"
        out["settled_lap"] = int(settled + 1)
        out["time_to_adapt"] = float(res.laps[settled].driving_time - (res.laps[0].driving_time - res.laps[0].time))
        out["distance_to_adapt"] = float(res.road_length * (settled + 1))
    # learning curve fit T_k = T_inf + A exp(-(k-1)/tau) on the clean laps
    kk = np.flatnonzero(valid).astype(float)
    if len(kk) >= 4 and times[valid][0] > ref * (1 + 0.25 * tol):
        best = None
        for tau in np.geomspace(0.2, 30, 80):
            X = np.column_stack([np.ones_like(kk), np.exp(-kk / tau)])
            coef, *_ = np.linalg.lstsq(X, times[valid], rcond=None)
            err = float(np.sum((X @ coef - times[valid]) ** 2))
            if coef[1] > 0 and (best is None or err < best[0]):
                best = (err, tau, coef)
        if best is not None:
            _, tau, coef = best
            out["fit"] = {"t_inf": float(coef[0]), "gain": float(coef[1]), "tau_laps": float(tau),
                          "laps_to_95pct": float(3 * tau), "basis": "estimated (least-squares fit)"}
    return out
