"""Quasi-steady-state (QSS) lap-time simulation.

The car is treated as a sequence of steady states along the racing line.
1. Cornering limit: the speed at which the vehicle's lateral capacity
   (per-wheel Magic Formula peaks with load transfer and speed-dependent
   downforce) equals v^2 * curvature.
2. Forward pass: traction-, power- and gear-limited acceleration, with the
   tyre capacity left over after the lateral demand (friction ellipse).
3. Backward pass: braking limit with fixed brake bias, friction ellipse.
4. The speed profile is the minimum of the three.

Limitations, also reported with every result: no transient vehicle dynamics
(yaw inertia, suspension motion, tyre relaxation), a fixed racing line
(centreline unless one is given), and a friction ellipse instead of the full
combined-slip model. QSS is the standard tool for sensitivity studies. Use the
Virtual Proving Ground for transient behaviour.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .model import G, Vehicle


def segment_tuple(seg) -> tuple:
    """A track segment as ("straight", length, grade_pct, bank_deg) or ("corner", radius, angle_deg, grade_pct, bank_deg)."""
    if isinstance(seg, dict):
        kind = seg.get("type") or seg.get("kind")
        if kind == "straight":
            seg = ("straight", seg["length"], seg.get("grade", 0.0), seg.get("bank", 0.0))
        elif kind == "corner":
            seg = ("corner", seg["radius"], seg["angle"], seg.get("grade", 0.0), seg.get("bank", 0.0))
        else:
            raise ValueError(f"track segment type must be straight or corner, not {kind!r}")
    seg = list(seg)
    if not seg or seg[0] not in ("straight", "corner"):
        raise ValueError(f"track segment must start with 'straight' or 'corner': {seg!r}")
    n = 4 if seg[0] == "straight" else 5
    if len(seg) < n - 2 or len(seg) > n:
        raise ValueError(f"track segment {seg!r} has the wrong number of values")
    vals = [float(v) for v in seg[1:]] + [0.0] * (n - len(seg))
    if vals[0] < 0 or (seg[0] == "corner" and vals[0] <= 0):
        raise ValueError(f"track segment {seg!r}: length must not be negative and radius must be positive")
    if abs(vals[-2]) > 40 or abs(vals[-1]) > 45:
        raise ValueError(f"track segment {seg!r}: grade must be within ±40% and bank within ±45°")
    return (seg[0], *vals)


@dataclass
class Track:
    name: str
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray | None = None
    bank: np.ndarray | None = None  # rad, positive raises the outside of a left turn
    width: float = 12.0  # the road's width where no edges are given, otherwise its typical width
    closed: bool = True
    meta: dict = field(default_factory=dict)
    edge_left: np.ndarray | None = None  # m from the centreline to the left edge of the road, at every point
    edge_right: np.ndarray | None = None  # m from the centreline to the right edge
    kerb_left: np.ndarray | None = None  # m, width of the kerb beyond the left edge (0 where there is none)
    kerb_right: np.ndarray | None = None

    @classmethod
    def from_segments(cls, name: str, segments: list, ds: float = 1.0, closed: bool = True, width: float = 12.0) -> "Track":
        """Build a centreline from straight and corner segments.

        A segment is ``("straight", length[, grade_pct[, bank_deg]])`` or ``("corner", radius, angle_deg[, grade_pct[,
        bank_deg]])``, or the same as a dict (``{"type": "corner", "radius": 40, "angle": 90, "grade": 3, "bank": 5}``).
        Positive corner angle turns left. Grade is in percent (+ climbs). Bank on a corner is in degrees, positive tilting the
        road into the turn; on a straight, positive raises the right-hand edge. Elevation on a closed track that does not
        come back to its start is spread evenly over the lap, with a warning.
        """
        segs = [segment_tuple(sg) for sg in segments]
        x, y, z, bk, h = [0.0], [0.0], [0.0], [None], 0.0
        for sg in segs:
            if sg[0] == "straight":
                length, grade, bank = sg[1], sg[2], sg[3]
                n = max(int(np.ceil(length / ds)), 1)
                for _ in range(n):
                    x.append(x[-1] + length / n * np.cos(h))
                    y.append(y[-1] + length / n * np.sin(h))
                    z.append(z[-1] + length / n * grade / 100)
                    bk.append(bank)
            else:
                R, ang, grade = float(sg[1]), np.radians(sg[2]), sg[3]
                bank = sg[4] * (1.0 if ang >= 0 else -1.0)  # into the turn -> track convention (+ raises the right edge)
                length = R * abs(ang)
                n = max(int(np.ceil(length / ds)), 1)
                dh = ang / n
                for _ in range(n):
                    h += dh / 2
                    step = 2 * R * np.sin(abs(dh) / 2)
                    x.append(x[-1] + step * np.cos(h))
                    y.append(y[-1] + step * np.sin(h))
                    z.append(z[-1] + length / n * grade / 100)
                    bk.append(bank)
                    h += dh / 2
        bk[0] = bk[1] if len(bk) > 1 else 0.0
        x, y, z, bk = np.array(x), np.array(y), np.array(z), np.array(bk, float)
        meta = {"segments": [list(sg) for sg in segs]}
        warnings = []
        if closed and np.hypot(x[-1] - x[0], y[-1] - y[0]) < ds * 0.6:
            if abs(z[-1] - z[0]) > 0.01:
                L = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
                warnings.append(f"The climbs and descents end {z[-1] - z[0]:+.1f} m from the start height; the difference is "
                                "spread evenly over the lap so the track closes.")
                z = z - (z[-1] - z[0]) * L / max(L[-1], 1e-9)
            x, y, z, bk = x[:-1], y[:-1], z[:-1], bk[:-1]
        if warnings:
            meta["warnings"] = warnings
        hilly = bool(np.any(np.abs(z) > 1e-9))
        banked = bool(np.any(bk != 0))
        return cls(name, x, y, z if hilly else None, np.radians(bk) if banked else None, closed=closed, width=width, meta=meta)

    def resampled(self, ds: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Arc length, curvature, grade, banking and (x, y) at a uniform spacing."""
        x, y = self.x, self.y
        z = self.z if self.z is not None else np.zeros_like(x)
        b = self.bank if self.bank is not None else np.zeros_like(x)
        if self.closed:
            x, y, z, b = (np.append(a, a[0]) for a in (x, y, z, b))
        seg = np.hypot(np.diff(x), np.diff(y))
        s = np.concatenate([[0.0], np.cumsum(seg)])
        L = s[-1]
        n = max(int(round(L / ds)), 8)
        su = np.linspace(0.0, L, n + (0 if self.closed else 1), endpoint=not self.closed)
        xu, yu, zu, bu = (np.interp(su, s, a) for a in (x, y, z, b))
        # curvature from a periodic/central-difference of heading, lightly smoothed
        if self.closed:
            dx = (np.roll(xu, -1) - np.roll(xu, 1)) / 2
            dy = (np.roll(yu, -1) - np.roll(yu, 1)) / 2
            hd = np.unwrap(np.arctan2(dy, dx))
            dh = (np.roll(hd, -1) - np.roll(hd, 1))
            dh = (dh + np.pi) % (2 * np.pi) - np.pi
            kappa = dh / (2 * (L / len(su)))
            k = np.ones(3) / 3
            kappa = np.convolve(np.concatenate([kappa[-1:], kappa, kappa[:1]]), k, "valid")
            grade = (np.roll(zu, -1) - np.roll(zu, 1)) / (2 * (L / len(su)))
        else:
            hd = np.unwrap(np.arctan2(np.gradient(yu), np.gradient(xu)))
            kappa = np.gradient(hd, su)
            grade = np.gradient(zu, su)
        return su, kappa, grade, bu, np.stack([xu, yu], 1)

    @property
    def length(self) -> float:
        x, y = (np.append(self.x, self.x[0]), np.append(self.y, self.y[0])) if self.closed else (self.x, self.y)
        return float(np.hypot(np.diff(x), np.diff(y)).sum())

    def to_dict(self) -> dict:
        out = {"name": self.name, "x": self.x.tolist(), "y": self.y.tolist(),
               "z": None if self.z is None else self.z.tolist(), "bank": None if self.bank is None else self.bank.tolist(),
               "width": self.width, "closed": self.closed, "meta": self.meta}
        for k in ("edge_left", "edge_right", "kerb_left", "kerb_right"):
            a = getattr(self, k)
            if a is not None:
                out[k] = np.asarray(a, float).tolist()
        return out


def skidpad(radius: float = 30.0) -> Track:
    return Track.from_segments(f"Skidpad R{radius:g}", [("corner", radius, 360.0)], ds=0.5)


def oval(straight: float = 400.0, radius: float = 120.0) -> Track:
    return Track.from_segments("Oval", [("straight", straight), ("corner", radius, 180), ("straight", straight), ("corner", radius, 180)])


def closed_circuit(name: str, segments: list, free: tuple = (0, 2), ds: float = 1.0) -> Track:
    """Close a segment list exactly by solving the lengths of two non-parallel straights.

    Corner angles must sum to +/-360 degrees. ``free`` are indices of the two
    straights whose lengths are adjusted.
    """
    segs = [list(segment_tuple(sg)) for sg in segments]
    total = sum(sg[2] for sg in segs if sg[0] == "corner")
    if abs(abs(total) - 360.0) > 1e-6:
        raise ValueError(f"corner angles sum to {total} deg; a closed circuit needs +/-360")

    def end_point(sg_list):
        t = Track.from_segments("tmp", [tuple(x) for x in sg_list], ds=ds, closed=False)
        return np.array([t.x[-1], t.y[-1]])

    for sg in (segs[free[0]], segs[free[1]]):
        if sg[0] != "straight":
            raise ValueError("free segments must be straights")
    # the end point is affine in the two free lengths: solve the 2x2 system exactly
    base = [list(sg) for sg in segs]
    base[free[0]][1] = base[free[1]][1] = 0.0
    p0 = end_point(base)
    cols = []
    for f in free:
        b = [list(sg) for sg in base]
        b[f][1] = 100.0
        cols.append((end_point(b) - p0) / 100.0)
    L = np.linalg.solve(np.array(cols).T, -p0)
    if np.any(L < 5.0):
        raise ValueError(f"closure needs straights of {L.round(1)} m; choose other free segments")
    segs[free[0]][1], segs[free[1]][1] = float(L[0]), float(L[1])
    t = Track.from_segments(name, [tuple(x) for x in segs], ds=ds, closed=True)
    t.meta["closure_error_m"] = float(np.hypot(*end_point(segs)))
    return t


def auto_free(segments: list) -> tuple[int, int]:
    """Two straights whose lengths can close a loop: the first pair far from parallel (and not too short)."""
    segs = [segment_tuple(sg) for sg in segments]
    heads, h = [], 0.0
    for i, sg in enumerate(segs):
        if sg[0] == "straight":
            heads.append((i, h))
        else:
            h += np.radians(sg[2])
    best = None
    for k, (i, hi) in enumerate(heads):
        for j, hj in heads[k + 1:]:
            q = abs(np.sin(hi - hj))
            if q > 0.5:
                return (i, j)
            if best is None or q > best[0]:
                best = (q, (i, j))
    if best is None or best[0] < 0.05:
        raise ValueError("closing the loop needs two straights that are not parallel")
    return best[1]


def handling_circuit() -> Track:
    """A generic handling circuit built from standard segments (an original layout)."""
    segs = [("straight", 500), ("corner", 35, 90), ("straight", 150), ("corner", 80, 60), ("corner", 80, -60),
            ("straight", 220), ("corner", 25, 120), ("straight", 120), ("corner", 150, 45), ("straight", 260),
            ("corner", 45, 90), ("straight", 90), ("corner", 60, -45), ("corner", 40, 60), ("straight", 80)]
    return closed_circuit("Veltr handling circuit", segs, free=(2, 7))


def nordschleife() -> Track:
    """The Nürburgring Nordschleife (built by tools/build_nordschleife.py).

    The layout is the OpenStreetMap centreline moved onto the middle of the road as surveyed in the 2023 aerial photos
    of Rhineland-Palatinate; the width, the kerbs and the banking are measured from those photos and the 1 m lidar
    terrain model, and so is the elevation profile. ``meta`` carries the named sections, the checks against the
    published figures, what is measured and what is estimated, and the data attributions.
    """
    import json
    import os
    with open(os.path.join(os.path.dirname(__file__), "tracks", "nordschleife.json"), encoding="utf-8") as f:
        d = json.load(f)
    arr = lambda k: np.asarray(d[k], float) if d.get(k) is not None else None
    bank = arr("bank_deg")
    t = Track(d["name"], arr("x"), arr("y"), arr("z"), None if bank is None else np.radians(bank),
              width=float(d["width_m"]), closed=True, edge_left=arr("edge_left"), edge_right=arr("edge_right"),
              kerb_left=arr("kerb_left"), kerb_right=arr("kerb_right"))
    t.meta.update({k: d[k] for k in ("sections", "kerbs", "checks", "accuracy", "attribution", "description", "z_base_m")
                   if k in d})
    t.meta["source"] = d.get("source", "")
    if d.get("vertical_curve_m"):
        t.meta["vertical_curve_m"] = float(d["vertical_curve_m"])
    if d.get("estimated"):
        t.meta["estimated"] = d["estimated"]
    ter = os.path.join(os.path.dirname(__file__), "tracks", "nordschleife_terrain.json")
    if os.path.exists(ter):
        t.meta["terrain_file"] = ter
    return t


TRACKS = {"skidpad": skidpad, "oval": oval, "handling": handling_circuit, "nordschleife": nordschleife}


@dataclass
class LapResult:
    lap_time: float
    s: np.ndarray
    v: np.ndarray
    ax: np.ndarray
    ay: np.ndarray
    gear: np.ndarray
    throttle: np.ndarray
    brake: np.ndarray
    xy: np.ndarray
    limit: np.ndarray  # 0 corner, 1 traction/power, 2 braking
    summary: dict
    assumptions: list

    def to_dict(self, every: int = 1) -> dict:
        sl = slice(None, None, every)
        return {"lap_time": self.lap_time, "s": self.s[sl].tolist(), "v": self.v[sl].tolist(), "ax": self.ax[sl].tolist(),
                "ay": self.ay[sl].tolist(), "gear": self.gear[sl].tolist(), "throttle": self.throttle[sl].tolist(),
                "brake": self.brake[sl].tolist(), "xy": self.xy[sl].tolist(), "limit": self.limit[sl].tolist(),
                "summary": self.summary, "assumptions": self.assumptions}


def _ggv(vehicle: Vehicle, vmax: float, rho: float, n: int = 40) -> dict:
    v = np.linspace(1.0, vmax, n)
    ay = np.array([vehicle.max_lateral_accel(x, rho) for x in v])
    ax_t = np.array([vehicle.max_longitudinal_accel(x, False, rho) for x in v])
    ax_b = np.array([vehicle.max_longitudinal_accel(x, True, rho) for x in v])
    Rw = vehicle.wheel_radius()
    env = vehicle.powertrain.wheel_force_envelope(v, Rw)
    res = np.array([vehicle.resistive_force(x, rho) for x in v])
    return {"v": v, "ay": ay, "ax_traction": ax_t, "ax_brake": ax_b, "F_drive": env["max_force"], "gear": env["gear"],
            "F_resist": res}


def simulate_lap(vehicle: Vehicle, track: Track, ds: float = 2.0, rho: float = 1.204, v_start: float | None = None,
                 vmax: float = 110.0) -> LapResult:
    s, kappa, grade, bank, xy = track.resampled(ds)
    n = len(s)
    step = s[1] - s[0]
    vmax = min(vmax, vehicle.powertrain.top_speed_by_gearing(vehicle.wheel_radius()) * 1.02)
    T = _ggv(vehicle, vmax, rho)
    m = vehicle.mass

    def gg(v, key):
        return np.interp(v, T["v"], T[key])

    # 1) cornering limit: the highest speed the car can hold through the corner. Banking adds g*sin(bank) to the
    #    lateral acceleration available; holding speed also needs longitudinal tyre force against drag and gradient,
    #    which the friction ellipse takes from the lateral capacity (otherwise the speed would chatter at the limit).
    vc = np.full(n, vmax)
    ak = np.abs(kappa)
    slope = np.sin(np.arctan(grade))
    bank_ay = G * np.sin(bank) * np.sign(kappa)
    for i in range(n):
        if ak[i] < 1e-5:
            continue
        lo, hi = 0.5, vmax
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            hold = max(gg(mid, "F_resist") / m + G * slope[i], 0.0)
            r = min(hold / max(gg(mid, "ax_traction"), 1e-6), 1.0)
            cap = gg(mid, "ay") * np.sqrt(1.0 - r * r) + bank_ay[i]
            lo, hi = (mid, hi) if mid * mid * ak[i] <= cap else (lo, mid)
        vc[i] = lo

    def ell(v, i):
        ay_tyre = max(v * v * ak[i] - bank_ay[i], 0.0)  # lateral acceleration the tyres must provide
        r = np.clip(ay_tyre / max(gg(v, "ay"), 1e-6), 0.0, 1.0)
        return np.sqrt(1.0 - r * r)

    def accel(v, i):
        f_tire = m * gg(v, "ax_traction") * ell(v, i)
        f = min(f_tire, gg(v, "F_drive"))
        return (f - gg(v, "F_resist") - m * G * np.sin(np.arctan(grade[i]))) / m

    def decel(v, i):
        return (m * gg(v, "ax_brake") * ell(v, i) + gg(v, "F_resist") + m * G * np.sin(np.arctan(grade[i]))) / m

    # 2) forward / 3) backward passes; closed tracks start at the slowest apex and wrap twice
    i0 = int(np.argmin(vc)) if track.closed else 0
    order = (np.arange(n) + i0) % n if track.closed else np.arange(n)
    vf = vc.copy()
    v = vc[i0] if v_start is None or track.closed else v_start
    reps = 2 if track.closed else 1
    for rep in range(reps):  # the second lap removes the dependence on the start condition
        for i in order:
            v = min(v, vc[i])
            vf[i] = v
            v = np.sqrt(max(v * v + 2 * accel(v, i) * step, 0.25))
    vb = vf.copy()
    v = vb[order[-1]]
    for rep in range(reps):
        for i in order[::-1]:
            v = min(v, vf[i])
            vb[i] = v
            d = decel(v, i)
            v = np.sqrt(v * v + 2 * d * step)
    vel = np.minimum(vf, vb)
    # 4) derived channels
    vn = np.roll(vel, -1) if track.closed else np.append(vel[1:], vel[-1])
    ax = (vn * vn - vel * vel) / (2 * step)
    ay = vel * vel * kappa
    dt = 2 * step / (vel + vn)
    if not track.closed:
        dt[-1] = 0.0
    lap_time = float(dt.sum())
    gear = np.interp(vel, T["v"], T["gear"]).round().astype(int)
    drive = np.array([gg(vel[i], "F_drive") for i in range(n)])
    need = m * np.maximum(ax, 0) + np.array([gg(vel[i], "F_resist") for i in range(n)])
    throttle = np.clip(need / np.maximum(drive, 1.0), 0, 1) * (ax > -0.05)
    brake = (ax < -0.05 - np.array([gg(vel[i], "F_resist") for i in range(n)]) / m).astype(float)
    limit = np.where(np.isclose(vel, vc, rtol=1e-3), 0, np.where(ax >= 0, 1, 2))
    P_drive = np.clip(need, 0, None) * vel * (ax >= 0)
    energy = float((P_drive * dt).sum())
    summary = {
        "lap_time": lap_time, "length": float(s[-1] + (step if track.closed else 0)), "v_max": float(vel.max()),
        "v_min": float(vel.min()), "v_mean": float((s[-1] + step) / lap_time) if lap_time > 0 else None,
        "ay_max_g": float(np.abs(ay).max() / G), "ax_max_g": float(ax.max() / G), "ax_min_g": float(ax.min() / G),
        "full_throttle_fraction": float((dt * (throttle > 0.98)).sum() / lap_time),
        "braking_fraction": float((dt * brake).sum() / lap_time), "drive_energy_kJ": energy / 1e3,
        "ggv": {k: np.asarray(v).tolist() for k, v in T.items()},
    }
    assumptions = [
        "Quasi-steady state: no yaw/roll transients, tyre relaxation or suspension dynamics.",
        "Racing line = track centreline as given.",
        "Friction ellipse between lateral and longitudinal axle capacity (not the full combined-slip model).",
        "Fixed brake bias; aero coefficients at nominal ride height.",
    ]
    return LapResult(lap_time, s, vel, ax, ay, gear, throttle, brake, xy, limit, summary, assumptions)
