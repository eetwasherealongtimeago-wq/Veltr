"""3D suspension kinematics: double wishbone and MacPherson strut.

The upright is a rigid body whose pose (translation + rotation vector) is
solved from the linkage constraints with Newton's method, continued step by
step over wheel travel and steering rack travel. Geometry is in the vehicle
frame (x rearward from the nose, y to the driver's right, z up, ground at z = 0), metres.
The modelled corner has y > 0; ``Hardpoints.mirrored()`` gives the opposite side.

Outputs per state: camber, toe, caster, kingpin inclination, scrub radius,
mechanical trail, track change, wheel-centre path, spring length (motion
ratio), front-view instant centre and roll-centre height, side-view
instant-centre angle (anti-dive / anti-squat), and bump steer.

Sign conventions:
    camber   negative = wheel top leaning inboard
    toe      positive = toe-in (wheel front pointing to the centreline)
    caster   positive = kingpin top leaning rearward
    KPI      positive = kingpin top leaning inboard
    scrub    positive = contact patch outboard of the kingpin ground point
    trail    positive = kingpin ground point ahead of the contact patch
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def _rotvec(r):
    th = np.linalg.norm(r)
    if th < 1e-14:
        K = np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])
        return np.eye(3) + K
    k = r / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def _rot_about_axis(p, a, b, ang):
    """Rotate point p about the axis through a and b by ang (rad)."""
    k = (b - a) / np.linalg.norm(b - a)
    return a + _rotvec(k * ang) @ (p - a)


@dataclass
class Hardpoints:
    """Corner hardpoints (metres, vehicle frame: x rearward, y right, z up). Right-hand corner by default (y > 0)."""
    kind: str = "double_wishbone"  # double_wishbone | macpherson
    lca_front: tuple = (-0.10, 0.35, 0.18)
    lca_rear: tuple = (0.20, 0.35, 0.18)
    lca_outer: tuple = (0.0, 0.72, 0.15)
    uca_front: tuple = (-0.05, 0.42, 0.42)  # double wishbone only
    uca_rear: tuple = (0.20, 0.42, 0.42)
    uca_outer: tuple = (0.02, 0.68, 0.46)
    strut_top: tuple = (0.03, 0.58, 0.70)  # MacPherson top mount (body)
    strut_lower: tuple = (0.01, 0.66, 0.30)  # a second point on the strut axis, fixed to the upright
    tie_inner: tuple = (0.12, 0.38, 0.22)
    tie_outer: tuple = (0.13, 0.70, 0.20)
    wheel_center: tuple = (0.0, 0.78, 0.31)
    spindle: tuple = (0.0, 0.70, 0.31)  # point on the spin axis, inboard of the wheel centre
    spring_body: tuple = (0.05, 0.50, 0.62)
    spring_arm: tuple = (0.05, 0.55, 0.19)  # on the LCA (double wishbone) or upright (MacPherson)
    tire_radius: float = 0.31

    def arrays(self) -> dict:
        return {k: np.asarray(v, float) for k, v in self.__dict__.items() if isinstance(v, tuple)}

    def mirrored(self) -> "Hardpoints":
        d = {}
        for k, v in self.__dict__.items():
            d[k] = (v[0], -v[1], v[2]) if isinstance(v, tuple) else v
        return Hardpoints(**d)


@dataclass
class KinematicState:
    travel: float
    rack: float
    camber_deg: float
    toe_deg: float
    caster_deg: float
    kpi_deg: float
    scrub_radius: float
    mechanical_trail: float
    wheel_center: list
    contact_patch: list
    spring_length: float
    roll_center_height: float | None
    front_ic: list | None
    side_ic_angle_deg: float | None


@dataclass
class KinematicsResult:
    states: list
    summary: dict
    assumptions: list = field(default_factory=list)

    def series(self, key: str) -> np.ndarray:
        return np.array([getattr(s, key) for s in self.states], float)


class CornerKinematics:
    def __init__(self, hp: Hardpoints):
        self.hp = hp
        self.P = hp.arrays()
        P = self.P
        self.side = 1.0 if P["wheel_center"][1] > 0 else -1.0
        self.c0 = P["wheel_center"].copy()
        up_names = ["lca_outer", "tie_outer", "wheel_center", "spindle"]
        up_names += ["uca_outer"] if hp.kind == "double_wishbone" else ["strut_lower", "spring_arm"]
        self.up0 = {n: P[n] for n in up_names}
        self.L_tie = np.linalg.norm(P["tie_outer"] - P["tie_inner"])
        if hp.kind == "double_wishbone":
            self.L_uf = np.linalg.norm(P["uca_outer"] - P["uca_front"])
            self.L_ur = np.linalg.norm(P["uca_outer"] - P["uca_rear"])
            # strut axis unit vector fixed in the upright (MacPherson); unused here
        self.x = np.zeros(7)  # [theta_lca, tx, ty, tz, rx, ry, rz]

    # ------------------------------------------------------------- pose
    def _pose(self, x):
        R = _rotvec(x[4:7])
        t = x[1:4]
        return {n: self.c0 + R @ (p - self.c0) + t for n, p in self.up0.items()}, R

    def _lca_point(self, p0, th):
        return _rot_about_axis(p0, self.P["lca_front"], self.P["lca_rear"], th)

    def _residual(self, x, travel, rack):
        P = self.P
        up, R = self._pose(x)
        r = np.zeros(7)
        r[0:3] = up["lca_outer"] - self._lca_point(P["lca_outer"], x[0])
        if self.hp.kind == "double_wishbone":
            r[3] = np.linalg.norm(up["uca_outer"] - P["uca_front"]) - self.L_uf
            r[4] = np.linalg.norm(up["uca_outer"] - P["uca_rear"]) - self.L_ur
        else:
            # strut top mount lies on the strut axis (a line fixed in the upright)
            a = up["strut_lower"]
            u = R @ (P["strut_top"] - P["strut_lower"])
            u /= np.linalg.norm(u)
            d = P["strut_top"] - a
            perp = d - u * (d @ u)
            # two independent components of the perpendicular offset
            e1 = np.cross(u, [1.0, 0.0, 0.0])
            if np.linalg.norm(e1) < 0.3:
                e1 = np.cross(u, [0.0, 1.0, 0.0])
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(u, e1)
            r[3], r[4] = perp @ e1, perp @ e2
        ti = P["tie_inner"] + np.array([0.0, rack, 0.0])
        r[5] = np.linalg.norm(up["tie_outer"] - ti) - self.L_tie
        r[6] = up["wheel_center"][2] - (self.c0[2] + travel)
        return r

    def solve(self, travel: float, rack: float = 0.0, x0=None, tol: float = 1e-11, max_iter: int = 50):
        x = (self.x if x0 is None else x0).copy()
        for _ in range(max_iter):
            r = self._residual(x, travel, rack)
            if np.max(np.abs(r)) < tol:
                break
            J = np.zeros((7, 7))
            h = 1e-7
            for j in range(7):
                xp = x.copy()
                xp[j] += h
                J[:, j] = (self._residual(xp, travel, rack) - r) / h
            dx = np.linalg.lstsq(J, -r, rcond=None)[0]
            step = 1.0
            while step > 1e-4:
                xn = x + step * dx
                if np.max(np.abs(self._residual(xn, travel, rack))) < np.max(np.abs(r)) or step < 2e-4:
                    break
                step *= 0.5
            x = xn
        else:
            raise RuntimeError(f"kinematics did not converge at travel={travel:.4f} m, rack={rack:.4f} m "
                               "(linkage may bind: check hardpoints and travel range)")
        self.x = x
        return x

    # ------------------------------------------------------------- measures
    def _state(self, x, travel, rack, dx_pair=None) -> KinematicState:
        P, s = self.P, self.side
        up, R = self._pose(x)
        n = up["wheel_center"] - up["spindle"]
        n /= np.linalg.norm(n)  # outward spin axis
        camber = -np.degrees(np.arcsin(np.clip(n[2], -1, 1)))
        toe = np.degrees(np.arctan2(-n[0], abs(n[1])))
        if self.hp.kind == "double_wishbone":
            k_top = up["uca_outer"]
        else:
            k_top = P["strut_top"]
        k_bot = up["lca_outer"]
        k = k_top - k_bot
        k /= np.linalg.norm(k)
        caster = np.degrees(np.arctan2(k[0], k[2]))
        kpi = np.degrees(np.arctan2(-s * k[1], k[2]))
        # contact patch: wheel centre down the wheel plane by the tyre radius
        zdir = np.array([0.0, 0.0, 1.0]) - n * n[2]
        zdir /= np.linalg.norm(zdir)
        cp = up["wheel_center"] - self.hp.tire_radius * zdir
        # kingpin axis ground intersection (ground follows the contact patch height)
        tg = (cp[2] - k_bot[2]) / k[2]
        kg = k_bot + tg * k
        scrub = s * (cp[1] - kg[1])
        trail = cp[0] - kg[0]
        if self.hp.kind == "double_wishbone":
            spring_arm = self._lca_point(P["spring_arm"], x[0])
        else:
            spring_arm = up["spring_arm"]
        spring_len = float(np.linalg.norm(P["spring_body"] - spring_arm))
        rc_h, fic, side_ang = None, None, None
        if dx_pair is not None:
            fic, rc_h = self._front_ic(dx_pair, cp)
            side_ang = self._side_angle(dx_pair)
        return KinematicState(travel, rack, float(camber), float(toe), float(caster), float(kpi), float(scrub),
                              float(trail), up["wheel_center"].tolist(), cp.tolist(), spring_len, rc_h, fic, side_ang)

    def _points_pair(self, travel, rack, h=1e-4):
        xa = self.solve(travel - h, rack, self.x.copy())
        pa, _ = self._pose(xa)
        xb = self.solve(travel + h, rack, xa.copy())
        pb, _ = self._pose(xb)
        self.solve(travel, rack, xb.copy())
        return pa, pb

    def _front_ic(self, pair, cp):
        """Front-view (y-z) instant centre of the upright and the resulting roll-centre height."""
        pa, pb = pair
        A, b = [], []
        for nme in ("wheel_center", "lca_outer", "tie_outer"):
            p = 0.5 * (pa[nme] + pb[nme])
            d = pb[nme] - pa[nme]
            # planar rigid motion: d_y = -w (p_z - c_z), d_z = w (p_y - c_y); unknowns (w, w c_y, w c_z)
            A.append([-p[2], 0.0, 1.0]); b.append(d[1])
            A.append([p[1], -1.0, 0.0]); b.append(d[2])
        sol = np.linalg.lstsq(np.array(A), np.array(b), rcond=None)[0]
        w = sol[0]
        if abs(w) < 1e-10:  # pure translation: instant centre at infinity
            dvec = pb["wheel_center"] - pa["wheel_center"]
            direction = np.array([-dvec[2], dvec[1]])  # perpendicular to motion in (y, z)
            ic = None
        else:
            ic = np.array([sol[1] / w, sol[2] / w])
            direction = ic - cp[1:3]
        # roll centre: line from the contact patch through the IC, at the vehicle centreline y = 0
        if abs(direction[0]) < 1e-12:
            return (None if ic is None else ic.tolist()), None
        t = (0.0 - cp[1]) / direction[0]
        rc = cp[2] + t * direction[1]
        return (None if ic is None else [float(ic[0]), float(ic[1])]), float(rc)

    def _side_angle(self, pair):
        """Side-view path angle of the contact patch: atan(dx/dz) (deg). Anti-dive uses this."""
        pa, pb = pair
        d = pb["wheel_center"] - pa["wheel_center"]
        return float(np.degrees(np.arctan2(d[0], d[2])))

    # ------------------------------------------------------------- sweeps
    def sweep(self, travels, rack: float = 0.0) -> KinematicsResult:
        travels = np.asarray(travels, float)
        order = np.argsort(np.abs(travels))
        states = [None] * len(travels)
        self.x = np.zeros(7)
        self.solve(0.0, rack)
        x_static = self.x.copy()
        # continue outward from the static position in both directions
        for sign in (1, -1):
            self.x = x_static.copy()
            idx = [i for i in order if (travels[i] >= 0 if sign > 0 else travels[i] < 0)]
            idx.sort(key=lambda i: abs(travels[i]))
            for i in idx:
                self.solve(travels[i], rack)
                pair = self._points_pair(travels[i], rack)
                states[i] = self._state(self.x, travels[i], rack, pair)
        res = KinematicsResult(states, {})
        res.summary = self._summary(res)
        res.assumptions = ["Rigid links and ideal ball joints (no bushing compliance).",
                           "Contact patch from the unloaded tyre radius in the wheel plane.",
                           "Roll centre from the front-view instant centre assuming a symmetric opposite corner."]
        return res

    def steer_sweep(self, racks, travel: float = 0.0) -> list[KinematicState]:
        out = []
        self.x = np.zeros(7)
        self.solve(travel, 0.0)
        xs = self.x.copy()
        for sign in (1, -1):
            self.x = xs.copy()
            for r in sorted([r for r in racks if (r >= 0) == (sign > 0)], key=abs):
                self.solve(travel, r)
                out.append(self._state(self.x, travel, r))
        out.sort(key=lambda s: s.rack)
        return out

    def _summary(self, res: KinematicsResult) -> dict:
        tr = res.series("travel")
        i0 = int(np.argmin(np.abs(tr)))
        s0 = res.states[i0]

        def slope(key, scale=1.0):
            y = res.series(key)
            m = np.abs(tr) <= 0.02 + 1e-12
            if m.sum() < 2:
                m = np.argsort(np.abs(tr))[:3]
            return float(np.polyfit(tr[m], y[m], 1)[0] * scale)

        sl = res.series("spring_length")
        mr = -np.gradient(sl, tr)
        track = np.array([s.contact_patch[1] for s in res.states])
        return {
            "static": s0.__dict__,
            "camber_gain_deg_per_m": slope("camber_deg"),
            "bump_steer_deg_per_m": slope("toe_deg"),
            "motion_ratio": float(mr[i0]),
            "roll_center_height": s0.roll_center_height,
            "half_track_change_per_m": float(np.polyfit(tr, track, 1)[0]) * self.side,
            "side_view_angle_deg": s0.side_ic_angle_deg,
        }


def anti_dive_percent(side_angle_deg: float, wheelbase: float, cg_height: float, front_brake_fraction: float) -> float:
    """Anti-dive (outboard brakes): tan(theta) * (L / h) * front brake fraction * 100.

    theta is the side-view path angle of the wheel (rearward motion in bump
    is positive in this frame, which gives anti-dive at the front).
    """
    return float(np.tan(np.radians(side_angle_deg)) * wheelbase / cg_height * front_brake_fraction * 100.0)


def anti_squat_percent(side_angle_deg: float, wheelbase: float, cg_height: float) -> float:
    """Anti-squat for a driven rear axle with outboard drive (independent suspension)."""
    return float(-np.tan(np.radians(side_angle_deg)) * wheelbase / cg_height * 100.0)


def ackermann_percent(states_ypos: list, states_yneg: list, wheelbase: float, track: float) -> list[dict]:
    """Ackermann percentage for matching rack positions of the y > 0 corner and its mirror (y < 0).

    Steer angles are taken from the toe change; positive rack turns toward +y,
    which makes the y > 0 corner the inner wheel.
    """
    out = []
    for sl, sr in zip(states_ypos, states_yneg):
        dl, dr = -sl.toe_deg, sr.toe_deg  # steer angle (positive = turning toward +y) from toe change
        inner, outer = (dl, dr) if sl.rack > 0 else (dr, dl)
        if abs(outer) < 0.5:
            continue
        o = np.radians(abs(outer))
        ideal_inner = np.degrees(np.arctan(1.0 / (1.0 / np.tan(o) - track / wheelbase)))
        pct = (abs(inner) - abs(outer)) / (ideal_inner - abs(outer)) * 100.0 if ideal_inner > abs(outer) else None
        out.append({"rack": sl.rack, "inner_deg": abs(inner), "outer_deg": abs(outer), "ideal_inner_deg": ideal_inner,
                    "ackermann_percent": pct})
    return out
