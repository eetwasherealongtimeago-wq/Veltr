"""Vehicle definition shared by the lap simulator, analytics and the Virtual Proving Ground."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .powertrain import Powertrain
from .tire import MagicFormulaTire

G = 9.80665


@dataclass
class AeroMap:
    """Aerodynamic coefficients vs front/rear ride height and yaw.

    Each sample carries its source (simulation id, solver, fidelity) so the
    analytics layer can show where a number came from. Between samples the map
    interpolates linearly (Delaunay) or by RBF. Queries outside the sampled
    range are clamped to its boundary and flagged, never extrapolated.
    """
    ref_area: float = 2.0
    Cd: float = 0.32
    Cl_front: float = -0.10  # negative = downforce
    Cl_rear: float = -0.12
    Cs_per_deg: float = 0.03  # side-force slope with yaw
    samples: list = field(default_factory=list)  # dicts: rh_front, rh_rear, yaw, Cd, Cl_front, Cl_rear, source
    rh_front_nominal: float = 0.10
    rh_rear_nominal: float = 0.12

    def _interp(self, key, q):
        pts = np.array([[s["rh_front"], s["rh_rear"], s.get("yaw", 0.0)] for s in self.samples], float)
        val = np.array([s[key] for s in self.samples], float)
        active = [i for i in range(3) if np.ptp(pts[:, i]) > 1e-9]
        if not active:
            return float(val.mean()), False
        lo, hi = pts[:, active].min(0), pts[:, active].max(0)
        x = np.asarray(q, float)[active]
        clamped = bool(np.any(x < lo - 1e-12) or np.any(x > hi + 1e-12))
        x = np.clip(x, lo, hi)
        P = (pts[:, active] - lo) / np.where(hi > lo, hi - lo, 1.0)
        xq = (x - lo) / np.where(hi > lo, hi - lo, 1.0)
        if len(active) == 1:
            o = np.argsort(P[:, 0])
            return float(np.interp(xq[0], P[o, 0], val[o])), clamped
        try:
            from scipy.interpolate import LinearNDInterpolator
            f = LinearNDInterpolator(P, val)
            v = float(f(xq[None, :])[0])
            if np.isfinite(v):
                return v, clamped
        except Exception:
            pass
        d = np.linalg.norm(P - xq, axis=1)
        w = 1 / np.maximum(d, 1e-9) ** 2
        return float((w * val).sum() / w.sum()), clamped

    def coefficients(self, rh_front=None, rh_rear=None, yaw_deg: float = 0.0) -> dict:
        rf = self.rh_front_nominal if rh_front is None else rh_front
        rr = self.rh_rear_nominal if rh_rear is None else rh_rear
        if len(self.samples) >= 2:
            out, flag = {}, False
            for k in ("Cd", "Cl_front", "Cl_rear"):
                out[k], c = self._interp(k, (rf, rr, yaw_deg))
                flag |= c
            out["clamped"] = flag
        else:
            out = {"Cd": self.Cd, "Cl_front": self.Cl_front, "Cl_rear": self.Cl_rear, "clamped": False}
        out["Cs"] = self.Cs_per_deg * yaw_deg
        out["Cl"] = out["Cl_front"] + out["Cl_rear"]
        return out

    def forces(self, speed: float, rho: float = 1.204, **kw) -> dict:
        c = self.coefficients(**kw)
        q = 0.5 * rho * speed * speed * self.ref_area
        return {"drag": c["Cd"] * q, "downforce_front": -c["Cl_front"] * q, "downforce_rear": -c["Cl_rear"] * q,
                "side": c["Cs"] * q, "coefficients": c}


@dataclass
class Vehicle:
    name: str = "Concept car"
    mass: float = 1350.0  # kg with driver
    weight_front: float = 0.47  # static front axle fraction
    cg_height: float = 0.45
    wheelbase: float = 2.70
    track_front: float = 1.60
    track_rear: float = 1.58
    inertia: tuple = (500.0, 1900.0, 2100.0)  # Ixx, Iyy, Izz kg m^2
    roll_stiffness_front: float = 0.55  # fraction of total roll stiffness at the front axle
    roll_center_front: float = 0.05
    roll_center_rear: float = 0.08
    wheel_rate_front: float = 32000.0  # N/m per wheel
    wheel_rate_rear: float = 36000.0
    arb_front: float = 600.0  # N m/deg (at the wheels)
    arb_rear: float = 300.0
    damping_ratio: float = 0.35
    unsprung_mass_front: float = 40.0  # kg per corner (wheel, tyre, brake, hub, part of the links)
    unsprung_mass_rear: float = 42.0
    bump_travel_front: float = 0.08  # m of wheel travel to the bump stop from static
    bump_travel_rear: float = 0.09
    max_steer_deg: float = 32.0
    steering_ratio: float = 14.0
    brake_bias_front: float = 0.62
    max_brake_torque: float = 4500.0  # N m total
    tire_front: MagicFormulaTire = field(default_factory=MagicFormulaTire)
    tire_rear: MagicFormulaTire = field(default_factory=MagicFormulaTire)
    powertrain: Powertrain = field(default_factory=Powertrain)
    aero: AeroMap = field(default_factory=AeroMap)
    drag_rolling_coeff: float | None = None  # overrides tyre rolling resistance if set
    notes: str = ""

    # ----------------------------------------------------------------- statics
    @property
    def a(self) -> float:  # CG to front axle
        return self.wheelbase * (1 - self.weight_front)

    @property
    def b(self) -> float:  # CG to rear axle
        return self.wheelbase * self.weight_front

    def static_wheel_loads(self) -> dict:
        W = self.mass * G
        return {"FL": W * self.weight_front / 2, "FR": W * self.weight_front / 2,
                "RL": W * (1 - self.weight_front) / 2, "RR": W * (1 - self.weight_front) / 2}

    def natural_frequencies(self) -> dict:
        ms_f = self.mass * self.weight_front / 2
        ms_r = self.mass * (1 - self.weight_front) / 2
        return {"front_hz": float(np.sqrt(self.wheel_rate_front / ms_f) / (2 * np.pi)),
                "rear_hz": float(np.sqrt(self.wheel_rate_rear / ms_r) / (2 * np.pi))}

    def wheel_radius(self) -> float:
        return float(self.tire_rear.effective_rolling_radius(self.mass * G / 4))

    # ----------------------------------------------------------------- axle limits
    def wheel_loads(self, ax: float, ay: float, speed: float, rho: float = 1.204, rh=None, gz: float = G) -> np.ndarray:
        """Quasi-static wheel loads [FL, FR, RL, RR] for accelerations ax (+ forward), ay (+ left).

        ``gz`` is the acceleration pressing the car onto the road (g on the flat; g cos(grade) on a hill,
        more on a banked turn); ``ax`` and ``ay`` are the accelerations the tyres react, in the road plane.
        """
        W = self.mass * gz
        aero = self.aero.forces(speed, rho, **(rh or {}))
        Ff = W * self.weight_front + aero["downforce_front"] - self.mass * ax * self.cg_height / self.wheelbase
        Fr = W * (1 - self.weight_front) + aero["downforce_rear"] + self.mass * ax * self.cg_height / self.wheelbase
        # lateral transfer: geometric part through the roll centres + elastic part by roll stiffness share
        h_rc = self.roll_center_front * self.b / self.wheelbase + self.roll_center_rear * self.a / self.wheelbase
        elastic = self.mass * ay * (self.cg_height - h_rc)
        dF_f = (self.mass * ay * self.b / self.wheelbase * self.roll_center_front + elastic * self.roll_stiffness_front) / self.track_front
        dF_r = (self.mass * ay * self.a / self.wheelbase * self.roll_center_rear + elastic * (1 - self.roll_stiffness_front)) / self.track_rear
        # positive ay (left turn) loads the right-hand wheels
        return np.array([Ff / 2 - dF_f, Ff / 2 + dF_f, Fr / 2 - dF_r, Fr / 2 + dF_r])

    def max_lateral_accel(self, speed: float, rho: float = 1.204, tol: float = 1e-4) -> float:
        """Steady-state cornering limit: both axles must supply m*ay times their CG share."""
        def ok(ay):
            Fz = np.maximum(self.wheel_loads(0.0, ay, speed, rho), 0.0)
            cap_f = sum(self.tire_front.mu_y(Fz[i]) * Fz[i] for i in (0, 1))
            cap_r = sum(self.tire_rear.mu_y(Fz[i]) * Fz[i] for i in (2, 3))
            need_f = self.mass * ay * self.b / self.wheelbase
            need_r = self.mass * ay * self.a / self.wheelbase
            return cap_f >= need_f and cap_r >= need_r
        lo, hi = 0.0, 6.0 * G
        while hi - lo > tol:
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if ok(mid) else (lo, mid)
        return lo

    def max_longitudinal_accel(self, speed: float, braking: bool, rho: float = 1.204) -> float:
        """Tyre-limited longitudinal acceleration magnitude (no lateral demand)."""
        def cap(ax):
            Fz = np.maximum(self.wheel_loads(ax, 0.0, speed, rho), 0.0)
            muf = [self.tire_front.mu_x(Fz[i]) * Fz[i] for i in (0, 1)]
            mur = [self.tire_rear.mu_x(Fz[i]) * Fz[i] for i in (2, 3)]
            if braking:
                # fixed brake bias: the first axle to lock limits the deceleration
                total = self.mass * abs(ax)
                return min(sum(muf) / max(self.brake_bias_front, 1e-6), sum(mur) / max(1 - self.brake_bias_front, 1e-6)) >= total
            ax_ = self.powertrain.driven_axle
            avail = sum(mur) if ax_ == "rear" else sum(muf) if ax_ == "front" else sum(muf) + sum(mur)
            return avail >= self.mass * ax
        lo, hi = 0.0, 6.0 * G
        sgn = -1.0 if braking else 1.0
        while hi - lo > 1e-4:
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if cap(sgn * mid) else (lo, mid)
        return lo

    def resistive_force(self, speed: float, rho: float = 1.204, grade: float = 0.0) -> float:
        aero = self.aero.forces(speed, rho)
        W = self.mass * G
        if self.drag_rolling_coeff is not None:
            roll = self.drag_rolling_coeff * (W + aero["downforce_front"] + aero["downforce_rear"])
        else:
            loads = self.wheel_loads(0.0, 0.0, speed, rho)
            roll = float(self.tire_front.rolling_resistance(loads[:2], speed).sum() + self.tire_rear.rolling_resistance(loads[2:], speed).sum())
        return float(aero["drag"] + roll + W * np.sin(np.arctan(grade)))

    # ----------------------------------------------------------------- io
    def to_dict(self) -> dict:
        d = asdict(self)
        d["powertrain"] = self.powertrain.to_dict()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Vehicle":
        d = dict(d)
        tf = MagicFormulaTire.from_dict(d.pop("tire_front", {}))
        tr = MagicFormulaTire.from_dict(d.pop("tire_rear", {}))
        pt = Powertrain.from_dict(d.pop("powertrain", {}))
        ae = d.pop("aero", {})
        aero = AeroMap(**{k: v for k, v in ae.items() if k in AeroMap.__dataclass_fields__})
        if "inertia" in d:
            d["inertia"] = tuple(d["inertia"])
        return cls(tire_front=tf, tire_rear=tr, powertrain=pt, aero=aero,
                   **{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
