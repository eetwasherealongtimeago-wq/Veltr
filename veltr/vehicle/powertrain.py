"""Powertrain models: combustion engine or electric motor, gearbox, final drive, differential.

Used by the quasi-steady lap simulator and (ported to TypeScript) by the
Virtual Proving Ground. Torque curves are user data. The defaults are
representative curves, not a specific product.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

RPM_TO_RADS = 2 * np.pi / 60


@dataclass
class Engine:
    """Combustion engine: full-load torque curve vs rpm and an idle/limiter range."""
    rpm: list = field(default_factory=lambda: [1000, 2000, 3000, 4000, 5000, 6000, 7000, 7500])
    torque: list = field(default_factory=lambda: [220, 300, 350, 380, 390, 375, 340, 300])  # N m
    idle_rpm: float = 900.0
    redline_rpm: float = 7500.0
    inertia: float = 0.20  # kg m^2 (crank + flywheel)
    friction_torque: float = 25.0  # N m engine braking at closed throttle (mid range)
    bsfc_g_per_kwh: float = 260.0  # brake-specific fuel consumption (representative, for energy estimates)
    kind: str = "ice"

    def max_torque(self, rpm):
        return np.interp(rpm, self.rpm, self.torque, left=self.torque[0], right=0.0)

    def max_power(self) -> tuple[float, float]:
        r = np.linspace(self.rpm[0], self.redline_rpm, 400)
        P = self.max_torque(r) * r * RPM_TO_RADS
        i = int(np.argmax(P))
        return float(P[i]), float(r[i])

    def drag_torque(self, rpm):
        return self.friction_torque * (0.6 + 0.4 * np.asarray(rpm) / self.redline_rpm)


@dataclass
class ElectricMotor:
    """Electric motor: constant torque to base speed, then constant power, to max speed."""
    peak_torque: float = 400.0  # N m
    peak_power: float = 250e3  # W
    max_rpm: float = 16000.0
    regen_power: float = 120e3  # W
    efficiency: float = 0.92  # average motor+inverter
    inertia: float = 0.05
    kind: str = "ev"

    @property
    def base_rpm(self) -> float:
        return self.peak_power / self.peak_torque / RPM_TO_RADS

    def max_torque(self, rpm):
        rpm = np.maximum(np.asarray(rpm, float), 1.0)
        t = np.minimum(self.peak_torque, self.peak_power / (rpm * RPM_TO_RADS))
        return np.where(rpm <= self.max_rpm, t, 0.0)

    def max_power(self) -> tuple[float, float]:
        return self.peak_power, self.base_rpm

    def drag_torque(self, rpm):
        # regenerative braking available on lift-off (bounded by regen power)
        rpm = np.maximum(np.asarray(rpm, float), 1.0)
        return np.minimum(self.peak_torque * 0.5, self.regen_power / (rpm * RPM_TO_RADS))

    @property
    def redline_rpm(self):
        return self.max_rpm


@dataclass
class Differential:
    kind: str = "open"  # open | locked | lsd (clutch-type, preload + ramp locking)
    preload: float = 50.0  # N m (lsd)
    locking_power: float = 0.4  # fraction of input torque that can be transferred (drive ramp)
    locking_coast: float = 0.2

    def split(self, torque_in: float, omega_left: float, omega_right: float, coast: bool = False) -> tuple[float, float]:
        """Torque to (left, right) wheels for given wheel speeds (quasi-static model)."""
        if self.kind == "open":
            return 0.5 * torque_in, 0.5 * torque_in
        if self.kind == "locked":
            # the locked axle forces equal speed; the split is set by the tyres, solved in the vehicle model
            return 0.5 * torque_in, 0.5 * torque_in
        lock = self.locking_coast if coast else self.locking_power
        max_bias = self.preload + lock * abs(torque_in)
        dw = omega_left - omega_right
        if abs(dw) < 1e-6:
            return 0.5 * torque_in, 0.5 * torque_in
        # torque flows from the faster to the slower wheel, limited by the clutch capacity
        bias = -np.sign(dw) * min(max_bias, abs(torque_in) + self.preload)
        return 0.5 * (torque_in + bias), 0.5 * (torque_in - bias)


@dataclass
class Powertrain:
    unit: Engine | ElectricMotor = field(default_factory=Engine)
    gear_ratios: list = field(default_factory=lambda: [3.10, 2.10, 1.60, 1.28, 1.05, 0.87])
    final_drive: float = 3.90
    efficiency: float = 0.92  # gearbox + final drive mechanical efficiency
    shift_time: float = 0.12  # s with no drive torque during a shift
    driven_axle: str = "rear"  # front | rear | awd
    awd_front_fraction: float = 0.4
    differential: Differential = field(default_factory=Differential)

    def ratios(self) -> np.ndarray:
        return np.asarray(self.gear_ratios, float) * self.final_drive

    def wheel_force_envelope(self, speed, wheel_radius: float) -> dict:
        """Max tractive force at the wheels vs speed for each gear and the optimal-gear envelope."""
        speed = np.atleast_1d(np.asarray(speed, float))
        omega_w = speed / wheel_radius
        per_gear = []
        for g in self.ratios():
            rpm = omega_w * g / RPM_TO_RADS
            T = self.unit.max_torque(np.maximum(rpm, getattr(self.unit, "idle_rpm", 0.0)))
            T = np.where(rpm <= self.unit.redline_rpm, T, 0.0)
            per_gear.append(T * g * self.efficiency / wheel_radius)
        per_gear = np.array(per_gear)
        best = per_gear.max(0)
        gear = per_gear.argmax(0) + 1
        return {"speed": speed, "per_gear": per_gear, "max_force": best, "gear": gear}

    def max_tractive_force(self, speed: float, wheel_radius: float) -> tuple[float, int]:
        env = self.wheel_force_envelope([speed], wheel_radius)
        return float(env["max_force"][0]), int(env["gear"][0])

    def top_speed_by_gearing(self, wheel_radius: float) -> float:
        g = self.ratios()[-1]
        return float(self.unit.redline_rpm * RPM_TO_RADS / g * wheel_radius)

    def shift_points(self, wheel_radius: float) -> list[dict]:
        """Optimal upshift speeds: where the next gear delivers more wheel force."""
        v = np.linspace(1.0, self.top_speed_by_gearing(wheel_radius), 2000)
        env = self.wheel_force_envelope(v, wheel_radius)
        out = []
        for i in range(len(self.gear_ratios) - 1):
            a, b = env["per_gear"][i], env["per_gear"][i + 1]
            cross = np.flatnonzero((b >= a) & (a > 0) & (v > 2.0))
            red = v[np.flatnonzero(a > 0)[-1]] if np.any(a > 0) else v[-1]
            vs = float(v[cross[0]]) if cross.size else float(red)
            out.append({"from_gear": i + 1, "speed": vs, "rpm": float(vs / wheel_radius * self.ratios()[i] / RPM_TO_RADS)})
        return out

    def to_dict(self) -> dict:
        d = asdict(self)
        d["unit"]["kind"] = self.unit.kind
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Powertrain":
        d = dict(d)
        u = d.pop("unit", {}) or {}
        unit = ElectricMotor(**{k: v for k, v in u.items() if k in ElectricMotor.__dataclass_fields__}) if u.get("kind") == "ev" \
            else Engine(**{k: v for k, v in u.items() if k in Engine.__dataclass_fields__})
        diff = Differential(**d.pop("differential", {}))
        return cls(unit=unit, differential=diff, **{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
