"""Reduced-order thermal models for vehicle systems: radiator, brake disc, battery.

These are fast models for sweeps, lap or stint transients and optimisation.
They use textbook correlations whose typical uncertainty is +/-20-30%, and
each result carries its assumptions. Calibrate them against a detailed
simulation (OpenFOAM porous radiator, FEM thermal) or test data via the
``calibrate`` factors.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

SIGMA = 5.670374419e-8


# ----------------------------------------------------------------------------- radiator
def crossflow_effectiveness(ntu, cr):
    """Cross-flow, both fluids unmixed (Incropera eq. 11.32)."""
    ntu = np.maximum(ntu, 1e-12)
    if cr < 1e-9:
        return 1 - np.exp(-ntu)
    return 1 - np.exp((1 / cr) * ntu ** 0.22 * (np.exp(-cr * ntu ** 0.78) - 1))


@dataclass
class Radiator:
    face_area: float = 0.30  # m^2 core frontal area
    depth: float = 0.032  # m
    UA_ref: float = 1400.0  # W/K at the reference air mass flow
    m_air_ref: float = 0.9  # kg/s
    ua_exponent: float = 0.6  # UA ~ m_air^n (air-side dominated)
    darcy_d: float = 1.2e7  # 1/m^2 (porous core, OpenFOAM DarcyForchheimer 'd')
    forch_f: float = 900.0  # 1/m ('f')
    duct_loss_k: float = 0.6  # inlet/outlet duct losses in dynamic heads
    ram_recovery: float = 0.85  # fraction of freestream dynamic pressure available ahead of the core
    fan_pressure: float = 0.0  # Pa added by a fan
    coolant_cp: float = 3600.0  # J/kg K (50/50 glycol)
    calibrate: float = 1.0  # UA multiplier from detailed simulation / test

    def core_pressure_drop(self, u, rho=1.204, mu=1.81e-5):
        """Darcy-Forchheimer core loss (same model as Veltr's OpenFOAM porous zone)."""
        return (mu * self.darcy_d * u + 0.5 * rho * self.forch_f * u * abs(u)) * self.depth

    def air_flow(self, speed, rho=1.204, mu=1.81e-5) -> dict:
        """Core face velocity from the balance: ram + fan pressure = core loss + duct losses."""
        avail = self.ram_recovery * 0.5 * rho * speed ** 2 + self.fan_pressure
        lo, hi = 0.0, max(speed, 1.0) * 1.5 + 30.0
        for _ in range(80):
            u = 0.5 * (lo + hi)
            need = self.core_pressure_drop(u, rho, mu) + self.duct_loss_k * 0.5 * rho * u * u
            lo, hi = (u, hi) if need < avail else (lo, u)
        u = lo
        return {"face_velocity": u, "mass_flow": rho * u * self.face_area, "pressure_available": avail,
                "core_pressure_drop": float(self.core_pressure_drop(u, rho, mu))}

    def heat_rejection(self, speed, T_coolant_in, T_air, m_coolant, rho=1.204) -> dict:
        af = self.air_flow(speed, rho)
        m_air = af["mass_flow"]
        UA = self.calibrate * self.UA_ref * (max(m_air, 1e-6) / self.m_air_ref) ** self.ua_exponent
        C_air = m_air * 1006.0
        C_cool = m_coolant * self.coolant_cp
        Cmin, Cmax = min(C_air, C_cool), max(C_air, C_cool)
        if Cmin <= 0:
            return {**af, "Q": 0.0, "effectiveness": 0.0, "UA": UA}
        eps = float(crossflow_effectiveness(UA / Cmin, Cmin / Cmax))
        Q = eps * Cmin * (T_coolant_in - T_air)
        return {**af, "Q": float(Q), "effectiveness": eps, "UA": float(UA), "NTU": float(UA / Cmin),
                "T_coolant_out": float(T_coolant_in - Q / C_cool), "T_air_out": float(T_air + Q / C_air),
                "assumptions": ["Cross-flow epsilon-NTU, both fluids unmixed", "UA scales with air mass flow^%.2f" % self.ua_exponent,
                                "Ram/duct pressure balance with lumped loss coefficients"]}

    def required_speed(self, Q_target, T_coolant_in, T_air, m_coolant) -> float | None:
        lo, hi = 0.0, 120.0
        if self.heat_rejection(hi, T_coolant_in, T_air, m_coolant)["Q"] < Q_target:
            return None
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (lo, mid) if self.heat_rejection(mid, T_coolant_in, T_air, m_coolant)["Q"] >= Q_target else (mid, hi)
        return hi

    def to_dict(self):
        return asdict(self)


# ----------------------------------------------------------------------------- brake disc
@dataclass
class BrakeDisc:
    mass: float = 8.0  # kg
    cp: float = 460.0  # J/kg K (grey iron); carbon-ceramic ~ 800-1200
    diameter: float = 0.34
    area: float = 0.15  # m^2 wetted (both faces + vanes, effective)
    emissivity: float = 0.55
    heat_partition: float = 0.9  # fraction of braking energy into the disc (rest to the pad)
    vented: bool = True
    k_air: float = 0.028
    nu_air: float = 1.7e-5
    wheel_radius: float = 0.32
    max_temp: float = 700.0  # C, material/pad fade guidance
    calibrate: float = 1.0

    def h(self, speed: float) -> float:
        """Convective coefficient from rotating-disc correlations (Dorfman/Limpert form)."""
        omega = abs(speed) / self.wheel_radius
        re = omega * (self.diameter / 2) ** 2 / self.nu_air
        nu = 0.36 * re ** 0.5 if re < 2.4e5 else 0.015 * re ** 0.8
        hv = nu * self.k_air / self.diameter
        return self.calibrate * (hv * (1.6 if self.vented else 1.0) + 5.0)  # + natural convection floor

    def step(self, T: float, brake_power: float, speed: float, T_amb: float, dt: float) -> float:
        Tk, Ta = T + 273.15, T_amb + 273.15
        q_in = self.heat_partition * brake_power
        q_out = self.h(speed) * self.area * (T - T_amb) + self.emissivity * SIGMA * self.area * (Tk ** 4 - Ta ** 4)
        return T + (q_in - q_out) / (self.mass * self.cp) * dt

    def simulate(self, t, brake_power, speed, T0: float = 40.0, T_amb: float = 25.0) -> np.ndarray:
        t = np.asarray(t, float)
        T = np.empty(len(t))
        T[0] = T0
        for i in range(1, len(t)):
            dt = t[i] - t[i - 1]
            n = max(int(np.ceil(dt / 0.05)), 1)
            Ti = T[i - 1]
            for _ in range(n):
                Ti = self.step(Ti, brake_power[i - 1], speed[i - 1], T_amb, dt / n)
            T[i] = Ti
        return T


# ----------------------------------------------------------------------------- battery
@dataclass
class BatteryPack:
    mass: float = 450.0  # kg (cells + modules)
    cp: float = 1000.0  # J/kg K effective
    resistance: float = 0.08  # ohm pack internal resistance
    nominal_voltage: float = 400.0
    UA_coolant: float = 450.0  # W/K to the coolant plate
    T_max: float = 55.0  # C recommended cell limit (typical Li-ion)

    def step(self, T, power, T_coolant, dt):
        I = power / self.nominal_voltage
        q = I * I * self.resistance
        return T + (q - self.UA_coolant * (T - T_coolant)) / (self.mass * self.cp) * dt, q


def brake_power_from_lap(lap, vehicle, front: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-disc braking power over a lap from a QSS result (time, power, speed)."""
    v = np.asarray(lap.v)
    ax = np.asarray(lap.ax)
    ds = np.diff(lap.s, append=lap.s[-1] + (lap.s[1] - lap.s[0]))
    dt = ds / np.maximum(v, 0.5)
    t = np.concatenate([[0.0], np.cumsum(dt)[:-1]])
    resist = np.array([vehicle.resistive_force(x) for x in v])
    F_brake = np.clip(-vehicle.mass * ax - resist, 0.0, None)
    share = vehicle.brake_bias_front if front else 1 - vehicle.brake_bias_front
    return t, F_brake * v * share / 2.0, v
