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
    """Lumped brake disc: braking heat in, convection and radiation out.

    Convection combines two textbook mechanisms, blended as (h1^3 + h2^3)^(1/3)
    (Churchill-type mixed-convection blending):

    * the disc's own rotation: rotating disc in still air (Cobb & Saunders),
      Nu = 0.36 Re_w^0.5 laminar, 0.015 Re_w^0.8 turbulent, Re_w = w r^2 / nu;
    * air flowing past it: turbulent flat plate (Incropera eq. 7.38),
      Nu = 0.037 Re^0.8 Pr^(1/3), at ``exposure`` times the vehicle speed.

    Vented discs add the vane passage area, cooled at the rotation-driven rate
    times ``vane_effectiveness``. ``exposure`` (how much of the vehicle's speed
    reaches the disc: about 0.2-0.3 behind a wheel, 0.5-0.7 with a cooling
    duct) and ``vane_effectiveness`` are assumptions, not correlations:
    calibrate them, or ``calibrate``, against a test or a CFD/FEM run.
    """
    mass: float = 8.0  # kg
    cp: float = 460.0  # J/kg K (grey iron); carbon-ceramic ~ 800-1200
    diameter: float = 0.34
    inner_diameter: float = 0.0  # friction-ring inner diameter; 0 = 0.6 x diameter
    vane_area: float | None = None  # m^2 internal passage area; None = 1.1 x face area if vented
    emissivity: float = 0.55
    heat_partition: float = 0.9  # fraction of braking energy into the disc (rest to the pad)
    vented: bool = True
    exposure: float = 0.25
    vane_effectiveness: float = 1.0
    k_air: float = 0.028
    nu_air: float = 1.7e-5
    pr_air: float = 0.71
    wheel_radius: float = 0.32
    max_temp: float = 700.0  # C, material/pad fade guidance
    calibrate: float = 1.0

    @property
    def face_area(self) -> float:
        di = self.inner_diameter or 0.6 * self.diameter
        return 2 * np.pi / 4 * (self.diameter ** 2 - di ** 2)

    @property
    def vanes(self) -> float:
        if not self.vented:
            return 0.0
        return 1.1 * self.face_area if self.vane_area is None else self.vane_area

    @property
    def area(self) -> float:
        """Total convecting area (both faces + vane passages)."""
        return self.face_area + self.vanes

    def _h_rot(self, speed: float) -> float:
        omega = abs(speed) / self.wheel_radius
        re = omega * (self.diameter / 2) ** 2 / self.nu_air
        nu = 0.36 * re ** 0.5 if re < 2.4e5 else 0.015 * re ** 0.8
        return nu * self.k_air / (self.diameter / 2)

    def _h_cross(self, speed: float) -> float:
        re = self.exposure * abs(speed) * self.diameter / self.nu_air
        return 0.037 * re ** 0.8 * self.pr_air ** (1 / 3) * self.k_air / self.diameter

    def hA(self, speed: float) -> float:
        """Convective conductance (W/K) at a vehicle speed (m/s), incl. a 5 W/m2K natural-convection floor."""
        hf = (self._h_rot(speed) ** 3 + self._h_cross(speed) ** 3) ** (1 / 3)
        hv = self.vane_effectiveness * self._h_rot(speed)
        return self.calibrate * (hf * self.face_area + hv * self.vanes + 5.0 * self.area)

    def h(self, speed: float) -> float:
        """Area-averaged convective coefficient (W/m2K)."""
        return self.hA(speed) / self.area

    def step(self, T: float, brake_power: float, speed: float, T_amb: float, dt: float) -> float:
        Tk, Ta = T + 273.15, T_amb + 273.15
        q_in = self.heat_partition * brake_power
        q_out = self.hA(speed) * (T - T_amb) + self.emissivity * SIGMA * self.face_area * (Tk ** 4 - Ta ** 4)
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
