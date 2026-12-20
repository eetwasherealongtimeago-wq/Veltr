"""International Standard Atmosphere, moist-air properties and wind models."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

R_AIR = 287.05287
G0 = 9.80665
GAMMA = 1.4


@dataclass
class AirState:
    temperature: float  # K
    pressure: float  # Pa
    density: float  # kg/m^3
    viscosity: float  # Pa s
    kinematic_viscosity: float  # m^2/s
    speed_of_sound: float  # m/s

    def to_dict(self):
        return dict(self.__dict__)


def sutherland(T: float) -> float:
    return 1.458e-6 * T ** 1.5 / (T + 110.4)


def isa(altitude_m: float = 0.0, delta_t: float = 0.0) -> AirState:
    """ISA 1976 up to 20 km, with optional temperature offset (hot/cold day)."""
    h = float(altitude_m)
    if h <= 11000:
        T = 288.15 - 0.0065 * h
        p = 101325.0 * (T / 288.15) ** (G0 / (0.0065 * R_AIR))
    else:
        T = 216.65
        p = 22632.06 * np.exp(-G0 * (h - 11000) / (R_AIR * T))
    T += delta_t
    return air_state(T, p)


def saturation_pressure(T: float) -> float:
    """Buck (1981) saturation vapour pressure over water, Pa."""
    tc = T - 273.15
    return 611.21 * np.exp((18.678 - tc / 234.5) * (tc / (257.14 + tc)))


def air_state(T: float, p: float, relative_humidity: float = 0.0) -> AirState:
    pv = relative_humidity * saturation_pressure(T)
    rho = (p - pv) / (R_AIR * T) + pv / (461.495 * T)
    mu = sutherland(T)
    return AirState(T, p, rho, mu, mu / rho, float(np.sqrt(GAMMA * R_AIR * T)))


def conditions(temperature_c: float = 20.0, pressure_pa: float = 101325.0, humidity: float = 0.0,
               altitude_m: float | None = None) -> AirState:
    if altitude_m is not None:
        s = isa(altitude_m)
        return air_state(temperature_c + 273.15, s.pressure, humidity)
    return air_state(temperature_c + 273.15, pressure_pa, humidity)


# ---------------------------------------------------------------- wind
def wind_triangle(vehicle_speed: float, wind_speed: float, wind_dir_deg: float) -> dict:
    """Relative air velocity for a vehicle travelling along +x (forward).

    wind_dir_deg: direction the wind blows *from*, measured from the vehicle's
    nose (0 = headwind, 90 = from the left/port side).
    Returns airspeed and aerodynamic yaw angle (beta).
    """
    th = np.radians(wind_dir_deg)
    # air velocity relative to vehicle in vehicle axes (x forward, y left): headwind adds
    vx = vehicle_speed + wind_speed * np.cos(th)
    vy = -wind_speed * np.sin(th)
    V = float(np.hypot(vx, vy))
    beta = float(np.degrees(np.arctan2(-vy, vx)))
    return {"airspeed": V, "yaw_deg": beta, "headwind_component": float(wind_speed * np.cos(th)),
            "crosswind_component": float(wind_speed * np.sin(th))}


def gust_1_minus_cos(t: np.ndarray, amplitude: float, duration: float, t0: float = 0.0) -> np.ndarray:
    """Discrete '1-cosine' gust profile (aerospace / vehicle crosswind standard shape)."""
    tt = np.asarray(t, float) - t0
    g = np.where((tt >= 0) & (tt <= duration), 0.5 * amplitude * (1 - np.cos(2 * np.pi * tt / duration)), 0.0)
    return g


def turbulent_wind(duration: float, dt: float, mean: float, intensity: float, length_scale: float = 50.0,
                   seed: int = 0) -> np.ndarray:
    """Longitudinal turbulence time series with a von Karman-like spectrum (first-order Gauss-Markov approx)."""
    rng = np.random.default_rng(seed)
    n = int(duration / dt) + 1
    tau = length_scale / max(mean, 0.1)
    a = np.exp(-dt / tau)
    sigma = intensity * mean
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = a * x[i - 1] + sigma * np.sqrt(1 - a * a) * rng.standard_normal()
    return mean + x
