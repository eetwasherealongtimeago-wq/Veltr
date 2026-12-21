"""Starting points for a new vehicle definition, and quick characteristics computed from a definition.

The templates are representative values for a class of car, not data for any real model. Replace them with
measurements (mass and axle loads from scales, tyre data from a .tir file, aero from a run) for quantitative work.
"""
from __future__ import annotations

import numpy as np

from .model import G, Vehicle
from .powertrain import ElectricMotor, Engine, Powertrain
from .tire import MagicFormulaTire, racing_slick


def _hatch() -> Vehicle:
    v = Vehicle(name="Compact hatchback", mass=1250.0, weight_front=0.62, cg_height=0.53, wheelbase=2.55, track_front=1.52,
                track_rear=1.50, roll_stiffness_front=0.62, wheel_rate_front=26000.0, wheel_rate_rear=24000.0, arb_front=450.0,
                arb_rear=120.0, damping_ratio=0.30, unsprung_mass_front=36.0, unsprung_mass_rear=30.0, bump_travel_front=0.075,
                bump_travel_rear=0.085, steering_ratio=15.5, brake_bias_front=0.72, max_brake_torque=3200.0)
    v.powertrain = Powertrain(unit=Engine(rpm=[1000, 1500, 2000, 3000, 4000, 5000, 6000, 6500],
                                          torque=[130, 200, 250, 250, 245, 225, 190, 165], redline_rpm=6500.0, friction_torque=20.0),
                              gear_ratios=[3.62, 1.95, 1.28, 0.97, 0.78, 0.65], final_drive=4.06, driven_axle="front")
    v.aero.ref_area, v.aero.Cd, v.aero.Cl_front, v.aero.Cl_rear = 2.15, 0.31, 0.05, 0.08
    return v


def _coupe() -> Vehicle:
    v = Vehicle(name="Sports coupe", mass=1450.0, weight_front=0.52, cg_height=0.47, wheelbase=2.65, track_front=1.58,
                track_rear=1.56, roll_stiffness_front=0.58, wheel_rate_front=34000.0, wheel_rate_rear=38000.0, arb_front=700.0,
                arb_rear=350.0, damping_ratio=0.35, steering_ratio=13.5, brake_bias_front=0.64, max_brake_torque=5000.0)
    v.tire_front = MagicFormulaTire(R0=0.33, width=0.245)
    v.tire_rear = MagicFormulaTire(R0=0.335, width=0.275)
    v.tire_rear.pKy1 *= 1.12  # the wider rear tyre has more cornering stiffness
    v.aero.ref_area, v.aero.Cd, v.aero.Cl_front, v.aero.Cl_rear = 2.0, 0.32, -0.02, -0.05
    return v


def _ev() -> Vehicle:
    v = Vehicle(name="Electric saloon", mass=2050.0, weight_front=0.48, cg_height=0.48, wheelbase=2.88, track_front=1.62,
                track_rear=1.60, roll_stiffness_front=0.56, wheel_rate_front=38000.0, wheel_rate_rear=42000.0, arb_front=650.0,
                arb_rear=300.0, damping_ratio=0.32, unsprung_mass_front=48.0, unsprung_mass_rear=50.0, steering_ratio=14.5,
                brake_bias_front=0.66, max_brake_torque=6000.0)
    v.tire_front = MagicFormulaTire(R0=0.345, width=0.245, Fz0=5000.0)
    v.tire_rear = MagicFormulaTire(R0=0.345, width=0.275, Fz0=5000.0)
    v.tire_rear.pKy1 *= 1.12  # wider rear tyres, as road cars are often set up to understeer
    v.powertrain = Powertrain(unit=ElectricMotor(peak_torque=600.0, peak_power=300e3, max_rpm=16000.0, regen_power=150e3),
                              gear_ratios=[1.0], final_drive=9.0, efficiency=0.95, shift_time=0.0, driven_axle="awd",
                              awd_front_fraction=0.4)
    v.aero.ref_area, v.aero.Cd, v.aero.Cl_front, v.aero.Cl_rear = 2.3, 0.24, 0.03, 0.05
    return v


def _suv() -> Vehicle:
    v = Vehicle(name="Mid-size SUV", mass=2100.0, weight_front=0.55, cg_height=0.68, wheelbase=2.90, track_front=1.64,
                track_rear=1.65, roll_stiffness_front=0.60, wheel_rate_front=36000.0, wheel_rate_rear=40000.0, arb_front=900.0,
                arb_rear=450.0, damping_ratio=0.30, unsprung_mass_front=55.0, unsprung_mass_rear=58.0, bump_travel_front=0.10,
                bump_travel_rear=0.11, steering_ratio=16.0, brake_bias_front=0.68, max_brake_torque=6500.0)
    v.tire_front = MagicFormulaTire(R0=0.37, width=0.255, Fz0=5500.0)
    v.tire_rear = MagicFormulaTire(R0=0.37, width=0.255, Fz0=5500.0)
    v.powertrain = Powertrain(unit=Engine(rpm=[1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500],
                                          torque=[300, 480, 500, 500, 480, 440, 390, 330], idle_rpm=800.0, redline_rpm=4600.0,
                                          friction_torque=35.0, bsfc_g_per_kwh=215.0),
                              gear_ratios=[4.71, 3.14, 2.11, 1.67, 1.29, 1.0, 0.84, 0.67], final_drive=3.08, driven_axle="awd",
                              awd_front_fraction=0.4, shift_time=0.15)
    v.aero.ref_area, v.aero.Cd, v.aero.Cl_front, v.aero.Cl_rear = 2.75, 0.35, 0.06, 0.09
    return v


def _race() -> Vehicle:
    v = Vehicle(name="Single-seater (downforce)", mass=640.0, weight_front=0.44, cg_height=0.29, wheelbase=3.0, track_front=1.55,
                track_rear=1.50, roll_stiffness_front=0.55, roll_center_front=0.03, roll_center_rear=0.06, wheel_rate_front=120000.0,
                wheel_rate_rear=140000.0, arb_front=2500.0, arb_rear=1500.0, damping_ratio=0.5, unsprung_mass_front=22.0,
                unsprung_mass_rear=25.0, bump_travel_front=0.03, bump_travel_rear=0.035, max_steer_deg=20.0, steering_ratio=10.0,
                brake_bias_front=0.58, max_brake_torque=6000.0)
    v.tire_front, v.tire_rear = racing_slick(), racing_slick()
    v.tire_rear.width = 0.405
    v.tire_rear.pKy1 *= 1.2  # wider rear slicks
    v.powertrain = Powertrain(unit=Engine(rpm=[4000, 6000, 8000, 9000, 10000, 11000, 12000, 12500],
                                          torque=[250, 320, 360, 370, 365, 350, 320, 300], idle_rpm=3500.0, redline_rpm=12500.0,
                                          inertia=0.08, friction_torque=40.0),
                              gear_ratios=[2.9, 2.2, 1.8, 1.5, 1.3, 1.15], final_drive=3.4, shift_time=0.05, driven_axle="rear")
    v.aero.ref_area, v.aero.Cd, v.aero.Cl_front, v.aero.Cl_rear = 1.5, 0.95, -1.3, -1.7
    v.aero.rh_front_nominal, v.aero.rh_rear_nominal = 0.03, 0.06
    return v


TEMPLATES = {
    "hatchback": ("Compact hatchback", "Front-wheel drive, about 1250 kg, 1.4 l turbo petrol.", _hatch),
    "coupe": ("Sports coupe", "Rear-wheel drive, about 1450 kg, 3.0 l petrol, staggered tyres.", _coupe),
    "ev": ("Electric saloon", "All-wheel drive, about 2050 kg, 300 kW, single-speed.", _ev),
    "suv": ("Mid-size SUV", "All-wheel drive, about 2100 kg, high centre of gravity, 8-speed diesel.", _suv),
    "race": ("Single-seater", "About 640 kg with driver, slicks and large downforce.", _race),
}
NOTE = "Representative values for this class of car, not data for a real model: replace them with your own measurements."


def template_list() -> list[dict]:
    return [{"id": k, "name": n, "description": d} for k, (n, d, _) in TEMPLATES.items()]


def from_template(key: str) -> Vehicle:
    if key not in TEMPLATES:
        raise ValueError(f"unknown vehicle template {key!r}; choose from {', '.join(TEMPLATES)}")
    v = TEMPLATES[key][2]()
    v.notes = NOTE
    return v


def characteristics(v: Vehicle, rho: float = 1.204) -> dict:
    """Quick characteristics from the definition alone (linear and static estimates, no simulation run)."""
    from .scenarios import QuarterCar, bicycle_understeer_gradient, roll_stiffness, side_slope
    W = v.mass * G
    R = v.wheel_radius()
    out = {"mass_kg": v.mass, "weight_front_pct": 100 * v.weight_front, "cg_to_front_axle_m": v.a, "cg_to_rear_axle_m": v.b,
           "static_loads_N": v.static_wheel_loads(), "wheel_radius_m": R}
    for axle in ("front", "rear"):
        q = QuarterCar.from_vehicle(v, axle)
        f = q.natural_frequencies()
        out[f"{axle}_body_hz"] = f["body_hz"]
        out[f"{axle}_hop_hz"] = f["wheel_hop_hz"]
    K = bicycle_understeer_gradient(v)
    out["understeer_deg_per_g"] = float(np.degrees(K) * G)
    if abs(K) > 1e-9:
        out["characteristic_speed_kmh" if K > 0 else "critical_speed_kmh"] = float(np.sqrt(v.wheelbase / abs(K)) * 3.6)
    kf, kr = roll_stiffness(v)
    h_rc = v.roll_center_front * v.b / v.wheelbase + v.roll_center_rear * v.a / v.wheelbase
    hp = v.cg_height - h_rc
    out["roll_gradient_deg_per_g"] = float(np.degrees(v.mass * G * hp / max(kf + kr - v.mass * G * hp, 1e-9)))
    out["roll_stiffness_front_pct_from_springs"] = float(100 * kf / (kf + kr))
    out["lateral_g_60kmh"] = float(v.max_lateral_accel(60 / 3.6, rho) / G)
    out["lateral_g_150kmh"] = float(v.max_lateral_accel(150 / 3.6, rho) / G)
    P, rpm = v.powertrain.unit.max_power()
    out["peak_power_kw"] = float(P / 1e3)
    out["peak_power_rpm"] = float(rpm)
    out["power_to_mass_w_per_kg"] = float(P / v.mass)
    out["top_speed_by_gearing_kmh"] = float(v.powertrain.top_speed_by_gearing(R) * 3.6)
    ss = side_slope(v)
    out["static_stability_factor"] = ss["ssf"]
    out["drag_area_m2"] = v.aero.Cd * v.aero.ref_area
    out["downforce_150kmh_N"] = float(-(v.aero.Cl_front + v.aero.Cl_rear) * 0.5 * rho * (150 / 3.6) ** 2 * v.aero.ref_area)
    out["notes"] = ("Static and linear estimates from the definition: ride frequencies from a quarter car on the tyre, understeer "
                    "from the linear bicycle model, lateral grip from the steady-state axle limit.")
    out["weight_N"] = W
    return out
