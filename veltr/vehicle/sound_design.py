"""The sound design of a vehicle: the hardware the physical sound model is built from.

The physical model (``frontend/src/sound/synth``, run in the browser) needs the engine layout and firing order, the
cylinder size, the induction, the intake and exhaust geometry, the gearbox and the listener's place. This module
lists those settings with their ranges, works out defaults from the vehicle (cylinder count and displacement from
its engine component, the engine speeds and gears from its powertrain), validates edits and gives the model the
vehicle values it uses. Only the settings the user changed are stored (``sound.design``); the rest follow the vehicle.

The same keys are declared in ``frontend/src/sound/synth/types.ts`` (``SoundDesign``); a test keeps them in step.
"""
from __future__ import annotations

from dataclasses import asdict

import numpy as np

from .components import Setting

LAYOUTS = (("i1", "Single cylinder"), ("twin270", "Parallel twin, 270° crank"), ("vtwin45", "V-twin 45°"), ("i3", "Inline 3"),
           ("i4", "Inline 4"), ("flat4", "Flat 4 (boxer)"), ("i5", "Inline 5"), ("i6", "Inline 6"), ("v6", "V6 60°"),
           ("flat6", "Flat 6"), ("v8cross", "V8 cross-plane"), ("v8flat", "V8 flat-plane"), ("v10", "V10 72°"), ("v12", "V12 60°"),
           ("rotary2", "Rotary, 2 rotors"))
LAYOUT_CYLINDERS = {"i1": 1, "twin270": 2, "vtwin45": 2, "i3": 3, "i4": 4, "flat4": 4, "i5": 5, "i6": 6, "v6": 6, "flat6": 6,
                    "v8cross": 8, "v8flat": 8, "v10": 10, "v12": 12, "rotary2": 2}
_FOR_CYL = {1: "i1", 2: "twin270", 3: "i3", 4: "i4", 5: "i5", 6: "i6", 8: "v8cross", 10: "v10", 12: "v12"}


def _S(*a, **k) -> Setting:
    return Setting(*a, **k)


def _ch(key, label, default, pairs, help="", **k):
    return _S(key, label, default, kind="choice", choices=tuple(p[0] for p in pairs), choice_labels=tuple(p[1] for p in pairs), help=help, **k)


TURBO = {"induction": ["turbo", "twin_turbo"]}
SECTIONS: list[tuple[str, list[Setting]]] = [
    ("Engine", [
        _ch("layout", "Layout and firing order", "i4", LAYOUTS,
            "Sets when each cylinder fires and which exhaust bank it feeds: the rhythm of the pulses in each pipe."),
        _S("displacement_l", "Displacement", 2.0, "L", min=0.05, max=10,
           help="Total swept volume (a rotary: chamber volume times faces). Sets the size of each exhaust pulse."),
        _S("bore_stroke", "Bore / stroke", 1.0, min=0.6, max=1.6, help="Above 1 is over-square: a bigger valve area for the size."),
        _S("compression", "Compression ratio", 10.5, min=6, max=23),
        _ch("fuel", "Fuel", "petrol", (("petrol", "Petrol (spark ignition)"), ("diesel", "Diesel (compression ignition)")),
            "A diesel burns part of its fuel at once: the sharp pressure rise is its clatter."),
        _ch("cam", "Camshafts", "stock", (("stock", "Road"), ("sport", "Fast road"), ("race", "Race")),
            "Longer valve opening and more overlap: lumpier idle, more breathing high up."),
        _S("valves", "Valves per cylinder", 4, kind="int", min=2, max=5),
    ]),
    ("Induction", [
        _ch("induction", "Induction", "na", (("na", "Naturally aspirated"), ("turbo", "Turbocharger"), ("twin_turbo", "Twin turbochargers (one per bank)"),
                                              ("supercharger", "Supercharger"))),
        _ch("turbo_size", "Turbo size", "medium", (("small", "Small (fast spool, 45 mm wheel)"), ("medium", "Medium (58 mm wheel)"),
                                                   ("large", "Large (slow spool, 72 mm wheel)")),
            "The compressor wheel: a smaller one spins faster for the same boost, so it whistles higher.", show_if=TURBO),
        _S("boost_bar", "Boost", 1.0, "bar", min=0.1, max=3.5, show_if={"induction": ["turbo", "twin_turbo", "supercharger"]}),
        _ch("bov", "Blow-off valve", "recirculating", (("none", "None (the compressor surges: flutter)"),
                                                        ("recirculating", "Recirculating (quiet)"), ("atmospheric", "Vented to the air")),
            show_if=TURBO),
        _S("compressor_blades", "Compressor blades", 12, kind="int", min=6, max=20, help="Full plus splitter blades.", show_if=TURBO),
        _ch("sc_type", "Supercharger type", "roots", (("roots", "Roots (lobe blower)"), ("twin_screw", "Twin-screw"), ("centrifugal", "Centrifugal")),
            show_if={"induction": ["supercharger"]}),
        _S("sc_ratio", "Drive ratio", 2.0, help="Rotor (impeller) speed over crank speed. Roots about 2, centrifugal about 10.",
           min=0.5, max=15, show_if={"induction": ["supercharger"]}),
    ]),
    ("Intake", [
        _ch("intake", "Intake", "airbox", (("airbox", "Airbox and snorkel"), ("cone", "Open cone filter"), ("itb", "Individual throttle bodies"))),
        _S("runner_mm", "Runner length", 300.0, "mm", min=30, max=900, help="Valve to plenum (or trumpet). Sets the ram tuning."),
        _S("runner_d_mm", "Runner diameter", 40.0, "mm", min=15, max=90),
        _S("plenum_l", "Plenum volume", 3.0, "L", min=0.2, max=20, show_if={"intake": ["airbox", "cone"]}),
        _S("throttle_d_mm", "Throttle bore", 60.0, "mm", min=20, max=120),
        _S("airbox_l", "Airbox volume", 8.0, "L", min=1, max=40, show_if={"intake": ["airbox"]}),
    ]),
    ("Exhaust", [
        _ch("headers", "Manifold", "manifold", (("manifold", "Cast log manifold"), ("equal", "Equal-length headers (4-1)"),
                                                ("tri_y", "Tri-Y headers (4-2-1)"), ("unequal", "Unequal-length headers"))),
        _S("primary_mm", "Primary length", 450.0, "mm", min=100, max=1500, show_if={"headers": ["equal", "tri_y", "unequal"]}),
        _S("primary_d_mm", "Primary diameter", 38.0, "mm", min=20, max=70),
        _S("unequal_pct", "Length spread", 20.0, "%", min=0, max=60, show_if={"headers": ["unequal"]},
           help="Longest to shortest primary: pulses reach the collector unevenly (the flat-four rumble)."),
        _S("downpipe_mm", "Downpipe length", 600.0, "mm", min=100, max=2000),
        _S("pipe_d_mm", "Pipe diameter", 55.0, "mm", min=30, max=110),
        _ch("crossover", "Bank crossover", "none", (("none", "None (true dual)"), ("h", "H-pipe"), ("x", "X-pipe"), ("y", "Y (merge into one)")),
            "Two-bank engines only. Joining the banks evens out the pulses each pipe carries."),
        _S("cat", "Catalytic converter", True, kind="bool"),
        _ch("resonator", "Resonator", "inline", (("none", "None"), ("inline", "Straight-through (absorptive)"),
                                                 ("quarter_wave", "Quarter-wave side branch"), ("helmholtz", "Helmholtz chamber"))),
        _S("resonator_hz", "Tuned to", 120.0, "Hz", min=30, max=1000, show_if={"resonator": ["quarter_wave", "helmholtz"]},
           help="Takes out that frequency (drone). Tuned at hot-exhaust sound speed, so it drifts as the gas cools."),
        _S("resonator_l", "Chamber volume", 4.0, "L", min=0.3, max=20, show_if={"resonator": ["helmholtz"]}),
        _ch("muffler", "Muffler", "chambered", (("none", "None (straight pipe)"), ("straight", "Straight-through (packed)"),
                                                ("chambered", "Chambered (reflective)"), ("turbo", "Turbo (reversing)"))),
        _S("muffler_mm", "Muffler length", 450.0, "mm", min=150, max=1200, show_if={"muffler": ["straight", "chambered", "turbo"]}),
        _S("muffler_d_mm", "Muffler diameter", 220.0, "mm", min=80, max=400, show_if={"muffler": ["chambered", "turbo"]}),
        _ch("packing", "Packing", "light", (("light", "Light"), ("heavy", "Heavy")), show_if={"muffler": ["straight", "turbo"]}),
        _ch("valve", "Bypass valve", "none", (("none", "None"), ("closed", "Fitted, closed"), ("open", "Fitted, open"),
                                              ("auto", "Opens at high load and speed")),
            "A valve round the muffler, as on many sports exhausts.", show_if={"muffler": ["straight", "chambered", "turbo"]}),
        _S("tailpipe_mm", "Tailpipe length", 300.0, "mm", min=50, max=1500),
        _S("tailpipe_d_mm", "Tailpipe diameter", 50.0, "mm", min=25, max=120),
        _S("outlets", "Outlets", 1, kind="int", min=1, max=4),
        _ch("afterfire", "Overrun afterfire", "off", (("off", "Off"), ("mild", "Mild"), ("strong", "Strong")),
            "Fuel left on when the throttle closes and at the limiter: it lights in the hot collector (pops)."),
    ]),
    ("Drivetrain", [
        _ch("gearbox", "Gearbox", "manual", (("manual", "Manual (helical gears)"), ("sequential", "Sequential (straight-cut)"),
                                             ("dct", "Dual-clutch"), ("automatic", "Automatic (planetary)"), ("cvt", "CVT (chain)")),
            "Straight-cut gears whine about 20 dB more than helical ones."),
        _S("gear_teeth_sum", "Teeth per gear pair", 58, kind="int", min=30, max=120,
           help="Teeth of a pair added up (same centre distance for every gear): with the ratios it sets each pair's teeth."),
        _S("pinion_teeth", "Final drive pinion teeth", 11, kind="int", min=6, max=30),
    ]),
    ("Electric drive", [
        _S("pole_pairs", "Motor pole pairs", 4, kind="int", min=1, max=16),
        _S("slots", "Stator slots", 48, kind="int", min=6, max=144),
        _S("pwm_khz", "Inverter switching frequency", 10.0, "kHz", min=2, max=24),
    ]),
    ("Listener", [
        _ch("listener", "Listen from", "behind", (("cabin", "Driver's seat"), ("behind", "Behind the car"), ("passby", "Roadside (pass-by)"),
                                                   ("engine_bay", "At the open bonnet"))),
        _S("distance_m", "Distance", 3.0, "m", min=0.5, max=60, show_if={"listener": ["behind", "passby"]}),
        _ch("ground", "Ground", "asphalt", (("asphalt", "Asphalt"), ("grass", "Grass"))),
        _S("tyre_noise", "Tyre noise", True, kind="bool"),
        _S("wind_noise", "Wind noise", True, kind="bool"),
    ]),
]
SPEC = {s.key: s for _, ss in SECTIONS for s in ss}
MODES = ("physical", "loops", "off")


def spec() -> dict:
    return {"sections": [{"title": t, "settings": [asdict(s) for s in ss]} for t, ss in SECTIONS], "modes": list(MODES)}


def is_ev(vehicle: dict) -> bool:
    return ((vehicle.get("powertrain") or {}).get("unit") or {}).get("kind") == "ev"


def default_design(vehicle: dict) -> dict:
    """Defaults for this vehicle: its cylinder count and displacement where known, otherwise sensible values."""
    d = {k: s.default for k, s in SPEC.items()}
    snd = vehicle.get("sound") or {}
    pt = vehicle.get("powertrain") or {}
    unit = pt.get("unit") or {}
    cyl = snd.get("cylinders")
    if cyl:
        d["layout"] = _FOR_CYL.get(int(cyl), "i4")
    if snd.get("displacement_l"):
        d["displacement_l"] = float(snd["displacement_l"])
    elif unit.get("kind") == "ice" and unit.get("torque"):
        # about 100 N·m per litre for a naturally aspirated petrol engine
        d["displacement_l"] = float(np.clip(round(max(unit["torque"]) / 100, 1), 0.6, 8.0))
        if not cyl:
            d["layout"] = _FOR_CYL[4 if d["displacement_l"] <= 2.6 else 6 if d["displacement_l"] <= 3.8 else 8]
    n = LAYOUT_CYLINDERS[d["layout"]]
    if n >= 6 and d["layout"] not in ("i6", "rotary2"):
        d["outlets"] = 2
    if n >= 8:
        d["pipe_d_mm"] = 60.0
    ratios = pt.get("gear_ratios") or []
    if len(ratios) >= 7:
        d["gearbox"] = "dct"
    if (unit.get("redline_rpm") or 0) > 9500:
        d.update(cam="race", headers="equal", muffler="straight", cat=False, gearbox="sequential", intake="itb", runner_mm=180.0)
    if is_ev(vehicle):
        d["listener"] = "cabin"
    return d


def clean_design(patch: dict) -> dict:
    """Validate and coerce a design patch. Unknown keys are refused; ``None`` resets a setting to its default."""
    bad = set(patch) - set(SPEC)
    if bad:
        raise ValueError(f"the sound design has no setting {', '.join(sorted(bad))}")
    out = {}
    for key, v in patch.items():
        s = SPEC[key]
        if v is None:
            out[key] = None
            continue
        if s.kind in ("float", "int"):
            try:
                x = float(v)
            except (TypeError, ValueError):
                raise ValueError(f"{s.label} must be a number") from None
            if not np.isfinite(x) or (s.min is not None and x < s.min) or (s.max is not None and x > s.max):
                raise ValueError(f"{s.label} must be between {s.min:g} and {s.max:g} {s.unit}".rstrip())
            out[key] = int(round(x)) if s.kind == "int" else x
        elif s.kind == "bool":
            if not isinstance(v, bool):
                raise ValueError(f"{s.label} must be true or false")
            out[key] = v
        elif v not in s.choices:
            raise ValueError(f"{s.label}: choose one of {', '.join(s.choices)}")
        else:
            out[key] = v
    return out


def design(vehicle: dict) -> dict:
    """The full design: the vehicle's defaults with the user's changes on top."""
    d = default_design(vehicle)
    d.update({k: v for k, v in ((vehicle.get("sound") or {}).get("design") or {}).items() if k in SPEC and v is not None})
    return d


def vehicle_info(vehicle: dict) -> dict:
    """What the sound model takes from the vehicle definition (SI units)."""
    pt = vehicle.get("powertrain") or {}
    unit = pt.get("unit") or {}
    ev = unit.get("kind") == "ev"
    aero = vehicle.get("aero") or {}
    info = {
        "ev": ev,
        "gear_ratios": [float(x) for x in pt.get("gear_ratios") or [1.0]],
        "final_drive": float(pt.get("final_drive") or 3.5),
        "tyre_radius": float(((vehicle.get("tire_rear") or vehicle.get("tire_front") or {}).get("R0")) or 0.32),
        "driven_axle": pt.get("driven_axle") or "rear",
        "wheelbase": float(vehicle.get("wheelbase") or 2.6),
        "mass": float(vehicle.get("mass") or 1400),
        "cd_a": float((aero.get("Cd") or 0.32) * (aero.get("ref_area") or 2.0)),
    }
    if ev:
        info.update(idle_rpm=0.0, redline_rpm=float(unit.get("max_rpm") or 15000), peak_torque_nm=float(unit.get("peak_torque") or 300),
                    peak_power_w=float(unit.get("peak_power") or 150e3))
    else:
        rpm = [float(x) for x in unit.get("rpm") or [1000, 6000]]
        tq = [float(x) for x in unit.get("torque") or [150, 150]]
        info.update(idle_rpm=float(unit.get("idle_rpm") or 850), redline_rpm=float(unit.get("redline_rpm") or max(rpm)),
                    peak_torque_nm=max(tq), torque_curve={"rpm": rpm, "torque": tq})
    eng = (vehicle.get("sound") or {}).get("engine_x")  # behind the front axle; the sound model measures from the nose
    if eng is not None:
        info["engine_x"] = 0.85 + float(eng)
    return info
