"""Every statistic in a project as rows (section, quantity, value, unit, note), for "Copy all stats"."""
from __future__ import annotations

import numpy as np

CHARACTERISTICS = [
    ("front_body_hz", "Front ride frequency", "Hz", 1), ("rear_body_hz", "Rear ride frequency", "Hz", 1),
    ("front_hop_hz", "Front wheel-hop frequency", "Hz", 1), ("rear_hop_hz", "Rear wheel-hop frequency", "Hz", 1),
    ("cg_to_front_axle_m", "Centre of gravity to front axle", "mm", 1000),
    ("understeer_deg_per_g", "Understeer gradient (+ understeer)", "°/g", 1),
    ("characteristic_speed_kmh", "Characteristic speed", "km/h", 1), ("critical_speed_kmh", "Critical speed (oversteer)", "km/h", 1),
    ("roll_gradient_deg_per_g", "Roll gradient", "°/g", 1), ("lateral_g_60kmh", "Lateral grip at 60 km/h", "g", 1),
    ("lateral_g_150kmh", "Lateral grip at 150 km/h", "g", 1), ("static_stability_factor", "Static stability factor (t/2h)", "", 1),
    ("peak_power_kw", "Peak power", "kW", 1), ("peak_power_rpm", "Peak power at", "rpm", 1),
    ("power_to_mass_w_per_kg", "Power to mass", "W/kg", 1), ("top_speed_by_gearing_kmh", "Top speed by gearing", "km/h", 1),
    ("drag_area_m2", "Drag area CdA", "m²", 1), ("downforce_150kmh_N", "Downforce at 150 km/h (− = lift)", "N", 1),
]


def _r(x, k=1.0):
    try:
        v = float(x) * k
    except (TypeError, ValueError):
        return None
    return float(f"{v:.6g}") if np.isfinite(v) else None


def vehicle_rows(name: str, vd: dict, ch: dict | None) -> list[list]:
    sec = f"Vehicle: {name}"
    pt = vd.get("powertrain") or {}
    unit = pt.get("unit") or {}
    tf, tr = vd.get("tire_front") or {}, vd.get("tire_rear") or {}
    aero = vd.get("aero") or {}
    rows = [
        [sec, "Mass with driver", _r(vd.get("mass")), "kg", ""],
        [sec, "Weight on front axle", _r(vd.get("weight_front"), 100), "%", ""],
        [sec, "Centre of gravity height", _r(vd.get("cg_height"), 1000), "mm", ""],
        [sec, "Wheelbase", _r(vd.get("wheelbase"), 1000), "mm", ""],
        [sec, "Front track", _r(vd.get("track_front"), 1000), "mm", ""],
        [sec, "Rear track", _r(vd.get("track_rear"), 1000), "mm", ""],
        [sec, "Front tyre radius", _r(tf.get("R0"), 1000), "mm", tf.get("name", "")],
        [sec, "Rear tyre radius", _r(tr.get("R0"), 1000), "mm", tr.get("name", "")],
        [sec, "Front wheel rate", _r(vd.get("wheel_rate_front"), 0.001), "N/mm", ""],
        [sec, "Rear wheel rate", _r(vd.get("wheel_rate_rear"), 0.001), "N/mm", ""],
        [sec, "Front anti-roll bar", _r(vd.get("arb_front")), "N·m/°", ""],
        [sec, "Rear anti-roll bar", _r(vd.get("arb_rear")), "N·m/°", ""],
        [sec, "Front unsprung mass per corner", _r(vd.get("unsprung_mass_front")), "kg", ""],
        [sec, "Rear unsprung mass per corner", _r(vd.get("unsprung_mass_rear")), "kg", ""],
        [sec, "Front brake bias", _r(vd.get("brake_bias_front"), 100), "%", ""],
        [sec, "Maximum brake torque", _r(vd.get("max_brake_torque")), "N·m", ""],
        [sec, "Steering ratio", _r(vd.get("steering_ratio")), ":1", ""],
        [sec, "Driven wheels", {"front": "front", "rear": "rear", "awd": "all"}.get(pt.get("driven_axle"), pt.get("driven_axle")), "", ""],
        [sec, "Gear ratios", ", ".join(f"{g:g}" for g in pt.get("gear_ratios") or []), "", ""],
        [sec, "Final drive", _r(pt.get("final_drive")), ":1", ""],
        [sec, "Rev limit" if unit.get("kind") != "ev" else "Motor maximum speed",
         _r(unit.get("redline_rpm") if unit.get("kind") != "ev" else unit.get("max_rpm")), "rpm", ""],
        [sec, "Drag coefficient Cd", _r(aero.get("Cd")), "", ""],
        [sec, "Reference area", _r(aero.get("ref_area")), "m²", ""],
        [sec, "Lift coefficient front", _r(aero.get("Cl_front")), "", "− = downforce"],
        [sec, "Lift coefficient rear", _r(aero.get("Cl_rear")), "", "− = downforce"],
    ]
    extra = (vd.get("built_from_model") or {}).get("extra") or {}
    if extra.get("cylinders"):
        rows.append([sec, "Cylinders", extra["cylinders"], "", ""])
    if extra.get("displacement_l"):
        rows.append([sec, "Displacement", extra["displacement_l"], "L", ""])
    if extra.get("battery_kwh"):
        rows.append([sec, "Battery capacity", extra["battery_kwh"], "kWh", ""])
    snd = vd.get("sound") or {}
    if snd.get("loops"):
        on = snd.get("enabled", True)
        rows.append([sec, "Engine sound loops", len(snd["loops"]), "", "on" if on else "off"])
        typed = sorted(x["rpm"] for x in snd["loops"] if x.get("rpm") and x.get("rpm_source") in ("entered", "name"))
        if typed:
            rows.append([sec, "Loop speeds named or typed", ", ".join(f"{r:g}" for r in typed), "rpm",
                         "speeds worked out from the pitch are shown in the Vehicles workspace"])
    mode = snd.get("mode") or ("loops" if snd.get("loops") else "physical")
    rows.append([sec, "Engine sound", {"physical": "physical model", "loops": "recorded loops", "off": "off"}[mode], "", ""])
    if mode == "physical":
        from ..vehicle import sound_design as sd
        d = sd.design(vd)
        lab = lambda k: dict(zip(sd.SPEC[k].choices, sd.SPEC[k].choice_labels))[d[k]]  # noqa: E731
        if sd.is_ev(vd):
            rows.append([sec, "Sound model drive", f"motor {d['pole_pairs']} pole pairs, {d['slots']} slots, inverter {d['pwm_khz']:g} kHz", "", ""])
        else:
            rows.append([sec, "Sound model engine", f"{lab('layout')}, {d['displacement_l']:g} L, {lab('fuel').split(' (')[0].lower()}, "
                         f"{lab('induction').lower()}", "", ""])
            rows.append([sec, "Sound model exhaust", f"{lab('headers').lower()}, {d['pipe_d_mm']:g} mm pipe, "
                         f"{'cat, ' if d['cat'] else ''}{lab('resonator').lower()} resonator, {lab('muffler').lower()} muffler, "
                         f"{d['outlets']} outlet{'s' if d['outlets'] > 1 else ''}", "", ""])
        rows.append([sec, "Sound model gearbox", lab("gearbox"), "", ""])
    for key, label, u, k in CHARACTERISTICS:
        if ch and ch.get(key) is not None:
            rows.append([sec, label, _r(ch[key], k), u, "estimate from the definition"])
    return rows


def run_rows(run: dict) -> list[list]:
    when = (run.get("finished") or run.get("created") or "")[:16].replace("T", " ")
    sec = f"Run: {run.get('setup_name') or run['id']}" + (f" [{run['label']}]" if run.get("label") else "") + f" ({when})"
    note = "stale: inputs changed after this run" if run.get("stale") else ""
    rows = [[sec, "Analysis", run.get("type"), "", ""], [sec, "Status", run.get("status"), "", note]]
    for m in (run.get("metrics") or {}).values():
        if isinstance(m, dict):
            unc = f"± {m['uncertainty']:.3g}" if isinstance(m.get("uncertainty"), (int, float)) else ""
            rows.append([sec, m.get("label") or m.get("name"), _r(m.get("value")), m.get("unit", ""),
                         "; ".join(x for x in (unc, "verified" if m.get("verified") else "", note) if x)])
    return rows


def project_stats(p) -> dict:
    from ..vehicle.templates import characteristics
    from .sims.vehicle import track_from, vehicle_from
    d = p.data
    rows: list[list] = []
    sec = "Project"
    rows += [[sec, "Name", d.get("name"), "", ""], [sec, "Models", len(d["models"]), "", ""], [sec, "Vehicles", len(d["vehicles"]), "", ""],
             [sec, "Tracks", len(d["tracks"]), "", ""], [sec, "Simulation setups", len(d["setups"]), "", ""],
             [sec, "Runs", len(d["runs"]), "", ""]]
    for m in d["models"].values():
        s = f"Model: {m['name']}"
        rows.append([s, "Parts", len(m["components"]), "", ""])
        try:
            lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
            for _, mesh in p.model_meshes(m["id"], visible_only=True):
                if mesh.n_faces:
                    lo, hi = np.minimum(lo, mesh.bounds[0]), np.maximum(hi, mesh.bounds[1])
            if np.isfinite(lo).all():
                for i, ax in enumerate(("Length (x)", "Width (y)", "Height (z)")):
                    rows.append([s, ax, _r(hi[i] - lo[i], 1000), "mm", ""])
        except (OSError, KeyError, ValueError):
            rows.append([s, "Size", None, "", "geometry files could not be read"])
        asm = m.get("assemblies") or {}
        if asm:
            st = p.assembly_state(m["id"])
            rows.append([s, "Vehicle components", len(st["components"]), "", ""])
            for c in st["components"]:
                rows.append([s, f"Mass: {c['name']}", _r(c["mass"]), "kg", c["mass_note"]])
            known = [c["mass"] for c in st["components"] if c["mass"] is not None]
            rows.append([s, "Mass of components with a mass", _r(sum(known)), "kg", f"{len(known)} of {len(st['components'])} components"])
    for vid, vd in d["vehicles"].items():
        try:
            v, _, _ = vehicle_from(p, {"vehicle": vid})
            ch = characteristics(v)
        except (ValueError, KeyError):
            ch = None
        rows += vehicle_rows(vd.get("name", vid), vd, ch)
    for tid, t in d["tracks"].items():
        s = f"Track: {t.get('name', tid)}"
        try:
            tr = track_from(p, {"track": tid}, {})
            rows.append([s, "Length", _r(tr.length), "m", ""])
            if tr.z is not None:
                z = np.asarray(tr.z)
                rows.append([s, "Total climb", _r(np.clip(np.diff(z), 0, None).sum()), "m", ""])
            rows.append([s, "Closed loop", bool(tr.closed), "", ""])
        except (ValueError, KeyError) as e:
            rows.append([s, "Length", None, "", str(e)])
    runs = sorted((r for r in d["runs"].values() if r.get("status") in ("done", "partial") and not r.get("study")),
                  key=lambda r: r.get("finished") or r.get("created") or "")
    for r in runs:
        rows += run_rows(r)
    return {"title": f"{d.get('name')}: all statistics", "rows": rows}
