"""Vehicle engineering: lap time, straight-line performance, suspension kinematics, brake thermal over a lap."""
from __future__ import annotations

import numpy as np

from ...analytics.metrics import Metric, lap
from ...cfd import atmosphere
from ...vehicle import scenarios as S
from ..results import chart, write_series
from . import Param, RunOutput, SimType, register


# ------------------------------------------------------------------ shared
def vehicle_from(rc_or_project, setup, params=None):
    from ...vehicle.model import Vehicle
    project = getattr(rc_or_project, "project", rc_or_project)
    vid = setup.get("vehicle")
    if not vid or vid not in project.data["vehicles"]:
        raise ValueError("choose a vehicle for this simulation (create one in the Vehicles workspace, then pick it in the setup)")
    vd = dict(project.data["vehicles"][vid])
    v = Vehicle.from_dict({k: x for k, x in vd.items() if k not in ("id", "created", "modified", "hardpoints_front", "hardpoints_rear")})
    src_run = (params or {}).get("aero_from_run") or setup.get("aero_from_run")
    note = None
    if src_run:
        note = apply_aero_from_run(project, v, src_run)
    return v, vd, note


def apply_aero_from_run(project, v, rid: str) -> str:
    """Use drag/lift (and axle split when available) measured by an aero run in the vehicle model."""
    run = project.data["runs"].get(rid)
    if not run or run.get("status") not in ("done", "partial"):
        raise ValueError(f"aero run {rid} has no results")
    m = run.get("metrics") or {}

    def val(k):
        x = m.get(k)
        return x["value"] if isinstance(x, dict) else None
    cd, cl = val("Cd"), val("Cl")
    if cd is None:
        raise ValueError(f"run {rid} has no drag coefficient")
    A_run = (run.get("setup_snapshot") or {}).get("params", {}).get("ref_area_m2") or None
    cda = val("CdA")
    if cda:
        v.aero.ref_area = cda / cd
    elif A_run:
        v.aero.ref_area = A_run
    v.aero.Cd = cd
    clf, clr = val("Cl_front"), val("Cl_rear")
    if clf is not None and clr is not None:
        v.aero.Cl_front, v.aero.Cl_rear = clf, clr
    elif cl is not None:
        bal = val("aero_balance_front")
        b = bal if bal is not None else 0.5
        v.aero.Cl_front, v.aero.Cl_rear = cl * b, cl * (1 - b)
    v.aero.samples = []
    return (f"Aero coefficients from run {rid}: Cd {cd:.3f}, Cl {cl if cl is not None else float('nan'):.3f}, "
            f"A {v.aero.ref_area:.2f} m² (ride-height sensitivity not included).")


def track_from(project, setup, params):
    from ...vehicle.lapsim import TRACKS, Track, auto_free, closed_circuit
    tid = setup.get("track") or params.get("track")
    if tid in TRACKS:
        return TRACKS[tid]()
    if not tid or tid not in project.data["tracks"]:
        raise ValueError("choose a track (built-in: handling, nordschleife, oval, skidpad, or one from the Tracks panel)")
    t = project.data["tracks"][tid]
    kind = t.get("kind", "points")
    if kind == "builtin":
        return TRACKS[t["builtin"]]()
    if kind == "segments":
        segs = list(t["segments"])
        if not segs:
            raise ValueError(f"track {t.get('name', tid)} has no segments")
        if t.get("closed", True) and (t.get("free") or t.get("auto_close")):
            free = tuple(t["free"]) if t.get("free") else auto_free(segs)
            tr = closed_circuit(t.get("name", tid), segs, free=free, ds=t.get("ds", 1.0))
            tr.width = t.get("width", 12.0)
            return tr
        return Track.from_segments(t.get("name", tid), segs, ds=t.get("ds", 1.0), closed=t.get("closed", True), width=t.get("width", 12.0))
    tr = Track(t.get("name", tid), np.asarray(t["x"], float), np.asarray(t["y"], float),
               None if t.get("z") is None else np.asarray(t["z"], float),
               None if t.get("bank") is None else np.radians(np.asarray(t["bank"], float)),
               width=t.get("width", 12.0), closed=t.get("closed", True))
    return tr


SURFACE_LABELS = {k: s["name"] for k, s in S.SURFACES.items()}


def surface_params(group: str = "Road") -> list[Param]:
    return [Param("surface", "dry_asphalt", "Road surface", kind="choice", choices=list(S.SURFACES), choice_labels=SURFACE_LABELS,
                  group=group, help="Scales the tyre's grip and rolling resistance by typical values for the surface."),
            Param("mu_scale", 0.0, "Grip scale override (0 = typical for the surface)", "x dry", min=0.0, max=1.5, advanced=True,
                  group=group, help="Measured or assumed friction relative to dry asphalt, if you know it.")]


def apply_surface(v, p):
    """The vehicle on the run's road surface, and a note for the assumptions (None on dry asphalt at the default grip)."""
    key = p.get("surface") or "dry_asphalt"
    scale = p.get("mu_scale") or None
    if key == "dry_asphalt" and not scale:
        return v, None
    v2, s = S.with_surface(v, key, scale)
    return v2, S.surface_note(s)


def _air_density(project, setup):
    env = project.data["environments"].get(setup.get("environment") or "")
    air = (env or {}).get("air", {})
    return atmosphere.conditions(air.get("temperature_c", 20.0), air.get("pressure_pa", 101325.0), air.get("humidity", 0.0),
                                 air.get("altitude_m")).density


# ------------------------------------------------------------------ engine speed traces (for engine sound playback)
def engine_rpm(v, speed, gear) -> np.ndarray:
    """Engine (or motor) speed from road speed and gear, held at idle below it and at the limiter above it."""
    from ...vehicle.powertrain import RPM_TO_RADS
    R = v.wheel_radius()
    ratios = v.powertrain.ratios()
    g = np.clip(np.asarray(gear, int), 1, len(ratios)) - 1
    rpm = np.asarray(speed, float) / R * ratios[g] / RPM_TO_RADS
    return np.clip(rpm, getattr(v.powertrain.unit, "idle_rpm", 0.0), v.powertrain.unit.redline_rpm)


# ------------------------------------------------------------------ lap simulation
def lapsim_run(rc) -> RunOutput:
    from ...vehicle.lapsim import simulate_lap
    p = rc.params
    v, vd, note = vehicle_from(rc, rc.setup, p)
    v, snote = apply_surface(v, p)
    track = track_from(rc.project, rc.setup, p)
    rho = _air_density(rc.project, rc.setup)
    rc.progress(0.1, f"Simulating {track.name}")
    kw = {"vmax": p["vmax_kmh"] / 3.6} if p["vmax_kmh"] else {}
    res = simulate_lap(v, track, ds=p["ds"], rho=rho, **kw)
    metrics = lap(res, rc.run["id"])
    t = np.concatenate([[0.0], np.cumsum(np.diff(res.s) / np.maximum(0.5 * (res.v[1:] + res.v[:-1]), 0.1))])
    write_series(rc.path("series.json"), {"s": res.s, "t": t, "v": res.v, "ax": res.ax, "ay": res.ay, "gear": res.gear,
                                          "throttle": res.throttle, "brake": res.brake, "x": res.xy[:, 0], "y": res.xy[:, 1],
                                          "limit": res.limit, "rpm": engine_rpm(v, res.v, res.gear)})
    every = max(1, len(res.s) // 1500)
    sl = slice(None, None, every)
    charts = {
        "speed": chart("Speed", "Distance (m)", "Speed (km/h)", [{"name": "Speed", "x": res.s[sl], "y": res.v[sl] * 3.6}]),
        "accel": chart("Acceleration", "Distance (m)", "Acceleration (g)",
                       [{"name": "Longitudinal", "x": res.s[sl], "y": res.ax[sl] / 9.81}, {"name": "Lateral", "x": res.s[sl], "y": res.ay[sl] / 9.81}]),
        "inputs": chart("Driver inputs", "Distance (m)", "Fraction", [{"name": "Throttle", "x": res.s[sl], "y": res.throttle[sl]},
                                                                     {"name": "Brake", "x": res.s[sl], "y": res.brake[sl]}]),
        "gear": chart("Gear", "Distance (m)", "Gear", [{"name": "Gear", "x": res.s[sl], "y": res.gear[sl]}], step=True),
        "gg": chart("g-g diagram", "Lateral (g)", "Longitudinal (g)", [{"name": "Lap", "x": res.ay[sl] / 9.81, "y": res.ax[sl] / 9.81}], kind="scatter"),
    }
    notes = [x for x in (note, snote) if x] + list(track.meta.get("warnings", []))
    assumptions = list(res.assumptions) + notes
    return RunOutput(metrics=metrics, summary={**res.summary, "engine_trace": True, "track": {"name": track.name, "length_m": track.length},
                                               "map": {"x": res.xy[sl, 0].tolist(), "y": res.xy[sl, 1].tolist(), "v": res.v[sl].tolist()}},
                     assumptions=assumptions, files=["series.json"], charts=charts,
                     insight_ctx={"lap": res, "vehicle": v}, notes=notes,
                     viewport={"track_map": True})


register(SimType(
    id="vehicle.lapsim", name="Lap time (quasi-steady-state)", category="vehicle", run=lapsim_run,
    solver="Veltr QSS lap simulation (GGV envelope, forward/backward passes)",
    description="Lap time, speed trace, gear use and limiting factor around a track for a vehicle definition, optionally with "
                "drag/downforce measured by an aero run.",
    params=[Param("ds", 2.0, "Distance step", "m", min=0.25, max=10), Param("vmax_kmh", 0.0, "Speed limit (0 = none)", "km/h", min=0),
            *surface_params(),
            Param("aero_from_run", "", "Aero coefficients from run", kind="text",
                  help="Run id of an aero simulation; replaces the vehicle's Cd/Cl with the measured values.")],
    presets={"preview": {"ds": 4.0}, "standard": {"ds": 2.0}, "high": {"ds": 0.5}},
    preset_notes={"standard": "Skidpad and acceleration checks within 1% of closed form in the test suite."},
    estimate=lambda project, setup, p: {"seconds": 1.0, "memory_bytes": 5e7}, resource="light", needs=("vehicle", "track"),
    insight_kinds=("vehicle",), version="1",
    validation="Steady skidpad vs sqrt(mu g R) with downforce, straight-line acceleration vs ODE (tests/test_vehicle.py).",
    status="validated"))


# ------------------------------------------------------------------ straight-line performance
def grip_table(v, rho: float, step: float = 0.25):
    """(speeds, {braking: tyre-limited acceleration}) from rest to past the top speed, every `step` m/s.

    The tyres' traction and braking limits change with speed only through the aero load, smoothly: interpolated
    in this table they match Vehicle.max_longitudinal_accel to within its own tolerance (1e-4 m/s²), and a run
    no longer has to find them at every time step (tests/test_vehicle.py)."""
    top = v.powertrain.top_speed_by_gearing(v.wheel_radius())
    vt = np.arange(0.0, max(top * 1.01, 100 / 3.6) + 2 * step, step)
    return vt, {b: np.array([v.max_longitudinal_accel(x, b, rho) for x in vt]) for b in (False, True)}


def performance_run(rc) -> RunOutput:
    from ...vehicle.model import G
    p = rc.params
    v, vd, note = vehicle_from(rc, rc.setup, p)
    v, snote = apply_surface(v, p)
    note = " ".join(x for x in (note, snote) if x) or None
    rho = _air_density(rc.project, rc.setup)
    R = v.wheel_radius()
    dt = p["dt"]
    vt, grip = grip_table(v, rho)

    def tyre_force(speed, braking=False):
        return float(np.interp(speed, vt, grip[braking])) * v.mass

    def accel(speed, min_gear=1):
        """Acceleration in the best gear not below min_gear (a run only upshifts: no shift chatter)."""
        per = v.powertrain.wheel_force_envelope([max(speed, 0.1)], R)["per_gear"][:, 0]
        k = (min_gear - 1) + int(np.argmax(per[min_gear - 1:]))
        return (min(tyre_force(speed), float(per[k])) - v.resistive_force(speed, rho)) / v.mass, k + 1

    def decel(speed):
        brakes = v.max_brake_torque / R
        return (min(tyre_force(speed, True), brakes) + v.resistive_force(speed, rho)) / v.mass

    # acceleration run (shift time included as a pause in drive force)
    t, s, spd, gear_prev = 0.0, 0.0, 0.0, None
    T, S, V, GEAR, THR = [0.0], [0.0], [0.0], [1], [1.0]
    marks = {}
    while t < p["max_time_s"]:
        a, g = accel(spd, gear_prev or 1)
        if gear_prev is not None and g != gear_prev and p["shift_time_s"] > 0:
            ts = p["shift_time_s"]
            a_coast = -v.resistive_force(spd, rho) / v.mass
            T.append(t + 1e-6)
            S.append(s)
            V.append(spd)
            GEAR.append(gear_prev)
            THR.append(0.0)
            spd += a_coast * ts
            s += spd * ts
            t += ts
            T.append(t)
            S.append(s)
            V.append(spd)
            GEAR.append(g)
            THR.append(0.0)
        gear_prev = g
        if a <= 1e-3:
            break
        spd += a * dt
        s += spd * dt
        t += dt
        T.append(t)
        S.append(s)
        V.append(spd)
        GEAR.append(g)
        THR.append(1.0)
        for kmh in (60, 100, 160, 200):
            if f"0_{kmh}" not in marks and spd >= kmh / 3.6:
                marks[f"0_{kmh}"] = t
        if "quarter_mile" not in marks and s >= 402.336:
            marks["quarter_mile"] = t
            marks["quarter_mile_speed"] = spd
    # top speed: where the best-gear tractive force (traction-limited) meets drag + rolling resistance
    vg = np.linspace(1.0, v.powertrain.top_speed_by_gearing(R) * 1.001, 3000)
    env = v.powertrain.wheel_force_envelope(vg, R)["max_force"]
    surplus = np.array([min(f, tyre_force(x)) - v.resistive_force(x, rho) for x, f in zip(vg, env)])
    pos = np.flatnonzero(surplus > 0)
    top = float(vg[pos[-1]]) if pos.size else float(max(V))
    top_limit = "gearing (rev limiter)" if pos.size and pos[-1] == len(vg) - 1 else "power vs drag"
    # braking from 100 km/h
    spd, s = 100 / 3.6, 0.0
    while spd > 0:
        spd -= decel(spd) * dt
        s += max(spd, 0) * dt
    brake100 = s
    lat = [v.max_lateral_accel(x, rho) / G for x in np.linspace(10, max(top, 20), 25)]
    src = {"solver": "Veltr point-mass performance", "run": rc.run["id"]}
    m = {}

    def add(k, val, unit, label, d):
        if val is not None:
            m[k] = Metric(k, float(val), unit, label, direction=d, group="vehicle", source=src)
    add("t_0_100", marks.get("0_100"), "s", "0-100 km/h", "min")
    add("t_0_60", marks.get("0_60"), "s", "0-60 km/h", "min")
    add("t_0_200", marks.get("0_200"), "s", "0-200 km/h", "min")
    add("quarter_mile_s", marks.get("quarter_mile"), "s", "Quarter mile", "min")
    add("top_speed_kmh", top * 3.6, "km/h", f"Top speed (limited by {top_limit})", "max")
    add("brake_100_0_m", brake100, "m", "Braking distance 100-0 km/h", "min")
    add("lateral_g_low", lat[0], "g", "Lateral grip at 10 m/s", "max")
    add("lateral_g_high", lat[-1], "g", f"Lateral grip at {max(top, 20) * 3.6:.0f} km/h", "max")
    charts = {"accel": chart("Acceleration run", "Time (s)", "Speed (km/h)", [{"name": "Speed", "x": T[::5], "y": np.asarray(V[::5]) * 3.6}]),
              "lateral": chart("Lateral grip vs speed", "Speed (km/h)", "Lateral acceleration (g)",
                               [{"name": "Max lateral", "x": np.linspace(10, max(top, 20), 25) * 3.6, "y": lat}])}
    every = max(1, len(T) // 4000)
    write_series(rc.path("series.json"), {"t": T[::every], "s": S[::every], "v": V[::every], "gear": GEAR[::every],
                                          "throttle": THR[::every], "rpm": engine_rpm(v, V[::every], GEAR[::every])})
    return RunOutput(metrics=m, files=["series.json"], summary={"engine_trace": True, "marks": marks, "top_speed_kmh": top * 3.6, "top_speed_limit": top_limit,
                                         "braking_100_m": brake100},
                     assumptions=["Point-mass longitudinal dynamics with tyre-limited traction/braking and the powertrain envelope.",
                                  "Rotational inertia of wheels and driveline neglected (times slightly optimistic).",
                                  "Launch from rest with ideal clutch slip; shift pauses as specified."] + ([note] if note else []),
                     charts=charts, insight_ctx={"vehicle": v})


register(SimType(
    id="vehicle.performance", name="Straight-line performance", category="vehicle", run=performance_run,
    solver="Veltr point-mass performance",
    description="0-100 km/h, quarter mile, top speed, braking distance and lateral grip vs speed.",
    params=[Param("dt", 0.005, "Time step", "s", min=1e-4, max=0.05, advanced=True),
            Param("shift_time_s", 0.15, "Gear-shift time", "s", min=0, max=1.0),
            Param("max_time_s", 60.0, "Maximum run time", "s", min=5, max=600, advanced=True),
            *surface_params(),
            Param("aero_from_run", "", "Aero coefficients from run", kind="text")],
    presets={"preview": {"dt": 0.02}, "standard": {"dt": 0.005}, "high": {"dt": 0.001}},
    estimate=lambda project, setup, p: {"seconds": 1.0, "memory_bytes": 2e7}, resource="light", needs=("vehicle",),
    insight_kinds=("vehicle",), version="1",
    validation="Same tyre/powertrain models as the lap simulation; acceleration ODE check in tests/test_vehicle.py.", status="validated"))


# ------------------------------------------------------------------ suspension kinematics
def kinematics_run(rc) -> RunOutput:
    from ...vehicle.suspension import CornerKinematics, Hardpoints, ackermann_percent, anti_dive_percent
    p = rc.params
    axle = p["axle"]
    hp_d = rc.setup.get("hardpoints")
    vd = None
    if not hp_d and rc.setup.get("vehicle"):
        vd = rc.project.data["vehicles"].get(rc.setup["vehicle"], {})
        hp_d = vd.get(f"hardpoints_{axle}")
    hp = Hardpoints(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in (hp_d or {}).items() if k in Hardpoints.__dataclass_fields__})
    ck = CornerKinematics(hp)
    travels = np.linspace(-p["travel_mm"] / 1e3, p["travel_mm"] / 1e3, p["steps"])
    rc.progress(0.2, "Solving wheel travel")
    res = ck.sweep(travels)
    keys = ("camber_deg", "toe_deg", "caster_deg", "kpi_deg", "scrub_radius", "mechanical_trail", "roll_center_height", "spring_length")
    curves = {k: [getattr(s, k) for s in res.states] for k in keys}
    tr_mm = travels * 1e3
    charts = {
        "camber": chart("Camber vs wheel travel", "Wheel travel (mm, + = bump)", "Camber (deg)", [{"name": "Camber", "x": tr_mm, "y": curves["camber_deg"]}]),
        "toe": chart("Bump steer", "Wheel travel (mm, + = bump)", "Toe (deg, + = toe-in)", [{"name": "Toe", "x": tr_mm, "y": curves["toe_deg"]}]),
        "rc": chart("Roll-centre height", "Wheel travel (mm)", "Height (mm)",
                    [{"name": "Roll centre", "x": tr_mm, "y": [np.nan if h is None else 1e3 * h for h in curves["roll_center_height"]]}]),
        "caster": chart("Caster and kingpin inclination", "Wheel travel (mm)", "Angle (deg)",
                        [{"name": "Caster", "x": tr_mm, "y": curves["caster_deg"]}, {"name": "KPI", "x": tr_mm, "y": curves["kpi_deg"]}]),
    }
    summ = dict(res.summary)
    src = {"solver": "Veltr suspension kinematics", "run": rc.run["id"]}
    m = {"camber_gain": Metric("camber_gain", summ["camber_gain_deg_per_m"] / 1e3, "deg/mm", "Camber gain", group="kinematics", source=src),
         "bump_steer": Metric("bump_steer", summ["bump_steer_deg_per_m"] / 1e3, "deg/mm", "Bump steer", group="kinematics", source=src),
         "motion_ratio": Metric("motion_ratio", summ["motion_ratio"], "", "Spring motion ratio", group="kinematics", source=src)}
    if summ.get("roll_center_height") is not None:
        m["roll_center_mm"] = Metric("roll_center_mm", summ["roll_center_height"] * 1e3, "mm", "Static roll-centre height", group="kinematics", source=src)
    st = summ["static"]
    for k, lab, unit in (("camber_deg", "Static camber", "deg"), ("toe_deg", "Static toe", "deg"), ("caster_deg", "Caster", "deg"),
                         ("kpi_deg", "Kingpin inclination", "deg")):
        m[k] = Metric(k, st[k], unit, lab, group="kinematics", source=src)
    if st.get("scrub_radius") is not None:
        m["scrub_mm"] = Metric("scrub_mm", st["scrub_radius"] * 1e3, "mm", "Scrub radius", group="kinematics", source=src)
    if p["steer_mm"] > 0:
        rc.progress(0.6, "Steering sweep")
        racks = np.linspace(-p["steer_mm"] / 1e3, p["steer_mm"] / 1e3, 21)
        right = ck.steer_sweep(racks)
        left = CornerKinematics(hp.mirrored()).steer_sweep(racks)
        vd = vd or (rc.project.data["vehicles"].get(rc.setup.get("vehicle") or "", {}))
        wb = vd.get("wheelbase", 2.7) if vd else 2.7
        track = 2 * abs(hp.wheel_center[1])
        ack = ackermann_percent(right, left, wb, track)
        summ["ackermann"] = ack
        vals = [a["ackermann_percent"] for a in ack if a["ackermann_percent"] is not None]
        if vals:
            m["ackermann_percent"] = Metric("ackermann_percent", float(np.median(vals)), "%", "Ackermann (median over steer range)",
                                            group="kinematics", source=src)
        charts["steer"] = chart("Steer angles vs rack travel", "Rack travel (mm)", "Steer angle (deg)",
                                [{"name": "y>0 corner", "x": racks * 1e3, "y": [-s.toe_deg for s in right]},
                                 {"name": "y<0 corner", "x": racks * 1e3, "y": [s.toe_deg for s in left]}])
    if vd and summ.get("side_view_angle_deg") is not None and axle == "front":
        summ["anti_dive_percent"] = anti_dive_percent(summ["side_view_angle_deg"], vd.get("wheelbase", 2.7), vd.get("cg_height", 0.45),
                                                      vd.get("brake_bias_front", 0.62))
    pts = {k: list(v) for k, v in hp.arrays().items()} if hasattr(hp, "arrays") else {}
    return RunOutput(metrics=m, summary={**summ, "curves": curves, "travel_mm": tr_mm.tolist(), "hardpoints": pts},
                     assumptions=list(res.assumptions), charts=charts, insight_ctx={"kinematics": summ},
                     viewport={"kinematics": True})


register(SimType(
    id="vehicle.kinematics", name="Suspension kinematics", category="vehicle", run=kinematics_run,
    solver="Veltr 3D linkage solver (Newton)",
    description="Camber, toe (bump steer), caster, KPI, scrub, trail, roll centre, motion ratio and Ackermann from hardpoints; "
                "double wishbone or MacPherson strut.",
    params=[Param("axle", "front", "Axle", kind="choice", choices=["front", "rear"]),
            Param("travel_mm", 80.0, "Wheel travel ±", "mm", min=5, max=300),
            Param("steps", 41, "Travel steps", kind="int", min=5, max=401),
            Param("steer_mm", 40.0, "Rack travel ± (0 = no steering sweep)", "mm", min=0, max=200)],
    presets={"preview": {"steps": 21}, "standard": {"steps": 41}, "high": {"steps": 161}},
    estimate=lambda project, setup, p: {"seconds": 1.0 + p["steps"] * 0.01, "memory_bytes": 2e7}, resource="light",
    needs=("vehicle",), insight_kinds=("vehicle",), version="1",
    validation="Planar SLA vs analytic four-bar (1e-7 deg), parallelogram linkage (camber 0, motion ratio 0.5) (tests/test_vehicle.py).",
    status="validated"))


# ------------------------------------------------------------------ brake thermal over laps
def brakes_run(rc) -> RunOutput:
    from ...vehicle.lapsim import simulate_lap
    from ...vehicle.thermal_roms import BrakeDisc, brake_power_from_lap
    p = rc.params
    v, vd, note = vehicle_from(rc, rc.setup, p)
    v, snote = apply_surface(v, p)
    note = " ".join(x for x in (note, snote) if x) or None
    track = track_from(rc.project, rc.setup, p)
    rho = _air_density(rc.project, rc.setup)
    res = simulate_lap(v, track, ds=2.0, rho=rho)
    out_series, m = [], {}
    src = {"solver": "Veltr brake disc ROM", "fidelity": "reduced-order (±25%)", "run": rc.run["id"]}
    peak_all = 0.0
    for axle in ("front", "rear"):
        disc_d = (vd.get(f"brake_disc_{axle}") or {})
        disc = BrakeDisc(**{k: x for k, x in disc_d.items() if k in BrakeDisc.__dataclass_fields__})
        t, P, spd = brake_power_from_lap(res, v, front=axle == "front")
        lap_t = t[-1] + (t[1] - t[0])
        tt = np.concatenate([t + k * lap_t for k in range(p["laps"])])
        PP = np.tile(P, p["laps"])
        VV = np.tile(spd, p["laps"])
        T = disc.simulate(tt, PP, VV, T0=p["initial_temp_c"], T_amb=p["ambient_c"])
        peak = float(np.max(T))
        peak_all = max(peak_all, peak)
        m[f"{axle}_disc_peak_C"] = Metric(f"{axle}_disc_peak_C", peak, "°C", f"Peak {axle} disc temperature", direction="min",
                                          group="thermal", source=src, verified=False)
        every = max(1, len(tt) // 1500)
        out_series.append({"name": f"{axle.title()} disc", "x": tt[::every], "y": T[::every]})
        limit = disc.max_temp
    charts = {"temps": chart(f"Disc temperature over {p['laps']} laps", "Time (s)", "Temperature (°C)", out_series)}
    return RunOutput(metrics=m, summary={"laps": p["laps"], "lap_time_s": res.lap_time},
                     assumptions=["Lumped disc temperature (no radial gradient); convection from a rotating-disc correlation; radiation included.",
                                  "Brake power from the QSS lap with fixed bias; heat partition to the disc as specified.",
                                  "Reduced-order model: calibrate against a CFD/thermal run or test for absolute values (±25%)."] + ([note] if note else []),
                     charts=charts, insight_ctx={"brake_peak_temp": peak_all, "brake_max_temp": limit})


register(SimType(
    id="vehicle.brakes", name="Brake temperatures over laps", category="thermal", run=brakes_run,
    solver="Veltr brake disc ROM + QSS lap", status="experimental",
    description="Disc temperature build-up over consecutive laps from the lap simulation's braking power.",
    params=[Param("laps", 5, "Laps", kind="int", min=1, max=100), Param("initial_temp_c", 40.0, "Initial disc temperature", "°C"),
            Param("ambient_c", 25.0, "Ambient temperature", "°C"), *surface_params(),
            Param("aero_from_run", "", "Aero coefficients from run", kind="text")],
    presets={}, estimate=lambda project, setup, p: {"seconds": 1.0 + 0.2 * p["laps"], "memory_bytes": 5e7}, resource="light",
    needs=("vehicle", "track"), insight_kinds=("vehicle",), version="1",
    validation="Cooling against the analytic exponential decay within 0.2% (tests/test_vehicle.py); correlation itself ±25%."))
