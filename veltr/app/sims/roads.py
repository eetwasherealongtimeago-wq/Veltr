"""Road scenarios: mid-corner steady state, hills and slopes, ride over rough roads and single obstacles."""
from __future__ import annotations

import numpy as np

from ...analytics.metrics import Metric
from ...vehicle import scenarios as S
from ...vehicle.model import G
from ..results import chart
from . import Param, RunOutput, SimType, register
from .vehicle import SURFACE_LABELS, _air_density, apply_surface, surface_params, vehicle_from

def _metric(out, src, key, value, unit, label, direction=None, group="vehicle", verified=True):
    if value is None or not np.isfinite(value):
        return
    out[key] = Metric(key, float(value), unit, label, direction=direction, group=group, source=src, verified=verified)


def _nan(x):
    return np.nan if x is None else x


# ------------------------------------------------------------------ cornering
CORNER_LIMITS = ["Steady state on a constant radius: no yaw, roll or load transients (corner entry and exit are not modelled).",
                 "Magic Formula lateral force per wheel with quasi-static load transfer (roll centres and roll stiffness split).",
                 "A wheel that also drives or brakes keeps sqrt(1 - (Fx/Fx_max)^2) of its lateral grip (friction ellipse).",
                 "No camber, toe or steering compliance; open differentials; drive split by the powertrain's driven axle.",
                 "Inside-wheel lift is treated as the limit: the model is not valid beyond it."]


def cornering_run(rc) -> RunOutput:
    p = rc.params
    v, vd, note = vehicle_from(rc, rc.setup, p)
    v, snote = apply_surface(v, p)
    rho = _air_density(rc.project, rc.setup)
    R, ax, grade, bank = p["radius_m"], p["accel_g"] * G, p["grade_pct"] / 100, p["bank_deg"]
    rc.progress(0.05, f"Constant-radius test on {R:g} m")
    sw = S.cornering_sweep(v, R, ax, grade, bank, rho, n=p["steps"])
    if not sw["states"]:
        raise RuntimeError(f"The car cannot hold a {R:g} m radius in these conditions even at walking pace "
                           f"(limited by {sw['reason']}). Reduce the braking or throttle, the slope or the radius.")
    st = sw["states"]
    lim = sw["limit_state"]
    ay = np.array([s.ay for s in st]) / G
    ratio = v.steering_ratio
    steer = np.degrees([s.steer for s in st]) * ratio
    charts = {
        "handling": chart("Steering-wheel angle vs lateral acceleration", "Lateral acceleration (g)", "Steering-wheel angle (deg)",
                          [{"name": "Steering", "x": ay, "y": steer},
                           {"name": "Neutral steer (L/R)", "x": ay, "y": np.full(len(ay), np.degrees(v.wheelbase / R) * ratio)}]),
        "slip": chart("Slip angles", "Lateral acceleration (g)", "Angle (deg)",
                      [{"name": "Front tyres", "x": ay, "y": np.degrees([s.alpha_f for s in st])},
                       {"name": "Rear tyres", "x": ay, "y": np.degrees([s.alpha_r for s in st])},
                       {"name": "Body slip", "x": ay, "y": np.degrees([s.beta for s in st])}]),
        "loads": chart("Wheel loads", "Lateral acceleration (g)", "Vertical load (kN)",
                       [{"name": n, "x": ay, "y": [s.Fz[i] / 1e3 for s in st]}
                        for i, n in enumerate(("Inner front", "Outer front", "Inner rear", "Outer rear"))]),
        "grip": chart("Axle grip used", "Lateral acceleration (g)", "Share of the axle's grip (%)",
                      [{"name": "Front axle", "x": ay, "y": [100 * s.util_f for s in st]},
                       {"name": "Rear axle", "x": ay, "y": [100 * s.util_r for s in st]}]),
        "roll": chart("Body roll", "Lateral acceleration (g)", "Roll angle (deg)",
                      [{"name": "Roll", "x": ay, "y": np.degrees([s.roll for s in st])}]),
    }
    # limit speed vs radius, for this corner and for a flat, dry corner taken at constant speed
    rc.progress(0.4, "Limit speed against radius")
    radii = np.geomspace(max(5.0, R / 8), max(R * 6, 60.0), p["radii"])
    vs, vs_ref = [], []
    plain_ref = p.get("surface", "dry_asphalt") != "dry_asphalt" or p.get("mu_scale") or ax or grade or bank
    v_dry = vehicle_from(rc, rc.setup, p)[0] if plain_ref else v
    for k, r in enumerate(radii):
        vs.append(S.corner_limit(v, r, ax, grade, bank, rho)[0] * 3.6)
        if plain_ref:
            vs_ref.append(S.corner_limit(v_dry, r, 0.0, 0.0, 0.0, rho)[0] * 3.6)
        rc.progress(0.4 + 0.3 * (k + 1) / len(radii))
    series = [{"name": "This corner", "x": radii, "y": np.where(np.array(vs) > 0.5 * 3.6, vs, np.nan)}]
    if plain_ref:
        series.append({"name": "Flat dry road, steady speed", "x": radii, "y": vs_ref})
    charts["radius"] = chart("Limit speed vs corner radius", "Corner radius (m)", "Limit speed (km/h)", series)
    # mid-corner braking and throttle
    rc.progress(0.7, "Braking and throttle mid-corner")
    axs = np.linspace(-0.8, 0.5, p["radii"])
    vlim_ax = [S.corner_limit(v, R, a * G, grade, bank, rho)[0] * 3.6 for a in axs]
    charts["accel"] = chart(f"Limit speed with braking or throttle mid-corner (R {R:g} m)", "Longitudinal acceleration (g, + = throttle)",
                            "Limit speed (km/h)", [{"name": "Limit speed", "x": axs, "y": np.where(np.array(vlim_ax) > 1.8, vlim_ax, np.nan)}])

    src = {"solver": "Veltr steady-state cornering", "run": rc.run["id"]}
    m: dict = {}
    K = sw["understeer_gradient"]
    K_deg_g = np.degrees(K) * G
    _metric(m, src, "corner_limit_kmh", sw["limit_speed"] * 3.6, "km/h", f"Limit speed on a {R:g} m radius", "max")
    _metric(m, src, "corner_limit_g", lim.ay / G, "g", "Lateral acceleration at the limit", "max")
    _metric(m, src, "understeer_gradient", K_deg_g, "deg/g", "Understeer gradient (+ understeer)")
    _metric(m, src, "roll_gradient", np.degrees(sw["roll_gradient"]) * G, "deg/g", "Roll gradient", "min")
    _metric(m, src, "steering_at_limit", np.degrees(lim.steer) * ratio, "deg", "Steering-wheel angle at the limit")
    _metric(m, src, "body_slip_at_limit", np.degrees(lim.beta), "deg", "Body slip angle at the limit")
    _metric(m, src, "roll_at_limit", np.degrees(lim.roll), "deg", "Body roll at the limit", "min")
    speed_note = None
    if np.isfinite(K) and abs(K) > 1e-7:
        vc = np.sqrt(v.wheelbase / abs(K))
        if K > 0:
            _metric(m, src, "characteristic_speed_kmh", vc * 3.6, "km/h", "Characteristic speed (steering sensitivity peaks)")
        else:
            _metric(m, src, "critical_speed_kmh", vc * 3.6, "km/h", "Critical speed (oversteer: unstable above)", "max")
            speed_note = vc
    summary = {"limit_reason": sw["reason"], "radius_m": R, "accel_g": p["accel_g"], "grade_pct": p["grade_pct"], "bank_deg": bank,
               "surface": SURFACE_LABELS.get(p.get("surface"), p.get("surface")),
               "limit_wheel_loads_N": {n: float(x) for n, x in zip(("inner_front", "outer_front", "inner_rear", "outer_rear"), lim.Fz)}}
    assumptions = CORNER_LIMITS + [x for x in (note, snote) if x]
    ctx = {"vehicle": v, "cornering": {"understeer_deg_per_g": K_deg_g, "critical_speed": speed_note, "reason": sw["reason"],
                                       "limit_kmh": sw["limit_speed"] * 3.6, "radius": R}}
    return RunOutput(metrics=m, summary=summary, assumptions=assumptions, charts=charts, insight_ctx=ctx,
                     notes=[x for x in (note, snote) if x])


register(SimType(
    id="vehicle.cornering", name="Cornering: mid-corner balance and limit", category="vehicle", run=cornering_run,
    solver="Veltr steady-state cornering (Magic Formula, quasi-static load transfer)",
    description="Constant-radius test up to the limit: steering, slip angles, wheel loads, roll and which axle gives up first, with "
                "braking or throttle mid-corner, uphill or downhill, banked or off-camber, on any road surface.",
    params=[Param("radius_m", 50.0, "Corner radius", "m", min=3, max=2000, group="Corner"),
            Param("accel_g", 0.0, "Braking (-) or throttle (+) mid-corner", "g", min=-1.5, max=1.0, group="Corner",
                  help="Longitudinal acceleration held through the corner: negative is trail braking, positive is power on."),
            Param("grade_pct", 0.0, "Slope", "%", min=-30, max=30, group="Corner", help="Positive climbs."),
            Param("bank_deg", 0.0, "Banking", "°", min=-20, max=45, group="Corner",
                  help="Positive tilts the road into the turn; negative is an off-camber corner."),
            *surface_params(),
            Param("steps", 60, "Speed steps", kind="int", min=10, max=400, advanced=True),
            Param("radii", 16, "Radius and acceleration steps for the charts", kind="int", min=4, max=60, advanced=True),
            Param("aero_from_run", "", "Aero coefficients from run", kind="text", advanced=True)],
    presets={"preview": {"steps": 25, "radii": 8}, "standard": {"steps": 60, "radii": 16}, "high": {"steps": 200, "radii": 40}},
    preset_notes={"standard": "Understeer gradient within 3% of the linear bicycle model and the limit within 1% of the steady-state "
                              "lateral limit in the test suite."},
    estimate=lambda project, setup, p: {"seconds": 1.0 + 0.25 * p["radii"], "memory_bytes": 3e7}, resource="light", needs=("vehicle",),
    insight_kinds=("vehicle",), version="1",
    validation="Understeer gradient vs m/L (b/Cf - a/Cr); limit vs the axle-capacity lateral limit; zero slip at the banked "
               "neutral speed (tests/test_scenarios.py).",
    status="validated"))


# ------------------------------------------------------------------ hills
HILL_LIMITS = ["Rigid-body load transfer on the slope; quasi-static (no pitch dynamics, no suspension compliance).",
               "Traction from the Magic Formula longitudinal peak; AWD shares torque ideally between the axles.",
               "Hill start assumes the clutch (or motor) delivers peak torque in first gear from rest.",
               "Parking-brake hold is limited by tyre grip, and by the brake's holding torque when it is given.",
               "Side-slope rollover uses the static stability factor t/2h, which ignores suspension and tyre compliance "
               "(the real threshold is lower).",
               "Disc temperatures on the descent use the lumped brake-disc model (reduced-order, ±25%)."]


def hills_run(rc) -> RunOutput:
    from ...vehicle.thermal_roms import BrakeDisc
    p = rc.params
    v, vd, note = vehicle_from(rc, rc.setup, p)
    v, snote = apply_surface(v, p)
    rho = _air_density(rc.project, rc.setup)
    R = v.wheel_radius()
    g = abs(p["grade_pct"]) / 100
    src = {"solver": "Veltr slope performance", "run": rc.run["id"]}
    m: dict = {}
    charts = {}

    rc.progress(0.05, "Climbing ability by gear")
    gr = S.gradeability(v, rho)
    gears = gr["per_gear"]
    charts["gears"] = chart("Steepest climb by gear", "Gear", "Slope (%)", [{"name": "Steepest climb", "x": list(range(len(gears))),
                                                                              "y": [100 * x["grade"] for x in gears]}],
                            kind="bar", categories=[f"Gear {x['gear']}" for x in gears])
    _metric(m, src, "max_grade_pct", 100 * gr["max_grade"], "%", "Steepest climb (any gear)", "max")
    _metric(m, src, "traction_grade_pct", 100 * S.traction_limit_grade(v), "%", "Steepest slope the driven wheels can grip", "max")
    if gears:
        _metric(m, src, "hill_start_pct", 100 * gears[0]["grade"], "%", "Steepest hill start (1st gear)", "max")

    rc.progress(0.2, "Steady climbing speed")
    grades = np.linspace(0.0, 0.40, 17)
    vg = np.linspace(0.5, v.powertrain.top_speed_by_gearing(R), 300)
    env = v.powertrain.wheel_force_envelope(vg, R)["max_force"]
    drag = np.array([v.aero.forces(x, rho)["drag"] for x in vg])
    climb = []
    for gg in grades:
        th = np.arctan(gg)
        need = v.mass * G * np.sin(th) + S._rolling(v, th) + drag
        trac = np.array([S.traction_on_grade(v, th, x, rho) for x in vg[::10]])
        trac = np.interp(vg, vg[::10], trac)
        ok = np.minimum(env, trac) >= need
        climb.append(vg[ok].max() * 3.6 if ok.any() else np.nan)
    charts["climb"] = chart("Top speed on a climb", "Slope (%)", "Speed (km/h)", [{"name": "Top speed", "x": grades * 100, "y": climb}])

    rc.progress(0.35, "Parking brake")
    pb = p["parking_brake"]
    pt = p["parking_torque_nm"]
    up, down = S.parking_grade(v, True, pb, pt), S.parking_grade(v, False, pb, pt)
    _metric(m, src, "park_uphill_pct", 100 * up, "%", "Parking brake holds, facing uphill", "max")
    _metric(m, src, "park_downhill_pct", 100 * down, "%", "Parking brake holds, facing downhill", "max")

    rc.progress(0.45, "Braking on slopes")
    V = p["brake_speed_kmh"] / 3.6
    sl = np.linspace(-0.30, 0.30, 13)
    dist = [S.stopping_distance(v, V, x, rho)["distance"] for x in sl]
    charts["stopping"] = chart(f"Stopping distance from {p['brake_speed_kmh']:g} km/h", "Slope (%, + = uphill)", "Distance (m)",
                               [{"name": "Stopping distance", "x": sl * 100, "y": np.where(np.isfinite(dist), dist, np.nan)}])
    for key, gx, lab in (("stop_flat_m", 0.0, "on the flat"), ("stop_downhill_m", -g, f"{100 * g:g}% downhill"),
                         ("stop_uphill_m", g, f"{100 * g:g}% uphill")):
        d = S.stopping_distance(v, V, gx, rho)["distance"]
        _metric(m, src, key, d, "m", f"Stopping distance from {p['brake_speed_kmh']:g} km/h {lab}", "min")

    rc.progress(0.6, "Acceleration on slopes")
    target = p["accel_target_kmh"] / 3.6
    sl_up = np.linspace(0.0, 0.30, 7)
    tt = [S.accel_time(v, x, target, rho) for x in sl_up]
    charts["accel"] = chart(f"0-{p['accel_target_kmh']:g} km/h on a climb", "Slope (%)", "Time (s)",
                            [{"name": "Time", "x": sl_up * 100, "y": [_nan(x) for x in tt]}])
    t_flat, t_up = S.accel_time(v, 0.0, target, rho), S.accel_time(v, g, target, rho)
    _metric(m, src, "accel_flat_s", t_flat, "s", f"0-{p['accel_target_kmh']:g} km/h on the flat (no shift pauses)", "min")
    _metric(m, src, "accel_uphill_s", t_up, "s", f"0-{p['accel_target_kmh']:g} km/h on a {100 * g:g}% climb", "min")

    rc.progress(0.75, "Long descent")
    discs = {}
    for axle in ("front", "rear"):
        d = vd.get(f"brake_disc_{axle}") or {}
        discs[axle] = BrakeDisc(**{k: x for k, x in d.items() if k in BrakeDisc.__dataclass_fields__}, **({} if "wheel_radius" in d else {"wheel_radius": R}))
    dg = -abs(p["descent_grade_pct"]) / 100
    ds = p["descent_speed_kmh"] / 3.6
    dsc = S.descent(v, dg, ds, p["descent_length_m"], discs["front"], discs["rear"], int(p["engine_brake_gear"]),
                    T0=p["initial_temp_c"], T_amb=p["ambient_c"], rho=rho)
    every = max(1, len(dsc["discs"]["front"]["t"]) // 400)
    charts["descent"] = chart(f"Disc temperature down {p['descent_length_m'] / 1e3:g} km at {abs(dg) * 100:g}%",
                              "Time (s)", "Temperature (°C)",
                              [{"name": f"{a.title()} disc", "x": dsc["discs"][a]["t"][::every], "y": dsc["discs"][a]["T"][::every]}
                               for a in ("front", "rear")])
    rom = {**src, "solver": "Veltr brake disc ROM", "fidelity": "reduced-order (±25%)"}
    _metric(m, rom, "descent_brake_kw", dsc["brake_power"] / 1e3, "kW", "Brake power holding speed on the descent", "min", "thermal", False)
    for a in ("front", "rear"):
        _metric(m, rom, f"descent_{a}_disc_C", dsc["discs"][a]["peak"], "°C", f"{a.title()} disc temperature at the bottom", "min",
                "thermal", False)

    ss = S.side_slope(v)
    _metric(m, src, "rollover_deg", ss["rollover_deg"], "°", "Side slope where the car tips (static)", "max")
    _metric(m, src, "side_slide_deg", ss["slide_deg"], "°", "Side slope where the tyres slide", "max")
    summary = {"gradeability": gears, "side_slope": ss, "parking_brake_on": pb,
               "descent": {"grade_pct": dg * 100, "speed_kmh": ds * 3.6, "length_m": p["descent_length_m"],
                           "engine_brake_force_N": dsc["engine_brake_force"], "brake_force_N": dsc["brake_force"]},
               "surface": SURFACE_LABELS.get(p.get("surface"), p.get("surface"))}
    peak = max(dsc["discs"]["front"]["peak"], dsc["discs"]["rear"]["peak"])
    ctx = {"vehicle": v, "brake_peak_temp": peak, "brake_max_temp": min(discs["front"].max_temp, discs["rear"].max_temp),
           "hills": {"park_up": up, "park_down": down, "parking_brake": pb}}
    return RunOutput(metrics=m, summary=summary, assumptions=HILL_LIMITS + [x for x in (note, snote) if x], charts=charts,
                     insight_ctx=ctx, notes=[x for x in (note, snote) if x])


register(SimType(
    id="vehicle.hills", name="Hills and slopes", category="vehicle", run=hills_run,
    solver="Veltr slope performance (quasi-static) + brake disc ROM",
    description="Climbing ability by gear, hill starts, parking-brake hold uphill and downhill, braking and acceleration on slopes, "
                "brake temperatures on a long descent and side-slope tip-over.",
    params=[Param("grade_pct", 12.0, "Slope for the checks", "%", min=0, max=60, group="Slope"),
            Param("brake_speed_kmh", 100.0, "Braking from", "km/h", min=10, max=300, group="Slope"),
            Param("accel_target_kmh", 100.0, "Accelerate to", "km/h", min=10, max=300, group="Slope"),
            Param("parking_brake", "rear", "Parking brake acts on", kind="choice", choices=["rear", "front", "all"],
                  choice_labels={"rear": "Rear wheels", "front": "Front wheels", "all": "All wheels"}, group="Slope"),
            Param("parking_torque_nm", 0.0, "Parking brake torque (0 = tyre grip only)", "N·m", min=0, max=20000, group="Slope",
                  help="Holding torque of the parking brake summed over its wheels. Without it the result is the tyre-grip limit, "
                       "which is usually well above what the brake itself holds."),
            Param("descent_grade_pct", 8.0, "Descent slope", "%", min=1, max=30, group="Descent"),
            Param("descent_length_m", 5000.0, "Descent length", "m", min=100, max=50000, group="Descent"),
            Param("descent_speed_kmh", 60.0, "Speed held on the descent", "km/h", min=10, max=200, group="Descent"),
            Param("engine_brake_gear", 0, "Engine or regenerative braking in gear (0 = none)", kind="int", min=0, max=10, group="Descent",
                  help="Gear held on the descent; its closed-throttle drag (or an electric motor's regeneration) takes part of the load off the brakes."),
            Param("initial_temp_c", 40.0, "Disc temperature at the top", "°C", group="Descent"),
            Param("ambient_c", 20.0, "Ambient temperature", "°C", group="Descent"),
            *surface_params(),
            Param("aero_from_run", "", "Aero coefficients from run", kind="text", advanced=True)],
    presets={}, estimate=lambda project, setup, p: {"seconds": 4.0, "memory_bytes": 3e7}, resource="light", needs=("vehicle",),
    insight_kinds=("vehicle",), version="1",
    validation="Traction-limited climb vs mu a/(L - mu h) (RWD), mu b/(L + mu h) (FWD), mu (AWD); parking brake vs the same "
               "closed forms; braking distance vs V^2/(2 mu g) with ideal bias (tests/test_scenarios.py).",
    status="validated"))


# ------------------------------------------------------------------ ride
RIDE_LIMITS = ["Linear quarter-car per axle (body, wheel, spring, damper, tyre): no pitch or roll coupling, no seat or "
               "engine-mount dynamics. Rear wheels meet an obstacle wheelbase/speed after the front.",
               "Point-contact tyre: real tyres envelop short bumps and potholes, so sharp-edged results are pessimistic.",
               "Road roughness from ISO 8608 classes (waviness 2). Comfort uses ISO 2631-1 Wk weighting of the body acceleration at "
               "the wheel; the seat usually reduces it, so the labels are a conservative guide.",
               "In time, linear spring and damper with a bump stop (a spring 5x the wheel rate) at the bump travel, and a tyre that "
               "can leave the road; no rebound stop. The spectra and RMS values are linear (tyre always in contact)."]


def ride_run(rc) -> RunOutput:
    p = rc.params
    v, vd, note = vehicle_from(rc, rc.setup, p)
    V = p["speed_kmh"] / 3.6
    cls = p["road_class"]
    src = {"solver": "Veltr quarter-car ride", "run": rc.run["id"]}
    m: dict = {}
    qs = {a: S.QuarterCar.from_vehicle(v, a) for a in ("front", "rear")}
    charts = {}
    f_plot = np.geomspace(0.3, 40.0, 300)

    rc.progress(0.05, f"ISO 8608 class {cls} road at {p['speed_kmh']:g} km/h")
    spec = {a: q.spectral_rms(cls, V) for a, q in qs.items()}
    psd_series, tr_series = [], []
    for a, q in qs.items():
        fr = q.natural_frequencies()
        sp = spec[a]
        lab = a.title()
        _metric(m, src, f"{a}_body_hz", fr["body_hz"], "Hz", f"{lab} body frequency (on the tyre)")
        _metric(m, src, f"{a}_hop_hz", fr["wheel_hop_hz"], "Hz", f"{lab} wheel-hop frequency")
        _metric(m, src, f"{a}_comfort_rms", sp["accel_wk_rms"], "m/s²", f"{lab} weighted body acceleration (ISO 2631 Wk)", "min")
        _metric(m, src, f"{a}_travel_rms_mm", 1e3 * sp["travel_rms"], "mm", f"{lab} suspension travel, RMS", "min")
        _metric(m, src, f"{a}_tyre_load_rms_pct", 100 * sp["tyre_rms"] / q.static_tyre_load, "%",
                f"{lab} tyre load variation, RMS (% of static)", "min")
        psd_series.append({"name": f"{lab} (Wk weighted)", "x": f_plot, "y": np.interp(f_plot, sp["f"], sp["accel_wk_psd"], left=0, right=0)})
        tr_series.append({"name": lab, "x": f_plot, "y": np.abs(q.response(f_plot)["accel"]) / (2 * np.pi * f_plot) ** 2})
    charts["psd"] = chart(f"Body acceleration spectrum, class {cls} road at {p['speed_kmh']:g} km/h", "Frequency (Hz)",
                          "PSD ((m/s²)²/Hz)", psd_series, log_x=True)
    charts["transmissibility"] = chart("Road-to-body transmissibility", "Frequency (Hz)", "Body / road displacement", tr_series, log_x=True)
    speeds = np.linspace(20.0, max(160.0, p["speed_kmh"]), 15)
    charts["comfort_speed"] = chart(f"Weighted body acceleration vs speed, class {cls}", "Speed (km/h)", "Weighted RMS (m/s²)",
                                    [{"name": a.title(), "x": speeds, "y": [q.spectral_rms(cls, x / 3.6, 1500)["accel_wk_rms"] for x in speeds]}
                                     for a, q in qs.items()])
    worst = max(spec[a]["accel_wk_rms"] for a in qs)
    comfort = S.comfort_label(worst)

    # time domain: a stretch of random road, then a bump and a pothole
    rc.progress(0.4, "Random road in time")
    x, z = S.random_road(cls, p["random_length_m"], dx=0.05, seed=int(p["seed"]))
    t = x / V
    flags = []
    rr = {}
    for a, q in qs.items():
        delay = v.wheelbase / V if a == "rear" else 0.0
        zr = np.interp(t - delay, t, z, left=z[0])
        rr[a] = q.simulate(t, zr)
        peak = float(np.max(rr[a]["travel"]))
        _metric(m, src, f"{a}_random_peak_travel_mm", 1e3 * peak, "mm", f"{a.title()} peak bump travel on the random road", "min")
        if peak > q.travel:
            flags.append(f"{a.title()} suspension reaches the bump stop on the class {cls} road ({1e3 * peak:.0f} mm of {1e3 * q.travel:.0f} mm).")
        if rr[a]["airborne_s"] > 0:
            flags.append(f"{a.title()} wheels leave the road on the class {cls} road at {p['speed_kmh']:g} km/h "
                         f"({1e3 * rr[a]['airborne_s']:.0f} ms over {p['random_length_m']:g} m).")
    n10 = t <= min(10.0, t[-1])
    ev = max(1, int(n10.sum()) // 800)
    charts["random"] = chart(f"Body acceleration on a class {cls} road (first {min(10.0, t[-1]):.0f} s)", "Time (s)", "Acceleration (m/s²)",
                             [{"name": a.title(), "x": t[n10][::ev], "y": rr[a]["accel"][n10][::ev]} for a in qs])

    rc.progress(0.7, "Bump and pothole")
    events = {"bump": (p["bump_height_mm"] / 1e3, p["bump_length_m"], p["bump_speed_kmh"] / 3.6),
              "pothole": (-p["pothole_depth_mm"] / 1e3, p["pothole_length_m"], p["pothole_speed_kmh"] / 3.6)}
    for ev_name, (h, length, spd) in events.items():
        if h == 0:
            continue
        tail = v.wheelbase / spd + 1.2
        tb, zb = S.bump_profile(h, length, spd, tail=tail)
        res = {}
        for a, q in qs.items():
            delay = v.wheelbase / spd if a == "rear" else 0.0
            zr = np.interp(tb - delay, tb, zb, left=0.0)
            res[a] = q.simulate(tb, zr)
            lab = a.title()
            peak = float(np.max(res[a]["travel"]))
            minc = float(np.min(res[a]["contact"]))
            _metric(m, src, f"{ev_name}_{a}_peak_travel_mm", 1e3 * peak, "mm", f"{ev_name.title()}: {a} peak bump travel", "min")
            _metric(m, src, f"{ev_name}_{a}_min_contact_pct", 100 * minc / q.static_tyre_load, "%",
                    f"{ev_name.title()}: {a} lowest tyre load (% of static)", "max")
            _metric(m, src, f"{ev_name}_{a}_peak_accel", float(np.max(np.abs(res[a]["accel"]))), "m/s²",
                    f"{ev_name.title()}: {a} peak body acceleration", "min")
            _metric(m, src, f"{ev_name}_{a}_airborne_ms", 1e3 * res[a]["airborne_s"], "ms", f"{ev_name.title()}: {a} wheel off the road", "min")
            if peak > q.travel:
                flags.append(f"{ev_name.title()}: the {a} suspension reaches the bump stop ({1e3 * peak:.0f} mm of {1e3 * q.travel:.0f} mm).")
            if res[a]["airborne_s"] > 0:
                flags.append(f"{ev_name.title()}: the {a} wheels leave the road for {1e3 * res[a]['airborne_s']:.0f} ms.")
        step = max(1, len(tb) // 700)
        what = f"{abs(h) * 1e3:g} mm {'bump' if h > 0 else 'pothole'}, {length:g} m long, at {spd * 3.6:g} km/h"
        charts[f"{ev_name}_travel"] = chart(f"{ev_name.title()} ({what}): suspension travel", "Time (s)", "Travel (mm, + = bump)",
                                            [{"name": a.title(), "x": tb[::step], "y": 1e3 * res[a]["travel"][::step]} for a in qs])
        charts[f"{ev_name}_contact"] = chart(f"{ev_name.title()} ({what}): tyre load", "Time (s)", "Vertical load (kN)",
                                             [{"name": a.title(), "x": tb[::step], "y": res[a]["contact"][::step] / 1e3} for a in qs])
    summary = {"road_class": cls, "road": S.ISO8608_DESC[cls], "speed_kmh": p["speed_kmh"], "comfort": comfort, "flags": flags,
               "quarter_cars": {a: {"sprung_kg": q.ms, "unsprung_kg": q.mu, "wheel_rate_N_m": q.ks, "damping_N_s_m": q.cs,
                                    "tyre_rate_N_m": q.kt, "bump_travel_m": q.travel} for a, q in qs.items()}}
    ctx = {"vehicle": v, "ride": {"comfort": comfort, "worst_rms": worst, "flags": flags, "road_class": cls,
                                  "speed_kmh": p["speed_kmh"],
                                  "tyre_rms_pct": max(100 * spec[a]["tyre_rms"] / qs[a].static_tyre_load for a in qs)}}
    return RunOutput(metrics=m, summary=summary, assumptions=RIDE_LIMITS + ([note] if note else []), charts=charts,
                     insight_ctx=ctx, notes=flags + ([note] if note else []))


register(SimType(
    id="vehicle.ride", name="Ride over rough roads, bumps and potholes", category="vehicle", run=ride_run,
    solver="Veltr quarter-car ride (frequency and time domain)",
    description="Comfort (ISO 2631 weighting), suspension travel and tyre grip variation on ISO 8608 road classes, and the response to "
                "a single bump and pothole, front and rear.",
    params=[Param("road_class", "C", "Road roughness (ISO 8608)", kind="choice", choices=list(S.ISO8608),
                  choice_labels={k: f"{k}: {d}" for k, d in S.ISO8608_DESC.items()}, group="Road"),
            Param("speed_kmh", 72.0, "Speed", "km/h", min=5, max=300, group="Road"),
            Param("bump_height_mm", 50.0, "Bump height (0 = skip)", "mm", min=0, max=300, group="Bump"),
            Param("bump_length_m", 0.5, "Bump length", "m", min=0.05, max=10, group="Bump"),
            Param("bump_speed_kmh", 30.0, "Speed over the bump", "km/h", min=2, max=200, group="Bump"),
            Param("pothole_depth_mm", 60.0, "Pothole depth (0 = skip)", "mm", min=0, max=300, group="Pothole"),
            Param("pothole_length_m", 0.6, "Pothole length", "m", min=0.05, max=5, group="Pothole"),
            Param("pothole_speed_kmh", 50.0, "Speed over the pothole", "km/h", min=2, max=200, group="Pothole"),
            Param("random_length_m", 400.0, "Random road length", "m", min=50, max=5000, advanced=True, group="Road"),
            Param("seed", 1, "Random road seed", kind="int", min=0, max=10000, advanced=True, group="Road")],
    presets={"preview": {"random_length_m": 150.0}, "standard": {"random_length_m": 400.0}, "high": {"random_length_m": 2000.0}},
    preset_notes={"standard": "Time-domain RMS within 7% of the spectral RMS in the test suite; frequencies exact for the linear model."},
    estimate=lambda project, setup, p: {"seconds": 2.0 + p["random_length_m"] / 500, "memory_bytes": 5e7}, resource="light",
    needs=("vehicle",), insight_kinds=("vehicle",), version="1",
    validation="2-DOF natural frequencies vs eigenvalues, Wk weighting vs the ISO 2631-1 table (2%), spectral vs time-domain RMS "
               "(7%) (tests/test_scenarios.py).",
    status="validated"))
