"""Automated driver testing on the transient vehicle model.

The automated drivers (beginner to optimal) drive the vehicle around one or more tracks, in one or more weather
conditions and for one or more vehicle configurations, using the same physics as the interactive simulator. The run
reports lap times, how long each driver took to get used to the car, telemetry, lap comparisons, scores, engineering
findings and suggested changes, which are checked by driving the changed car again.
"""
from __future__ import annotations

import itertools
import math
import multiprocessing
import os
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import numpy as np

from ...analytics.metrics import Metric
from ...vehicle import batch
from ...vehicle import driver as DR
from ...vehicle import dynamics as D
from ...vehicle import evaluation as E
from ..results import chart, write_series
from . import Param, RunOutput, SimType, register
from .vehicle import track_from, vehicle_from

MAX_DRIVES = 400
SKILL_NAMES = {k: DR.SKILLS[k].name for k in DR.SKILL_ORDER}
WEATHER_LABELS = {k: v["name"] for k, v in D.WEATHER.items()}

NOT_CERTIFICATION = ("These results come from a simulation with modelled drivers. They support engineering decisions; "
                     "they are not a safety assessment or certification and do not replace physical testing.")


def _list(x) -> list[str]:
    if not x:
        return []
    if isinstance(x, (list, tuple)):
        return [str(i).strip() for i in x if str(i).strip()]
    return [i.strip() for i in str(x).replace(";", ",").split(",") if i.strip()]


def _uniq(xs) -> list:
    out = []
    for x in xs:
        if x and x not in out:
            out.append(x)
    return out


def _workers(rc, n: int, p: dict) -> int:
    want = int(p.get("workers") or 0)
    if want <= 0:
        want = max(1, min(rc.threads, (os.cpu_count() or 2) - 1))
    return max(1, min(want, n))


def _run_jobs(rc, fn, specs: list[dict], f0: float, f1: float, label: str, on_done=None) -> dict:
    """``on_done(result)`` may return a dict of live analytics for the job."""
    """Run work items in worker processes (or here, with one worker); returns key -> result. Stops early when the
    run is cancelled and returns what finished."""
    out: dict = {}
    n = len(specs)
    if n == 0:
        return out
    workers = _workers(rc, n, rc.params)
    if workers <= 1:
        for i, sp in enumerate(specs):
            if rc.cancelled():
                break
            r = fn(sp)
            out[r["key"]] = r
            live = on_done(r) if on_done else None
            rc.progress(f0 + (f1 - f0) * (i + 1) / n, f"{label}: {i + 1} of {n}", live)
        return out
    rc.log(f"{label}: {n} drives on {workers} worker processes")
    ctx = multiprocessing.get_context("spawn")  # never fork a server process that runs threads
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        pending = {ex.submit(fn, sp) for sp in specs}
        while pending:
            done, pending = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
            for f in done:
                r = f.result()
                out[r["key"]] = r
                live = on_done(r) if on_done else None
                rc.progress(f0 + (f1 - f0) * len(out) / n, f"{label}: {len(out)} of {n}", live)
            if rc.cancelled():
                for f in pending:
                    f.cancel()
                break
    return out


def _case_label(vname: str, tname: str, wkey: str, multi: dict) -> str:
    parts = []
    if multi["vehicles"]:
        parts.append(vname)
    if multi["tracks"]:
        parts.append(tname)
    if multi["weather"]:
        parts.append(WEATHER_LABELS.get(wkey, wkey))
    return " · ".join(parts) or f"{vname} on {tname}"


def _lap_table(res: DR.DriveResult) -> list[dict]:
    return [{"lap": lp.number, "time": lp.time, "valid": lp.valid, "incidents": lp.incidents,
             "mistakes": [m.get("mistake") for m in lp.mistakes], "belief": lp.belief, "driving_time": lp.driving_time,
             "zone_times": lp.zone_times} for lp in res.laps]


TELEMETRY_CHANNELS_LIGHT = ("t", "v", "throttle", "brake", "steer", "gear", "ax", "ay", "beta")


def _telemetry(res: DR.DriveResult) -> dict:
    """Best, first and last laps with every channel; the other laps with the main channels."""
    best = res.best()
    keep_full = {lp.number for lp in (best, res.laps[0] if res.laps else None, res.laps[-1] if res.laps else None) if lp}
    laps = {}
    for lp in res.laps:
        chans = lp.data if lp.number in keep_full else {k: lp.data[k] for k in TELEMETRY_CHANNELS_LIGHT if k in lp.data}
        laps[str(lp.number)] = {k: np.round(np.asarray(v, float), 4) for k, v in chans.items()}
    return {"s": res.laps[0].s if res.laps else [], "units": DR.UNITS, "best_lap": best.number if best else None, "laps": laps}


def drivertest_run(rc) -> RunOutput:
    p = rc.params
    project, setup = rc.project, rc.setup
    skills = [k for k in DR.SKILL_ORDER if p.get(f"skill_{k}")]
    if not skills:
        raise ValueError("choose at least one driver skill level")
    weathers = _uniq([p["weather"]] + _list(p.get("also_weather")))
    for w in weathers:
        if w not in D.WEATHER:
            raise ValueError(f"unknown weather {w!r}; choose from {', '.join(D.WEATHER)}")
    track_ids = _uniq([setup.get("track") or p.get("track")] + _list(p.get("also_tracks")))
    vehicle_ids = _uniq([setup.get("vehicle")] + _list(p.get("also_vehicles")))
    laps, repeats = int(p["laps"]), int(p["repeats"])
    rough = None if p["roughness"] == "none" else p["roughness"]
    opts = D.Options(tyre_temperature=bool(p["tyre_temperature"]), roughness=rough, kerbs=bool(p["kerbs"]), dt=float(p["dt"]))
    aids = {"abs": bool(p["abs"]), "tc": bool(p["tc"])}
    tyres = p["tyres"]

    rc.progress(0.01, "Preparing vehicles and tracks")
    vehicles, notes = {}, []
    for vid in vehicle_ids:
        v, vd, note = vehicle_from(project, {**setup, "vehicle": vid}, p)
        vehicles[vid] = (v, vd.get("name") or vid)
        if note:
            notes.append(note)
    tracks = {}
    for tid in track_ids:
        tr = track_from(project, {**setup, "track": tid}, p)
        road = D.road_from_track(tr, roughness=rough, kerbs=bool(p["kerbs"]))
        tracks[tid] = (tr, road)
        notes.extend(tr.meta.get("warnings", []))
    multi = {"vehicles": len(vehicles) > 1, "tracks": len(tracks) > 1, "weather": len(weathers) > 1}
    cases = []
    for (vid, (v, vname)), (tid, (tr, road)), wk in itertools.product(vehicles.items(), tracks.items(), weathers):
        weather = D.Weather(kind=wk, wind_speed=float(p["wind_speed"]), wind_from_deg=float(p["wind_from_deg"]))
        line = DR.racing_line(road, car_width=max(v.track_front, v.track_rear) + 0.25)
        corners = DR.find_corners(road, line)
        cases.append({"index": len(cases), "vehicle_id": vid, "vehicle_name": vname, "vehicle": v, "track_id": tid,
                      "track_name": tr.name, "road": road, "weather_key": wk, "weather": weather, "line": line,
                      "corners": corners, "label": _case_label(vname, tr.name, wk, multi)})
    n_drives = len(cases) * len(skills) * repeats
    if n_drives > MAX_DRIVES:
        raise ValueError(f"{n_drives} drives requested (cases x skill levels x repeats); the limit for one run is {MAX_DRIVES}")

    specs = []
    for c in cases:
        for si, sk in enumerate(skills):
            for r in range(repeats):
                specs.append({"key": (c["index"], sk, r), "vehicle": c["vehicle"], "road": c["road"], "weather": c["weather"],
                              "skill": sk, "laps": laps, "seed": int(p["seed"]) + 1009 * r + 17 * si, "options": opts,
                              "line": c["line"], "corners": c["corners"], "aids": aids, "tyres": tyres})
    live_laps: dict = {}

    def on_done(r):
        ci, sk, rep = r["key"]
        res = r["result"]
        live_laps.setdefault(sk, []).append({"case": ci, "repeat": rep, "laps": [float(x) for x in res.lap_times()],
                                             "status": res.adaptation.get("status"),
                                             "settled_lap": res.adaptation.get("settled_lap")})
        return {"drivertest": {"drives": live_laps}}

    t0 = time.time()
    verify_on = bool(p["verify"]) and "professional" in skills
    f_drive = 0.8 if verify_on else 0.95
    results = _run_jobs(rc, batch.drive_job, specs, 0.03, f_drive, "Automated drivers", on_done)
    if not results:
        from ..jobs import Cancelled
        raise Cancelled()
    partial = len(results) < len(specs)
    drive_wall = time.time() - t0

    # ---------------------------------------------------------------- evaluation per case
    rc.progress(f_drive, "Evaluating")
    case_out = []
    for c in cases:
        runs = {}
        for sk in skills:
            rs = [results[(c["index"], sk, r)]["result"] for r in range(repeats) if (c["index"], sk, r) in results]
            if rs:
                runs[sk] = rs
        if not runs:
            continue
        rho = c["weather"].density()
        try:
            qss = E.qss_on_line(c["vehicle"], c["road"], c["line"], rho=rho)
        except Exception as e:  # the comparison is optional
            qss = None
            notes.append(f"Quasi-steady comparison lap failed for {c['label']}: {e}")
        case = E.CaseResult(c["vehicle"], c["road"], c["weather"], runs, qss_time=qss, label=c["label"])
        ev = E.evaluate(case)
        c["case"] = case
        c["eval"] = ev
        case_out.append(c)

    # ---------------------------------------------------------------- verification of the suggestions
    if verify_on and not rc.cancelled():
        vspecs = []
        n_ver = int(p["verify_count"])
        for c in case_out:
            sug = c["eval"]["suggestions"][:n_ver]
            if not sug or "professional" not in c["case"].runs:
                continue
            bel = c["case"].runs["professional"][0].belief
            common = {"road": c["road"], "weather": c["weather"], "belief": bel, "laps": int(p["verify_laps"]),
                      "seed": int(p["seed"]) + 4242, "tyres": tyres, "line": c["line"], "corners": c["corners"], "options": opts}
            vspecs.append({**common, "key": (c["index"], -1), "vehicle": c["vehicle"], "aids": aids})
            for j, sgg in enumerate(sug):
                v2, a2 = E.apply_changes(c["vehicle"], sgg["changes"], aids)
                vspecs.append({**common, "key": (c["index"], j), "vehicle": v2, "aids": a2})
        vres = _run_jobs(rc, batch.verify_job, vspecs, f_drive, 0.97, "Checking suggested changes")
        for c in case_out:
            base = vres.get((c["index"], -1))
            if not base:
                continue
            checked = []
            for j, sgg in enumerate(c["eval"]["suggestions"][:n_ver]):
                rr = vres.get((c["index"], j))
                checked.append(E.verdict(base["result"], sgg, rr["result"]) if rr else sgg)
            c["eval"]["suggestions"] = checked + c["eval"]["suggestions"][n_ver:]
            c["eval"]["verification"] = {"driver": E.VERIFY_NOTE, "laps": int(p["verify_laps"]), "base": base["result"]}

    # ---------------------------------------------------------------- files, charts, metrics
    rc.progress(0.98, "Writing telemetry")
    files = []
    summary_cases = []
    for c in case_out:
        ev = c["eval"]
        drivers = {}
        for sk, rs in c["case"].runs.items():
            for r_i, res in enumerate(rs):
                fname = f"telemetry_c{c['index']}_{sk}_{r_i}.json"
                write_series(rc.path(fname), _telemetry(res))
                files.append(fname)
            r0 = rs[0]
            best = r0.best()
            drivers[sk] = {"name": SKILL_NAMES[sk], "repeats": [{"laps": _lap_table(res), "events": res.events,
                                                                 "adaptation": res.adaptation, "wall_s": res.wall_time,
                                                                 "sim_s": res.sim_time,
                                                                 "telemetry": f"telemetry_c{c['index']}_{sk}_{i}.json"}
                                                                for i, res in enumerate(rs)],
                           "best_lap": best.time if best else None, "skill": DR.SKILLS[sk].to_dict()}
        line, road = c["line"], c["road"]
        every = max(1, len(line.x) // 1200)
        summary_cases.append({
            "index": c["index"], "label": c["label"], "vehicle_id": c["vehicle_id"], "vehicle_name": c["vehicle_name"],
            "track_id": c["track_id"], "track_name": c["track_name"], "track_length_m": road.length, "closed": road.closed,
            "weather": c["weather_key"], "weather_name": WEATHER_LABELS.get(c["weather_key"]),
            "qss_lap": c["case"].qss_time, "drivers": drivers, "corners": c["corners"],
            "line": {"x": np.asarray(line.x[::every]).tolist(), "y": np.asarray(line.y[::every]).tolist(),
                     "n": np.asarray(line.n[::every]).tolist(), "s": np.asarray(road.table[::every, D.T_S]).tolist()},
            "evaluation": {k: ev[k] for k in ("scores", "measures", "rules", "mistakes", "incidents", "findings",
                                              "suggestions", "adaptation", "corner_times", "basis") if k in ev}
                          | ({"verification": ev["verification"]} if "verification" in ev else {}),
        })
    primary = case_out[0]
    charts = _charts(primary, skills)
    if len(case_out) > 1:
        charts["cases"] = chart("Best lap by test case", "Test case", "Best clean lap (s)",
                                [{"name": SKILL_NAMES[sk], "x": [c["index"] + 1 for c in case_out if sk in c["case"].runs
                                                                 and E._best(c["case"].runs[sk])],
                                  "y": [E._best(c["case"].runs[sk]) for c in case_out if sk in c["case"].runs
                                        and E._best(c["case"].runs[sk])]} for sk in skills], kind="scatter")
    metrics = _metrics(primary, rc.run["id"])
    fastest = _fastest(primary)
    sl = slice(None, None, max(1, len(fastest.s) // 1500)) if fastest else slice(None)
    summary = {"kind": "drivertest", "cases": summary_cases, "skills": skills, "laps": laps, "repeats": repeats,
               "drives": len(results), "drives_requested": len(specs), "partial": partial, "wall_s": drive_wall,
               "tyres": tyres, "aids": aids, "options": {"tyre_temperature": opts.tyre_temperature, "roughness": rough,
                                                        "kerbs": opts.kerbs, "dt": opts.dt},
               "track": {"name": primary["track_name"], "length_m": primary["road"].length},
               "not_certification": NOT_CERTIFICATION}
    if fastest is not None:
        summary["map"] = {"x": np.asarray(fastest.data["x"][sl], float).tolist(), "y": np.asarray(fastest.data["y"][sl], float).tolist(),
                          "v": np.asarray(fastest.data["v"][sl], float).tolist()}
    assumptions = ([NOT_CERTIFICATION] + list(D.LIMITATIONS) + list(DR.ASSUMPTIONS)
                   + [f"{k.capitalize()}: {t}" for k, t in E.BASIS.items()] + notes)
    return RunOutput(metrics=metrics, summary=summary, assumptions=assumptions, files=files, charts=charts,
                     viewport={"track_map": True}, notes=notes, status="partial" if partial or rc.cancelled() else "done")


def _fastest(c) -> DR.LapRecord | None:
    best = None
    for rs in c["case"].runs.values():
        for r in rs:
            b = r.best()
            if b is not None and b.valid and (best is None or b.time < best.time):
                best = b
    return best


def _charts(c, skills) -> dict:
    case = c["case"]
    runs = {sk: case.runs[sk][0] for sk in skills if sk in case.runs}
    charts = {}
    charts["lap_times"] = chart("Lap times", "Lap", "Lap time (s)",
                                [{"name": SKILL_NAMES[sk], "x": [lp.number for lp in r.laps], "y": [lp.time for lp in r.laps]}
                                 for sk, r in runs.items()])
    charts["confidence"] = chart("Cornering grip the driver is using", "Lap", "Share of the car's grip envelope",
                                 [{"name": SKILL_NAMES[sk], "x": [lp.number for lp in r.laps],
                                   "y": [lp.belief.get("lateral", float("nan")) for lp in r.laps]} for sk, r in runs.items()])
    bests = {sk: r.best() for sk, r in runs.items() if r.best() is not None}
    if bests:
        any_lp = next(iter(bests.values()))
        every = max(1, len(any_lp.s) // 1200)
        sl = slice(None, None, every)
        charts["speed"] = chart("Speed on each driver's best lap", "Distance (m)", "Speed (km/h)",
                                [{"name": SKILL_NAMES[sk], "x": lp.s[sl], "y": np.asarray(lp.data["v"])[sl] * 3.6}
                                 for sk, lp in bests.items()])
        ref_sk = "optimal" if "optimal" in bests else min(bests, key=lambda k: bests[k].time)
        ref = bests[ref_sk]
        charts["delta"] = chart(f"Time lost to the {SKILL_NAMES[ref_sk].lower()} driver's best lap", "Distance (m)", "Delta (s)",
                                [{"name": SKILL_NAMES[sk], "x": ref.s[sl], "y": E.delta_time(ref, lp)["delta"][sl]}
                                 for sk, lp in bests.items() if sk != ref_sk])
        fast = bests[ref_sk]
        charts["gg"] = chart(f"g-g diagram ({SKILL_NAMES[ref_sk].lower()} driver's best lap)", "Lateral (g)", "Longitudinal (g)",
                             [{"name": SKILL_NAMES[ref_sk], "x": np.asarray(fast.data["ay"])[sl] / 9.81,
                               "y": np.asarray(fast.data["ax"])[sl] / 9.81}], kind="scatter")
        pro_sk = "professional" if "professional" in bests else ref_sk
        pro = bests[pro_sk]
        charts["tyres"] = chart(f"Tyre temperatures ({SKILL_NAMES[pro_sk].lower()} driver's best lap)", "Distance (m)",
                                "Temperature (°C)", [{"name": n, "x": pro.s[sl], "y": np.asarray(pro.data[f"tyre_{w}"])[sl]}
                                                      for n, w in (("Front left", "fl"), ("Front right", "fr"),
                                                                   ("Rear left", "rl"), ("Rear right", "rr"))])
        charts["inputs"] = chart(f"Driver inputs ({SKILL_NAMES[pro_sk].lower()} driver's best lap)", "Distance (m)", "Pedal travel",
                                 [{"name": "Throttle", "x": pro.s[sl], "y": np.asarray(pro.data["throttle"])[sl]},
                                  {"name": "Brake", "x": pro.s[sl], "y": np.asarray(pro.data["brake"])[sl]}])
    return charts


def _metrics(c, run_id: str) -> dict:
    ev = c["eval"]
    src = {"solver": "Veltr transient vehicle model with automated drivers", "fidelity": "transient", "run": run_id}
    m: dict = {}

    def add(key, value, unit, label, direction=None, basis="calculated", group="drivers", verified=True):
        if value is None or (isinstance(value, float) and not math.isfinite(value)):
            return
        m[key] = Metric(key, float(value), unit, label, basis=basis, direction=direction, group=group, source=src, verified=verified)

    for sk, rs in c["case"].runs.items():
        add(f"best_lap_{sk}", E._best(rs), "s", f"Best clean lap, {SKILL_NAMES[sk].lower()} driver", "min")
        a = ev["adaptation"].get(sk, {})
        if a.get("time_to_adapt_s") is not None:
            add(f"adapt_time_{sk}", a["time_to_adapt_s"], "s", f"Driving time to get used to the car, {SKILL_NAMES[sk].lower()}",
                "min", basis="calculated from simulated lap times; the learning model is an approximation", group="adaptation")
            add(f"adapt_laps_{sk}", a["settled_lap"], "laps", f"Laps to get used to the car, {SKILL_NAMES[sk].lower()}", "min",
                basis="calculated from simulated lap times; the learning model is an approximation", group="adaptation")
            add(f"adapt_km_{sk}", a["distance_to_adapt_m"] / 1000, "km", f"Distance to get used to the car, {SKILL_NAMES[sk].lower()}",
                "min", basis="calculated from simulated lap times; the learning model is an approximation", group="adaptation")
        inc = sum(lp.incidents for r in rs for lp in r.laps)
        add(f"incidents_{sk}", inc, "", f"Spins and excursions, {SKILL_NAMES[sk].lower()} driver", "min")
    if c["case"].qss_time:
        add("qss_lap", c["case"].qss_time, "s", "Quasi-steady lap on the same line (calculated limit)", "min", group="reference")
    for k, sc in ev["scores"].items():
        add(f"score_{k}", sc["value"], "/100", f"{k.replace('_', ' ').capitalize()} score",
            None if k == "difficulty" else "max", basis="judgement: " + E.SCORE_RULES.get(k, ""), group="scores", verified=False)
    return m


def drivertest_estimate(project, setup, p) -> dict:
    skills = sum(1 for k in DR.SKILL_ORDER if p.get(f"skill_{k}")) or 1
    nw = 1 + len(_list(p.get("also_weather")))
    nt = 1 + len(_list(p.get("also_tracks")))
    nv = 1 + len(_list(p.get("also_vehicles")))
    drives = skills * nw * nt * nv * int(p.get("repeats", 1))
    workers = max(1, min((os.cpu_count() or 2) - 1, drives))
    per_lap = 3.0 * (float(p.get("dt", 0.001)) / 0.001) ** -1
    ver = (int(p.get("verify_count", 3)) + 1) * int(p.get("verify_laps", 4)) * per_lap * nw * nt * nv if p.get("verify") else 0
    secs = 12 + (drives * int(p.get("laps", 6)) * per_lap + ver) / workers
    return {"seconds": secs, "memory_bytes": 2.5e8 + 6e7 * workers}


DRIVER_GROUP = "Drivers"
register(SimType(
    id="vehicle.drivertest", name="Automated driver test", category="vehicle", run=drivertest_run,
    solver="Veltr transient vehicle model (14 DOF, Magic Formula tyres with temperature, drivetrain) with automated drivers",
    description="Automated drivers from beginner to optimal drive the car lap after lap on the same physics as the "
                "interactive simulator. Reports lap times, how long each driver took to get used to the car, telemetry, lap "
                "comparisons, drivability, stability, predictability, difficulty and mistake-recovery scores, engineering "
                "findings, and suggested changes checked by driving the changed car again. Repeat across tracks, weather "
                "and vehicle configurations.",
    params=[
        Param("skill_beginner", True, "Beginner", kind="bool", group=DRIVER_GROUP),
        Param("skill_intermediate", True, "Intermediate", kind="bool", group=DRIVER_GROUP),
        Param("skill_advanced", False, "Advanced", kind="bool", group=DRIVER_GROUP),
        Param("skill_professional", True, "Professional", kind="bool", group=DRIVER_GROUP),
        Param("skill_optimal", True, "Optimal (ideal driver)", kind="bool", group=DRIVER_GROUP),
        Param("laps", 6, "Laps per driver", kind="int", min=2, max=40, group=DRIVER_GROUP,
              help="Each driver starts not knowing the car (except the optimal driver) and learns it lap by lap."),
        Param("repeats", 1, "Repeats per driver", kind="int", min=1, max=10, group=DRIVER_GROUP,
              help="Independent runs with different random seeds: shows the spread of lap times and incidents."),
        Param("seed", 1, "Random seed", kind="int", min=0, max=10_000_000, group=DRIVER_GROUP, advanced=True),
        Param("weather", "dry", "Weather", kind="choice", choices=list(D.WEATHER), choice_labels=WEATHER_LABELS, group="Conditions"),
        Param("also_weather", "", "Also test in", kind="text", group="Conditions",
              help="More weather conditions, comma separated: " + ", ".join(D.WEATHER)),
        Param("wind_speed", 0.0, "Wind speed", "m/s", min=0, max=40, group="Conditions"),
        Param("wind_from_deg", 0.0, "Wind from (track frame)", "deg", min=0, max=360, group="Conditions", advanced=True),
        Param("tyres", "warm", "Tyres at the start", kind="choice", choices=["warm", "cold"],
              choice_labels={"warm": "Warm (out-lap done)", "cold": "Cold (at ambient)"}, group="Conditions"),
        Param("abs", True, "ABS", kind="bool", group="Conditions"),
        Param("tc", False, "Traction control", kind="bool", group="Conditions"),
        Param("also_tracks", "", "Also test on tracks", kind="text", group="Tracks and vehicles",
              help="Track ids or built-in tracks (handling, nordschleife, oval, skidpad), comma separated."),
        Param("also_vehicles", "", "Also test vehicles", kind="text", group="Tracks and vehicles",
              help="Vehicle ids, comma separated: other configurations to compare under the same conditions."),
        Param("tyre_temperature", True, "Tyre temperature model", kind="bool", group="Model"),
        Param("roughness", "A", "Road roughness (ISO 8608)", kind="choice", choices=["none", "A", "B", "C"],
              choice_labels={"none": "Smooth", "A": "A (very good)", "B": "B (good)", "C": "C (average)"}, group="Model"),
        Param("kerbs", True, "Kerbs at corners", kind="bool", group="Model"),
        Param("dt", 0.001, "Time step", "s", min=0.0002, max=0.002, group="Model", advanced=True),
        Param("verify", True, "Check suggested changes by driving them", kind="bool", group="Evaluation"),
        Param("verify_count", 3, "Suggestions to check", kind="int", min=1, max=8, group="Evaluation"),
        Param("verify_laps", 4, "Laps per check", kind="int", min=2, max=12, group="Evaluation", advanced=True),
        Param("workers", 0, "Worker processes (0 = automatic)", kind="int", min=0, max=64, group="Compute", advanced=True),
    ],
    presets={"preview": {"laps": 3, "skill_beginner": False, "skill_intermediate": False, "verify": False},
             "standard": {"laps": 6}, "high": {"laps": 10, "repeats": 3, "skill_advanced": True, "verify_laps": 6}},
    preset_notes={"standard": "Six laps per driver: enough for most drivers to settle; the adaptation report says when not."},
    estimate=drivertest_estimate, resource="heavy", needs=("vehicle", "track"), version="1",
    validation="Tyre kernel against the Magic Formula reference, braking and skidpad limits against the quasi-steady model, "
               "time-step convergence (tests/test_dynamics.py); driver ranking and adaptation (tests/test_driver.py).",
    status="experimental"))
