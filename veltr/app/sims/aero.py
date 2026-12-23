"""Aerodynamics: LBM (transient, multi-body), OpenFOAM RANS (high fidelity), vortex lattice (wings).

Vehicle frame (all of Veltr): x rearward from the nose (streamwise), y to the
driver's right, z up, ground at z = 0 (right-handed). A positive yaw angle means
the relative wind comes from the vehicle's right.
"""
from __future__ import annotations

import json
import os
import re

import numpy as np

from ...analytics import insights as ins
from ...analytics.metrics import Metric, aero_lbm, aero_openfoam
from ...cfd import atmosphere
from ...geometry.analysis import projected_area
from ..project import pose_matrix
from ..results import chart, write_streamlines, write_surface
from . import Param, RunOutput, SimType, register


# ------------------------------------------------------------------ shared
def relative_wind(vehicle_speed: float, wind_speed: float = 0.0, wind_from_deg: float = 0.0) -> dict:
    """Air velocity relative to the vehicle.

    ``wind_from_deg``: direction the wind blows from, measured clockwise from
    the nose seen from above (0 = headwind, 90 = from the right, -90 = from the left).
    """
    th = np.radians(wind_from_deg)
    vx = vehicle_speed + wind_speed * np.cos(th)  # +x = rearward along the body
    vy = -wind_speed * np.sin(th)
    return {"airspeed": float(np.hypot(vx, vy)), "yaw_deg": float(np.degrees(np.arctan2(-vy, vx))),
            "headwind": float(wind_speed * np.cos(th)), "crosswind": float(wind_speed * np.sin(th))}


def flow_conditions(env: dict, p: dict) -> dict:
    air = env.get("air", {})
    st = atmosphere.conditions(air.get("temperature_c", 20.0), air.get("pressure_pa", 101325.0), air.get("humidity", 0.0),
                               air.get("altitude_m"))
    V = p["speed_kmh"] / 3.6
    wind = env.get("wind", {})
    rw = relative_wind(V, wind.get("speed", 0.0), wind.get("from_deg", 0.0))
    yaw = rw["yaw_deg"] + p.get("yaw_offset_deg", 0.0)
    return {"vehicle_speed": V, "airspeed": rw["airspeed"], "yaw_deg": yaw, "rho": st.density, "nu": st.kinematic_viscosity,
            "temperature_K": st.temperature, "wind": rw, "ground": env.get("ground", {}).get("type", "moving")}


def _parts(rc):
    """[(instance, component, TriMesh)] with the subject instance first."""
    env = rc.environment()
    items = rc.project.instance_meshes(env, rc.setup.get("instances"))
    if not items:
        raise ValueError("the environment contains no models (add a model instance in the Environment workspace)")
    subject = rc.setup.get("subject") or items[0][0]["id"]
    items.sort(key=lambda t: t[0]["id"] != subject)
    return env, items, subject


def _wheel_hubs(items) -> dict:
    """Centre and rolling radius of each wheel, per (instance, component key).

    All parts of one wheel (tyre, rim, brake disc) turn about the same axle at the
    tyre's rate. Parts are grouped by their wheel position when one is assigned
    (Model > Find wheels), otherwise by overlapping position; the largest part of
    a group sets the centre and radius.
    """
    groups: dict = {}
    for inst, comp, mesh in items:
        if comp.get("role") != "wheel" or not mesh.n_faces:
            continue
        groups.setdefault((inst["id"], comp.get("wheel")), []).append((comp, mesh))
    out = {}
    for (iid, pos), members in groups.items():
        clusters: list[list] = []
        if pos:
            clusters = [members]
        else:
            for comp, mesh in sorted(members, key=lambda cm: -float(cm[1].extents[2])):
                lo, hi = mesh.bounds
                c = 0.5 * (lo + hi)
                for cl in clusters:
                    lo0, hi0 = cl[0][1].bounds
                    if np.linalg.norm(c - 0.5 * (lo0 + hi0)) < 0.25 * float(hi0[2] - lo0[2]):
                        cl.append((comp, mesh))
                        break
                else:
                    clusters.append([(comp, mesh)])
        for cl in clusters:
            main = max(cl, key=lambda cm: float(cm[1].extents[2]))[1]
            lo, hi = main.bounds
            hub = (0.5 * (lo + hi), 0.5 * float(hi[2] - lo[2]))
            for comp, _ in cl:
                out[(iid, comp["key"])] = hub
    return out


def _wheel_motion(inst, hub, vs):
    c, R = hub
    axis = pose_matrix(inst.get("pose", {}))[:3, :3] @ np.array([0.0, 1.0, 0.0])
    # u_wall = omega x r: the contact patch (r = -R z) must move at +vs (with the ground)
    return c, axis, -vs / max(R, 1e-3)


def _group(inst, comp, per_component):
    base = inst.get("name") or inst["id"]
    return f"{base}/{comp['name']}" if per_component else base


def _vehicle_info(rc):
    vid = rc.setup.get("vehicle")
    if vid and vid in rc.project.data["vehicles"]:
        v = rc.project.data["vehicles"][vid]
        return {"wheelbase": v.get("wheelbase"), "weight_front": v.get("weight_front")}
    return {}


def _convergence_from_history(hist: dict, group: str, warm_fraction: float) -> dict:
    from ...cfd.stats import history_convergence
    steps = np.asarray(hist.get("step", []), float)
    if warm_fraction >= 1.0:  # stopped in the start-up transient: nothing was averaged, nothing to judge
        none = {"state": "insufficient", "samples": 0, "window_start": None, "mean": None, "sem": None, "drift": None}
        return {"Cd": dict(none), "Cl": dict(none), "state": "insufficient", "reason": "start-up"}
    out = {}
    for q in ("Cd", "Cl"):
        v = np.asarray(hist.get(f"{group}.{q}", []), float)
        if len(v) >= 8:
            out[q] = history_convergence(steps, v, 1.0 - warm_fraction)
    states = [out[k]["state"] for k in out]
    out["state"] = ("drifting" if "drifting" in states else "insufficient" if "insufficient" in states
                    else "oscillating" if "oscillating" in states else "converged") if states else "insufficient"
    return out


# ================================================================== LBM
# Cell updates per second per core, millions, until this computer has a measured speed: 4 cores did 15.4 (Ahmed body,
# 2.5M cells) and 11.6 (two cars with rotating wheels, 20M cells) over whole runs, live pictures included.
LBM_MLUPS_PER_CORE = 3.5
_MIN_TIMED_STEPS, _MIN_TIMED_SECONDS = 200, 30.0  # shorter runs are mostly start-up and compiling


def _speed_file() -> str:
    from ..paths import data_dir
    return os.path.join(data_dir(), "measured_speed.json")


def measured_lbm_rate(threads: int) -> float | None:
    """Millions of cell updates per second of the last long LBM run on this computer with this many threads."""
    try:
        with open(_speed_file(), encoding="utf-8") as f:
            v = float((json.load(f).get("lbm_mlups") or {}).get(str(int(threads))) or 0)
        return v if v > 0 else None
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def record_lbm_rate(threads: int, cells: int, steps: int, seconds: float) -> float | None:
    """Store the speed of a run's stepping (steps taken in this session, over their wall time) for later estimates."""
    if steps < _MIN_TIMED_STEPS or seconds < _MIN_TIMED_SECONDS:
        return None
    from ..paths import write_json_atomic
    rate = cells * steps / seconds / 1e6
    try:
        with open(_speed_file(), encoding="utf-8") as f:
            d = json.load(f)
        d = d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        d = {}
    rates = d.get("lbm_mlups") if isinstance(d.get("lbm_mlups"), dict) else {}
    rates[str(int(threads))] = round(rate, 3)
    d["lbm_mlups"] = rates
    try:
        write_json_atomic(_speed_file(), d)
    except OSError:
        return None
    return rate


def lbm_rate(threads: int | None = None) -> tuple[float, str]:
    """(MLUPS, how it was found) for estimating an LBM run's time on this computer."""
    from ...cfd.lbm import HAVE_NUMBA
    from ..paths import load_settings
    from ..system import default_threads
    if threads is None:
        threads = default_threads(load_settings().get("compute", {}).get("threads", 0))
    measured = measured_lbm_rate(threads)
    if measured:
        return measured, f"Run time at this computer's measured speed ({measured:.1f} million cell updates/s, last run)."
    if not HAVE_NUMBA:
        return 0.3, "Run time at the slow pure-Python speed (numba is not installed)."
    rate = LBM_MLUPS_PER_CORE * threads
    return rate, (f"Run time assumed at {LBM_MLUPS_PER_CORE:g} million cell updates/s per core ({rate:.0f} on {threads}); "
                  "after its first LBM run the estimate uses this computer's measured speed.")


def _stopped_note(meta: dict) -> str:
    """What a run stopped early (time limit, cancelled) can be used for."""
    why = {"time_budget_reached": "at its time limit", "cancelled": "when cancelled"}.get(meta.get("status"), "early")
    steps, warm, total = meta.get("steps") or 0, meta.get("warmup_steps") or 0, meta.get("total_steps")
    if steps > warm:
        return (f"Run stopped {why}: the averages cover {steps - warm:,} of the {(total or steps) - warm:,} averaging "
                "steps and carry larger uncertainty.")
    need = ""
    if total and steps and meta.get("wall_time_s"):
        need = f" The full run needs about {meta['wall_time_s'] / steps * total / 60:,.0f} min on this computer."
    return (f"Run stopped {why} during the start-up transient ({steps:,} of {warm:,} steps), before averaging began: "
            "the forces and flow pictures are from the developing flow and are not results. Run it again with a "
            f"longer time limit (Compute > Time limit), or use the Preview preset for a quicker look.{need}")


def _lbm_objects(rc, p, fc):
    from ...cfd.lbm import FlowObject
    env, items, subject = _parts(rc)
    vs = fc["vehicle_speed"]
    objs, meta = [], []
    hubs = _wheel_hubs(items)
    for inst, comp, mesh in items:
        motion = inst.get("motion") or {}
        kw = {"kind": "static"}
        if motion.get("kind") == "rotating":
            kw = {"kind": "rotating", "center": tuple(motion["center"]), "axis": tuple(motion["axis"]), "omega": float(motion["omega"])}
        elif motion.get("kind") == "translating":
            kw = {"kind": "translating", "velocity": tuple(motion["velocity"])}
        elif comp.get("role") == "wheel" and p["rotating_wheels"] and fc["ground"] == "moving" and (inst["id"], comp["key"]) in hubs:
            c, ax, om = _wheel_motion(inst, hubs[(inst["id"], comp["key"])], vs)
            kw = {"kind": "rotating", "center": tuple(c), "axis": tuple(ax), "omega": om}
        objs.append(FlowObject(name=mesh.name, mesh=mesh, group=_group(inst, comp, p["component_forces"]),
                               thin=not comp.get("closed", True), **kw))
        meta.append({"instance": inst["id"], "component": comp["key"], "name": mesh.name, "motion": kw["kind"],
                     "subject": inst["id"] == subject})
    subj_meshes = [o.mesh for o, m in zip(objs, meta) if m["subject"]]
    ref_area = p.get("ref_area_m2") or projected_area(subj_meshes, (1, 0, 0), 400)["area"]
    lo = np.min([m.bounds[0] for m in subj_meshes], axis=0)
    hi = np.max([m.bounds[1] for m in subj_meshes], axis=0)
    return objs, meta, float(ref_area), float(p.get("ref_length_m") or hi[0] - lo[0])


def _lbm_settings(p, fc, ref_area, ref_length, threads, totals=None):
    from ...cfd.lbm import LBMSettings
    return LBMSettings(totals=totals, wall_model=p.get("wall_model", "werner-wengle"),
                       wall_interpolation=bool(p.get("wall_interpolation", True)), air_speed=fc["airspeed"], vehicle_speed=fc["vehicle_speed"], yaw_deg=fc["yaw_deg"], density=fc["rho"],
                       nu=fc["nu"], cells_per_length=p["cells_per_length"], ref_area=ref_area, ref_length=ref_length,
                       upstream=p["upstream"], downstream=p["downstream"], lateral=p["lateral"], top=p["top"],
                       ground=fc["ground"], lateral_bc=p["lateral_bc"], warmup_lengths=p["warmup_lengths"],
                       average_lengths=p["average_lengths"], threads=threads, smagorinsky=p["smagorinsky"],
                       u_lattice=p["u_lattice"])


def lbm_estimate(project, setup, p):
    from ...cfd.lbm import estimate

    class _RC:  # minimal context for _lbm_objects
        pass
    rc = _RC()
    rc.project, rc.setup = project, setup
    rc.environment = lambda: project.get("environments", setup["environment"])
    fc = flow_conditions(rc.environment(), p)
    objs, _, A, L = _lbm_objects(rc, p, fc)
    rate, basis = lbm_rate()
    e = estimate(objs, _lbm_settings(p, fc, A, L, 0), mlups=rate)
    return {"seconds": e["estimated_seconds"], "memory_bytes": e["memory_bytes"], "cells": e["cells"], "steps": e["steps"],
            "grid": [e["nx"], e["ny"], e["nz"]], "dx_m": e["dx"], "assumed_mlups": e["assumed_mlups"], "basis": basis}


def _live_flow_payload(f: dict) -> dict:
    """The solver's live flow picture for the job event: arrays as base64 float32, ranges for the colour map."""
    from ..results import b64
    out = {k: v for k, v in f.items() if not isinstance(v, np.ndarray)}
    for k, v in f.items():
        if isinstance(v, np.ndarray):
            out[k] = b64(np.asarray(v, np.float32).reshape(-1))
    sp = np.asarray(f["speed"], float)
    sp = sp[np.isfinite(sp)]
    out["speed_range"] = [float(np.percentile(sp, 1)), float(np.percentile(sp, 99))] if sp.size else [0.0, 1.0]
    return out


def lbm_run(rc) -> RunOutput:
    from ...cfd.fields import FieldGrid
    from ...cfd.lbm import LBMSimulation
    p = rc.params
    env = rc.environment()
    fc = flow_conditions(env, p)
    objs, meta, A, L = _lbm_objects(rc, p, fc)
    subject_groups = list(dict.fromkeys(o.group for o, m in zip(objs, meta) if m["subject"]))
    s = _lbm_settings(p, fc, A, L, rc.threads, totals={"subject": subject_groups})
    rc.progress(0.01, "Voxelising geometry")
    sim = LBMSimulation(objs, s)
    ck = rc.path("checkpoint.npz")
    ckh = rc.path("checkpoint_history.json")
    if os.path.exists(ck) and os.path.exists(ckh):
        sim.load_checkpoint(ck)
        with open(ckh) as f:
            sim.history = json.load(f)
        rc.log(f"Resumed from checkpoint at step {sim.step_count}")
    last_ck = [os.path.getmtime(ck) if os.path.exists(ck) else 0.0]
    import time as _t

    def progress(frac, msg, live=None):
        if live and "flow" in live:
            live = {**live, "flow": _live_flow_payload(live["flow"])}
        rc.progress(0.02 + 0.9 * frac, msg, live)
        if p["checkpoint_minutes"] > 0 and _t.time() - max(last_ck[0], 0) > 60 * p["checkpoint_minutes"]:
            sim.save_checkpoint(ck)
            with open(ckh, "w") as f:
                json.dump(sim.history, f)
            last_ck[0] = _t.time()

    first_step = sim.step_count  # after a resume, only this session's steps count towards its speed
    res = sim.run(progress=progress, cancel=rc.cancelled, time_budget_s=p["time_budget_min"] * 60 if p["time_budget_min"] else None)
    record_lbm_rate(rc.threads, int(np.prod(sim.shape)), res.meta["steps"] - first_step, res.meta["wall_time_s"])
    rc.progress(0.93, "Post-processing fields")
    F = sim.mean_fields()
    grid = FieldGrid(origin=sim.origin, dx=sim.dx, shape=sim.shape, fields=F, solid=sim.solid, L=sim.L, speed=s.air_speed,
                     T=sim.T, source="Veltr LBM",
                     notes=["Time-averaged over the averaging window.", "Stored at half precision for visualisation; "
                            "forces were integrated at full precision during the run."])
    grid.ensure_vorticity()
    grid.save(rc.path("field.npz"), dtype=np.float16)
    parts = []
    for i, (o, m) in enumerate(zip(objs, meta)):
        cp = sim.surface_cp(i, F)
        parts.append({"name": o.name, "group": o.group, "vertices": o.mesh.vertices, "faces": o.mesh.faces, "scalars": {"cp": cp}})
    surf = write_surface(rc.path("surface.npz"), parts)
    subj = [o.mesh for o, m in zip(objs, meta) if m["subject"]]
    lo = np.min([mm.bounds[0] for mm in subj], axis=0)
    hi = np.max([mm.bounds[1] for mm in subj], axis=0)
    lines = grid.streamlines(grid.seed_rake(lo, hi, p["streamline_rake_y"], p["streamline_rake_z"]))
    write_streamlines(rc.path("streamlines.npz"), lines)
    for f in ("checkpoint.npz", "checkpoint_history.json"):
        if os.path.exists(rc.path(f)) and res.meta.get("status") == "completed":
            os.remove(rc.path(f))
    subject_inst = next((m["instance"] for m in meta if m["subject"]), None)
    subject_name = next((i.get("name") or i["id"] for i in env.get("instances", []) if i["id"] == subject_inst), subject_inst)
    metrics = aero_lbm(res, rc.run["id"], subject_name)
    # convergence of the quantity the headline metrics report: the subject total when there are several bodies
    warm_frac = res.meta["warmup_steps"] / max(res.meta["steps"], 1)
    members = (res.totals or {}).get("subject", {}).get("members") if len(res.groups) > 1 else None
    if members:
        hist = {"step": res.history["step"]}
        for q in ("Cd", "Cl"):
            hist[f"subject.{q}"] = np.sum([np.asarray(res.history[f"{g}.{q}"], float) for g in members], axis=0)
        conv = _convergence_from_history(hist, "subject", warm_frac)
        conv["group"] = subject_name or "subject"
    else:
        first = next(iter(res.groups))
        conv = _convergence_from_history(res.history, first, warm_frac)
        conv["group"] = first if len(res.groups) > 1 else None
    charts = {"history": chart("Force coefficients vs flow time", "Flow time (s)", "Coefficient",
                               [{"name": f"{g} {q}", "x": res.history["t"], "y": res.history[f"{g}.{q}"]}
                                for g in list(res.groups)[:4] for q in ("Cd", "Cl")],
                               shade_from=res.meta["warmup_steps"] * res.meta["dt_s"])}
    if len(res.groups) > 1:
        charts["groups"] = chart("Drag by body", "", "Drag (N)", [{"name": "Drag", "x": list(range(len(res.groups))),
                                                                   "y": [g["drag_N"] for g in res.groups.values()]}],
                                 categories=list(res.groups), kind="bar")
    vi = _vehicle_info(rc)
    ctx = {"convergence": conv, "transient": True, "ref_area": A, "weight_front": vi.get("weight_front"),
           "part_cd": {g: v["Cd"] for g, v in res.groups.items()} if p["component_forces"] else {}}
    status = "done" if res.meta.get("status") == "completed" else "partial"
    notes = [] if status == "done" else [_stopped_note(res.meta)]
    return RunOutput(
        metrics=metrics, status=status, notes=notes, assumptions=res.assumptions,
        summary={"groups": res.groups, "totals": res.totals, "meta": res.meta, "flow": fc, "objects": meta, "convergence": conv, "ref_area_m2": A,
                 "ref_length_m": L},
        files=["field.npz", "surface.npz", "surface.json", "streamlines.npz"], charts=charts, insight_ctx=ctx,
        viewport={"surface": "surface.npz", "field": "field.npz", "streamlines": "streamlines.npz", "fields": surf["fields"],
                  "default_field": "cp", "frame": "vehicle"})


register(SimType(
    id="aero.lbm", name="External aerodynamics - transient LBM", category="aero", run=lbm_run, solver="Veltr LBM (D3Q19 RLB-LES, numba)",
    description="Time-accurate lattice-Boltzmann flow around one or several bodies: drag, lift, balance, wakes, drafting, "
                "dirty air, crosswind, rotating wheels and moving ground. Best for comparisons and multi-vehicle effects.",
    params=[
        Param("speed_kmh", 120.0, "Vehicle speed", "km/h", min=1, max=600, group="Conditions"),
        Param("yaw_offset_deg", 0.0, "Additional yaw", "deg", min=-30, max=30, group="Conditions",
              help="Added to the yaw from the environment wind. Positive = wind from the right."),
        Param("rotating_wheels", True, "Rotating wheels", kind="bool", group="Conditions",
              help="Components with role 'wheel' spin at road speed (needs a moving ground)."),
        Param("component_forces", False, "Forces per component", kind="bool", group="Outputs"),
        Param("cells_per_length", 96, "Cells per body length", kind="int", min=24, max=400, group="Resolution",
              help="Grid spacing = body length / this. Memory grows with the cube."),
        Param("warmup_lengths", 2.5, "Start-up (flow passes)", min=0.5, max=20, group="Averaging"),
        Param("average_lengths", 3.0, "Averaging (flow passes)", min=0.5, max=50, group="Averaging"),
        Param("upstream", 1.0, "Domain upstream", "body lengths", min=0.5, max=5, group="Domain", advanced=True),
        Param("downstream", 2.5, "Domain downstream", "body lengths", min=1, max=10, group="Domain", advanced=True),
        Param("lateral", 0.75, "Domain each side", "body lengths", min=0.3, max=5, group="Domain", advanced=True),
        Param("top", 1.0, "Domain above", "body lengths", min=0.3, max=5, group="Domain", advanced=True),
        Param("lateral_bc", "slip", "Side boundaries", kind="choice", choices=["slip", "periodic", "farfield"], group="Domain", advanced=True),
        Param("u_lattice", 0.08, "Lattice velocity", min=0.02, max=0.12, group="Numerics", advanced=True,
              help="Lattice Mach number = u·√3. Lower is more accurate and slower."),
        Param("smagorinsky", 0.16, "Smagorinsky constant", min=0.0, max=0.3, group="Numerics", advanced=True),
        Param("wall_model", "werner-wengle", "Wall model", kind="choice", choices=["werner-wengle", "none"], group="Numerics",
              advanced=True, help="Equilibrium wall function for the unresolved boundary layer. Without it, flow separates "
                                  "too early on rounded bodies at road-vehicle Reynolds numbers."),
        Param("wall_interpolation", True, "Interpolated walls", kind="bool", group="Numerics", advanced=True,
              help="Place walls at the true surface position (interpolated bounce-back) instead of a voxel staircase."),
        Param("ref_area_m2", 0.0, "Reference area (0 = frontal area)", "m²", min=0, group="Outputs", advanced=True),
        Param("ref_length_m", 0.0, "Reference length (0 = body length)", "m", min=0, group="Outputs", advanced=True),
        Param("time_budget_min", 0.0, "Time limit (0 = none)", "min", min=0, group="Compute"),
        Param("checkpoint_minutes", 10.0, "Checkpoint every", "min", min=0, group="Compute", advanced=True),
        Param("streamline_rake_y", 14, "Streamline rake columns", kind="int", min=2, max=60, group="Outputs", advanced=True),
        Param("streamline_rake_z", 9, "Streamline rake rows", kind="int", min=2, max=40, group="Outputs", advanced=True),
    ],
    presets={"preview": {"cells_per_length": 64, "warmup_lengths": 2.0, "average_lengths": 2.0},
             "standard": {"cells_per_length": 112, "warmup_lengths": 2.5, "average_lengths": 3.0},
             "high": {"cells_per_length": 180, "warmup_lengths": 3.0, "average_lengths": 6.0, "u_lattice": 0.06}},
    preset_notes={"preview": "Coarse grid: flow structures and wakes only. Force values are not reliable at this resolution.",
                  "standard": "Flow structures, wakes and drafting trends. Absolute drag on ground vehicles is over-predicted "
                              "(Ahmed body +51% at 64 cells/length): use the OpenFOAM simulation for drag and downforce numbers.",
                  "high": "Finer grid and longer averaging; boundary layers are modelled by a wall function, not resolved. "
                          "Use OpenFOAM for absolute forces."},
    estimate=lbm_estimate, available=lambda: (__import__("veltr.core.jit", fromlist=["HAVE_NUMBA"]).HAVE_NUMBA,
                                              "numba is not installed (pip install numba)"),
    resource="heavy", insight_kinds=("aero",), version="1",
    validation="Sphere at Re=100 vs Schiller-Naumann: Cd +7.6% at 16 cells/diameter with interpolated walls (+14% with "
               "staircase walls; tests/test_lbm.py). Ahmed body 25° on a moving ground, Re 2.8 million, with wall function and "
               "interpolated walls: Cd 0.51 / 0.475 / 0.431 at 32 / 48 / 64 cells per length against 0.285 measured (1.06 "
               "without the wall treatment). The excess is mostly forebody pressure drag, so ground-vehicle drag fails "
               "validation at present (docs/VALIDATION.md).",
    status="experimental"))


# ================================================================== OpenFOAM
def _foam_name(s: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_]", "_", s)
    return ("p_" + s) if not s or s[0].isdigit() else s


def _foam_env(rc):
    from ...cfd.openfoam.runner import OpenFOAMEnv, find_openfoam
    cfg = rc.settings.get("openfoam", {}) if rc else {}
    if cfg.get("mode") not in (None, "auto"):
        return OpenFOAMEnv(cfg["mode"], cfg.get("bashrc"))
    env = find_openfoam()
    if env is None:
        raise RuntimeError("OpenFOAM was not found. On Windows install OpenFOAM (ESI) inside WSL2 - see the README.")
    return env


def _foam_case(rc, p, fc):
    from ...cfd.openfoam.case import ExternalAeroCase, FoamPart, PorousZone, radiator_porous_coefficients
    env, items, subject = _parts(rc)
    parts, porous, used = [], [], set()
    hubs = _wheel_hubs(items)
    for inst, comp, mesh in items:
        name = _foam_name(f"{inst.get('name') or inst['id']}_{comp['name']}")
        while name in used:
            name += "_"
        used.add(name)
        if comp.get("role") == "radiator" and p["radiator_porous"]:
            lo, hi = mesh.bounds
            co = radiator_porous_coefficients(p["radiator_dp_pa"], p["radiator_face_velocity"], fc["rho"], fc["rho"] * fc["nu"],
                                              thickness=float(max(hi[0] - lo[0], 1e-3)))
            porous.append(PorousZone(name, tuple(lo), tuple(hi), d=(co["d"], co["d"] * 100, co["d"] * 100),
                                     f=(co["f"], co["f"] * 100, co["f"] * 100)))
            continue
        rot = None
        if comp.get("role") == "wheel" and p["rotating_wheels"] and fc["ground"] == "moving" and (inst["id"], comp["key"]) in hubs:
            c, ax, om = _wheel_motion(inst, hubs[(inst["id"], comp["key"])], fc["vehicle_speed"])
            rot = {"origin": c.tolist(), "axis": ax.tolist(), "omega": om}
        lv = (p["surface_level_min"], p["surface_level_max"])
        parts.append(FoamPart(name, mesh, level=lv, rotating=rot, report=inst["id"] == subject))
    vi = _vehicle_info(rc)
    case = ExternalAeroCase(parts, speed=fc["airspeed"], vehicle_speed=fc["vehicle_speed"], yaw_deg=fc["yaw_deg"], rho=fc["rho"],
                            nu=fc["nu"], ground=fc["ground"], base_cells_per_length=p["base_cells_per_length"],
                            box_levels=(p["wake_level"], p["near_level"]), feature_level=p["surface_level_max"],
                            layers=p["layers"], iterations=p["iterations"], write_interval=p["write_interval"],
                            nprocs=p["nprocs"] or max(1, min(rc.threads if rc else 4, 8)), porous=porous,
                            wheelbase=vi.get("wheelbase"), first_order=p["first_order"],
                            ref_area=p.get("ref_area_m2") or None)
    return case


def foam_estimate(project, setup, p):
    class _RC:
        pass
    rc = _RC()
    rc.project, rc.setup, rc.threads, rc.settings = project, setup, 4, {}
    rc.environment = lambda: project.get("environments", setup["environment"])
    fc = flow_conditions(rc.environment(), p)
    case = _foam_case(rc, p, fc)
    e = case.estimate_cells()
    cells = e["estimated_cells"]  # was read as "cells": every RANS estimate said 0 cells, no memory and 60 s
    # 4 processes: 0.9 us per cell and iteration (Ahmed body 391k cells, 1000 iterations in 371 s; Concept GT 470k
    # in 398 s); meshing, initialisation and reading the results about 60 s more (runs of 420 s and 462 s)
    return {"cells": cells, "memory_bytes": cells * 1.6e3,
            "seconds": cells * p["iterations"] * 0.9e-6 / max(case.nprocs / 4, 0.25) + 60,
            **{k: v for k, v in e.items() if k not in ("estimated_cells",)}}


def _foam_live_coeffs(hist: list, average_fraction: float) -> dict:
    """Coefficient history of the writes so far, with the convergence of the window the result will average."""
    from ...cfd.stats import history_convergence
    it = [h["iteration"] for h in hist]
    out = {"t": it, "Cd": [h["Cd"] for h in hist], "Cl": [h["Cl"] for h in hist], "x_label": "Iteration",
           "warm_t": it[int(len(it) * (1 - average_fraction))] if len(it) > 1 else None}
    if len(it) >= 6:
        out["conv"] = {}
        for k in ("Cd", "Cl"):
            c = history_convergence(it, out[k], average_fraction)
            out["conv"][k] = {kk: c.get(kk) for kk in ("state", "mean", "std", "sem", "drift", "oscillation", "samples")}
    return out


def foam_run(rc) -> RunOutput:
    import shutil

    from ...cfd.openfoam.runner import case_workdir
    foam = _foam_env(rc)
    final = rc.path("case")
    cdir = case_workdir(final, foam, rc.run["id"])
    if cdir != final:
        rc.log(f"OpenFOAM rejects this run folder's path; running the case in {cdir} and moving it here afterwards")
    try:
        out = _foam_run(rc, foam, cdir)
    finally:
        if cdir != final and os.path.isdir(cdir):
            try:
                if os.path.isdir(final):
                    shutil.rmtree(final)
                shutil.move(cdir, final)
            except OSError as e:
                rc.log(f"the case stays in {cdir}: moving it to the run folder failed ({e})")
                final = cdir
    out.summary["case_dir"] = final
    return out


def _foam_run(rc, foam, cdir: str) -> RunOutput:
    from ...cfd.openfoam import post
    from ...cfd.openfoam.runner import run_case
    p = rc.params
    env = rc.environment()
    fc = flow_conditions(env, p)
    case = _foam_case(rc, p, fc)
    rc.progress(0.01, "Writing OpenFOAM case")
    case.write(cdir)
    hist = []
    meta = post.load_meta(cdir)

    def on_write(t):
        try:
            f = post.wall_forces(cdir, t, meta=meta)
        except Exception as e:  # a partially written time must not kill the run
            rc.log(f"force evaluation at t={t} skipped: {e}")
            return
        hist.append(post.history_entry(f))
        live[:] = [{"iteration": f["iteration"], "Cd": f["Cd"], "Cl": f["Cl"], "coeffs": _foam_live_coeffs(hist, p["average_fraction"])}]

    live: list = []

    def progress(frac, msg, *extra):
        # runner stages (meshing ~first 25 %, then solver iterations); live forces ride along once available
        rc.progress(0.02 + 0.88 * frac, msg + (f" | Cd {live[0]['Cd']:.4f}, Cl {live[0]['Cl']:.4f}" if live else ""),
                    live[0] if live else None)

    out = run_case(cdir, foam, nprocs=case.nprocs, iterations=p["iterations"], progress=progress, cancel=rc.cancelled,
                   log_cb=foam_log(rc.log), on_write=on_write)
    if rc.cancelled() and len(hist) < 2:
        from ..jobs import Cancelled
        raise Cancelled()
    rc.progress(0.91, "Integrating forces")
    summ = post.summarize_history(hist, p["average_fraction"]) if hist else {}
    forces = post.wall_forces(cdir, meta=meta)
    metrics = aero_openfoam(forces, summ, rc.run["id"])
    rc.progress(0.93, "Surface data")
    sd = post.surface_data(cdir, meta=meta)
    parts = []
    for name, d in sd.items():
        V, T = d["vertices"], d["triangles"].astype(np.int64)
        parts.append({"name": name, "vertices": V, "faces": T,
                      "scalars": {k: _tri_to_vertex(V, T, d[k]) for k in ("cp", "cf", "y_plus")}})
    surf = write_surface(rc.path("surface.npz"), parts)
    rc.progress(0.95, "Resampling the flow field for visualisation")
    solids = [pp.mesh for pp in case.parts]
    grid = post.resample(cdir, meta=meta, max_points=p["viz_points"], solids=solids)
    grid.ensure_vorticity()
    grid.save(rc.path("field.npz"), dtype=np.float16)
    lo, hi = case.bounds()
    write_streamlines(rc.path("streamlines.npz"), grid.streamlines(grid.seed_rake(lo, hi)))
    it = [h["iteration"] for h in hist]
    charts = {"history": chart("Force coefficients vs iteration", "Iteration", "Coefficient",
                               [{"name": "Cd", "x": it, "y": [h["Cd"] for h in hist]},
                                {"name": "Cl", "x": it, "y": [h["Cl"] for h in hist]}],
                               shade_from=it[int(len(it) * (1 - p["average_fraction"]))] if it else None)}
    b = summ.get("bins") or forces["bins"]
    charts["drag_x"] = chart("Net drag along the body", "x (m)", "Drag per slice (N)", [{"name": "Drag", "x": b["x"], "y": b["drag"]}],
                             kind="bar_x")
    vi = _vehicle_info(rc)
    ctx = ins.aero_context(forces, summ, weight_front=vi.get("weight_front"))
    status = "done" if not rc.cancelled() else "partial"  # decomposed case kept for ParaView; deleting the run reclaims space
    return RunOutput(
        metrics=metrics, status=status,
        assumptions=["Steady RANS, k-omega SST with Spalding wall functions; results are window averages of the iterate history.",
                     f"Mesh: snappyHexMesh, {p['base_cells_per_length']:g} base cells per body length, surface levels "
                     f"{p['surface_level_min']}-{p['surface_level_max']}, {p['layers']} prism layers.",
                     "Unsteady separation (e.g. slanted rear windows) makes steady RANS oscillate; the window spread is reported."],
        summary={"forces": {k: v for k, v in forces.items() if k not in ("bins",)}, "convergence": summ, "flow": fc,
                 "stages": out.get("stages"), "notes": out.get("notes"), "case_dir": cdir},
        files=["field.npz", "surface.npz", "surface.json", "streamlines.npz"], charts=charts, insight_ctx=ctx,
        notes=list(out.get("notes") or []),
        viewport={"surface": "surface.npz", "field": "field.npz", "streamlines": "streamlines.npz", "fields": surf["fields"],
                  "default_field": "cp", "frame": "vehicle"})


def _tri_to_vertex(V, T, vals):
    """Area-weighted average of per-triangle values at vertices (smooth display)."""
    a = np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1)
    num = np.zeros(len(V))
    den = np.zeros(len(V))
    for k in range(3):
        np.add.at(num, T[:, k], a * vals)
        np.add.at(den, T[:, k], a)
    return num / np.maximum(den, 1e-300)


def foam_log(log):
    """The runner's (stage, line) log callback, for the run's log: each stage's start, and warnings and errors.
    OpenFOAM prints thousands of lines per run; every line stays in the case folder (log.<stage>)."""
    seen = set()

    def cb(stage: str, line: str):
        if stage not in seen:
            seen.add(stage)
            log(f"{stage}: started")
        low = line.lower()
        if "fatal" in low or "error" in low or "warning" in low:
            log(f"{stage}: {line.strip()}")
    return cb


def _foam_available():
    from ..system import solvers
    s = solvers().get("openfoam", {})
    return bool(s.get("available")), s.get("reason")


register(SimType(
    id="aero.openfoam", name="External aerodynamics - OpenFOAM RANS", category="aero", run=foam_run, solver="OpenFOAM simpleFoam (k-omega SST)",
    description="Body-fitted finite-volume RANS with snappyHexMesh: the reference path for absolute drag, lift, balance, "
                "surface pressure/friction and cooling-flow (porous radiator) studies.",
    params=[
        Param("speed_kmh", 120.0, "Vehicle speed", "km/h", min=1, max=600, group="Conditions"),
        Param("yaw_offset_deg", 0.0, "Additional yaw", "deg", min=-30, max=30, group="Conditions"),
        Param("rotating_wheels", True, "Rotating wheels", kind="bool", group="Conditions"),
        Param("radiator_porous", True, "Radiators as porous media", kind="bool", group="Cooling",
              help="Components with role 'radiator' become Darcy-Forchheimer zones fitted to the pressure drop below."),
        Param("radiator_dp_pa", 250.0, "Radiator pressure drop", "Pa", min=1, group="Cooling"),
        Param("radiator_face_velocity", 5.0, "…at face velocity", "m/s", min=0.1, group="Cooling"),
        Param("base_cells_per_length", 12.0, "Background cells per body length", min=4, max=60, group="Mesh"),
        Param("surface_level_min", 3, "Surface refinement min", kind="int", min=0, max=8, group="Mesh"),
        Param("surface_level_max", 4, "Surface refinement max", kind="int", min=0, max=9, group="Mesh"),
        Param("wake_level", 2, "Wake box level", kind="int", min=0, max=6, group="Mesh", advanced=True),
        Param("near_level", 3, "Near-body box level", kind="int", min=0, max=7, group="Mesh", advanced=True),
        Param("layers", 0, "Prism layers", kind="int", min=0, max=10, group="Mesh"),
        Param("iterations", 1000, "Iterations", kind="int", min=50, max=20000, group="Solver"),
        Param("write_interval", 50, "Force sampling interval", "iterations", kind="int", min=5, max=1000, group="Solver", advanced=True),
        Param("average_fraction", 0.4, "Averaging window", "fraction of history", min=0.1, max=0.9, group="Solver"),
        Param("first_order", False, "Robust first-order convection", kind="bool", group="Solver", advanced=True),
        Param("nprocs", 0, "Processes (0 = auto)", kind="int", min=0, max=64, group="Compute"),
        Param("viz_points", 2_000_000, "Visualisation grid points", kind="int", min=100_000, max=20_000_000, group="Outputs", advanced=True),
        Param("ref_area_m2", 0.0, "Reference area (0 = frontal area)", "m²", min=0, group="Outputs", advanced=True),
    ],
    presets={"preview": {"base_cells_per_length": 8, "surface_level_min": 2, "surface_level_max": 3, "iterations": 400, "layers": 0},
             "standard": {"base_cells_per_length": 12, "surface_level_min": 3, "surface_level_max": 4, "iterations": 1000, "layers": 0},
             "high": {"base_cells_per_length": 16, "surface_level_min": 4, "surface_level_max": 5, "iterations": 2500, "layers": 3}},
    preset_notes={"preview": "Coarse mesh. Ahmed body 25°: Cd 0.262 vs 0.285 measured (-8%), 111k cells.",
                  "standard": "Ahmed body 25°: Cd 0.245 vs 0.285 measured (-14%), 391k cells. Steady RANS with wall "
                              "functions under-predicts this body's drag.",
                  "high": "Finer surface mesh with prism layers; run a mesh study to state the discretisation error."},
    estimate=foam_estimate, available=_foam_available, resource="heavy", insight_kinds=("aero",), version="1",
    validation="Ahmed body 25° (Ahmed, Ramm & Faltin 1984): Cd -8% at Preview, -14% at Standard; Couette wall-force "
               "exactness (tests/test_cfd_openfoam.py).",
    status="validated"))


# ================================================================== VLM
def vlm_wings(setup: dict, p: dict) -> list:
    """The wing elements to analyse: the setup's Wings list (what the Wings editor and the optimiser change), or, for
    setups made before it existed, the 'wings' setting."""
    w = setup.get("wings")
    return p["wings"] if w is None else w


def vlm_run(rc) -> RunOutput:
    from ...cfd import vlm
    p = rc.params
    wings = vlm_wings(rc.setup, p)
    if not wings:
        raise ValueError("define at least one wing element (Simulation > Wings)")
    surfaces = []
    for i, w in enumerate(wings):
        inv = w.get("inverted", True)
        inc = w.get("incidence_deg", 0.0) * (-1.0 if inv else 1.0)  # inverted: positive = leading edge down = more downforce
        surfaces.append(vlm.rectangular_wing(w["span"], w["chord"], airfoil=w.get("airfoil", "4412"), incidence=inc,
                                             height=w.get("height", 0.0) if p["ground_effect"] else w.get("height", 1.0),
                                             inverted=inv, n_chord=p["n_chord"], n_span=p["n_span"],
                                             x_le=w.get("x_le", 0.0), name=w.get("name", f"element{i + 1}"),
                                             taper=w.get("taper", 1.0), sweep_deg=w.get("sweep_deg", 0.0)))
    st = atmosphere.conditions(20.0)
    V = p["speed_kmh"] / 3.6
    res = vlm.solve(surfaces, V=V, alpha_deg=p["alpha_deg"], rho=st.density, nu=st.kinematic_viscosity, ground=p["ground_effect"])
    src = {"solver": "Vortex lattice (Veltr)", "fidelity": "potential flow", "run": rc.run["id"]}
    m = {}
    for k, lab, unit, d in (("CL", "Lift coefficient", "", None), ("CDi", "Induced drag coefficient", "", "min"),
                            ("CD0", "Profile drag coefficient (estimate)", "", "min"), ("downforce", "Downforce", "N", "max"),
                            ("drag", "Drag", "N", "min"), ("span_efficiency", "Span efficiency", "", "max"),
                            ("center_of_pressure_x", "Centre of pressure x", "m", None)):
        v = getattr(res, k)
        m[k] = Metric(k, float(v), unit, lab, direction=d, group="aero", source=src, verified=k != "CD0")
    if res.drag > 0:
        m["L_over_D"] = Metric("L_over_D", res.downforce / res.drag, "", "Downforce / drag", direction="max", group="aero", source=src)
    corners = np.asarray(res.panels["corners"], float)
    n = len(corners)
    V4 = corners.reshape(-1, 3)
    F = np.concatenate([np.stack([4 * np.arange(n), 4 * np.arange(n) + 1, 4 * np.arange(n) + 2], 1),
                        np.stack([4 * np.arange(n), 4 * np.arange(n) + 2, 4 * np.arange(n) + 3], 1)])
    cpd = np.repeat(np.asarray(res.panels["cp_delta"], float), 4)
    surf = write_surface(rc.path("surface.npz"), [{"name": "lifting surfaces", "vertices": V4, "faces": F, "scalars": {"cp_delta": cpd}}])
    strips = res.strips
    charts = {"span": chart("Spanwise load", "y (m)", "Section lift coefficient",
                            [{"name": s, "x": [y for y, ss in zip(strips["y"], strips["surface"]) if ss == s],
                              "y": [c for c, ss in zip(strips["cl"], strips["surface"]) if ss == s]}
                             for s in dict.fromkeys(strips["surface"])])}
    return RunOutput(metrics=m, assumptions=list(res.assumptions), summary={"result": res.to_dict(), "warnings": res.warnings},
                     files=["surface.npz", "surface.json"], charts=charts, notes=list(res.warnings),
                     viewport={"surface": "surface.npz", "fields": surf["fields"], "default_field": "cp_delta"})


register(SimType(
    id="aero.vlm", name="Wings and ground effect - vortex lattice", category="aero", run=vlm_run, solver="Vortex lattice (Veltr)",
    description="Seconds-fast lift, induced drag and span loading of wings, multi-element setups and wings in ground effect. "
                "Attached flow only: use it to size and trim wings before a full CFD run.",
    params=[
        Param("speed_kmh", 200.0, "Speed", "km/h", min=1, max=600),
        Param("alpha_deg", 0.0, "Angle of attack", "deg", min=-20, max=20),
        Param("ground_effect", True, "Ground effect", kind="bool"),
        Param("wings", [{"name": "rear wing", "span": 1.2, "chord": 0.30, "airfoil": "6412", "incidence_deg": 8.0, "height": 1.05,
                         "x_le": 4.2, "inverted": True}], "Wing elements", kind="json", hidden=True,
              help="Used only when the setup has no Wings list (setups made before it existed). span, chord (m), airfoil (NACA 4-digit), incidence_deg (for inverted elements positive = leading edge down = more downforce), "
                   "height above ground (m), x_le, taper, sweep_deg, inverted"),
        Param("n_chord", 8, "Chordwise panels", kind="int", min=2, max=30, advanced=True),
        Param("n_span", 24, "Spanwise panels (half span)", kind="int", min=4, max=120, advanced=True),
    ],
    presets={"preview": {"n_chord": 4, "n_span": 12}, "standard": {"n_chord": 8, "n_span": 24}, "high": {"n_chord": 14, "n_span": 48}},
    preset_notes={"preview": "Coarse lattice (≈1-2% on CL).", "standard": "Converged to <0.5% on CL for typical wings.",
                  "high": "Lattice-converged; remaining error is the potential-flow model itself."},
    estimate=lambda project, setup, p: {"seconds": 1.0 + 1e-6 * (len(vlm_wings(setup, p)) * p["n_chord"] * p["n_span"] * 2) ** 2,
                                        "memory_bytes": 5e7},
    check=lambda project, setup, p: [] if vlm_wings(setup, p) else ["There are no wing elements: add one in the Wings section."],
    resource="light", needs=("none",), insight_kinds=(), version="1",
    validation="Lift slope vs lifting-surface reference values, elliptic-wing span efficiency, high-AR limit, camber zero-lift angle, ground-effect trend (tests/test_aero_vlm.py).",
    status="validated"))
