"""Simulation types: parameters, presets, estimates and runners.

Each simulation type declares its parameters (with units and help), the
quality presets (Preview / Standard / High fidelity; Custom = any edit), what
it was validated against, and a ``run`` function that calls the solver and
returns metrics with provenance, result files and charts.

Presets change resolution and averaging, never physics silently: every preset
lists what it trades, and results carry the fidelity they were produced at.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import time
import traceback
from dataclasses import dataclass, field

from ...analytics import compare, insights
from ...analytics.metrics import Metric, as_dicts
from ..cache import make_key
from ..paths import jsonable

PRESETS = ("preview", "standard", "high")
PRESET_LABELS = {"preview": "Preview", "standard": "Standard", "high": "High fidelity", "custom": "Custom"}


@dataclass
class Param:
    name: str
    default: object
    label: str
    unit: str = ""
    kind: str = "float"  # float | int | bool | choice | text | vector | json
    min: float | None = None
    max: float | None = None
    choices: list | None = None
    help: str = ""
    choice_labels: dict | None = None  # value -> what the UI shows
    advanced: bool = False
    group: str = "General"
    hidden: bool = False  # set through its own editor (e.g. the Wings section), not the settings form

    def to_dict(self):
        return {k: v for k, v in self.__dict__.items() if v is not None}


@dataclass
class SimType:
    id: str
    name: str
    category: str  # aero | structural | thermal | vehicle | multiphysics
    description: str
    params: list[Param]
    run: object  # fn(rc: RunCtx) -> RunOutput
    presets: dict = field(default_factory=dict)  # preset -> {param: value}
    preset_notes: dict = field(default_factory=dict)  # preset -> text (what accuracy / cost it trades)
    estimate: object = None  # fn(project, setup, params) -> dict(seconds, memory_bytes, ...)
    check: object = None  # fn(project, setup, params) -> [problem, ...]: what stops a run before it starts
    available: object = None  # fn() -> (bool, reason)
    resource: str = "heavy"
    needs: tuple = ("environment",)  # environment | model | vehicle | track
    insight_kinds: tuple = ()
    version: str = "1"  # bump to invalidate cached results when the solver changes
    validation: str = ""  # what it has been checked against (docs/VALIDATION.md)
    status: str = "validated"  # validated | experimental
    solver: str = ""

    def schema(self) -> dict:
        ok, why = self.is_available()
        return {"id": self.id, "name": self.name, "category": self.category, "description": self.description,
                "params": [p.to_dict() for p in self.params], "presets": self.presets, "preset_notes": self.preset_notes,
                "resource": self.resource, "needs": list(self.needs), "validation": self.validation, "status": self.status,
                "solver": self.solver, "available": ok, "unavailable_reason": why}

    def is_available(self) -> tuple[bool, str | None]:
        if self.available is None:
            return True, None
        try:
            ok, why = self.available()
            return bool(ok), (None if ok else why)
        except Exception as e:
            return False, str(e)


REGISTRY: dict[str, SimType] = {}


def register(st: SimType) -> SimType:
    REGISTRY[st.id] = st
    return st


def get_type(tid: str) -> SimType:
    _load()
    try:
        return REGISTRY[tid]
    except KeyError:
        raise KeyError(f"unknown simulation type '{tid}'") from None


def all_types() -> list[dict]:
    _load()
    return [st.schema() for st in REGISTRY.values()]


_loaded = False


def _load():
    global _loaded
    if not _loaded:
        from . import aero, frame, proving, roads, solid, vehicle  # noqa: F401  (registration side effects)
        _loaded = True


def resolve_params(st: SimType, setup: dict) -> dict:
    """Defaults <- preset <- user overrides. Returns a fresh dict."""
    out = {p.name: copy.deepcopy(p.default) for p in st.params}
    preset = setup.get("preset") or "standard"
    out.update(copy.deepcopy(st.presets.get(preset, {})))
    for k, v in (setup.get("params") or {}).items():
        if k in out:
            out[k] = v
    return validate_params(st, out)


def validate_params(st: SimType, params: dict) -> dict:
    spec = {p.name: p for p in st.params}
    for k, v in list(params.items()):
        p = spec.get(k)
        if p is None or v is None:
            continue
        if p.kind == "float":
            v = float(v)
        elif p.kind == "int":
            v = int(round(float(v)))
        elif p.kind == "bool":
            v = bool(v)
        elif p.kind == "choice" and p.choices and v not in p.choices:
            raise ValueError(f"{p.label}: '{v}' is not one of {p.choices}")
        elif p.kind in ("json", "vector") and isinstance(v, str):
            try:
                v = json.loads(v)
            except ValueError:
                raise ValueError(f"{p.label}: '{v[:40]}' is not valid JSON") from None
            if not isinstance(v, (list, dict)):
                raise ValueError(f"{p.label} must be a list or an object, not {type(v).__name__}")
        if p.kind in ("float", "int"):
            if p.min is not None and v < p.min:
                raise ValueError(f"{p.label} must be ≥ {p.min} {p.unit}".strip())
            if p.max is not None and v > p.max:
                raise ValueError(f"{p.label} must be ≤ {p.max} {p.unit}".strip())
        params[k] = v
    return params


def _strip(d):
    """Remove fields that do not affect results (names, timestamps, UI state)."""
    if isinstance(d, dict):
        return {k: _strip(v) for k, v in d.items() if k not in ("name", "created", "modified", "notes", "ui", "description", "label")}
    if isinstance(d, list):
        return [_strip(v) for v in d]
    return d


# setup fields besides params that solvers read: boundary conditions, which parts and which object, probes,
# suspension hardpoints, and the tube frame (joints and tubes)
SETUP_INPUTS = ("components", "subject", "supports", "loads", "thermal_bcs", "probes", "hardpoints", "wings")


def inputs_hash(project, setup: dict) -> str:
    """Hash of everything that determines a result (used for staleness and the result cache)."""
    st = get_type(setup["type"])
    params = resolve_params(st, setup)
    parts = [st.id, st.version, params, setup.get("instances"), setup.get("model")]
    extra = {k: setup[k] for k in SETUP_INPUTS if setup.get(k) not in (None, [], {})}
    if extra:  # appended only when present, so setups without them keep their hash
        parts.append(_strip(extra))  # names and labels of loads and supports do not change results
    if setup.get("frame"):  # joint and tube names connect the frame, so they stay in
        parts.append(setup["frame"])
        tube_mats = sorted({t.get("material") or params.get("default_material") for t in setup["frame"].get("tubes") or []} - {None, ""})
        parts.append([project.data["materials"].get(m) or m for m in tube_mats])
    env = project.data["environments"].get(setup.get("environment") or "")
    if env:
        parts.append(_strip(env))
    for mid in project.setup_models(setup):
        if mid in project.data["models"]:
            parts.append(project.model_hash(mid))
            mats = sorted({c.get("material") for c in project.data["models"][mid]["components"] if c.get("material")})
            parts.append([project.data["materials"].get(m) or m for m in mats])
    for key in ("vehicle", "track"):
        ref = setup.get(key) or params.get(key)
        if isinstance(ref, str):
            coll = project.data["vehicles" if key == "vehicle" else "tracks"]
            if ref in coll:
                parts.append(_strip(coll[ref]))
    return make_key(*parts)[:32]


# ---------------------------------------------------------------------- run context
class RunCtx:
    def __init__(self, project, setup: dict, params: dict, run: dict, job, settings: dict):
        self.project = project
        self.setup = setup
        self.params = params
        self.run = run
        self.dir = project.run_dir(run["id"])
        self.job = job
        self.settings = settings
        from ..system import default_threads
        self.threads = default_threads(settings.get("compute", {}).get("threads", 0))

    def path(self, name: str) -> str:
        return os.path.join(self.dir, name)

    def progress(self, frac: float, msg: str | None = None, live: dict | None = None):
        if self.job:
            self.job.progress(frac, msg, live)

    def log(self, line: str):
        if self.job:
            self.job.log(line)

    def cancelled(self) -> bool:
        return bool(self.job and self.job.cancelled())

    def environment(self) -> dict:
        eid = self.setup.get("environment")
        if not eid:
            raise ValueError("this simulation needs an environment (Environment workspace)")
        return self.project.get("environments", eid)

    def material(self, mid: str | None) -> dict:
        from ...materials import get as get_material
        if not mid:
            raise ValueError("a component has no material assigned (Model workspace > Materials)")
        return copy.deepcopy(self.project.data["materials"].get(mid) or get_material(mid))


@dataclass
class RunOutput:
    metrics: dict  # name -> Metric
    summary: dict = field(default_factory=dict)
    assumptions: list = field(default_factory=list)
    files: list = field(default_factory=list)  # run-dir files worth keeping/caching
    charts: dict = field(default_factory=dict)
    viewport: dict = field(default_factory=dict)
    insight_ctx: dict = field(default_factory=dict)
    status: str = "done"  # done | partial (time budget / cancelled with usable data)
    notes: list = field(default_factory=list)
    checks: list = field(default_factory=list)  # [{name, ok, value, limit, detail}] shown with the results


def _pct(x: float) -> str:
    v = x * 100
    return "0 %" if v == 0 else f"{v:.2g} %" if v >= 0.01 else f"{v:.1e} %"


def equilibrium_check(eq: dict | None, what: str = "") -> list[dict]:
    """The reaction-balance check of a static solve (solid.equilibrium) as a results check."""
    if not eq:
        return []
    fa, fr = eq["applied_force_N"], eq["reaction_force_N"]
    vec = lambda v: "(" + ", ".join(f"{x:.4g}" for x in v) + ")"  # noqa: E731
    return [{"name": "Reactions balance the loads" + (f" ({what})" if what else ""), "ok": bool(eq["ok"]),
             "value": _pct(eq["relative"]) + " out of balance", "limit": f"at most {_pct(eq['tolerance'])}",
             "detail": f"Applied force {vec(fa)} N, support reactions {vec(fr)} N. Out of balance: force "
                       f"{_pct(eq['relative_force'])} of the applied load, moment {_pct(eq['relative_moment'])} of the "
                       "applied moment (about the centroid)."}]


def solver_check(info: dict | None, what: str = "") -> list[dict]:
    """The linear solve's convergence (solid.linear_solve info) as a results check."""
    if not info or info.get("relative_residual") is None:
        return []
    from ...structural.solid import LIMIT_TEXT, RESIDUAL_LIMIT, solution_ok
    how = info.get("method", "")
    if info.get("iterations") is not None:
        how += f", {info['iterations']:,} iterations"
    rr, be = info["relative_residual"], info.get("backward_error")
    rounding = be is not None and rr > RESIDUAL_LIMIT
    return [{"name": "Equations solved" + (f" ({what})" if what else ""),
             "ok": solution_ok(rr, be) if be is not None else rr <= RESIDUAL_LIMIT,
             "value": f"residual {rr:.1e}" + (f" (rounding: backward error {be:.0e})" if rounding else ""),
             "limit": LIMIT_TEXT,
             "detail": f"{how}. The residual is |K u − f| / |f|: how far the displacements are from satisfying the "
                       "stiffness equations. Where it is above 1e-06 only because of rounding (thin walls make the "
                       "equations ill-conditioned: the answer rounded to double precision leaves that much), the "
                       "backward error |K u − f| / (|K| |u| + |f|) shows it: at most 1e-14."}]


def estimate(project, setup: dict) -> dict:
    st = get_type(setup["type"])
    params = resolve_params(st, setup)
    if st.estimate is None:
        return {"seconds": None, "memory_bytes": None}
    try:
        return jsonable(st.estimate(project, setup, params))
    except Exception as e:
        return {"error": str(e)}


def problems(project, setup: dict) -> list[str]:
    """What would stop this setup's run, found before it is queued (and before any meshing)."""
    st = get_type(setup["type"])
    if st.check is None:
        return []
    try:
        return list(st.check(project, setup, resolve_params(st, setup)))
    except (ValueError, LookupError) as e:
        return [str(e)]


def previous_run(project, setup_id: str, exclude: str | None = None) -> dict | None:
    runs = [r for r in project.data["runs"].values()
            if r.get("setup") == setup_id and r.get("status") == "done" and r["id"] != exclude]
    runs.sort(key=lambda r: r.get("finished") or "")
    return runs[-1] if runs else None


def execute(project, setup: dict, run: dict, job, settings: dict, cache=None) -> dict:
    """Run a setup (job function body). Writes run.json; returns the full record."""
    st = get_type(setup["type"])
    params = resolve_params(st, setup)
    rid = run["id"]
    t0 = time.time()
    project.update_run(rid, status="running", started=run.get("started") or _now())
    key = make_key("result", run["inputs_hash"], st.version)
    if cache is not None and not setup.get("no_cache"):
        cached = cache.restore(key, project.run_dir(rid))
        if cached:
            if job:
                job.log("Identical inputs found in the result cache - reusing the stored result (no re-computation).")
            cached = dict(cached)
            cached["cached_from"] = cached.get("run_id")
            cached["duration_s"] = time.time() - t0
            cached["headline"] = _headline(project, setup, cached.get("metrics", {}), rid)
            return project.finish_run(rid, "done", cached)
    rc = RunCtx(project, setup, params, run, job, settings)
    try:
        out: RunOutput = st.run(rc)
    except Exception as e:
        from ..jobs import Cancelled
        if isinstance(e, Cancelled) or (job and job.cancelled()):
            project.finish_run(rid, "cancelled", {"duration_s": time.time() - t0})
            raise
        tb = traceback.format_exc()
        if job:
            job.log(tb)
        project.finish_run(rid, "failed", {"duration_s": time.time() - t0, "traceback": tb[-4000:]}, error=f"{type(e).__name__}: {e}")
        raise
    md = as_dicts(out.metrics) if out.metrics and isinstance(next(iter(out.metrics.values())), Metric) else (out.metrics or {})
    try:
        ins = insights.analyze(md, out.insight_ctx, kinds=list(st.insight_kinds) or None) if st.insight_kinds else []
    except Exception as e:  # insights must never lose a result
        ins = []
        out.notes.append(f"Insight rules failed: {e}")
    result = {"run_id": rid, "metrics": md, "summary": out.summary, "assumptions": out.assumptions, "files": out.files,
              "charts": out.charts, "viewport": out.viewport, "insights": ins, "notes": out.notes, "checks": out.checks,
              "params": params,
              "preset": setup.get("preset") or "standard", "fidelity_note": st.preset_notes.get(setup.get("preset") or "standard"),
              "solver": st.solver, "validation": st.validation, "sim_status": st.status, "duration_s": time.time() - t0}
    result["headline"] = _headline(project, setup, md, rid)
    status = "done" if out.status == "done" else "partial"
    if job and job.cancelled() and status == "done":
        status = "partial"
    full = project.finish_run(rid, status, result)
    if cache is not None and status == "done":
        cache.put(key, project.run_dir(rid), out.files, {k: v for k, v in result.items() if k != "headline"})
    return full


def _headline(project, setup, md, rid) -> dict | None:
    prev = previous_run(project, setup["id"], exclude=rid)
    if not prev or not prev.get("metrics"):
        return None
    rows = compare.compare_metrics(prev["metrics"], md)
    h = compare.headline(rows)
    h["baseline_run"] = prev["id"]
    return h


def _now():
    from ..project import now_iso
    return now_iso()


def hash_dict(d) -> str:
    return hashlib.sha256(json.dumps(jsonable(d), sort_keys=True).encode()).hexdigest()[:16]
