"""Application state: open project, job queue, result cache, autosave, simulation and study submission."""
from __future__ import annotations

import copy
import os
import secrets
import threading
from collections import OrderedDict

import numpy as np

from . import paths, sims, system
from .cache import ResultCache
from .jobs import Cancelled, JobManager
from .project import Project, now_iso
from .system import memory


class ProjectView(Project):
    """Overlay of a project where some entities are replaced (study variants). Writes go to the real project."""

    def __init__(self, base: Project, overlays: dict):
        self.__dict__.update(base.__dict__)
        self._base = base
        self.data = dict(base.data)
        for kind, items in overlays.items():
            self.data[kind] = {**base.data[kind], **items}

    def save(self):
        self._base.save()

    def touch(self, event=None):
        self._base.touch(event)

    def refresh_staleness(self):
        self._base.refresh_staleness()


def apply_solver_settings(settings: dict) -> None:
    """Settings, Solvers: a CalculiX executable chosen by the user goes to the solver lookup."""
    ccx = (settings.get("calculix") or {}).get("path")
    if ccx:
        os.environ["VELTR_CCX"] = ccx
    elif os.environ.get("VELTR_CCX_FROM_SETTINGS"):
        os.environ.pop("VELTR_CCX", None)
    os.environ["VELTR_CCX_FROM_SETTINGS"] = "1" if ccx else ""
    bashrc = (settings.get("openfoam") or {}).get("bashrc")
    if bashrc:
        os.environ["VELTR_OPENFOAM_BASHRC"] = bashrc


def set_path(obj: dict, path: str, value):
    """Set a dotted path; list indices and instance ids (instances.<id>) are understood."""
    keys = path.split(".")
    cur = obj
    for i, k in enumerate(keys[:-1]):
        if isinstance(cur, list):
            if k.isdigit():
                cur = cur[int(k)]
            else:
                cur = next(x for x in cur if x.get("id") == k)
            continue
        if k not in cur or cur[k] is None:
            cur[k] = [] if keys[i + 1].isdigit() else {}
        cur = cur[k]
    last = keys[-1]
    if isinstance(cur, list):
        cur[int(last)] = value
    else:
        cur[last] = value


def get_path(obj, path: str):
    cur = obj
    for k in path.split("."):
        if isinstance(cur, list):
            cur = cur[int(k)] if k.isdigit() else next(x for x in cur if x.get("id") == k)
        else:
            cur = cur[k]
    return cur


class AppState:
    def __init__(self, settings: dict | None = None, cache_root: str | None = None, autosave: bool = True):
        self.settings = settings or paths.load_settings()
        c = self.settings["compute"]
        self.jobs = JobManager(c.get("heavy_jobs_in_parallel", 1), c.get("light_jobs_in_parallel", 2))
        self.cache = ResultCache(cache_root, max_bytes=c.get("cache_max_gb", 20) * 1e9)
        self.project: Project | None = None
        self.token = secrets.token_urlsafe(24)
        self.lock = threading.RLock()
        self.grids: OrderedDict = OrderedDict()  # (project, run) -> FieldGrid (LRU, a few hundred MB each)
        self._stop = threading.Event()
        self.quit_handlers: list = []  # set by the launcher: close the window / end the serve loop
        self._updates = None
        apply_solver_settings(self.settings)
        if autosave:
            threading.Thread(target=self._autosave_loop, name="veltr-autosave", daemon=True).start()

    # ------------------------------------------------------------ projects
    def _attach(self, p: Project):
        if self.project is not None:
            self.close_project()
        self.project = p
        p.listeners.append(lambda ev: self.jobs.publish({"type": "project.changed", **ev}))
        paths.add_recent(p.path, p.name)
        self.grids.clear()
        self.jobs.publish({"type": "project.opened", "project": p.overview()})
        return p

    def create_project(self, name: str, folder: str | None = None, description: str = "") -> Project:
        folder = folder or self.settings.get("projects_dir") or paths.default_projects_dir()
        return self._attach(Project.create(folder, name, description))

    def open_project(self, path: str, force: bool = False) -> Project:
        if self.project is not None and os.path.realpath(self.project.path) == os.path.realpath(
                os.path.dirname(path) if path.endswith("project.json") else path):
            return self.project
        return self._attach(Project.open(path, force=force))

    def close_project(self):
        with self.lock:
            if self.project is not None:
                running = [j for j in self.jobs.jobs.values() if j.status in ("queued", "running") and j.meta.get("project") == self.project.path]
                for j in running:
                    self.jobs.cancel(j.id)
                self.project.close()
                self.jobs.publish({"type": "project.closed", "path": self.project.path})
                self.project = None
                self.grids.clear()

    def require_project(self) -> Project:
        if self.project is None:
            raise LookupError("no project is open")
        return self.project

    def _autosave_loop(self):
        while not self._stop.wait(5.0):
            p = self.project
            if p is not None:
                try:
                    if p.autosave(self.settings.get("autosave_seconds", 60), self.settings.get("backups_kept", 10)):
                        self.jobs.publish({"type": "project.autosaved", "time": now_iso()})
                except Exception as e:
                    self.jobs.publish({"type": "notice", "level": "warning", "text": f"Autosave failed: {e}"})

    def shutdown(self):
        self._stop.set()
        self.jobs.shutdown()
        import sys as _sys
        if "veltr.app.devices" in _sys.modules:  # release wheels and stop any force feedback
            _sys.modules["veltr.app.devices"].shutdown_service()
        if self.project:
            self.project.close()

    @property
    def updates(self):
        if self._updates is None:
            from .updates import UpdateManager
            self._updates = UpdateManager(request_quit=self.request_quit)
        return self._updates

    def request_quit(self) -> None:
        """Ask the launcher to quit (after an update or uninstall has been handed to its helper)."""
        for h in list(self.quit_handlers):
            try:
                h()
            except Exception:
                pass

    def update_settings(self, patch: dict) -> dict:
        self.settings = paths.update_settings(patch)
        if "calculix" in patch or "openfoam" in patch:
            apply_solver_settings(self.settings)
            system.forget_solvers()
        c = self.settings["compute"]
        self.jobs.set_slots(c.get("heavy_jobs_in_parallel"), c.get("light_jobs_in_parallel"))
        self.cache.max_bytes = c.get("cache_max_gb", 20) * 1e9
        return self.settings

    # ------------------------------------------------------------ simulations
    def check_resources(self, est: dict) -> str | None:
        need = est.get("memory_bytes")
        mem = memory()
        frac = self.settings["compute"].get("max_memory_fraction", 0.75)
        if need and mem["total"] and need > frac * mem["total"]:
            return (f"Estimated memory {need / 1e9:.1f} GB exceeds {frac:.0%} of installed RAM ({mem['total'] / 1e9:.1f} GB). "
                    "Lower the resolution or raise the limit in Settings > Compute.")
        return None

    def submit_setup(self, setup_id: str, force: bool = False, label: str = "", project: Project | None = None,
                     priority: int = 0, study: str | None = None, use_cache: bool = True) -> dict:
        """Queue a run of a setup. force: skip the memory check. use_cache: reuse a cached result with identical inputs."""
        p = project or self.require_project()
        setup = p.get("setups", setup_id)
        st = sims.get_type(setup["type"])
        ok, why = st.is_available()
        if not ok:
            raise RuntimeError(f"{st.name} is unavailable: {why}")
        blocking = sims.problems(p, setup)
        if blocking:
            raise ValueError("This run cannot start yet: " + " ".join(blocking))
        est = sims.estimate(p, setup)
        if "error" in est:
            raise ValueError(f"setup is incomplete: {est['error']}")
        problem = self.check_resources(est)
        if problem and not force:
            raise MemoryError(problem)
        h = sims.inputs_hash(p, setup)
        run = p.new_run(setup, h, est, label=label)
        if study:
            p.update_run(run["id"], study=study)
        rid = run["id"]

        def job(ctx):
            return sims.execute(p, setup, p.data["runs"][rid], ctx, self.settings, self.cache if use_cache else None)

        j = self.jobs.submit(job, f"{setup.get('name', setup_id)}", kind=setup["type"], resource=st.resource, priority=priority,
                             estimate_s=est.get("seconds"), meta={"run": rid, "setup": setup_id, "project": p.path, "study": study})
        p.update_run(rid, job=j.id)
        return {"run": p.data["runs"][rid], "job": j.to_dict(), "estimate": est, "warning": problem}

    def run_sync(self, setup_id: str, project: Project | None = None, timeout: float | None = None, study: str | None = None,
                 use_cache: bool = True) -> dict:
        r = self.submit_setup(setup_id, project=project, force=True, study=study, use_cache=use_cache)
        j = self.jobs.wait(r["job"]["id"], timeout)
        p = project or self.project
        rec = p.run_record(r["run"]["id"])
        if j.status != "done":
            raise RuntimeError(j.error or f"run {rec['id']} {j.status}")
        return rec

    # ------------------------------------------------------------ studies
    def submit_study(self, study_id: str) -> dict:
        from ..optimization.pareto import Constraint, Objective
        from ..optimization.space import DesignSpace, Parameter
        from ..optimization.study import Budget, Study
        p = self.require_project()
        sd = p.get("studies", study_id)
        base_setup = p.get("setups", sd["setup"])
        st = sims.get_type(base_setup["type"])
        params = [Parameter(**{k: v for k, v in q.items() if k in Parameter.__dataclass_fields__}) for q in sd["parameters"]]
        space = DesignSpace(params)
        objectives = [Objective(o["name"], o.get("direction", "min"), o.get("unit", ""), o.get("weight", 1.0)) for o in sd["objectives"]]
        constraints = [Constraint(c["name"], c.get("kind", "<="), c["limit"], c.get("unit", "")) for c in sd.get("constraints", [])]
        b = sd.get("budget", {})
        budget = Budget(b.get("max_evaluations", 30), (b.get("max_hours") or 0) * 3600 or None,
                        b.get("max_parallel", 1) if st.resource == "light" else 1)
        method = sd.get("method", "lhs")
        opts = sd.get("method_options", {})

        def job(ctx):
            records_runs = {}

            def evaluator(values: dict) -> dict:
                ctx.check()
                view, setup = self._variant(p, base_setup, params, values)
                rec = self._run_variant(view, setup, ctx, study_id)
                records_runs[len(records_runs)] = rec["id"]
                out = {k: v["value"] for k, v in rec.get("metrics", {}).items() if isinstance(v, dict) and v.get("value") is not None}
                out["_run"] = rec["id"]
                return out

            study = Study(space, objectives, evaluator, constraints, budget, evaluator_version=st.version)
            study.cancel_event = ctx.job._cancel

            def on_record(r):
                done = sum(1 for x in study.records if x.status in ("ok", "failed", "cached"))
                ctx.progress(min(done / max(budget.max_evaluations, 1), 0.99), f"design {done}/{budget.max_evaluations}",
                             {"record": r.to_dict()})
                self._store_study(p, study_id, study, method, partial=True)
            study.on_record = on_record
            sens = None
            if method in ("lhs", "sobol", "random", "factorial", "oat"):
                study.run_doe(method, opts.get("n", budget.max_evaluations)) if method not in ("factorial", "oat") else study.run_doe(method, **opts)
            elif method == "sweep":
                study.run_sweep(opts["parameter"], opts["values"])
            elif method == "nsga2":
                study.run_nsga2(opts.get("pop_size", 12), opts.get("generations", 10), opts.get("seed", 0))
            elif method == "bayes":
                study.run_bayes(opts.get("n_init", 6), opts.get("n_iter", budget.max_evaluations - opts.get("n_init", 6)), opts.get("seed", 0))
            elif method in ("morris", "local"):
                from ..optimization import sensitivity
                obj = objectives[0]

                def f(x):
                    r = study.evaluate_batch(np.atleast_2d(x))[0]
                    return float(r.outputs.get(obj.name, np.nan))
                if method == "morris":
                    sens = sensitivity.morris(f, space, trajectories=opts.get("trajectories", 6), levels=opts.get("levels", 4))
                else:
                    sens = sensitivity.local_sensitivity(f, space, rel_step=opts.get("rel_step", 0.05))
            else:
                raise ValueError(f"unknown study method {method}")
            return self._store_study(p, study_id, study, method, partial=False, sensitivity=sens)

        j = self.jobs.submit(job, f"Study: {sd.get('name', study_id)}", kind="study", resource="light" if st.resource == "light" else "heavy",
                             meta={"study": study_id, "project": p.path})
        p.update("studies", study_id, {"status": "running", "job": j.id})
        return {"job": j.to_dict()}

    def _variant(self, p: Project, base_setup: dict, params, values: dict):
        setup = copy.deepcopy(base_setup)
        overlays = {}
        for q in params:
            v = values[q.name]
            if q.kind == "choice":
                v = q.choices[int(v)] if isinstance(v, (int, np.integer)) and not isinstance(v, bool) else v
            v = v.item() if hasattr(v, "item") else v
            target = q.target or f"params.{q.name}"
            head, _, rest = target.partition(".")
            if head == "params":
                setup.setdefault("params", {})
                set_path(setup["params"], rest, v)
                setup["preset"] = setup.get("preset") or "standard"
            elif head == "setup":
                set_path(setup, rest, v)
            elif head in ("vehicle", "environment"):
                kind = "vehicles" if head == "vehicle" else "environments"
                eid = setup.get(head)
                if not eid:
                    raise ValueError(f"study parameter {q.name} targets the {head}, but the setup has none")
                ent = overlays.setdefault(kind, {}).get(eid) or copy.deepcopy(p.data[kind][eid])
                set_path(ent, rest, v)
                overlays[kind][eid] = ent
            elif head == "model":
                mid, _, mpath = rest.partition(".")
                ent = overlays.setdefault("models", {}).get(mid) or copy.deepcopy(p.data["models"][mid])
                set_path(ent, mpath, v)
                overlays["models"][mid] = ent
            else:
                raise ValueError(f"unsupported study target '{target}'")
        setup["id"] = base_setup["id"]
        view = ProjectView(p, overlays) if overlays else p
        return view, setup

    def _run_variant(self, view, setup, ctx, study_id: str) -> dict:
        h = sims.inputs_hash(view, setup)
        run = view.new_run(setup, h, label=f"study {study_id}")
        view.update_run(run["id"], study=study_id)
        return sims.execute(view, setup, view.data["runs"][run["id"]], _SubJob(ctx), self.settings, self.cache)

    def _store_study(self, p: Project, study_id: str, study, method: str, partial: bool, sensitivity=None) -> dict:
        summ = study.summary()
        res = {"status": "running" if partial else "done", "method": method, "records": [r.to_dict() for r in study.records],
               "summary": summ, "sensitivity": sensitivity, "updated": now_iso()}
        p.update("studies", study_id, {"result": {"__replace__": True, **res}, "status": res["status"]})
        return res

    def apply_study_design(self, study_id: str, record_id: int) -> dict:
        """Write a study design's parameter values into the base setup/vehicle/environment (a new revision)."""
        from ..optimization.space import Parameter
        p = self.require_project()
        sd = p.get("studies", study_id)
        rec = next(r for r in sd["result"]["records"] if r["id"] == record_id)
        params = [Parameter(**{k: v for k, v in q.items() if k in Parameter.__dataclass_fields__}) for q in sd["parameters"]]
        base = p.get("setups", sd["setup"])
        view, setup = self._variant(p, base, params, rec["params"])
        with p.lock:
            p.update("setups", base["id"], {k: v for k, v in setup.items() if k not in ("id", "created", "modified")}, replace=False)
            if isinstance(view, ProjectView):
                for kind in ("vehicles", "environments", "models"):
                    for eid, ent in view.data.get(kind, {}).items():
                        if ent is not p.data[kind].get(eid):
                            p.data[kind][eid] = ent
            p.refresh_staleness()
            p.touch({"type": "study.applied", "study": study_id, "record": record_id})
        return p.commit(f"Applied design #{record_id} from study '{sd.get('name', study_id)}'")

    # ------------------------------------------------------------ field grids
    def grid(self, rid: str):
        from ..cfd.fields import FieldGrid
        p = self.require_project()
        key = (p.path, rid)
        if key in self.grids:
            self.grids.move_to_end(key)
            return self.grids[key]
        fn = os.path.join(p.run_dir(rid), "field.npz")
        if not os.path.exists(fn):
            raise FileNotFoundError("this run has no flow field")
        g = FieldGrid.load(fn)
        self.grids[key] = g
        while len(self.grids) > 3:
            self.grids.popitem(last=False)
        return g


class _SubJob:
    """Progress/log adapter so a study evaluation reports through the study's job without moving its progress bar."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.job = ctx.job

    def progress(self, frac, msg=None, live=None):
        if msg:
            self.ctx.emit("sub_progress", {"progress": frac, "message": msg})

    def log(self, line):
        self.ctx.log(line)

    def cancelled(self):
        return self.ctx.cancelled()

    def check(self):
        if self.ctx.cancelled():
            raise Cancelled()
