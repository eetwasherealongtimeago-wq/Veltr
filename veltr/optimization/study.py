"""Design studies: sweeps, DOE, multi-objective optimisation and sensitivity, with budgets and caching.

An evaluator maps a parameter dict to an output dict, e.g. a lap simulation,
a FEM solve or an aero run submitted through the job queue. The study records
every evaluation with status and timing, reuses cached results for repeated
designs, and stops at the user's evaluation or time budget.

Every recorded design was simulated (``verified: True``). Surrogate
predictions appear only as clearly labelled suggestions.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from .pareto import Constraint, Objective, best_balance, hypervolume, nsga2, pareto_front
from .space import SAMPLERS, DesignSpace, sweep


@dataclass
class Budget:
    max_evaluations: int = 100
    max_seconds: float | None = None
    max_parallel: int = 1


@dataclass
class Record:
    id: int
    params: dict
    outputs: dict
    status: str  # ok | failed | cached | skipped
    seconds: float
    error: str | None = None
    verified: bool = True

    def to_dict(self):
        return self.__dict__.copy()


def _key(params: dict, version: str) -> str:
    return hashlib.sha1(json.dumps({"p": params, "v": version}, sort_keys=True, default=str).encode()).hexdigest()


@dataclass
class Study:
    space: DesignSpace
    objectives: list
    evaluator: object  # callable(params: dict) -> dict
    constraints: list = field(default_factory=list)
    budget: Budget = field(default_factory=Budget)
    evaluator_version: str = "1"
    cache: dict = field(default_factory=dict)
    records: list = field(default_factory=list)
    on_record: object = None
    cancel_event: threading.Event = field(default_factory=threading.Event)

    def __post_init__(self):
        self._t0 = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------ evaluation
    def _budget_left(self) -> bool:
        if self.cancel_event.is_set():
            return False
        n = sum(1 for r in self.records if r.status in ("ok", "failed"))
        if n >= self.budget.max_evaluations:
            return False
        if self.budget.max_seconds and self._t0 and time.time() - self._t0 > self.budget.max_seconds:
            return False
        return True

    def _eval_one(self, params: dict) -> Record:
        k = _key(params, self.evaluator_version)
        with self._lock:
            rid = len(self.records)
            if k in self.cache:
                rec = Record(rid, params, self.cache[k], "cached", 0.0)
                self.records.append(rec)
                return rec
            if not self._budget_left():
                rec = Record(rid, params, {}, "skipped", 0.0)
                self.records.append(rec)
                return rec
            placeholder = Record(rid, params, {}, "running", 0.0)
            self.records.append(placeholder)
        t = time.time()
        try:
            out = dict(self.evaluator(params))
            rec = Record(rid, params, out, "ok", time.time() - t)
            with self._lock:
                self.cache[k] = out
        except Exception as exc:  # a failed design is data, not a crash
            rec = Record(rid, params, {}, "failed", time.time() - t, error=str(exc))
        with self._lock:
            self.records[rid] = rec
        if self.on_record:
            self.on_record(rec)
        return rec

    def evaluate_batch(self, X) -> list[Record]:
        dicts = self.space.as_dicts(X)
        if self._t0 is None:
            self._t0 = time.time()
        if self.budget.max_parallel > 1:
            with ThreadPoolExecutor(self.budget.max_parallel) as ex:
                return list(ex.map(self._eval_one, dicts))
        return [self._eval_one(d) for d in dicts]

    def _FC(self, recs: list[Record]):
        F, CV = [], []
        for r in recs:
            if r.status in ("ok", "cached") and all(o.name in r.outputs for o in self.objectives):
                F.append([float(o.to_min(r.outputs[o.name])) for o in self.objectives])
                CV.append(sum(float(c.violation(r.outputs.get(c.name, np.inf))) for c in self.constraints))
            else:
                F.append([1e30] * len(self.objectives))
                CV.append(1e30)
        return np.array(F), np.array(CV)

    # ------------------------------------------------------------ methods
    def run_doe(self, method: str = "lhs", n: int = 20, **kw) -> list[Record]:
        if method in ("factorial", "oat"):
            X = SAMPLERS[method](self.space, **kw)
        else:
            X = SAMPLERS[method](self.space, n, **kw)
        return self.evaluate_batch(X)

    def run_sweep(self, name: str, values) -> list[Record]:
        return self.evaluate_batch(sweep(self.space, name, values))

    def run_nsga2(self, pop_size: int = 24, generations: int = 20, seed: int = 0, callback=None):
        lo = np.array([p.low if p.kind != "choice" else 0 for p in self.space.parameters], float)
        hi = np.array([p.high if p.kind != "choice" else len(p.choices) - 1 for p in self.space.parameters], float)
        imask = [p.kind in ("integer", "choice") for p in self.space.parameters]

        def ev(X):
            return self._FC(self.evaluate_batch(X))

        return nsga2(ev, lo, hi, pop_size=pop_size, generations=generations, seed=seed, integer_mask=imask,
                     callback=callback, max_evaluations=self.budget.max_evaluations)

    def run_bayes(self, n_init: int = 8, n_iter: int = 20, seed: int = 0):
        from .surrogate import bayes_opt
        if len(self.objectives) != 1:
            raise ValueError("Bayesian optimisation here is single-objective; use NSGA-II for several objectives")
        lo = np.array([p.low for p in self.space.parameters], float)
        hi = np.array([p.high for p in self.space.parameters], float)
        penalty = 1e3

        def f(x):
            r = self.evaluate_batch(np.atleast_2d(x))[0]
            F, CV = self._FC([r])
            return float(F[0, 0] + penalty * CV[0]) if CV[0] < 1e29 else 1e6

        return bayes_opt(f, lo, hi, n_init=n_init, n_iter=n_iter, seed=seed,
                         callback=lambda *a: self._budget_left())

    # ------------------------------------------------------------ analysis
    def table(self) -> list[dict]:
        rows = []
        for r in self.records:
            row = {"id": r.id, "status": r.status, **r.params, **{f"out.{k}": v for k, v in r.outputs.items() if np.isscalar(v)}}
            rows.append(row)
        return rows

    def summary(self) -> dict:
        ok = [r for r in self.records if r.status in ("ok", "cached")]
        if not ok:
            return {"evaluations": len(self.records), "feasible": 0}
        F, CV = self._FC(ok)
        feas = np.flatnonzero(CV == 0)
        out = {"evaluations": sum(1 for r in self.records if r.status == "ok"),
               "cached": sum(1 for r in self.records if r.status == "cached"),
               "failed": sum(1 for r in self.records if r.status == "failed"),
               "feasible": int(len(feas)), "objectives": [o.__dict__ for o in self.objectives],
               "constraints": [c.__dict__ for c in self.constraints]}
        if len(feas):
            front = feas[pareto_front(F[feas])]
            out["pareto_ids"] = [ok[i].id for i in front]
            bb = front[best_balance(F[front], [o.weight for o in self.objectives])]
            out["best_balance_id"] = ok[bb].id
            out["best_per_objective"] = {o.name: ok[feas[int(np.argmin(F[feas, j]))]].id for j, o in enumerate(self.objectives)}
            if len(self.objectives) >= 2:
                ref = F[feas].max(0) + 0.1 * np.ptp(F[feas], 0) + 1e-12
                out["hypervolume"] = hypervolume(F[front], ref)
        return out


__all__ = ["Budget", "Constraint", "Objective", "Record", "Study"]
