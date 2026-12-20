"""Pareto utilities and NSGA-II (Deb et al. 2002) with constrained domination.

All objectives are minimised internally; maximise by negating (``Objective``
does this for you). Constraints are g(x) <= 0, and violation is the sum of
positive parts.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Objective:
    name: str
    direction: str = "min"  # min | max
    unit: str = ""
    weight: float = 1.0  # for 'best balance' selection

    def to_min(self, v):
        return np.asarray(v, float) * (1.0 if self.direction == "min" else -1.0)


@dataclass
class Constraint:
    name: str
    kind: str = "<="  # <= | >=
    limit: float = 0.0
    unit: str = ""

    def violation(self, v):
        v = np.asarray(v, float)
        return np.maximum(v - self.limit, 0.0) if self.kind == "<=" else np.maximum(self.limit - v, 0.0)


def dominates(a, b) -> bool:
    return bool(np.all(a <= b) and np.any(a < b))


def non_dominated_sort(F: np.ndarray, cv: np.ndarray | None = None) -> list[np.ndarray]:
    """Fast non-dominated sort with constrained domination (feasible first, then by violation)."""
    n = len(F)
    cv = np.zeros(n) if cv is None else np.asarray(cv, float)
    S = [[] for _ in range(n)]
    cnt = np.zeros(n, int)
    for p in range(n):
        for q in range(p + 1, n):
            if cv[p] == 0 and cv[q] == 0:
                pd, qd = dominates(F[p], F[q]), dominates(F[q], F[p])
            else:
                pd, qd = cv[p] < cv[q], cv[q] < cv[p]
            if pd:
                S[p].append(q)
                cnt[q] += 1
            elif qd:
                S[q].append(p)
                cnt[p] += 1
    fronts = []
    cur = np.flatnonzero(cnt == 0)
    while len(cur):
        fronts.append(cur)
        nxt = []
        for p in cur:
            for q in S[p]:
                cnt[q] -= 1
                if cnt[q] == 0:
                    nxt.append(q)
        cur = np.array(nxt, int)
    return fronts


def crowding_distance(F: np.ndarray) -> np.ndarray:
    n, m = F.shape
    d = np.zeros(n)
    if n <= 2:
        return np.full(n, np.inf)
    for j in range(m):
        o = np.argsort(F[:, j])
        rng = F[o[-1], j] - F[o[0], j]
        d[o[0]] = d[o[-1]] = np.inf
        if rng > 0:
            d[o[1:-1]] += (F[o[2:], j] - F[o[:-2], j]) / rng
    return d


def pareto_front(F: np.ndarray, cv=None) -> np.ndarray:
    return non_dominated_sort(np.asarray(F, float), cv)[0]


def hypervolume_2d(F: np.ndarray, ref) -> float:
    F = np.asarray(F, float)
    F = F[np.all(F < ref, axis=1)]
    if len(F) == 0:
        return 0.0
    F = F[pareto_front(F)]
    F = F[np.argsort(F[:, 0])]
    hv, prev = 0.0, ref[1]
    for f1, f2 in F:
        hv += (ref[0] - f1) * (prev - f2)
        prev = f2
    return float(hv)


def hypervolume(F: np.ndarray, ref, n_mc: int = 200_000, seed: int = 0) -> float:
    F = np.asarray(F, float)
    if F.shape[1] == 2:
        return hypervolume_2d(F, ref)
    lo = F.min(0)
    rng = np.random.default_rng(seed)
    P = lo + rng.random((n_mc, F.shape[1])) * (np.asarray(ref) - lo)
    dom = np.zeros(n_mc, bool)
    for f in F:
        dom |= np.all(P >= f, axis=1)
    return float(dom.mean() * np.prod(np.asarray(ref) - lo))


def best_balance(F: np.ndarray, weights=None) -> int:
    """Knee-style compromise: the front member closest to the ideal point after normalisation."""
    F = np.asarray(F, float)
    lo, hi = F.min(0), F.max(0)
    N = (F - lo) / np.where(hi > lo, hi - lo, 1.0)
    w = np.ones(F.shape[1]) if weights is None else np.asarray(weights, float)
    return int(np.argmin(np.sqrt(((N * w) ** 2).sum(1))))


@dataclass
class NSGA2Result:
    X: np.ndarray
    F: np.ndarray
    CV: np.ndarray
    history: list = field(default_factory=list)
    evaluations: int = 0

    @property
    def front(self) -> np.ndarray:
        feas = self.CV == 0
        idx = np.flatnonzero(feas)
        if len(idx) == 0:
            return np.array([int(np.argmin(self.CV))])
        return idx[pareto_front(self.F[idx])]


def nsga2(evaluate, lower, upper, pop_size: int = 40, generations: int = 50, seed: int = 0, eta_c: float = 15.0,
          eta_m: float = 20.0, p_cross: float = 0.9, integer_mask=None, callback=None, max_evaluations: int | None = None,
          initial: np.ndarray | None = None) -> NSGA2Result:
    """``evaluate(X) -> (F, CV)`` for a batch X (n x d); F minimised, CV >= 0 constraint violation."""
    rng = np.random.default_rng(seed)
    lo, hi = np.asarray(lower, float), np.asarray(upper, float)
    d = len(lo)
    imask = np.zeros(d, bool) if integer_mask is None else np.asarray(integer_mask, bool)

    def fix(X):
        X = np.clip(X, lo, hi)
        X[:, imask] = np.round(X[:, imask])
        return X

    X = lo + rng.random((pop_size, d)) * (hi - lo)
    if initial is not None:
        X[:len(initial)] = initial[:pop_size]
    X = fix(X)
    F, CV = evaluate(X)
    F, CV = np.asarray(F, float), np.asarray(CV, float)
    n_eval = pop_size
    hist = []

    def rank_crowd(F, CV):
        fronts = non_dominated_sort(F, CV)
        rank = np.empty(len(F), int)
        crowd = np.empty(len(F))
        for r, fr in enumerate(fronts):
            rank[fr] = r
            crowd[fr] = crowding_distance(F[fr])
        return rank, crowd

    rank, crowd = rank_crowd(F, CV)
    for gen in range(generations):
        if max_evaluations and n_eval + pop_size > max_evaluations:
            break
        # binary tournament
        def pick():
            a, b = rng.integers(0, pop_size, 2)
            if rank[a] != rank[b]:
                return a if rank[a] < rank[b] else b
            return a if crowd[a] > crowd[b] else b
        kids = []
        while len(kids) < pop_size:
            p1, p2 = X[pick()].copy(), X[pick()].copy()
            if rng.random() < p_cross:  # SBX
                for j in range(d):
                    if rng.random() < 0.5 and abs(p1[j] - p2[j]) > 1e-14:
                        u = rng.random()
                        beta = (2 * u) ** (1 / (eta_c + 1)) if u <= 0.5 else (1 / (2 * (1 - u))) ** (1 / (eta_c + 1))
                        c1 = 0.5 * ((1 + beta) * p1[j] + (1 - beta) * p2[j])
                        c2 = 0.5 * ((1 - beta) * p1[j] + (1 + beta) * p2[j])
                        p1[j], p2[j] = c1, c2
            for c in (p1, p2):  # polynomial mutation
                for j in range(d):
                    if rng.random() < 1.0 / d:
                        u = rng.random()
                        dl = (2 * u) ** (1 / (eta_m + 1)) - 1 if u < 0.5 else 1 - (2 * (1 - u)) ** (1 / (eta_m + 1))
                        c[j] += dl * (hi[j] - lo[j])
                kids.append(c)
        Q = fix(np.array(kids[:pop_size]))
        FQ, CVQ = evaluate(Q)
        n_eval += len(Q)
        X2, F2, CV2 = np.vstack([X, Q]), np.vstack([F, np.asarray(FQ, float)]), np.concatenate([CV, np.asarray(CVQ, float)])
        fronts = non_dominated_sort(F2, CV2)
        sel = []
        for fr in fronts:
            if len(sel) + len(fr) <= pop_size:
                sel.extend(fr)
            else:
                cd = crowding_distance(F2[fr])
                sel.extend(fr[np.argsort(-cd)][:pop_size - len(sel)])
                break
        sel = np.array(sel)
        X, F, CV = X2[sel], F2[sel], CV2[sel]
        rank, crowd = rank_crowd(F, CV)
        hist.append({"generation": gen + 1, "evaluations": n_eval, "feasible": int((CV == 0).sum()),
                     "front_size": int((rank == 0).sum())})
        if callback and callback(gen + 1, X, F, CV) is False:
            break
    return NSGA2Result(X, F, CV, hist, n_eval)
