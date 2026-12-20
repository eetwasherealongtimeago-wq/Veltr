"""Sensitivity analysis: local elasticities, Morris screening, Sobol variance indices.

Sobol indices need many evaluations: N*(d+2) with N of 512 or more. Run them
on fast models (ROMs, lap sim, VLM) or on a validated surrogate, never directly
on CFD. ``sobol_indices`` reports bootstrap confidence intervals so weak
estimates are visible.
"""
from __future__ import annotations

import numpy as np

from .space import DesignSpace


def local_sensitivity(f, space: DesignSpace, x0=None, rel_step: float = 0.02) -> list[dict]:
    """Central-difference derivatives and normalised elasticities (d ln f / d ln x) at x0."""
    x0 = space.baseline() if x0 is None else np.asarray(x0, float)
    f0 = float(f(x0))
    out = []
    for i, p in enumerate(space.parameters):
        h = rel_step * (p.high - p.low)
        xp, xm = x0.copy(), x0.copy()
        xp[i] = min(x0[i] + h, p.high)
        xm[i] = max(x0[i] - h, p.low)
        fp, fm = float(f(xp)), float(f(xm))
        d = (fp - fm) / (xp[i] - xm[i])
        el = d * x0[i] / f0 if abs(f0) > 1e-12 and abs(x0[i]) > 1e-12 else None
        out.append({"parameter": p.name, "derivative": d, "elasticity": el,
                    "effect_over_range": d * (p.high - p.low), "unit": p.unit})
    out.sort(key=lambda r: -abs(r["effect_over_range"]))
    return out


def morris(f, space: DesignSpace, trajectories: int = 20, levels: int = 4, seed: int = 0) -> list[dict]:
    """Morris elementary effects (mu*, sigma) for screening many parameters cheaply."""
    rng = np.random.default_rng(seed)
    d = space.dim
    delta = levels / (2.0 * (levels - 1))
    grid = np.arange(levels - int(levels / 2)) / (levels - 1)
    ee = [[] for _ in range(d)]
    for _ in range(trajectories):
        u = rng.choice(grid, d)
        x = space.from_unit(u)[0]
        y = float(f(x))
        for i in rng.permutation(d):
            u2 = u.copy()
            u2[i] = u[i] + delta if u[i] + delta <= 1 else u[i] - delta
            x2 = space.from_unit(u2)[0]
            y2 = float(f(x2))
            ee[i].append((y2 - y) / (u2[i] - u[i]))
            u, y = u2, y2
    out = []
    for i, p in enumerate(space.parameters):
        e = np.array(ee[i])
        out.append({"parameter": p.name, "mu_star": float(np.abs(e).mean()), "mu": float(e.mean()), "sigma": float(e.std(ddof=1))})
    out.sort(key=lambda r: -r["mu_star"])
    return out


def sobol_indices(f, space: DesignSpace, n: int = 1024, seed: int = 0, n_boot: int = 200, vectorized: bool = False) -> dict:
    """First-order (Saltelli 2010) and total (Jansen 1999) Sobol indices with bootstrap 95% CIs."""
    from scipy.stats import qmc
    d = space.dim
    base = qmc.Sobol(d=2 * d, scramble=True, seed=seed).random(n)
    A, B = base[:, :d], base[:, d:]

    def ev(U):
        X = space.from_unit(U)
        return np.asarray(f(X), float) if vectorized else np.array([float(f(x)) for x in X])

    fA, fB = ev(A), ev(B)
    fAB = []
    for i in range(d):
        ABi = A.copy()
        ABi[:, i] = B[:, i]
        fAB.append(ev(ABi))
    fAB = np.array(fAB)

    def est(idx):
        a, b, ab = fA[idx], fB[idx], fAB[:, idx]
        var = np.var(np.concatenate([a, b]), ddof=1)
        S1 = np.mean(b * (ab - a), axis=1) / var
        ST = 0.5 * np.mean((a - ab) ** 2, axis=1) / var
        return S1, ST

    S1, ST = est(np.arange(n))
    rng = np.random.default_rng(seed + 1)
    boots = [est(rng.integers(0, n, n)) for _ in range(n_boot)]
    s1b, stb = np.array([b[0] for b in boots]), np.array([b[1] for b in boots])
    rows = []
    for i, p in enumerate(space.parameters):
        rows.append({"parameter": p.name, "S1": float(S1[i]), "ST": float(ST[i]),
                     "S1_ci": [float(np.percentile(s1b[:, i], 2.5)), float(np.percentile(s1b[:, i], 97.5))],
                     "ST_ci": [float(np.percentile(stb[:, i], 2.5)), float(np.percentile(stb[:, i], 97.5))]})
    rows.sort(key=lambda r: -r["ST"])
    return {"indices": rows, "evaluations": int(n * (d + 2)), "variance": float(np.var(np.concatenate([fA, fB]), ddof=1)),
            "interaction_share": float(max(0.0, 1.0 - S1.sum()))}
