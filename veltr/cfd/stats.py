"""Statistics for force histories (shared by the LBM and OpenFOAM paths)."""
from __future__ import annotations

import numpy as np


def window_stats(v, n_batches: int = 10) -> dict:
    """Mean, spread and batch-means standard error of a correlated series."""
    v = np.asarray(v, float)
    if len(v) < 4:
        return {"mean": float(v.mean()) if len(v) else float("nan"), "std": 0.0, "sem": float("nan"), "n": int(len(v))}
    bs = len(v) // n_batches
    bm = np.array([v[i * bs:(i + 1) * bs].mean() for i in range(n_batches)]) if bs > 0 else v
    return {"mean": float(v.mean()), "std": float(v.std()), "sem": float(bm.std(ddof=1) / np.sqrt(len(bm))),
            "min": float(v.min()), "max": float(v.max()), "n": int(len(v))}


def history_convergence(x, v, average_fraction: float = 0.3, drift_tol: float = 0.02, osc_tol: float = 0.02) -> dict:
    """Classify a (pseudo-)time history: converged, oscillating (unsteady physics) or still drifting.

    The averaging window is the last ``average_fraction`` of the history.
    Drift compares the means of the window's two halves; oscillation is the
    window's standard deviation relative to its mean.
    """
    x, v = np.asarray(x, float), np.asarray(v, float)
    if len(v) < 6:
        return {"state": "insufficient", "samples": int(len(v)), "window_start": None, **window_stats(v)}
    x0 = x[-1] - average_fraction * (x[-1] - x[0])
    w = v[x >= x0]
    if len(w) < 4:
        w = v[-4:]
    h = len(w) // 2
    scale = max(abs(w.mean()), 1e-9)
    diff = abs(w[h:].mean() - w[:h].mean())
    drift = diff / scale
    st = window_stats(w, n_batches=min(10, max(2, len(w) // 2)))
    osc = st["std"] / scale
    # a half-to-half change only counts as drift if it stands out from the oscillation noise
    noise = 2.0 * np.sqrt(2.0) * (st["sem"] if np.isfinite(st["sem"]) else 0.0)
    drifting = drift > drift_tol and diff > noise
    state = "drifting" if drifting else ("oscillating" if osc > osc_tol else "converged")
    return {"state": state, "drift": float(drift), "oscillation": float(osc), "window_start": float(x0),
            "samples": int(len(w)), **st}


STATE_TEXT = {
    "converged": "Settled: the averaging window shows no significant drift or oscillation.",
    "oscillating": ("The solution keeps oscillating (unsteady flow features such as separation). The value shown is "
                    "the window average with its spread; a transient run resolves this flow properly."),
    "drifting": "Still changing: run more iterations before relying on this value.",
    "insufficient": "Too few samples to judge convergence.",
}
