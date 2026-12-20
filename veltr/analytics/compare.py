"""Revision and design comparison with uncertainty-aware verdicts.

A difference counts as an improvement or regression only when it exceeds the
comparison threshold: k times the combined 1-sigma uncertainty of the two
results, or a relative floor when no uncertainty is known. Otherwise the
verdict is 'within uncertainty'. A comparison where either side is an
estimate (surrogate/ROM) is marked unverified.
"""
from __future__ import annotations

import numpy as np

from .metrics import Metric


def _get(m):
    if isinstance(m, Metric):
        return m.to_dict()
    return m


def compare_metrics(base: dict, new: dict, k_sigma: float = 2.0, rel_floor: float = 0.005) -> list[dict]:
    rows = []
    for name in sorted(set(base) & set(new)):
        a, b = _get(base[name]), _get(new[name])
        va, vb = a["value"], b["value"]
        delta = vb - va
        rel = delta / abs(va) if abs(va) > 1e-12 else None
        ua, ub = a.get("uncertainty"), b.get("uncertainty")
        if ua is not None and ub is not None:
            sigma = float(np.hypot(ua, ub))
            threshold = k_sigma * sigma
            basis = f"{k_sigma:g} x combined uncertainty"
        else:
            sigma = None
            threshold = rel_floor * max(abs(va), abs(vb), 1e-12)
            basis = f"{rel_floor * 100:g}% relative floor (uncertainty not quantified)"
        direction = a.get("direction") or b.get("direction")
        significant = abs(delta) > threshold
        if not significant:
            verdict = "within uncertainty"
        elif direction is None:
            verdict = "changed"
        else:
            better = delta < 0 if direction == "min" else delta > 0
            verdict = "improved" if better else "regressed"
        verified = bool(a.get("verified", True) and b.get("verified", True))
        rows.append({"metric": name, "label": a.get("label") or name, "unit": a.get("unit", ""), "base": va, "new": vb,
                     "delta": delta, "relative": rel, "sigma": sigma, "threshold": threshold, "threshold_basis": basis,
                     "direction": direction, "verdict": verdict, "verified": verified,
                     "z": (abs(delta) / sigma) if sigma else None})
    order = {"regressed": 0, "improved": 1, "changed": 2, "within uncertainty": 3}
    rows.sort(key=lambda r: (order[r["verdict"]], -abs(r["relative"] or 0)))
    return rows


def headline(rows: list[dict]) -> dict:
    imp = [r for r in rows if r["verdict"] == "improved"]
    reg = [r for r in rows if r["verdict"] == "regressed"]
    unver = [r for r in rows if not r["verified"] and r["verdict"] != "within uncertainty"]
    return {"improved": [r["metric"] for r in imp], "regressed": [r["metric"] for r in reg],
            "unverified_changes": [r["metric"] for r in unver], "unchanged": sum(r["verdict"] == "within uncertainty" for r in rows)}


def compare_fields(a: np.ndarray, b: np.ndarray) -> dict:
    """Pointwise difference of two fields on the same grid/mesh (NaN-aware)."""
    d = np.asarray(b, float) - np.asarray(a, float)
    m = np.isfinite(d)
    if not m.any():
        return {"delta": d, "max_increase": None, "max_decrease": None, "rms": None}
    return {"delta": d, "max_increase": float(np.nanmax(d)), "max_decrease": float(np.nanmin(d)), "rms": float(np.sqrt(np.nanmean(d[m] ** 2)))}
