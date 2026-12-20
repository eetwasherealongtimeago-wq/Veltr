"""High-cycle fatigue: rainflow counting, S-N curves, mean-stress correction,
Palmgren-Miner damage, and nodal life maps for proportional loading.

Stress-life (S-N) approach. Valid for high-cycle fatigue (>~1e4 cycles) where
stresses are mostly elastic. Estimated S-N curves (from UTS with Marin
factors) carry large scatter (+/- a factor of 3 or more on life) and are
flagged as estimates.
"""
from __future__ import annotations

import numpy as np


# ------------------------------------------------------------------ rainflow
def reversals(series) -> np.ndarray:
    """Turning points of a load history (plateaus collapsed)."""
    x = np.asarray(series, float)
    if len(x) < 3:
        return x
    x = x[np.r_[True, np.diff(x) != 0]]
    if len(x) < 3:
        return x
    d = np.diff(x)
    keep = np.r_[True, d[1:] * d[:-1] < 0, True]
    return x[keep]


def rainflow(series) -> list[tuple[float, float, float]]:
    """ASTM E1049-85 rainflow counting. Returns (range, mean, count) with count 0.5 or 1."""
    pts = list(reversals(series))
    stack: list[float] = []
    out = []
    for p in pts:
        stack.append(p)
        while len(stack) >= 3:
            X = abs(stack[-1] - stack[-2])
            Y = abs(stack[-2] - stack[-3])
            if X < Y:
                break
            if len(stack) == 3:
                out.append((Y, 0.5 * (stack[0] + stack[1]), 0.5))
                stack.pop(0)
            else:
                out.append((Y, 0.5 * (stack[-2] + stack[-3]), 1.0))
                last = stack.pop()
                stack.pop()
                stack.pop()
                stack.append(last)
    for a, b in zip(stack[:-1], stack[1:]):
        out.append((abs(b - a), 0.5 * (a + b), 0.5))
    return out


def histogram(cycles, bins: int = 32):
    if not cycles:
        return {"ranges": [], "counts": []}
    r = np.array([c[0] for c in cycles])
    n = np.array([c[2] for c in cycles])
    h, e = np.histogram(r, bins=bins, weights=n)
    return {"ranges": (0.5 * (e[1:] + e[:-1])).tolist(), "counts": h.tolist()}


# ------------------------------------------------------------------- S-N
def marin_factors(su: float, surface: str = "machined", diameter_m: float = 0.01, load: str = "bending",
                  temperature_c: float = 20.0, reliability: float = 0.5) -> dict:
    """Marin modifying factors (Shigley's Mechanical Engineering Design, SI form)."""
    su_mpa = su / 1e6
    ab = {"ground": (1.58, -0.085), "machined": (4.51, -0.265), "cold_drawn": (4.51, -0.265),
          "hot_rolled": (57.7, -0.718), "as_forged": (272.0, -0.995), "as_cast": (272.0, -0.995)}
    a, b = ab.get(surface, ab["machined"])
    ka = min(1.0, a * su_mpa ** b)
    d = diameter_m * 1e3
    kb = 1.0 if load == "axial" else (1.24 * d ** -0.107 if d <= 51 else 1.51 * d ** -0.157) if d > 2.79 else 1.0
    kc = {"bending": 1.0, "axial": 0.85, "torsion": 0.59}.get(load, 1.0)
    T = temperature_c
    kd = 0.975 + 0.432e-3 * T - 0.115e-5 * T ** 2 + 0.104e-8 * T ** 3 - 0.595e-12 * T ** 4 if T > 20 else 1.0
    za = {0.5: 0.0, 0.9: 1.288, 0.95: 1.645, 0.99: 2.326, 0.999: 3.091}.get(reliability, 0.0)
    ke = 1 - 0.08 * za
    return {"ka": ka, "kb": kb, "kc": kc, "kd": kd, "ke": ke, "total": ka * kb * kc * kd * ke}


class SNCurve:
    """Two-segment log-log S-N curve: 0.9*Su at 1e3 cycles to Se at N_knee, then flat (ferrous) or sloped."""

    def __init__(self, su: float, se: float, n_knee: float = 1e6, endurance_limit: bool = True,
                 slope_after: float | None = None, estimated: bool = True, source: str = ""):
        self.su, self.se, self.n_knee = su, se, n_knee
        self.endurance = endurance_limit
        self.estimated = estimated
        self.source = source
        f = 0.9 * su
        self.b = np.log10(f / se) / (3 - np.log10(n_knee))  # negative slope
        self.a = f / (1e3 ** self.b)
        self.slope_after = slope_after

    def cycles(self, sa: np.ndarray) -> np.ndarray:
        sa = np.asarray(sa, float)
        N = np.where(sa > 0, (sa / self.a) ** (1 / self.b), np.inf)
        if self.endurance:
            N = np.where(sa <= self.se, np.inf, N)
        elif self.slope_after:
            b2 = self.slope_after
            beyond = sa < self.se
            N = np.where(beyond, self.n_knee * (sa / self.se) ** (1 / b2), N)
        N = np.where(sa >= self.su, 1.0, np.maximum(N, 1.0))
        return N

    def to_dict(self):
        n = np.logspace(3, 9, 40)
        s = np.array([self.stress_at(x) for x in n])
        return {"N": n.tolist(), "S": s.tolist(), "su": self.su, "se": self.se, "n_knee": self.n_knee,
                "estimated": self.estimated, "endurance_limit": self.endurance, "source": self.source}

    def stress_at(self, N: float) -> float:
        if self.endurance and N >= self.n_knee:
            return self.se
        if N >= self.n_knee and self.slope_after:
            return self.se * (N / self.n_knee) ** self.slope_after
        return float(self.a * N ** self.b)


def sn_curve_for(material: dict, marin: dict | None = None) -> SNCurve:
    su = material["uts"]
    cat = material.get("category", "")
    k = (marin or {}).get("total", 1.0)
    fat = material.get("fatigue")
    ferrous = cat in ("Steel", "Stainless steel", "Cast iron") or cat.startswith("Titanium")
    if fat and "Sf" in fat:
        return SNCurve(su, fat["Sf"] * k, fat["N"], endurance_limit=ferrous, slope_after=None if ferrous else -0.05,
                       estimated=False, source="material fatigue strength (typical), Marin-modified")
    if ferrous:
        se = (0.5 * su if su <= 1400e6 else 700e6) * k
        return SNCurve(su, se, 1e6, True, estimated=True, source="estimated: Se' = 0.5 Su (Shigley), Marin-modified")
    se = 0.35 * su * k  # non-ferrous at 5e8, conservative estimate
    return SNCurve(su, se, 5e8, False, slope_after=-0.05, estimated=True,
                   source="estimated: 0.35 Su at 5e8 cycles (non-ferrous, no endurance limit)")


def equivalent_amplitude(sa, sm, su, method: str = "goodman", sy: float | None = None):
    sa = np.asarray(sa, float)
    sm = np.asarray(sm, float)
    if method == "none":
        return sa
    if method == "goodman":
        r = np.where(sm > 0, sa / np.maximum(1 - sm / su, 1e-6), sa)
    elif method == "gerber":
        r = np.where(sm > 0, sa / np.maximum(1 - (sm / su) ** 2, 1e-6), sa)
    elif method == "swt":
        smax = sa + sm
        r = np.sqrt(np.maximum(smax, 0) * sa)
    else:
        raise ValueError(method)
    return np.where(sm + sa >= su, np.inf, r)


# ----------------------------------------------------------- life maps
def miner_life(cycles, sn: SNCurve, stress_scale, su: float, method: str = "goodman") -> dict:
    """Damage per history repeat at points whose stress = cycle_value * stress_scale.

    cycles: rainflow output on the load-factor history.
    stress_scale: (N,) signed equivalent stress at unit load factor.
    """
    s = np.atleast_1d(np.asarray(stress_scale, float))
    D = np.zeros_like(s)
    for rng, mean, cnt in cycles:
        sa = 0.5 * rng * np.abs(s)
        sm = mean * s
        seq = equivalent_amplitude(sa, sm, su, method)
        N = sn.cycles(seq)
        D += cnt / N
    life = np.where(D > 0, 1.0 / D, np.inf)
    return {"damage_per_repeat": D, "repeats_to_failure": life}


def signed_von_mises(stress: np.ndarray) -> np.ndarray:
    """von Mises with the sign of the hydrostatic stress (common for proportional loading)."""
    from .solid import von_mises

    vm = von_mises(stress)
    hyd = stress[:, :3].sum(1)
    return np.where(hyd >= 0, vm, -vm)
