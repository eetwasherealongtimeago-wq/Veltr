"""Design variables, design spaces and design-of-experiments sampling."""
from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass, field

import numpy as np


@dataclass
class Parameter:
    name: str
    low: float = 0.0
    high: float = 1.0
    kind: str = "continuous"  # continuous | integer | choice
    choices: list = field(default_factory=list)
    log: bool = False
    unit: str = ""
    baseline: float | None = None
    target: str = ""  # dotted path into the model/simulation config that this parameter sets

    def from_unit(self, u):
        """Map u in [0, 1] to a parameter value."""
        u = np.clip(np.asarray(u, float), 0.0, 1.0)
        if self.kind == "choice":
            idx = np.minimum((u * len(self.choices)).astype(int), len(self.choices) - 1)
            return idx  # index into choices
        if self.log:
            v = np.exp(np.log(self.low) + u * (np.log(self.high) - np.log(self.low)))
        else:
            v = self.low + u * (self.high - self.low)
        if self.kind == "integer":
            v = np.round(v)
        return v

    def to_unit(self, v):
        v = np.asarray(v, float)
        if self.kind == "choice":
            return (v + 0.5) / len(self.choices)
        if self.log:
            return (np.log(v) - np.log(self.low)) / (np.log(self.high) - np.log(self.low))
        return (v - self.low) / (self.high - self.low)

    def value(self, raw):
        return self.choices[int(raw)] if self.kind == "choice" else (int(raw) if self.kind == "integer" else float(raw))


@dataclass
class DesignSpace:
    parameters: list

    @property
    def dim(self) -> int:
        return len(self.parameters)

    @property
    def names(self) -> list:
        return [p.name for p in self.parameters]

    def from_unit(self, U) -> np.ndarray:
        U = np.atleast_2d(U)
        return np.stack([p.from_unit(U[:, i]) for i, p in enumerate(self.parameters)], 1)

    def to_unit(self, X) -> np.ndarray:
        X = np.atleast_2d(X)
        return np.stack([p.to_unit(X[:, i]) for i, p in enumerate(self.parameters)], 1)

    def as_dicts(self, X) -> list[dict]:
        return [{p.name: p.value(x[i]) for i, p in enumerate(self.parameters)} for x in np.atleast_2d(X)]

    def baseline(self) -> np.ndarray:
        return np.array([p.baseline if p.baseline is not None else 0.5 * (p.low + p.high) for p in self.parameters], float)

    def to_dict(self) -> dict:
        return {"parameters": [asdict(p) for p in self.parameters]}

    @classmethod
    def from_dict(cls, d: dict) -> "DesignSpace":
        return cls([Parameter(**p) for p in d["parameters"]])


# ---------------------------------------------------------------------- sampling
def full_factorial(space: DesignSpace, levels: int | list = 3) -> np.ndarray:
    lv = [levels] * space.dim if isinstance(levels, int) else list(levels)
    axes = []
    for p, n in zip(space.parameters, lv):
        if p.kind == "choice":
            axes.append(np.arange(len(p.choices), dtype=float))
        else:
            axes.append(np.unique(p.from_unit(np.linspace(0, 1, n))))
    return np.array(list(itertools.product(*axes)), float)


def latin_hypercube(space: DesignSpace, n: int, seed: int | None = 0, optimize: bool = True) -> np.ndarray:
    from scipy.stats import qmc
    s = qmc.LatinHypercube(d=space.dim, seed=seed, optimization="random-cd" if optimize and space.dim > 1 else None)
    return space.from_unit(s.random(n))


def sobol_sequence(space: DesignSpace, n: int, seed: int | None = 0) -> np.ndarray:
    from scipy.stats import qmc
    m = int(np.ceil(np.log2(max(n, 2))))
    s = qmc.Sobol(d=space.dim, scramble=True, seed=seed)
    return space.from_unit(s.random_base2(m)[:n])


def one_at_a_time(space: DesignSpace, levels: int = 5) -> np.ndarray:
    """Vary each parameter alone around the baseline (classic parameter sweep)."""
    base = space.baseline()
    rows = [base.copy()]
    for i, p in enumerate(space.parameters):
        for u in np.linspace(0, 1, levels):
            x = base.copy()
            x[i] = p.from_unit(u)
            if not np.allclose(x, base):
                rows.append(x)
    return np.array(rows)


def sweep(space: DesignSpace, name: str, values) -> np.ndarray:
    base = space.baseline()
    i = space.names.index(name)
    out = np.repeat(base[None, :], len(values), 0)
    out[:, i] = values
    return out


SAMPLERS = {"factorial": full_factorial, "lhs": latin_hypercube, "sobol": sobol_sequence, "oat": one_at_a_time}
