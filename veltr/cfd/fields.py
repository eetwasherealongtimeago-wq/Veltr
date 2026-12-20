"""Solver-independent flow-field container on a regular grid.

Both the LBM solver and the OpenFOAM post-processor hand their results to the
viewer as a ``FieldGrid``: normalised fields on a uniform Cartesian grid, a
solid mask, and a body-to-grid transform. Slices, streamlines, probes and
vorticity are computed here once for every solver.

Normalisation (all dimensionless):
    ux, uy, uz, speed  velocity / freestream speed
    cp                 (p - p_inf) / (0.5 rho U^2)
    cp_total           cp + speed^2 (1 = freestream total pressure, < 1 = losses)
    turbulence_intensity  sqrt(2k/3) / U
    vorticity          |curl u| * L / U
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import lbm_kernels as K


@dataclass
class FieldGrid:
    origin: np.ndarray  # grid-frame coordinate of node (0,0,0)
    dx: float
    shape: tuple
    fields: dict
    solid: np.ndarray  # bool, True inside bodies
    L: float  # reference length used for vorticity normalisation
    speed: float  # freestream speed (m/s)
    T: np.ndarray = field(default_factory=lambda: np.eye(4))  # body frame -> grid frame
    source: str = ""
    notes: list = field(default_factory=list)

    # -------------------------------------------------------- transforms
    def to_grid(self, p):
        q = np.asarray(p, float) @ self.T[:3, :3].T + self.T[:3, 3]
        return (q - self.origin) / self.dx

    def to_body(self, idx):
        p = self.origin + np.asarray(idx, float) * self.dx
        Ti = np.linalg.inv(self.T)
        return p @ Ti[:3, :3].T + Ti[:3, 3]

    def coords(self, axis: int) -> np.ndarray:
        return self.origin[axis] + np.arange(self.shape[axis]) * self.dx

    # -------------------------------------------------------- derived
    def ensure_vorticity(self):
        if "vorticity" in self.fields or "ux" not in self.fields:
            return
        ux, uy, uz = (np.nan_to_num(self.fields[k]) for k in ("ux", "uy", "uz"))
        gx, gy, gz = np.gradient(ux), np.gradient(uy), np.gradient(uz)
        w = np.sqrt((gz[1] - gy[2]) ** 2 + (gx[2] - gz[0]) ** 2 + (gy[0] - gx[1]) ** 2) * (self.L / self.dx)
        self.fields["vorticity"] = np.where(self.solid, np.nan, w).astype(np.float32)

    def sample(self, name: str, points) -> np.ndarray:
        """Trilinear probe of a field at body-frame points (NaN inside solids/outside grid)."""
        a = self.fields[name]
        g = self.to_grid(np.atleast_2d(np.asarray(points, float)))
        out = np.full(len(g), np.nan)
        i0 = np.floor(g).astype(int)
        inside = np.all((i0 >= 0) & (i0 < np.array(self.shape) - 1), axis=1)
        if not inside.any():
            return out
        i, j, k = i0[inside].T
        fx, fy, fz = (g[inside] - i0[inside]).T
        val = np.zeros(len(i))
        for di in (0, 1):
            wx = fx if di else 1 - fx
            for dj in (0, 1):
                wy = fy if dj else 1 - fy
                for dk in (0, 1):
                    wz = fz if dk else 1 - fz
                    val += wx * wy * wz * a[i + di, j + dj, k + dk]  # NaN corner (solid) -> NaN result
        out[inside] = val
        return out

    def field_range(self, name: str, robust: bool = True) -> tuple[float, float]:
        a = self.fields[name]
        v = a[np.isfinite(a)]
        if v.size == 0:
            return 0.0, 1.0
        if robust:
            return float(np.percentile(v, 0.5)), float(np.percentile(v, 99.5))
        return float(v.min()), float(v.max())

    def volume(self, name: str, max_dim: int = 128) -> dict:
        """Block-averaged copy for volume rendering / iso-surfaces (NaN = solid, ignored in averages)."""
        a = self.fields[name]
        f = max(1, int(np.ceil(max(self.shape) / max_dim)))
        n = [s // f for s in self.shape]
        b = a[:n[0] * f, :n[1] * f, :n[2] * f].reshape(n[0], f, n[1], f, n[2], f)
        with np.errstate(invalid="ignore"):
            v = np.nanmean(b, axis=(1, 3, 5)) if f > 1 else b.reshape(n)
        return {"name": name, "shape": n, "dx": self.dx * f, "origin": (self.origin + 0.5 * (f - 1) * self.dx).tolist(),
                "data": v.astype(np.float32), "T": self.T.tolist()}

    def save(self, path: str, dtype=np.float32) -> None:
        """Compressed .npz; ``dtype=np.float16`` halves the size (3 significant digits - fine for display/probes)."""
        arrays = {f"f_{k}": np.asarray(v, dtype) for k, v in self.fields.items()}
        np.savez_compressed(path, origin=np.asarray(self.origin, float), dx=self.dx, shape=np.asarray(self.shape),
                            solid=np.packbits(self.solid.ravel()), L=self.L, speed=self.speed, T=self.T,
                            source=np.array(self.source), notes=np.array("\n".join(self.notes)), **arrays)

    @classmethod
    def load(cls, path: str) -> "FieldGrid":
        d = np.load(path, allow_pickle=False)
        shape = tuple(int(v) for v in d["shape"])
        solid = np.unpackbits(d["solid"])[:int(np.prod(shape))].astype(bool).reshape(shape)
        fields = {k[2:]: d[k].astype(np.float32) for k in d.files if k.startswith("f_")}
        notes = str(d["notes"])
        return cls(origin=d["origin"], dx=float(d["dx"]), shape=shape, fields=fields, solid=solid, L=float(d["L"]),
                   speed=float(d["speed"]), T=d["T"], source=str(d["source"]), notes=notes.split("\n") if notes else [])

    def slice(self, axis: int, position: float, names=None) -> dict:
        """Planar slice normal to a grid axis at a grid-frame coordinate."""
        idx = int(np.clip(round((position - self.origin[axis]) / self.dx), 0, self.shape[axis] - 1))
        names = names or list(self.fields)
        plane = {0: "yz", 1: "xz", 2: "xy"}[axis]
        sl = {nm: np.take(self.fields[nm], idx, axis=axis).astype(np.float32) for nm in names if nm in self.fields}
        corner = self.origin.copy()
        corner[axis] = self.origin[axis] + idx * self.dx
        return {"plane": plane, "axis": axis, "index": idx, "position": float(corner[axis]),
                "origin": corner.tolist(), "dx": self.dx, "fields": sl}

    def default_slices(self, body_lo, body_hi, names=None) -> list[dict]:
        lo = self.to_grid(np.asarray(body_lo)) * self.dx + self.origin
        hi = self.to_grid(np.asarray(body_hi)) * self.dx + self.origin
        mid_y = 0.5 * (lo[1] + hi[1])
        z_low = lo[2] + 0.25 * (hi[2] - lo[2])
        wake_x = hi[0] + 0.25 * (hi[0] - lo[0])
        return [self.slice(1, mid_y, names), self.slice(2, z_low, names), self.slice(0, wake_x, names)]

    def streamlines(self, seeds_body: np.ndarray, step_cells: float = 0.5, max_points: int = 2000) -> list[dict]:
        seeds = self.to_grid(seeds_body)
        n = len(seeds)
        pts = np.zeros((n, max_points, 3))
        spd = np.zeros((n, max_points))
        ln = np.zeros(n, np.int64)
        ux, uy, uz = (np.nan_to_num(self.fields[k]).astype(np.float64) for k in ("ux", "uy", "uz"))
        K.streamlines(ux, uy, uz, self.solid, seeds.astype(np.float64), step_cells, max_points, pts, spd, ln)
        out = []
        for i in range(n):
            if ln[i] >= 3:
                out.append({"points": self.to_body(pts[i, :ln[i]]).astype(np.float32),
                            "speed": spd[i, :ln[i]].astype(np.float32)})
        return out

    def seed_rake(self, body_lo, body_hi, n_y: int = 14, n_z: int = 9, upstream: float = 0.3) -> np.ndarray:
        lo, hi = np.asarray(body_lo, float), np.asarray(body_hi, float)
        L = hi[0] - lo[0]
        x0 = lo[0] - upstream * L
        ys = np.linspace(lo[1] - 0.05 * L, hi[1] + 0.05 * L, n_y)
        zs = np.linspace(max(lo[2], 0.02) + 0.01, hi[2] + 0.05 * L, n_z)
        Y, Z = np.meshgrid(ys, zs, indexing="ij")
        return np.stack([np.full(Y.size, x0), Y.ravel(), Z.ravel()], 1)

    def summary(self) -> dict:
        return {"shape": list(self.shape), "dx": self.dx, "origin": self.origin.tolist(), "fields": sorted(self.fields),
                "source": self.source, "notes": self.notes}
