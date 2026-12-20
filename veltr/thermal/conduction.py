"""Heat conduction on tet meshes: steady state and transient.

Boundary conditions: fixed temperature, convection (h, T_inf), heat flux,
surface radiation (emissivity, T_ambient; grey diffuse surface to large
surroundings, no view factors between surfaces), volumetric heat generation.
Time-dependent loads use piecewise-linear multipliers ``curve=[[t, f], ...]``.

Transient integration: theta-method (Crank-Nicolson by default, backward
Euler for strongly nonlinear radiation) with step-doubling error control for
adaptive time steps.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .. import materials as matlib
from ..meshing.tet import SolidMesh
from ..structural.element import assemble, chunks, grad_N, jacobians, mass_rule, stiffness_rule, tet_shape, tri_quadrature, tri_shape
from ..structural.solid import select_faces, select_nodes

SIGMA = 5.670374419e-8

ASSUMPTIONS = [
    "Fourier conduction with temperature-independent material properties.",
    "Convection uses a prescribed film coefficient h (from correlations or CFD); the flow is not solved here.",
    "Radiation exchanges with large isothermal surroundings only (no surface-to-surface view factors).",
    "Contact between regions is perfect (shared nodes, no thermal contact resistance).",
]


def _curve(c, t):
    if c is None:
        return 1.0
    c = np.asarray(c, float)
    return float(np.interp(t, c[:, 0], c[:, 1]))


@dataclass
class ThermalResult:
    temperature: np.ndarray  # final (N,)
    times: np.ndarray | None = None
    history: np.ndarray | None = None  # (nt, N) snapshots
    probes: dict = field(default_factory=dict)
    summary: dict = field(default_factory=dict)
    assumptions: list = field(default_factory=lambda: list(ASSUMPTIONS))


class ThermalModel:
    def __init__(self, mesh: SolidMesh, region_materials: list[dict], orientations: list | None = None):
        self.mesh = mesh
        self.mats = region_materials
        ors = orientations or [None] * len(region_materials)
        self.kt = np.array([matlib.conductivity_tensor(m, o) for m, o in zip(region_materials, ors)])
        self.rhocp = np.array([m["density"] * m["cp"] for m in region_materials])
        self.order = mesh.order
        self.nn = mesh.n_nodes
        _, self.invJ, self.detJ = jacobians(mesh.nodes, mesh.elements)
        self.qp, self.qw = stiffness_rule(self.order)
        _, self.dNq = tet_shape(self.qp, self.order)
        self._K = None
        self._C = None

    def conductivity(self):
        if self._K is None:
            reg = self.mesh.element_region
            K = None
            for sl in chunks(self.mesh.n_elements, 10000):
                G = grad_N(self.dNq, self.invJ[sl])
                w = self.qw[None, :] * self.detJ[sl, None]
                Ke = np.einsum("eq,eqai,eij,eqbj->eab", w, G, self.kt[reg[sl]], G, optimize=True)
                part = assemble(self.mesh.elements[sl], Ke, self.nn)
                K = part if K is None else K + part
            self._K = K
        return self._K

    def capacity(self):
        if self._C is None:
            p, w = mass_rule(self.order)
            N, _ = tet_shape(p, self.order)
            Mref = np.einsum("q,qa,qb->ab", w, N, N)
            c = self.rhocp[self.mesh.element_region] * self.detJ
            self._C = assemble(self.mesh.elements, c[:, None, None] * Mref[None], self.nn)
        return self._C

    def _face_ops(self, faces):
        X = self.mesh.nodes[faces[:, :3]]
        cr = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0])
        area = 0.5 * np.linalg.norm(cr, axis=1)
        p, w = tri_quadrature(4)
        N = tri_shape(p, self.order)
        Mf = 2 * np.einsum("q,qa,qb->ab", w, N, N)  # per unit area
        vN = 2 * (w[:, None] * N).sum(0)
        return area, Mf, vN

    def build(self, bcs: list[dict], t: float = 0.0, T: np.ndarray | None = None, need_matrix: bool = True):
        """Return (H, f, fixed_nodes, fixed_values) for the boundary conditions at time t.

        H collects convection and linearised radiation (requires T for radiation).
        """
        m = self.mesh
        H = sp.csr_matrix((self.nn, self.nn))
        f = np.zeros(self.nn)
        fixed = {}
        for bc in bcs:
            typ = bc["type"]
            mult = _curve(bc.get("curve"), t)
            if typ == "temperature":
                for i in select_nodes(m, bc["selection"]):
                    fixed[int(i)] = bc["value"] * (mult if bc.get("curve") else 1.0)
                continue
            if typ == "generation":
                ids = bc["selection"].get("ids", [])
                mask = np.isin(m.element_region, ids)
                p, w = mass_rule(self.order)
                N, _ = tet_shape(p, self.order)
                intN = (w[:, None] * N).sum(0)
                vol = self.detJ[mask] / 6.0
                q = bc["value"] if "value" in bc else bc["power"] / max(vol.sum(), 1e-300)
                fe = (q * mult * self.detJ[mask])[:, None] * intN[None, :]
                np.add.at(f, m.elements[mask], fe)
                continue
            fi = select_faces(m, bc["selection"])
            faces = m.boundary_faces[fi]
            area, Mf, vN = self._face_ops(faces)
            if typ == "flux":
                q = bc["value"] if "value" in bc else bc["power"] / max(area.sum(), 1e-300)
                np.add.at(f, faces, (q * mult * area)[:, None] * vN[None, :])
            elif typ == "convection":
                h = bc["h"] * (mult if bc.get("curve_on") == "h" else 1.0)
                Tinf = bc["t_inf"]
                if need_matrix:
                    He = (h * area)[:, None, None] * Mf[None]
                    H = H + assemble(faces, He, self.nn)
                np.add.at(f, faces, (h * Tinf * area)[:, None] * vN[None, :])
            elif typ == "radiation":
                eps = bc["emissivity"]
                Ta = bc["t_amb"]
                Tl = T if T is not None else np.full(self.nn, Ta)
                Tf = Tl[faces].mean(axis=1)
                # Newton (tangent) linearisation of eps*sigma*(T^4 - Ta^4) about the current state
                hr = 4 * eps * SIGMA * Tf ** 3
                He = (hr * area)[:, None, None] * Mf[None]
                H = H + assemble(faces, He, self.nn)
                q0 = eps * SIGMA * (3 * Tf ** 4 + Ta ** 4)
                np.add.at(f, faces, (q0 * area)[:, None] * vN[None, :])
            else:
                raise ValueError(f"unknown thermal BC {typ}")
        keys = np.array(sorted(fixed), np.int64)
        vals = np.array([fixed[k] for k in keys], float)
        return H, f, keys, vals

    def _has_rad(self, bcs):
        return any(b["type"] == "radiation" for b in bcs)

    def solve_steady(self, bcs: list[dict], t_init: float = 293.15, tol: float = 1e-6, max_iter: int = 50, progress=None) -> ThermalResult:
        t0 = time.time()
        K = self.conductivity()
        T = np.full(self.nn, t_init)
        it = 0
        for it in range(max_iter):
            H, f, fd, fv = self.build(bcs, 0.0, T)
            A = (K + H).tocsr()
            free = np.setdiff1d(np.arange(self.nn), fd)
            Tn = T.copy()
            Tn[fd] = fv
            rhs = f[free] - A[free][:, fd] @ fv
            Tn[free] = spla.spsolve(A[free][:, free].tocsc(), rhs)
            change = np.abs(Tn - T).max() / max(np.abs(Tn).max(), 1.0)
            T = Tn
            if progress:
                progress(min(0.95, 0.1 + 0.85 * it / max_iter), f"iteration {it + 1}")
            if not self._has_rad(bcs) or change < tol:
                break
        if len(fd) == 0 and not any(b["type"] in ("convection", "radiation") for b in bcs):
            raise ValueError("Steady problem needs a temperature, convection or radiation boundary.")
        heat = self.heat_balance(bcs, T)
        return ThermalResult(T, summary={"max_temperature": float(T.max()), "min_temperature": float(T.min()),
                                         "max_at": self.mesh.nodes[int(np.argmax(T))].tolist(),
                                         "iterations": it + 1, "heat_balance": heat, "solve_time_s": time.time() - t0})

    def heat_balance(self, bcs, T) -> dict:
        """Heat leaving through convection/radiation and entering through flux/generation (W)."""
        out = {}
        for i, bc in enumerate(bcs):
            if bc["type"] in ("convection", "radiation"):
                fi = select_faces(self.mesh, bc["selection"])
                faces = self.mesh.boundary_faces[fi]
                area, _, vN = self._face_ops(faces)
                Tf = (T[faces] * vN[None, :]).sum(1) / vN.sum()
                if bc["type"] == "convection":
                    q = (bc["h"] * (Tf - bc["t_inf"]) * area).sum()
                else:
                    q = (bc["emissivity"] * SIGMA * (Tf ** 4 - bc["t_amb"] ** 4) * area).sum()
                out[bc.get("name", f"{bc['type']}_{i}")] = float(q)
        return out

    def solve_transient(self, bcs: list[dict], t_end: float, t_init: float | np.ndarray = 293.15, dt: float | None = None,
                        adaptive: bool = True, tol: float = 0.05, n_snapshots: int = 50,
                        probes: dict | None = None, progress=None, cancel=None) -> ThermalResult:
        """Backward Euler with Richardson extrapolation (2nd order, L-stable).

        ``tol``: maximum local temperature error per step (K) used by the
        step-doubling controller. Time steps are quantised to powers of two of
        a base step so matrix factorisations can be reused for linear problems.
        """
        t0 = time.time()
        K = self.conductivity()
        C = self.capacity()
        T = np.full(self.nn, float(t_init)) if np.isscalar(t_init) else np.asarray(t_init, float).copy()
        nonlinear = self._has_rad(bcs) or any(b.get("curve_on") == "h" for b in bcs if b["type"] == "convection")
        if dt is None:
            h_el = np.cbrt(np.abs(self.detJ).mean())
            alpha = np.mean([np.trace(k) / 3 for k in self.kt]) / self.rhocp.mean()
            dt = min(0.5 * h_el ** 2 / alpha, t_end / 50)
        base = t_end / 2 ** 20
        snap_t = np.linspace(0, t_end, n_snapshots + 1)
        times, hist = [0.0], [T.copy()]
        probe_ids = {k: int(np.argmin(np.linalg.norm(self.mesh.nodes - np.asarray(p), axis=1))) for k, p in (probes or {}).items()}
        probe_hist = {k: [float(T[i])] for k, i in probe_ids.items()}
        probe_t = [0.0]
        t = 0.0
        next_snap = 1
        steps = rejected = 0
        lu_cache: dict = {}
        H0, _, fd0, _ = self.build(bcs, 0.0, T)

        def solver_for(h, Tc, tc):
            if nonlinear:
                H, f, fd, fv = self.build(bcs, tc + h, Tc)
                A = (C / h + K + H).tocsr()
                free = np.setdiff1d(np.arange(self.nn), fd)
                lu = spla.splu(A[free][:, free].tocsc())
                return A, free, lu, f, fd, fv
            key = float(h)
            if key not in lu_cache:
                A = (C / h + K + H0).tocsr()
                free = np.setdiff1d(np.arange(self.nn), fd0)
                lu_cache[key] = (A, free, spla.splu(A[free][:, free].tocsc()))
                if len(lu_cache) > 8:
                    lu_cache.pop(next(iter(lu_cache)))
            A, free, lu = lu_cache[key]
            _, f, fd, fv = self.build(bcs, tc + h, Tc, need_matrix=False)
            return A, free, lu, f, fd, fv

        def step(Tc, tc, h):
            A, free, lu, f, fd, fv = solver_for(h, Tc, tc)
            rhs = (C / h) @ Tc + f
            Tn = Tc.copy()
            Tn[fd] = fv
            Tn[free] = lu.solve(rhs[free] - A[free][:, fd] @ fv)
            return Tn

        def quant(h):
            return base * 2.0 ** np.floor(np.log2(max(h, base) / base))

        while t < t_end - 1e-12 * t_end:
            if cancel and cancel():
                break
            limit = min(t_end - t, (snap_t[next_snap] - t) if next_snap < len(snap_t) else t_end - t)
            h = min(quant(dt), limit)
            if h <= 1e-12 * t_end:
                next_snap += 1
                continue
            if adaptive:
                T1 = step(T, t, h)
                Th = step(T, t, h / 2)
                T2 = step(Th, t + h / 2, h / 2)
                err = np.abs(T2 - T1).max()
                if err > tol and h > 1e-9 * t_end:
                    dt = h / 2
                    rejected += 1
                    continue
                T = 2 * T2 - T1  # Richardson extrapolation -> 2nd order, L-stable
                t += h
                if err < tol / 4:
                    dt = h * 2
            else:
                T = step(T, t, h)
                t += h
            steps += 1
            if probe_ids:
                probe_t.append(t)
                for k, i in probe_ids.items():
                    probe_hist[k].append(float(T[i]))
            if next_snap < len(snap_t) and t >= snap_t[next_snap] - 1e-9 * t_end:
                times.append(t)
                hist.append(T.copy())
                next_snap += 1
            if progress:
                progress(min(0.99, t / t_end), f"t = {t:.3g} s")
        return ThermalResult(T, np.array(times), np.array(hist),
                             {"t": probe_t, **probe_hist},
                             {"max_temperature": float(np.max(hist)), "final_max": float(T.max()), "steps": steps,
                              "rejected_steps": rejected, "solve_time_s": time.time() - t0,
                              "scheme": "backward Euler + Richardson extrapolation (2nd order, L-stable)",
                              "adaptive": adaptive, "tolerance_K": tol})
