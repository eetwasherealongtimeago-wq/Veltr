"""Heat conduction on tet meshes: steady state and transient.

Boundary conditions: fixed temperature, convection (h, T_inf), heat flux,
surface radiation (emissivity, T_ambient; grey diffuse surface to large
surroundings, no view factors between surfaces), volumetric heat generation.
Time-dependent loads use piecewise-linear multipliers ``curve=[[t, f], ...]``.

Transient integration: backward Euler with Richardson extrapolation (second
order, L-stable) and step-doubling error control for adaptive time steps.
Linear systems: sparse direct factorisation below 20k unknowns (8k in a transient,
which factorises again for each new time-step size), conjugate gradients with
smoothed-aggregation AMG above (pyamg; Jacobi if missing).
Radiation is linearised about the current state each step and applied
matrix-free on the radiating faces, so the system matrix (and its
preconditioner) is reused across steps.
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
# Free unknowns below which a sparse direct factorisation is used: a steady solve factorises once (35k nodes: 3.8 s
# and 0.2 GB). A transient factorises again for each new time-step size (about 20 times) and solves some 400 times, so
# there multigrid wins from about 10k nodes. Measured, a 120 s brake-disc transient, 110 steps, 4 cores, direct
# against multigrid (convection only / with radiation): first-order 5.6k nodes 3.1-5.0 s / 4.0-4.7 s, 12k 13-17 s /
# 7.5-8.0 s, 26k 38-54 s / 12-16 s; second-order 12k 7-12 s / 12 s, 29k 47-63 s / 25-26 s, 55k 207-230 s / 44 s;
# the same temperatures to 1e-7 K (tests/test_thermal.py checks both).
DIRECT_MAX = 20_000
TRANSIENT_DIRECT_MAX = 8_000
DAMPED_STEPS = 4  # plain backward-Euler steps after t=0 and each load-curve breakpoint (Rannacher-type damping)


def solve_cost(n: int, transient: bool, order: int = 1) -> tuple[float, float, str]:
    """(seconds, bytes, solver) of a heat-transfer solve of n nodes on 4 cores, radiating. A transient's time is for
    about 110 steps (a 120 s brake-disc stop at the default step tolerance) and scales with the steps it takes.
    Measured: transients as at DIRECT_MAX (0.6-0.8 ms per node first-order, 0.8-0.9 ms second-order); steady, 12k
    nodes direct 0.6 s, 26k-79k multigrid 1.2-4.5 s; a factorisation of 12k / 35k / 79k nodes 0.3 / 3.8 / 32 s with
    0.04 / 0.22 / 0.81 GB of fill and solves in 6 / 43 / 150 ms."""
    r = n / 12_000
    direct = n <= (TRANSIENT_DIRECT_MAX if transient else DIRECT_MAX)
    factor, per_solve, fill = 0.3 * r ** 2.45, 6e-3 * r ** 1.75, 0.04e9 * r ** 1.6
    if transient:
        steps = (0.9e-3 if order == 2 else 0.7e-3) * n
        sec = max(steps, 20 * factor + 750 * per_solve) if direct else steps
    else:
        sec = factor + 15 * per_solve + 1e-5 * n if direct else 5.5e-5 * n
    if direct:
        return sec, 2e3 * n + fill, "direct (SuperLU)"
    try:
        import pyamg  # noqa: F401
    except ImportError:
        return 4 * sec, 2e3 * n, "Jacobi-CG (pyamg is not installed)"
    return sec, 3e3 * n, "multigrid (pyamg)"


class SPDSolver:
    """Solver for a fixed SPD matrix A (free-free block), reusable as a preconditioner for A + low-rank changes."""

    def __init__(self, A, direct_max: int | None = None):
        self.A = A.tocsr()
        n = A.shape[0]
        self.kind = "direct"
        if n <= (DIRECT_MAX if direct_max is None else direct_max):
            from ..structural.solid import factorize_spd
            self.apply = factorize_spd(A).solve
            return
        try:
            import pyamg
            ml = pyamg.smoothed_aggregation_solver(self.A, max_coarse=500)
            M = ml.aspreconditioner(cycle="V")
            self.apply = lambda b: M @ b
            self.kind = "amg-cg"
        except ImportError:
            d = 1.0 / self.A.diagonal()
            self.apply = lambda b: d * b
            self.kind = "jacobi-cg"

    def solve(self, b, x0=None, extra=None, rtol: float = 1e-10) -> tuple[np.ndarray, int]:
        """Solve (A + extra) x = b; extra is an optional matrix-free addition x -> dA @ x."""
        if self.kind == "direct" and extra is None:
            return self.apply(b), 0
        n = self.A.shape[0]
        op = self.A if extra is None else spla.LinearOperator((n, n), matvec=lambda x: self.A @ x + extra(x), dtype=float)
        it = [0]

        def cb(_):
            it[0] += 1
        x, info = spla.cg(op, b, x0=x0, rtol=rtol, atol=0.0, maxiter=1000,
                          M=spla.LinearOperator((n, n), matvec=self.apply, dtype=float), callback=cb)
        if info != 0:
            if extra is not None:
                raise RuntimeError(f"thermal solver did not converge (CG info {info})")
            from ..structural.solid import factorize_spd
            x = factorize_spd(self.A).solve(np.asarray(b, float))
        return x, it[0]

ASSUMPTIONS = [
    "Fourier conduction with temperature-independent material properties.",
    "Convection uses a prescribed film coefficient h (from correlations or CFD); the flow is not solved here.",
    "Radiation exchanges with large isothermal surroundings only (no surface-to-surface view factors).",
    "Contact between regions is perfect (shared nodes, no thermal contact resistance).",
    "Transient: lumped heat capacity (keeps temperatures within physical bounds after sudden loads).",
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
    peak: np.ndarray | None = None  # transient: nodal maximum over time


class ThermalModel:
    def __init__(self, mesh: SolidMesh, region_materials: list[dict], orientations: list | None = None, lumped: bool = True):
        self.mesh = mesh
        self.lumped = lumped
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
        self._sel_cache: dict = {}
        self._face_basis = None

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
        """Heat-capacity matrix. Lumped (diagonal) by default: the consistent matrix violates the discrete maximum
        principle for small steps after sudden loads (spurious undershoot ahead of a heating front). Linear tets use
        row-sum lumping, quadratic tets HRZ diagonal scaling (row sums would give non-positive vertex masses);
        both conserve the total heat capacity exactly."""
        if self._C is None:
            p, w = mass_rule(self.order)
            N, _ = tet_shape(p, self.order)
            Mref = np.einsum("q,qa,qb->ab", w, N, N)
            c = self.rhocp[self.mesh.element_region] * self.detJ
            if self.lumped:
                d = Mref.sum(1) if self.order == 1 else np.diag(Mref) * Mref.sum() / np.trace(Mref)
                diag = np.bincount(self.mesh.elements.ravel(), (c[:, None] * d[None, :]).ravel(), minlength=self.nn)
                self._C = sp.diags(diag).tocsr()
            else:
                self._C = assemble(self.mesh.elements, c[:, None, None] * Mref[None], self.nn)
        return self._C

    def _face_ops(self, faces):
        X = self.mesh.nodes[faces[:, :3]]
        cr = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0])
        area = 0.5 * np.linalg.norm(cr, axis=1)
        if self._face_basis is None:
            p, w = tri_quadrature(4)
            N = tri_shape(p, self.order)
            self._face_basis = (2 * np.einsum("q,qa,qb->ab", w, N, N), 2 * (w[:, None] * N).sum(0))  # per unit area
        Mf, vN = self._face_basis
        return area, Mf, vN

    def _faces(self, sel: dict):
        """(boundary faces, areas) of a selection, cached (selections are re-evaluated every time step otherwise)."""
        import json
        key = json.dumps(sel, sort_keys=True, default=str)
        if key not in self._sel_cache:
            faces = self.mesh.boundary_faces[select_faces(self.mesh, sel)]
            self._sel_cache[key] = (faces, self._face_ops(faces)[0])
        return self._sel_cache[key]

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
            faces, area = self._faces(bc["selection"])
            _, Mf, vN = self._face_ops(faces[:0])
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

    # ---------------------------------------------------------------- surface terms (convection, radiation)
    def _surface_terms(self, bcs):
        return [(bc, *self._faces(bc["selection"])) for bc in bcs if bc["type"] in ("convection", "radiation")]

    def _coefs(self, terms, t, T):
        """Per-face conductance (W/K): h*A for convection, linearised 4*eps*sigma*T^3*A for radiation."""
        out = []
        for bc, faces, area in terms:
            if bc["type"] == "convection":
                out.append(bc["h"] * (_curve(bc.get("curve"), t) if bc.get("curve_on") == "h" else 1.0) * area)
            else:
                Tf = T[faces].mean(axis=1)
                out.append(4 * bc["emissivity"] * SIGMA * Tf ** 3 * area)
        return out

    def _rad_rhs(self, terms, T):
        """Load vector of the Newton-linearised radiation about T."""
        _, _, vN = self._face_ops(np.zeros((0, 3), np.int64))
        f = np.zeros(self.nn)
        for bc, faces, area in terms:
            if bc["type"] == "radiation":
                Tf = T[faces].mean(axis=1)
                q0 = bc["emissivity"] * SIGMA * (3 * Tf ** 4 + bc["t_amb"] ** 4) * area
                f += np.bincount(faces.ravel(), (q0[:, None] * vN[None, :]).ravel(), minlength=self.nn)
        return f

    def _apply_terms(self, terms, dcoefs, x):
        """Matrix-free product of the change in surface conductance with x."""
        _, Mf, _ = self._face_ops(np.zeros((0, 3), np.int64))
        y = np.zeros(self.nn)
        for (bc, faces, area), dc in zip(terms, dcoefs):
            if dc is None or not np.any(dc):
                continue
            X = x[faces] @ Mf
            y += np.bincount(faces.ravel(), (dc[:, None] * X).ravel(), minlength=self.nn)
        return y

    def _linear_bcs(self, bcs):
        return [b for b in bcs if b["type"] != "radiation"]

    def solve_steady(self, bcs: list[dict], t_init: float = 293.15, tol: float = 1e-6, max_iter: int = 50, progress=None) -> ThermalResult:
        t0 = time.time()
        if not any(b["type"] in ("temperature", "convection", "radiation") for b in bcs):
            raise ValueError("Steady problem needs a temperature, convection or radiation boundary.")
        K = self.conductivity()
        T = np.full(self.nn, float(t_init))
        terms = self._surface_terms(bcs)
        H0, _, fd, fv = self.build(bcs, 0.0, T)
        coef0 = self._coefs(terms, 0.0, T)
        A0 = (K + H0).tocsr()
        free = np.setdiff1d(np.arange(self.nn), fd)
        solver = SPDSolver(A0[free][:, free])
        Afd = A0[free][:, fd]
        lin = self._linear_bcs(bcs)
        radiating = self._has_rad(bcs)
        it, cg_its = 0, 0
        for it in range(max_iter):
            _, f, _, fv = self.build(lin, 0.0, None, need_matrix=False)
            f = f + self._rad_rhs(terms, T)
            dco = [c - c0 for c, c0 in zip(self._coefs(terms, 0.0, T), coef0)]
            xf = np.zeros(self.nn)
            xf[fd] = fv
            rhs = f[free] - Afd @ fv - self._apply_terms(terms, dco, xf)[free]

            def extra(x, dco=dco):
                full = np.zeros(self.nn)
                full[free] = x
                return self._apply_terms(terms, dco, full)[free]
            x, n_it = solver.solve(rhs, x0=T[free], extra=extra if any(np.any(d) for d in dco) else None)
            cg_its += n_it
            Tn = T.copy()
            Tn[fd] = fv
            Tn[free] = x
            change = np.abs(Tn - T).max() / max(np.abs(Tn).max(), 1.0)
            T = Tn
            if progress:
                progress(min(0.95, 0.1 + 0.85 * it / max_iter), f"iteration {it + 1}")
            if not radiating or change < tol:
                break
        heat = self.heat_balance(bcs, T)
        return ThermalResult(T, summary={"max_temperature": float(T.max()), "min_temperature": float(T.min()),
                                         "max_at": self.mesh.nodes[int(np.argmax(T))].tolist(),
                                         "iterations": it + 1, "heat_balance": heat, "solve_time_s": time.time() - t0,
                                         "linear_solver": solver.kind, "cg_iterations": cg_its})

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
                        probes: dict | None = None, progress=None, cancel=None, rel_tol: float = 0.0) -> ThermalResult:
        """Backward Euler with Richardson extrapolation (2nd order, L-stable), damped start after load jumps.

        ``tol``: maximum local temperature error per step (K) used by the
        step-doubling controller; ``rel_tol`` relaxes it to a fraction of the
        temperature range reached so far (whichever is larger). Time steps are quantised to powers of two of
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
        terms = self._surface_terms(bcs)
        lin = self._linear_bcs(bcs)
        H0, _, fd, _ = self.build(bcs, 0.0, T)
        coef0 = self._coefs(terms, 0.0, T)
        free = np.setdiff1d(np.arange(self.nn), fd)
        base_KH = (K + H0).tocsr()
        cache: dict = {}
        stats = {"cg_iterations": 0, "factorisations": 0}

        def linear(h):
            key = float(h)
            if key not in cache:
                A0 = (C / h + base_KH).tocsr()
                cache[key] = (SPDSolver(A0[free][:, free], min(DIRECT_MAX, TRANSIENT_DIRECT_MAX)), A0[free][:, fd])
                stats["factorisations"] += 1
                stats["linear_solver"] = cache[key][0].kind
                if len(cache) > 6:
                    cache.pop(next(iter(cache)))
            return cache[key]

        def step(Tc, tc, h):
            solver, Afd = linear(h)
            _, f, _, fv = self.build(lin, tc + h, None, need_matrix=False)
            rhs_full = (C / h) @ Tc + f + (self._rad_rhs(terms, Tc) if nonlinear else 0.0)
            dco = [c - c0 for c, c0 in zip(self._coefs(terms, tc + h, Tc), coef0)] if nonlinear else []
            active = any(np.any(d) for d in dco)
            xf = np.zeros(self.nn)
            xf[fd] = fv
            rhs = rhs_full[free] - Afd @ fv - (self._apply_terms(terms, dco, xf)[free] if active else 0.0)

            def extra(x):
                full = np.zeros(self.nn)
                full[free] = x
                return self._apply_terms(terms, dco, full)[free]
            x, n_it = solver.solve(rhs, x0=Tc[free], extra=extra if active else None, rtol=1e-10)
            stats["cg_iterations"] += n_it
            Tn = Tc.copy()
            Tn[fd] = fv
            Tn[free] = x
            return Tn

        def quant(h):
            return base * 2.0 ** np.floor(np.log2(max(h, base) / base))

        T_hi, T_lo = float(T.max()), float(T.min())
        peak = T.copy()  # nodal maximum over time
        breaks = sorted({float(x) for b in bcs if b.get("curve") is not None for x in np.asarray(b["curve"], float)[:, 0]
                         if 0 < x < t_end})
        damp_left = DAMPED_STEPS
        while t < t_end - 1e-12 * t_end:
            if cancel and cancel():
                break
            # steps stay on the power-of-two ladder (so factorisations are reused); snapshots are interpolated
            h = min(quant(dt), t_end - t)
            if h <= 1e-12 * t_end:
                break
            T_prev, t_prev = T, t
            if adaptive:
                T1 = step(T, t, h)
                Th = step(T, t, h / 2)
                T2 = step(Th, t + h / 2, h / 2)
                err = np.abs(T2 - T1).max()
                tol_eff = max(tol, rel_tol * (T_hi - T_lo))
                if err > tol_eff and h > 1e-9 * t_end:
                    dt = h / 2
                    rejected += 1
                    continue
                # Richardson extrapolation -> 2nd order, L-stable but not positivity-preserving: right after a load
                # discontinuity the stiff modes would undershoot, so the first steps keep the (monotone) BE result.
                if damp_left > 0:
                    T = T2
                    damp_left -= 1
                else:
                    T = 2 * T2 - T1
                t += h
                if any(t_prev < b <= t for b in breaks):
                    damp_left = DAMPED_STEPS
                T_hi, T_lo = max(T_hi, float(T.max())), min(T_lo, float(T.min()))
                if err < tol_eff / 4:
                    dt = h * 2
            else:
                T = step(T, t, h)
                t += h
            steps += 1
            np.maximum(peak, T, out=peak)
            if probe_ids:
                probe_t.append(t)
                for k, i in probe_ids.items():
                    probe_hist[k].append(float(T[i]))
            while next_snap < len(snap_t) and snap_t[next_snap] <= t + 1e-9 * t_end:
                ts = snap_t[next_snap]
                w = (ts - t_prev) / (t - t_prev) if t > t_prev else 1.0
                times.append(ts)
                hist.append((1 - w) * T_prev + w * T)
                next_snap += 1
            if progress:
                progress(min(0.99, t / t_end), f"t = {t:.3g} s")
        return ThermalResult(T, np.array(times), np.array(hist),
                             {"t": probe_t, **probe_hist},
                             {"max_temperature": float(peak.max()), "peak_at": self.mesh.nodes[int(np.argmax(peak))].tolist(),
                              "final_max": float(T.max()), "steps": steps,
                              "rejected_steps": rejected, "solve_time_s": time.time() - t0, **stats,
                              "scheme": "backward Euler + Richardson extrapolation (2nd order, L-stable)",
                              "adaptive": adaptive, "tolerance_K": tol, "relative_tolerance": rel_tol}, peak=peak)
