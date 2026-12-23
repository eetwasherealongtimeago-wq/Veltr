"""Transient LES lattice-Boltzmann external aerodynamics (Preview / Standard fidelity).

What it is
  A D3Q19 regularised-BGK lattice Boltzmann solver with a Smagorinsky
  subgrid model on a uniform Cartesian grid, voxelised (staircase) walls,
  moving ground and rotating wheels. It is genuinely time-accurate, so it
  captures wakes, vortex shedding, drafting and dirty air between several
  bodies. Forces come from momentum exchange; mean values are time averages
  with batch-means statistical uncertainty.

What it is not
  At Preview/Standard resolutions boundary layers are not resolved (first
  cell y+ in the hundreds to thousands) and no wall model is used, so
  separation on smooth surfaces is approximated. Force coefficients are
  indicative (typically within 10-30% for bluff automotive shapes) and are
  best used for *relative* comparisons between configurations at the same
  resolution. Use the OpenFOAM RANS (High Fidelity) path for absolute values.
"""
from __future__ import annotations

import os
import time
import warnings
from dataclasses import dataclass, field

import numpy as np

from ..core.jit import HAVE_NUMBA, set_threads
from ..geometry.analysis import projected_area, voxelize, voxelize_surface
from ..geometry.mesh import TriMesh
from . import lbm_kernels as K
from .stats import window_stats

ASSUMPTIONS = [
    "Weakly compressible lattice Boltzmann (D3Q19), regularised BGK collision, Smagorinsky LES (Cs = {cs}).",
    "{walls}",
    "Lattice Mach number {ma:.3f}: compressibility error in pressure of order Ma^2 = {ma2:.1%}.",
    "Velocity inlet, zero-gradient outlet with sponge layer; lateral/top boundaries: {lat}.",
    "Ground: {ground}. Wheels rotate as rigid bodies (contact patch modelled by voxel overlap).",
    "Forces by momentum exchange; reported values are time averages after the start-up transient.",
]


MIN_GAP_CELLS = 6  # fluid cells across the underbody gap below which ground-effect forces are flagged


@dataclass
class FlowObject:
    name: str
    mesh: TriMesh
    kind: str = "static"  # static | rotating | translating
    center: tuple | None = None  # rotation centre (physical, before yaw)
    axis: tuple | None = None
    omega: float = 0.0  # rad/s
    velocity: tuple | None = None  # m/s
    group: str | None = None  # force-reporting group (vehicle)
    thin: bool = False  # voxelise as a surface (open/thin geometry)


@dataclass
class LBMSettings:
    air_speed: float = 30.0  # m/s relative air speed
    vehicle_speed: float | None = None  # ground/wheel speed (defaults to air_speed)
    yaw_deg: float = 0.0
    density: float = 1.204
    nu: float = 1.516e-5
    cells_per_length: int = 48
    dx: float | None = None
    ref_length: float | None = None
    ref_area: float | None = None
    upstream: float = 1.0  # domain margins in reference lengths
    downstream: float = 2.5
    lateral: float = 0.75
    top: float = 1.0
    ground: str = "moving"  # moving | fixed | slip | none
    lateral_bc: str = "slip"  # slip | periodic | farfield
    u_lattice: float = 0.08
    smagorinsky: float = 0.16
    wall_model: str = "none"  # none | werner-wengle (equilibrium wall function, slip-velocity form)
    wall_interpolation: bool = False  # interpolated bounce-back (Bouzidi) with mesh wall distances
    wall_tau_min: float = 0.52  # floor on the wall-node relaxation time with the wall model (stability)
    q_min: float = 0.25  # floor on the interpolated wall fraction (small q is unstable at low viscosity)
    warmup_lengths: float = 2.5  # vehicle lengths of flow travel before averaging
    average_lengths: float = 3.0
    max_steps: int | None = None
    convergence_tol: float = 0.01
    threads: int = 0
    min_tau_offset: float = 1e-5
    moment_ref: tuple | None = None
    snapshot_every: int = 0  # steps between transient slice snapshots (0 = off)
    checkpoint_every: int = 0
    totals: dict | None = None  # name -> list of group names reported as one summed body


@dataclass
class LBMResult:
    groups: dict
    history: dict
    meta: dict
    fields: dict = field(default_factory=dict)
    snapshots: list = field(default_factory=list)
    assumptions: list = field(default_factory=list)
    totals: dict = field(default_factory=dict)  # name -> group statistics summed over member groups


def _rotz(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


def estimate(objects: list[FlowObject], s: LBMSettings, mlups: float | None = None) -> dict:
    """Grid size, memory and run-time estimate before running."""
    lo = np.min([o.mesh.bounds[0] for o in objects], axis=0)
    hi = np.max([o.mesh.bounds[1] for o in objects], axis=0)
    L = s.ref_length or float(hi[0] - lo[0])
    dx = s.dx or L / s.cells_per_length
    ext = hi - lo
    nx = int(np.ceil((ext[0] + (s.upstream + s.downstream) * L) / dx))
    ny = int(np.ceil((ext[1] + 2 * s.lateral * L) / dx))
    nz = int(np.ceil((ext[2] + s.top * L + (0 if s.ground != "none" else s.top * L)) / dx))
    cells = nx * ny * nz
    steps = int((s.warmup_lengths + s.average_lengths) * L / dx / s.u_lattice)
    if s.max_steps:
        steps = min(steps, s.max_steps)
    mem = cells * (19 * 4 * 2 + 1 + 2 + 4 * 4 + 4 * 5)
    rate = mlups or (25.0 if HAVE_NUMBA else 0.3)
    return {"nx": nx, "ny": ny, "nz": nz, "cells": cells, "dx": dx, "steps": steps, "memory_bytes": mem,
            "estimated_seconds": cells * steps / (rate * 1e6), "assumed_mlups": rate}


class LBMSimulation:
    def __init__(self, objects: list[FlowObject], settings: LBMSettings):
        if not HAVE_NUMBA:
            raise RuntimeError("The LBM solver needs numba (pip install numba).")
        self.s = s = settings
        self.objects = objects
        if s.threads:
            set_threads(s.threads)
        vs = s.vehicle_speed if s.vehicle_speed is not None else s.air_speed
        self.R = _rotz(s.yaw_deg)  # body -> lattice frame
        lo0 = np.min([o.mesh.bounds[0] for o in objects], axis=0)
        hi0 = np.max([o.mesh.bounds[1] for o in objects], axis=0)
        self.L = s.ref_length or float(hi0[0] - lo0[0])
        self.dx = s.dx or self.L / s.cells_per_length
        pivot = np.array([(lo0[0] + hi0[0]) / 2, (lo0[1] + hi0[1]) / 2, 0.0])
        self.pivot = pivot
        T = np.eye(4)
        T[:3, :3] = self.R
        T[:3, 3] = pivot - self.R @ pivot
        self.T = T
        meshes = [o.mesh.transformed(T) for o in objects]
        lo = np.min([m.bounds[0] for m in meshes], axis=0)
        hi = np.max([m.bounds[1] for m in meshes], axis=0)
        L, dx = self.L, self.dx
        ground_z = 0.0 if s.ground != "none" else lo[2] - s.top * L
        origin = np.array([lo[0] - s.upstream * L, lo[1] - s.lateral * L, ground_z]) + 0.5 * dx
        upper = np.array([hi[0] + s.downstream * L, hi[1] + s.lateral * L, hi[2] + s.top * L])
        shape = np.ceil((upper - origin) / dx).astype(int) + 1
        self.origin, self.shape = origin, tuple(int(v) for v in shape)
        nx, ny, nz = self.shape
        # ---------------------------------------------------------- voxelise
        self.solid = np.zeros(self.shape, np.bool_)
        self.obj = np.zeros(self.shape, np.int16)
        n_obj = len(objects) + 1
        self.obj_kind = np.zeros(n_obj, np.int64)
        self.obj_center = np.zeros((n_obj, 3))
        self.obj_omega = np.zeros((n_obj, 3))
        self.obj_vel = np.zeros((n_obj, 3))
        self.u_lb = s.u_lattice
        uconv = s.u_lattice / s.air_speed  # lattice velocity per m/s
        dt = dx * uconv  # s per step
        self.dt = dt
        for k, (o, m) in enumerate(zip(objects, meshes), start=1):
            # voxelize() samples cell centres (origin + (i+0.5)h): shift so samples land on lattice nodes
            vox = (voxelize_surface if o.thin else voxelize)(m, origin - 0.5 * dx, dx, self.shape)
            self.solid |= vox
            self.obj[vox] = k
            if o.kind == "rotating":
                c = T[:3, :3] @ np.asarray(o.center, float) + T[:3, 3]
                self.obj_kind[k] = 1
                self.obj_center[k] = (c - origin) / dx
                ax = self.R @ np.asarray(o.axis, float)
                self.obj_omega[k] = ax / np.linalg.norm(ax) * o.omega * dt  # rad per step
            elif o.kind == "translating":
                self.obj_kind[k] = 2
                self.obj_vel[k] = self.R @ np.asarray(o.velocity, float) * uconv
        self.groups = {}
        for k, o in enumerate(objects, start=1):
            self.groups.setdefault(o.group or o.name, []).append(k)
        self.underbody_gap = self._underbody_gap(meshes) if s.ground in ("moving", "fixed") else None
        if s.wall_interpolation:
            from .lbm_links import link_fractions
            mlat = [((m.vertices - origin) / dx, m.faces) for m in meshes]
            self.bidx, self.qtab, self.link_info = link_fractions(self.solid, mlat, s.q_min)
        else:
            self.bidx = np.full((1, 1, 1), -1, np.int32)
            self.qtab = np.zeros((1, 19), np.float32)
            self.link_info = None
        # flow / boundaries
        self.u_in = np.array([s.u_lattice, 0.0, 0.0])
        ground_u = self.R @ np.array([vs, 0, 0]) * uconv
        self.wall_zlo_u = ground_u if s.ground == "moving" else np.zeros(3)
        self.bc_zlo = {"moving": K.BC_WALL, "fixed": K.BC_WALL, "slip": K.BC_SLIP, "none": K.BC_FARFIELD}[s.ground]
        self.bc_zhi = K.BC_SLIP if s.ground != "none" else K.BC_FARFIELD
        self.bc_y = {"slip": K.BC_SLIP, "periodic": K.BC_PERIODIC, "farfield": K.BC_FARFIELD}[s.lateral_bc]
        nu_lb = s.nu * dt / dx ** 2
        self.nu_lb = nu_lb
        self.wall_model = {"none": 0, "werner-wengle": 1}[s.wall_model]
        self.tau0 = max(0.5 + 3 * nu_lb, 0.5 + s.min_tau_offset)
        self.nu_lb_eff = (self.tau0 - 0.5) / 3
        self.cs2 = s.smagorinsky ** 2
        self.sponge_start = int(nx * 0.92)
        self.sponge_tau = max(self.tau0, 0.9)
        # arrays
        self.f = np.empty((19,) + self.shape, np.float32)
        self.g = np.empty_like(self.f)
        K.init_equilibrium(self.f, self.solid, *self.u_in)
        self.g[:] = self.f
        self.rho = np.ones(self.shape, np.float32)
        self.ux = np.full(self.shape, self.u_in[0], np.float32)
        self.uy = np.zeros(self.shape, np.float32)
        self.uz = np.zeros(self.shape, np.float32)
        self.acc = [np.zeros(self.shape, np.float64) for _ in range(5)]
        self.n_acc = 0
        self.force_acc = np.zeros((nx, n_obj, 6))
        ref = np.asarray(s.moment_ref, float) if s.moment_ref is not None else pivot
        self.ref_lattice = (T[:3, :3] @ ref + T[:3, 3] - origin) / dx
        self.step_count = 0
        self.history = {"step": [], "t": []}
        for g in self.groups:
            for q in ("Fx", "Fy", "Fz", "Mx", "My", "Mz"):
                self.history[f"{g}.{q}"] = []
        self.snapshots = []
        self.meshes_lattice = meshes
        self.ref_area = s.ref_area or projected_area([o.mesh for o in objects if (o.group or o.name) == next(iter(self.groups))], (1, 0, 0), 400)["area"]
        self.vs = vs

    def _underbody_gap(self, meshes) -> dict | None:
        """Fluid cells between the ground and the underside of the bodies, over the columns whose lowest solid node
        belongs to a body that does not touch the ground (wheels and stilts touch and are excluded). A lifted body
        whose gap is thinner than the grid counts as zero cells."""
        touching = np.zeros(len(meshes) + 1, bool)
        for k, m in enumerate(meshes, start=1):
            touching[k] = m.bounds[0][2] <= 1e-3 * self.L
        any_solid = self.solid.any(axis=2)
        first = np.argmax(self.solid, axis=2)
        owner = np.take_along_axis(self.obj, first[..., None], axis=2)[..., 0]
        cols = any_solid & ~touching[owner]
        if not cols.any():
            return None
        gaps = first[cols].astype(float)
        return {"min_cells": float(gaps.min()), "p10_cells": float(np.percentile(gaps, 10)),
                "median_cells": float(np.median(gaps)), "columns": int(cols.sum())}

    # ------------------------------------------------------------ stepping
    def run_steps(self, n: int, average: bool = False, avg_every: int = 4):
        s = self.s
        for _ in range(n):
            K.step(self.f, self.g, self.solid, self.obj, self.obj_kind, self.obj_center, self.obj_omega, self.obj_vel,
                   self.u_in, self.tau0, self.cs2, self.sponge_start, self.sponge_tau, self.bc_y, self.bc_zlo, self.bc_zhi,
                   self.wall_zlo_u, self.rho, self.ux, self.uy, self.uz, self.force_acc, self.ref_lattice,
                   self.wall_model, self.nu_lb, int(self.s.wall_interpolation), self.bidx, self.qtab, self.s.wall_tau_min)
            self.f, self.g = self.g, self.f
            self.step_count += 1
            F = self.force_acc.sum(axis=0)
            self.history["step"].append(self.step_count)
            self.history["t"].append(self.step_count * self.dt)
            for gname, ids in self.groups.items():
                v = F[ids].sum(axis=0)
                for q, val in zip(("Fx", "Fy", "Fz", "Mx", "My", "Mz"), v):
                    self.history[f"{gname}.{q}"].append(float(val))
            if average and self.step_count % avg_every == 0:
                K.accumulate(*self.acc, self.rho, self.ux, self.uy, self.uz)
                self.n_acc += 1
            if s.snapshot_every and self.step_count % s.snapshot_every == 0:
                self.snapshots.append(self._snapshot())

    def _snapshot(self):
        j = self.shape[1] // 2
        sp = np.sqrt(self.ux[:, j, :] ** 2 + self.uy[:, j, :] ** 2 + self.uz[:, j, :] ** 2) / self.u_lb
        return {"step": self.step_count, "t": self.step_count * self.dt, "plane": "xz", "index": j,
                "speed": sp.astype(np.float16)}

    def check_stability(self):
        r = self.rho[~self.solid]
        if not np.isfinite(r).all() or r.min() < 0.5 or r.max() > 1.5:
            raise FloatingPointError("LBM became unstable (density out of range). Increase resolution, "
                                     "reduce lattice velocity, or increase the Smagorinsky constant.")

    def run(self, progress=None, cancel=None, time_budget_s: float | None = None) -> LBMResult:
        s = self.s
        t0 = time.time()
        warm = int(s.warmup_lengths * self.L / self.dx / self.u_lb)
        avg = int(s.average_lengths * self.L / self.dx / self.u_lb)
        total = warm + avg
        if s.max_steps:
            total = min(total, s.max_steps)
            warm = min(warm, int(total * 0.45))
        chunk = 50
        cells = int(np.prod(self.shape))
        fluid_cells = int((~self.solid).sum())
        status = "completed"
        sent = [0.0, 0.0]  # wall time of the last live coefficients and the last live flow picture
        while self.step_count < total:
            n = min(chunk, total - self.step_count)
            ts = time.time()
            self.run_steps(n, average=self.step_count >= warm)
            self.mlups = cells * n / max(time.time() - ts, 1e-9) / 1e6
            self.check_stability()
            if progress:
                el = time.time() - t0
                rem = el / max(self.step_count, 1) * (total - self.step_count)
                phase = "start-up transient" if self.step_count < warm else "averaging"
                # live data for watching the run: coefficients a few times a second, a flow picture every 1.5 s
                live, now = None, time.time()
                if now - sent[0] >= 0.4 or self.step_count >= total:
                    live = {"coeffs": self.live_coeffs(warm), "mlups": self.mlups}
                    sent[0] = now
                    if now - sent[1] >= 1.5:
                        live["flow"] = self.live_flow()
                        sent[1] = now
                progress(self.step_count / total, f"step {self.step_count}/{total} ({phase}), {self.mlups:.1f} MLUPS, ~{rem:.0f}s left",
                         live)
            if cancel and cancel():
                status = "cancelled"
                break
            if time_budget_s and time.time() - t0 > time_budget_s:
                status = "time_budget_reached"
                break
        res = self.result(warm)
        res.meta.update({"status": status, "wall_time_s": time.time() - t0, "steps": self.step_count,
                         "warmup_steps": warm, "total_steps": total, "mlups": getattr(self, "mlups", None),
                         "fluid_cells": fluid_cells})
        return res

    def live_coeffs(self, warm: int, max_points: int = 300) -> dict:
        """Instantaneous drag and lift coefficients so far (wind axes, the subject's bodies summed), bin-averaged
        to at most ``max_points``, with the convergence of the averaging window once averaging has started (the
        same test the finished run reports)."""
        from .stats import history_convergence
        steps = np.asarray(self.history["step"], float)
        if not len(steps):
            return {}
        names = (self.s.totals or {}).get("subject") or [next(iter(self.groups))]
        q = 0.5 * self.u_lb ** 2 * (self.ref_area / self.dx ** 2)
        cd = np.sum([np.asarray(self.history[f"{g}.Fx"], float) for g in names], axis=0) / q
        cl = np.sum([np.asarray(self.history[f"{g}.Fz"], float) for g in names], axis=0) / q
        n = len(steps)
        edges = np.unique(np.linspace(0, n, min(n, max_points) + 1).astype(int))
        cnt = np.diff(edges)

        def binned(a):
            return (np.add.reduceat(np.asarray(a, float), edges[:-1]) / cnt).tolist()
        out = {"t": binned(self.history["t"]), "Cd": binned(cd), "Cl": binned(cl), "warm_t": warm * self.dt,
               "step": int(self.step_count), "bodies": names}
        if self.step_count > warm and n >= 8:
            frac = (self.step_count - warm) / self.step_count
            out["conv"] = {}
            for k, v in (("Cd", cd), ("Cl", cl)):
                c = history_convergence(steps, v, frac)
                out["conv"][k] = {kk: c.get(kk) for kk in ("state", "mean", "std", "sem", "drift", "oscillation", "samples")}
        return out

    def _live_nodes(self, n_arrows: int):
        """Lattice nodes for live arrows round the bodies (see ``fields.near_body_nodes``); computed once."""
        if getattr(self, "_live_cache", None) and self._live_cache[0] == n_arrows:
            return self._live_cache[1], self._live_cache[2]
        from .fields import near_body_nodes
        nodes, k = near_body_nodes(self.solid, self.L / self.dx, int(2.5 * n_arrows))
        self._live_cache = (n_arrows, nodes, k)
        return nodes, k

    def live_flow(self, max_cells: int = 160, n_arrows: int = 1600) -> dict:
        """The instantaneous flow for watching a run, placed in the body frame for the viewer: velocity arrows all
        round the bodies (close to the surfaces and in the near wake, leaving out air that still moves as the free
        stream), and speed / U on the bodies' centre plane (x-z through their middle) on a coarse grid."""
        nx, ny, nz = self.shape
        j = int(np.clip(round((self.pivot[1] - self.origin[1]) / self.dx), 0, ny - 1))
        # the region that shows the flow round the bodies: a little upstream, the near wake, up to above the roof
        if not hasattr(self, "_live_box"):
            idx = np.argwhere(self.solid)
            Lc = self.L / self.dx
            if len(idx):
                lo, hi = idx.min(0), idx.max(0)
                i0, i1 = int(max(lo[0] - 0.35 * Lc, 0)), int(min(hi[0] + 1.6 * Lc, nx - 1))
                k1 = int(min(hi[2] + 0.7 * Lc, nz - 1))
                self._live_box = (i0, i1 + 1, 0, k1 + 1)
            else:
                self._live_box = (0, nx, 0, nz)
        i0, i1, k0, k1 = self._live_box
        sol = self.solid[i0:i1, j, k0:k1]
        u = np.stack([np.where(sol, np.nan, a[i0:i1, j, k0:k1]) for a in (self.ux, self.uy, self.uz)], -1) / self.u_lb
        sp = np.linalg.norm(u, axis=-1)
        mx, mz = i1 - i0, k1 - k0
        f = max(1, int(np.ceil(max(mx, mz) / max_cells)))
        n0, n1 = mx // f, mz // f
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-solid blocks are NaN
            blk = np.nanmean(sp[:n0 * f, :n1 * f].reshape(n0, f, n1, f), axis=(1, 3)) if f > 1 else sp[:n0, :n1]
        Ti = np.linalg.inv(self.T)
        Rb = Ti[:3, :3]
        corner = self.origin + np.array([i0 + 0.5 * (f - 1), j, k0 + 0.5 * (f - 1)]) * self.dx
        # arrows: disturbed air round the bodies (|u - U| >= 4 % of U), thinned evenly to at most n_arrows
        nodes, k = self._live_nodes(n_arrows)
        v = np.stack([a[nodes[:, 0], nodes[:, 1], nodes[:, 2]] for a in (self.ux, self.uy, self.uz)], 1) / self.u_lb
        dev = np.linalg.norm(v - self.u_in / self.u_lb, axis=1)
        keep = np.flatnonzero(np.isfinite(dev) & (dev >= 0.04))
        if len(keep) > n_arrows:
            keep = keep[np.round(np.linspace(0, len(keep) - 1, n_arrows)).astype(int)]
        pg = self.origin + nodes[keep] * self.dx
        vb = v[keep] @ self.R  # body frame: v_body = R^T v_lattice
        return {"step": int(self.step_count), "t": self.step_count * self.dt, "plane": "xz",
                "corner": (Rb @ corner + Ti[:3, 3]).tolist(), "du": (Rb @ np.array([f * self.dx, 0, 0])).tolist(),
                "dv": (Rb @ np.array([0, 0, f * self.dx])).tolist(), "shape": [int(n0), int(n1)],
                "speed": blk.astype(np.float32),
                "points": (pg @ Rb.T + Ti[:3, 3]).astype(np.float32), "vectors": vb.astype(np.float32),
                "arrow_speed": np.linalg.norm(vb, axis=1).astype(np.float32), "spacing": k * self.dx}

    # --------------------------------------------------------- post-process
    def result(self, warm: int) -> LBMResult:
        s = self.s
        A_lb = self.ref_area / self.dx ** 2
        q_lb = 0.5 * self.u_lb ** 2 * A_lb
        q_phys = 0.5 * s.density * s.air_speed ** 2
        Rt = self.R.T
        steps = np.array(self.history["step"])
        sel = steps > warm

        def summed(names, k):
            return np.sum([np.array(self.history[f"{n}.{k}"]) for n in names], axis=0)

        def group_stats(names):
            F = np.stack([summed(names, k) for k in ("Fx", "Fy", "Fz")], 1)
            M = np.stack([summed(names, k) for k in ("Mx", "My", "Mz")], 1)
            Fw = F / q_lb  # wind-axis coefficients (x along flow)
            Fb = (Rt @ F.T).T / q_lb  # body-axis coefficients
            Mb = (Rt @ M.T).T / (q_lb * self.L / self.dx)
            stats = {}
            series = {"Cd": Fw[:, 0], "Cs": Fw[:, 1], "Cl": Fw[:, 2], "Cx_body": Fb[:, 0], "Cy_body": Fb[:, 1],
                      "Cm_pitch": Mb[:, 1], "Cm_yaw": Mb[:, 2], "Cm_roll": Mb[:, 0]}
            for k, v in series.items():
                vv = v[sel] if sel.any() else v[-max(1, len(v) // 4):]
                stats[k] = _stats(vv)
            cd, cl = stats["Cd"]["mean"], stats["Cl"]["mean"]
            cm = stats["Cm_pitch"]["mean"]
            # front/rear lift split about the moment reference (midpoint) using wheelbase if known
            first = self.groups[names[0]]
            wb = self.objects[first[0] - 1].mesh.meta.get("wheelbase") if first else None
            Lref = wb or self.L
            # axle loads from the pitching moment about the axle midpoint (moment_ref):
            # M_y = (wb/2)(L_f - L_r)  ->  Cl_f = Cl/2 + Cm*L/wb
            clf = cl / 2 + cm * self.L / Lref
            clr = cl / 2 - cm * self.L / Lref
            return {
                "coefficients": stats,
                "Cd": cd, "Cl": cl, "Cs": stats["Cs"]["mean"],
                "CdA": cd * self.ref_area, "ClA": cl * self.ref_area,
                "drag_N": cd * q_phys * self.ref_area, "lift_N": cl * q_phys * self.ref_area,
                "downforce_N": -cl * q_phys * self.ref_area, "side_force_N": stats["Cs"]["mean"] * q_phys * self.ref_area,
                "Cl_front": clf, "Cl_rear": clr,
                "aero_balance_front": float(clf / cl) if abs(cl) > 1e-6 else None,
                "efficiency_L_over_D": float(-cl / cd) if cd > 1e-9 else None,
                "drag_power_kW": cd * q_phys * self.ref_area * s.air_speed / 1e3,
                # stopped before averaging began (time limit, cancelled): the values are from the start-up transient
                # and their spread is no measure of their error
                "averaged": bool(sel.any()),
                "uncertainty_Cd": stats["Cd"]["sem"] if sel.any() else None,
                "uncertainty_Cl": stats["Cl"]["sem"] if sel.any() else None,
                "members": list(names),
            }

        groups = {g: group_stats([g]) for g in self.groups}
        # named totals (e.g. the subject vehicle summed over its components), from the summed force history so
        # the statistical uncertainty accounts for correlation between the parts
        totals = {}
        for tname, members in (s.totals or {}).items():
            members = [m for m in members if m in self.groups]
            if members:
                totals[tname] = group_stats(members)
        Re = s.air_speed * self.L / s.nu
        Re_lb = self.u_lb * (self.L / self.dx) / self.nu_lb_eff
        cf = 0.0576 * Re ** -0.2
        y_plus = 0.5 * self.dx * s.air_speed * np.sqrt(cf / 2) / s.nu
        conv = _convergence(self.history, self.groups, q_lb, warm)
        meta = {"solver": "Veltr LBM D3Q19 RLB-LES", "grid": list(self.shape), "cells": int(np.prod(self.shape)),
                "dx_m": self.dx, "dt_s": self.dt, "physical_time_s": self.step_count * self.dt,
                "reynolds_target": Re, "reynolds_lattice_molecular": Re_lb, "mach_lattice": self.u_lb * np.sqrt(3),
                "first_cell_y_plus_estimate": float(y_plus), "ref_area_m2": self.ref_area, "ref_length_m": self.L,
                "yaw_deg": s.yaw_deg, "air_speed": s.air_speed, "vehicle_speed": self.vs,
                "blockage_ratio": float(self.ref_area / ((self.shape[1] * self.dx) * (self.shape[2] * self.dx))),
                "tau0": self.tau0, "convergence": conv, "fidelity": "indicative (unresolved boundary layers)",
                "wall_model": s.wall_model, "wall_interpolation": bool(s.wall_interpolation), "wall_links": self.link_info}
        lat = {K.BC_SLIP: "free-slip", K.BC_PERIODIC: "periodic", K.BC_FARFIELD: "far-field (equilibrium)"}[self.bc_y]
        gr = {"moving": "moving ground at vehicle speed", "fixed": "stationary no-slip floor (wind-tunnel)",
              "slip": "free-slip floor", "none": "no ground (free air)"}[s.ground]
        ma = self.u_lb * np.sqrt(3)
        if s.wall_interpolation:
            walls = (f"Walls placed at the mesh surface by interpolated bounce-back (Bouzidi et al. 2001; wall fractions "
                     f"below {s.q_min:g} cell are raised to {s.q_min:g} for stability)")
        else:
            walls = "Staircase (voxel) walls with half-way bounce-back"
        if s.wall_model == "werner-wengle":
            walls += (f"; boundary layers are not resolved: an equilibrium wall function (Werner-Wengle power law, slip-velocity "
                      f"form, wall-node relaxation time at least {s.wall_tau_min:g}) supplies the wall shear stress. It assumes "
                      "attached, equilibrium boundary layers and is approximate near separation.")
        else:
            walls += "; boundary layers are not resolved and no wall model is applied."
        assumptions = [a.format(cs=s.smagorinsky, ma=ma, ma2=ma * ma, lat=lat, ground=gr, walls=walls) for a in ASSUMPTIONS]
        if self.underbody_gap:
            meta["underbody_gap_cells"] = self.underbody_gap
            gap = self.underbody_gap["p10_cells"]
            if gap < MIN_GAP_CELLS:
                need = int(np.ceil(s.cells_per_length * MIN_GAP_CELLS / max(gap, 0.5))) if not s.dx else None
                assumptions.append(
                    f"The gap between the underbody and the ground is resolved by only about {gap:.0f} cells (10th "
                    f"percentile; {MIN_GAP_CELLS} or more recommended). Underbody flow, ground effect and lift are unreliable"
                    + (f"; use at least {need} cells per length." if need else "."))
        if meta["blockage_ratio"] > 0.05:
            assumptions.append(f"Blockage ratio {meta['blockage_ratio']:.1%} exceeds 5%: forces are biased high; enlarge the domain.")
        hist = {"step": self.history["step"][::4], "t": self.history["t"][::4]}
        for g in self.groups:
            hist[f"{g}.Cd"] = (np.array(self.history[f"{g}.Fx"]) / q_lb)[::4].tolist()
            hist[f"{g}.Cl"] = (np.array(self.history[f"{g}.Fz"]) / q_lb)[::4].tolist()
            hist[f"{g}.Cs"] = (np.array(self.history[f"{g}.Fy"]) / q_lb)[::4].tolist()
        return LBMResult(groups, hist, meta, assumptions=assumptions, snapshots=self.snapshots, totals=totals)

    def mean_fields(self) -> dict:
        n = max(self.n_acc, 1)
        if self.n_acc == 0:
            rho, ux, uy, uz = self.rho.astype(float), self.ux.astype(float), self.uy.astype(float), self.uz.astype(float)
            u2 = ux * ux + uy * uy + uz * uz
        else:
            rho, ux, uy, uz, u2 = (a / n for a in self.acc)
        cp = (rho - 1.0) / 3.0 / (0.5 * self.u_lb ** 2)
        spd2 = ux * ux + uy * uy + uz * uz
        k = np.maximum(u2 - spd2, 0) * 0.5
        out = {"cp": cp, "ux": ux / self.u_lb, "uy": uy / self.u_lb, "uz": uz / self.u_lb,
               "speed": np.sqrt(spd2) / self.u_lb, "cp_total": cp + spd2 / self.u_lb ** 2,
               "turbulence_intensity": np.sqrt(2 * k / 3) / self.u_lb}
        for kname in out:
            out[kname] = np.where(self.solid, np.nan, out[kname])
        return out

    def vorticity(self, ux, uy, uz):
        gx = np.gradient(ux)
        gy = np.gradient(uy)
        gz = np.gradient(uz)
        wx = gz[1] - gy[2]
        wy = gx[2] - gz[0]
        wz = gy[0] - gx[1]
        # normalise by U/L (dimensionless with reference length)
        return np.sqrt(wx * wx + wy * wy + wz * wz) * (self.L / self.dx)

    def to_physical(self, idx):
        """Lattice coordinates -> physical (body frame) coordinates."""
        p = self.origin + np.asarray(idx, float) * self.dx
        Ti = np.linalg.inv(self.T)
        return p @ Ti[:3, :3].T + Ti[:3, 3]

    def to_lattice(self, p):
        q = np.asarray(p, float) @ self.T[:3, :3].T + self.T[:3, 3]
        return (q - self.origin) / self.dx

    def slices(self, fields: dict, names=("speed", "cp", "cp_total", "turbulence_intensity", "vorticity")) -> list[dict]:
        out = []
        nx, ny, nz = self.shape
        defs = [("xz", 1, ny // 2), ("xy", 2, max(1, int(round((0.25 * self.L) / self.dx)))),
                ("yz", 0, None)]
        # wake plane one vehicle length behind the body's rear
        lo = np.min([m.bounds[0] for m in self.meshes_lattice], axis=0)
        hi = np.max([m.bounds[1] for m in self.meshes_lattice], axis=0)
        defs[2] = ("yz", 0, int(min(nx - 2, (hi[0] + 0.25 * self.L - self.origin[0]) / self.dx)))
        for plane, axis, idx in defs:
            sl = {}
            for nm in names:
                if nm not in fields:
                    continue
                a = np.take(fields[nm], idx, axis=axis)
                sl[nm] = np.nan_to_num(a, nan=np.nan).astype(np.float32)
            corner0 = np.zeros(3)
            corner0[axis] = idx
            out.append({"plane": plane, "axis": axis, "index": int(idx), "fields": sl,
                        "origin_lattice": corner0.tolist(), "dx": self.dx})
        return out

    def surface_cp(self, mesh_index: int, fields: dict) -> np.ndarray:
        m = self.meshes_lattice[mesh_index]
        p = (m.vertices - self.origin) / self.dx
        n = m.vertex_normals()
        cp = fields["cp"]
        out = np.full(m.n_vertices, np.nan)
        for d in (1.0, 1.5, 2.0, 3.0):
            q = np.rint(p + d * n).astype(int)
            q = np.clip(q, 0, np.array(self.shape) - 1)
            v = cp[q[:, 0], q[:, 1], q[:, 2]]
            fill = np.isnan(out) & np.isfinite(v)
            out[fill] = v[fill]
        return out

    def streamlines(self, fields: dict, seeds_phys: np.ndarray, step_cells: float = 0.5, max_points: int = 2000) -> list[dict]:
        seeds = self.to_lattice(seeds_phys)
        n = len(seeds)
        pts = np.zeros((n, max_points, 3))
        spd = np.zeros((n, max_points))
        ln = np.zeros(n, np.int64)
        ux = np.nan_to_num(fields["ux"]).astype(np.float64)
        uy = np.nan_to_num(fields["uy"]).astype(np.float64)
        uz = np.nan_to_num(fields["uz"]).astype(np.float64)
        K.streamlines(ux, uy, uz, self.solid, seeds.astype(np.float64), step_cells, max_points, pts, spd, ln)
        out = []
        for i in range(n):
            if ln[i] < 3:
                continue
            P = self.to_physical(pts[i, :ln[i]])
            out.append({"points": P.astype(np.float32), "speed": spd[i, :ln[i]].astype(np.float32)})
        return out

    def default_seeds(self, n_y: int = 14, n_z: int = 9) -> np.ndarray:
        lo = np.min([o.mesh.bounds[0] for o in self.objects], axis=0)
        hi = np.max([o.mesh.bounds[1] for o in self.objects], axis=0)
        x0 = lo[0] - 0.3 * self.L
        ys = np.linspace(lo[1] - 0.05 * self.L, hi[1] + 0.05 * self.L, n_y)
        zs = np.linspace(max(lo[2], 0.02) + 0.01, hi[2] + 0.05 * self.L, n_z)
        Y, Z = np.meshgrid(ys, zs, indexing="ij")
        return np.stack([np.full(Y.size, x0), Y.ravel(), Z.ravel()], 1)

    # ---------------------------------------------------------- checkpoint
    def save_checkpoint(self, path: str):
        np.savez_compressed(path, f=self.f, step=self.step_count, n_acc=self.n_acc, *self.acc)

    def load_checkpoint(self, path: str):
        d = np.load(path)
        self.f[:] = d["f"]
        self.step_count = int(d["step"])
        self.n_acc = int(d["n_acc"])
        for i in range(5):
            self.acc[i][:] = d[f"arr_{i}"]


def _stats(v: np.ndarray) -> dict:
    return window_stats(v)


def _convergence(history, groups, q_lb, warm) -> dict:
    g = next(iter(groups))
    cd = np.array(history[f"{g}.Fx"]) / q_lb
    steps = np.array(history["step"])
    v = cd[steps > warm]
    if len(v) < 20:
        return {"converged": False, "reason": "averaging window too short"}
    h = len(v) // 2
    m1, m2 = v[:h].mean(), v[h:].mean()
    drift = abs(m2 - m1) / max(abs(v.mean()), 1e-9)
    st = _stats(v)
    rel_sem = st["sem"] / max(abs(st["mean"]), 1e-9)
    return {"converged": bool(drift < 0.03 and rel_sem < 0.02), "drift_between_halves": float(drift),
            "relative_standard_error": float(rel_sem), "samples": int(len(v))}
