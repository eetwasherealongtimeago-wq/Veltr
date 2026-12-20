"""Post-process OpenFOAM results directly from field files (no function objects needed).

Forces on a wall patch, per face (incompressible solver, kinematic pressure):

    f_pressure = rho * p_f * S_f                        (S_f points out of the fluid)
    f_shear    = rho * (nu + nut_w) * (U_P - U_w)_t / d * |S_f|

where U_P is the wall-adjacent cell velocity, d = n . (C_f - C_P) and nut_w is
the wall-function viscosity written by the nut boundary condition. This is the
same wall shear OpenFOAM's ``wallShearStress`` reports. Its tangential-only
form differs from the ``forces`` function object by the small normal viscous
term, which is negligible at these Reynolds numbers.

y+ = d * u_tau / nu, with u_tau = sqrt(tau_w / rho) from the same shear.
"""
from __future__ import annotations

import json
import os

import numpy as np

from ..fields import FieldGrid
from ..stats import history_convergence
from .foamio import FoamCase


def _case(case) -> FoamCase:
    return case if isinstance(case, FoamCase) else FoamCase(case)


def load_meta(case_dir: str) -> dict:
    path = os.path.join(case_dir, "veltr_case.json")
    with open(path) as fh:
        return json.load(fh)


def _patch_face_data(case: FoamCase, part: int, time: str, patch: str, rho: float, nu: float, cache: dict):
    m = case.mesh(part)
    if patch not in m.patches or m.patches[patch]["nFaces"] == 0:
        return None
    key = (part, time)
    if key not in cache:
        cache.clear()
        cache[key] = {n: case.field(part, time, n) for n in ("p", "U", "nut")}
    F = cache[key]
    p, U, nut = F["p"], F["U"], F["nut"]
    sl = m.patch_slice(patch)
    Cf_all, Sf_all = m.faces_geometry()
    C, _ = m.cells_geometry()
    Cf, Sf = Cf_all[sl], Sf_all[sl]
    own = m.owner[sl]
    magS = np.linalg.norm(Sf, axis=1)
    n = Sf / np.maximum(magS, 1e-300)[:, None]
    pb = p.boundary[patch]["value"]
    pf = pb if pb is not None else p.internal[own]
    Uw = U.boundary[patch]["value"]
    if Uw is None:
        Uw = np.zeros((len(own), 3))
    nut_w = nut.boundary[patch]["value"] if (nut is not None and nut.boundary[patch]["value"] is not None) else np.zeros(len(own))
    d = np.maximum(np.einsum("ij,ij->i", n, Cf - C[own]), 1e-12)
    dU = U.internal[own] - Uw
    dU_t = dU - n * np.einsum("ij,ij->i", n, dU)[:, None]
    nu_eff = nu + nut_w
    tau = rho * nu_eff[:, None] * dU_t / d[:, None]  # wall shear stress vector on the body (Pa)
    f_p = rho * pf[:, None] * Sf
    f_v = tau * magS[:, None]
    u_tau = np.sqrt(np.linalg.norm(tau, axis=1) / rho)
    return {"Cf": Cf, "Sf": Sf, "area": magS, "p": pf, "tau": tau, "f_p": f_p, "f_v": f_v,
            "y_plus": d * u_tau / nu, "d": d}


def wall_forces(case_dir, time: str | None = None, patches: list[str] | None = None, meta: dict | None = None,
                n_bins: int = 40) -> dict:
    """Integrated aerodynamic forces/moments and coefficients from the result fields.

    ``case_dir`` may be a path or a ``FoamCase`` (reuse it to parse the mesh once).
    """
    case = _case(case_dir)
    meta = meta or load_meta(case.dir)
    time = time or case.latest_time()
    if time is None:
        raise FileNotFoundError("no solution time directories found")
    patches = patches or meta.get("report_parts") or meta["parts"]
    rho, nu, U = meta["rho"], meta["nu"], meta["speed"]
    q = 0.5 * rho * U * U
    A, Lr = meta["ref_area"], meta["ref_length"]
    cofr = np.asarray(meta["cofr"], float)
    e_d = np.asarray(meta["drag_dir"], float)
    e_l = np.asarray(meta["lift_dir"], float)
    e_s = np.cross(e_l, e_d)  # side force direction (to the left of the flow)
    e_m = np.asarray(meta["pitch_axis"], float)
    lo = np.min([meta["part_bounds"][p][0] for p in patches if p in meta["part_bounds"]], axis=0)
    hi = np.max([meta["part_bounds"][p][1] for p in patches if p in meta["part_bounds"]], axis=0)
    edges = np.linspace(lo[0], hi[0], n_bins + 1)
    bins = {"x": (0.5 * (edges[1:] + edges[:-1])).tolist(), "drag": np.zeros(n_bins), "lift": np.zeros(n_bins)}
    per = {}
    yp_all, area_all = [], []
    cache: dict = {}
    for name in patches:
        F = np.zeros(3)
        Fp = np.zeros(3)
        M = np.zeros(3)
        area = 0.0
        for part in range(len(case.parts)):
            D = _patch_face_data(case, part, time, name, rho, nu, cache)
            if D is None:
                continue
            f = D["f_p"] + D["f_v"]
            F += f.sum(0)
            Fp += D["f_p"].sum(0)
            M += np.cross(D["Cf"] - cofr, f).sum(0)
            area += D["area"].sum()
            ib = np.clip(np.searchsorted(edges, D["Cf"][:, 0]) - 1, 0, n_bins - 1)
            bins["drag"] += np.bincount(ib, f @ e_d, n_bins)
            bins["lift"] += np.bincount(ib, f @ e_l, n_bins)
            yp_all.append(D["y_plus"])
            area_all.append(D["area"])
        per[name] = {"force": F.tolist(), "pressure_force": Fp.tolist(), "moment": M.tolist(), "area": area,
                     "Cd": float(F @ e_d / (q * A)), "Cl": float(F @ e_l / (q * A)), "Cs": float(F @ e_s / (q * A)),
                     "pressure_drag_fraction": float((Fp @ e_d) / (F @ e_d)) if abs(F @ e_d) > 1e-12 else None}
    F = np.sum([np.asarray(v["force"]) for v in per.values()], axis=0)
    M = np.sum([np.asarray(v["moment"]) for v in per.values()], axis=0)
    Cd, Cl, Cs = (float(F @ e / (q * A)) for e in (e_d, e_l, e_s))
    Cm = float(M @ e_m / (q * A * Lr))
    out = {"time": time, "iteration": float(time), "Cd": Cd, "Cl": Cl, "Cs": Cs, "Cm": Cm,
           "CdA": Cd * A, "ClA": Cl * A, "drag_N": float(F @ e_d), "lift_N": float(F @ e_l), "side_N": float(F @ e_s),
           "downforce_N": float(-(F @ e_l)), "L_over_D": float(Cl / Cd) if abs(Cd) > 1e-12 else None,
           "force": F.tolist(), "moment": M.tolist(), "cofr": cofr.tolist(), "ref_area": A, "ref_length": Lr,
           "dynamic_pressure": q, "parts": per, "bins": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in bins.items()}}
    wb = meta.get("wheelbase")
    if wb:
        # axle loads: Fz_f + Fz_r = L and (Fz_f - Fz_r) * wb/2 = My (moment about the axle mid-point CofR)
        out["Cl_front"] = Cl / 2 + Cm * Lr / wb
        out["Cl_rear"] = Cl / 2 - Cm * Lr / wb
        out["aero_balance_front"] = out["Cl_front"] / Cl if abs(Cl) > 1e-9 else None
    if yp_all:
        yp, ar = np.concatenate(yp_all), np.concatenate(area_all)
        out["y_plus"] = {"min": float(yp.min()), "max": float(yp.max()), "area_mean": float((yp * ar).sum() / ar.sum()),
                         "p05": float(np.percentile(yp, 5)), "p95": float(np.percentile(yp, 95)),
                         "fraction_in_log_layer": float(ar[(yp >= 30) & (yp <= 300)].sum() / ar.sum()),
                         "fraction_below_5": float(ar[yp < 5].sum() / ar.sum())}
    return out


HISTORY_KEYS = ("iteration", "Cd", "Cl", "Cs", "Cm", "Cl_front", "Cl_rear")


def history_entry(forces: dict) -> dict:
    """Compact per-write record of ``wall_forces``: coefficients plus the axial drag/lift bins
    (kept so that breakdowns can be window-averaged like the coefficients)."""
    h = {k: forces[k] for k in HISTORY_KEYS if k in forces}
    b = forces.get("bins")
    if b:
        h["bins"] = {"x": list(b["x"]), "drag": list(b["drag"]), "lift": list(b["lift"])}
    return h


def force_history(case_dir, meta: dict | None = None) -> list[dict]:
    """Coefficients at every result time currently on disk (the window kept by purgeWrite).

    During a run the job layer calls ``wall_forces`` on each write as it lands,
    which keeps the full history even though purgeWrite deletes old fields.
    """
    case = _case(case_dir)
    meta = meta or load_meta(case.dir)
    hist = []
    for t in case.times():
        if float(t) <= 0:
            continue
        hist.append(history_entry(wall_forces(case, t, meta=meta)))
    return hist


def summarize_history(hist: list[dict], average_fraction: float = 0.3) -> dict:
    """Window-averaged coefficients with uncertainty and a convergence verdict.

    Steady RANS of bluff bodies often never settles (e.g. slant separation on
    the 25-degree Ahmed body): the verdict is then 'oscillating' and the
    reported value is the window mean with its spread, not the last iterate.
    """
    if not hist:
        return {}
    it = np.array([h["iteration"] for h in hist], float)
    out = {"average_fraction": average_fraction}
    for k in HISTORY_KEYS[1:]:
        if k in hist[0]:
            out[k] = history_convergence(it, [h[k] for h in hist], average_fraction)
    states = [out[k]["state"] for k in ("Cd", "Cl") if k in out]
    out["state"] = ("drifting" if "drifting" in states else "insufficient" if "insufficient" in states
                    else "oscillating" if "oscillating" in states else "converged")
    # window-averaged axial breakdown over the same window as the coefficients
    n_win = max(1, int(round(len(hist) * average_fraction)))
    win = [h.get("bins") for h in hist[-n_win:]]
    if all(win) and len({len(b["drag"]) for b in win}) == 1:
        out["bins"] = {"x": win[-1]["x"], "samples": len(win),
                       "drag": np.mean([b["drag"] for b in win], axis=0).tolist(),
                       "lift": np.mean([b["lift"] for b in win], axis=0).tolist()}
    return out


def surface_data(case_dir, time: str | None = None, patches: list[str] | None = None, meta: dict | None = None) -> dict:
    """Triangulated body surfaces with per-triangle Cp, skin-friction coefficient and y+."""
    case = _case(case_dir)
    meta = meta or load_meta(case.dir)
    time = time or case.latest_time()
    patches = patches or meta["parts"]
    rho, nu, U = meta["rho"], meta["nu"], meta["speed"]
    q = 0.5 * rho * U * U
    out = {}
    cache: dict = {}
    for name in patches:
        V, T, cp, cf, yp = [], [], [], [], []
        off = 0
        for part in range(len(case.parts)):
            D = _patch_face_data(case, part, time, name, rho, nu, cache)
            if D is None:
                continue
            verts, tris, owner = case.mesh(part).patch_triangles(name)
            V.append(verts)
            T.append(tris + off)
            off += len(verts)
            cp.append((rho * D["p"] / q)[owner])
            cf.append((np.linalg.norm(D["tau"], axis=1) / q)[owner])
            yp.append(D["y_plus"][owner])
        if not V:
            continue
        out[name] = {"vertices": np.concatenate(V).astype(np.float32), "triangles": np.concatenate(T).astype(np.uint32),
                     "cp": np.concatenate(cp).astype(np.float32), "cf": np.concatenate(cf).astype(np.float32),
                     "y_plus": np.concatenate(yp).astype(np.float32)}
    return out


def resample(case_dir, time: str | None = None, meta: dict | None = None, bounds=None, max_points: int = 2_500_000,
             solids: list | None = None, k: int = 6) -> FieldGrid:
    """Inverse-distance resampling of cell-centre fields onto a uniform grid for the viewer.

    The grid is a visualisation product: integrated forces always come from
    ``wall_forces`` on the native mesh, never from the resampled fields.
    """
    from scipy.spatial import cKDTree

    case = _case(case_dir)
    meta = meta or load_meta(case.dir)
    time = time or case.latest_time()
    U_inf = meta["speed"]
    L = meta["body_length"]
    if bounds is None:
        lo = np.min([b[0] for b in meta["part_bounds"].values()], axis=0)
        hi = np.max([b[1] for b in meta["part_bounds"].values()], axis=0)
        dlo, dhi = np.asarray(meta["domain_min"]), np.asarray(meta["domain_max"])
        blo = np.maximum(lo - np.array([0.5, 0.4, 0.4]) * L, dlo)
        bhi = np.minimum(hi + np.array([1.5, 0.4, 0.5]) * L, dhi)
    else:
        blo, bhi = (np.asarray(b, float) for b in bounds)
    ext = bhi - blo
    dx = float((np.prod(ext) / max_points) ** (1 / 3))
    shape = tuple(int(v) for v in np.maximum(np.ceil(ext / dx).astype(int) + 1, 2))
    centres, vals = [], {"p": [], "U": [], "k": []}
    for part in range(len(case.parts)):
        C, _ = case.mesh(part).cells_geometry()
        centres.append(C)
        for n in vals:
            f = case.field(part, time, n)
            vals[n].append(f.internal if f is not None else np.zeros(len(C)))
    C = np.concatenate(centres)
    data = {n: np.concatenate(v) for n, v in vals.items()}
    tree = cKDTree(C)
    gx, gy, gz = (blo[i] + np.arange(shape[i]) * dx for i in range(3))
    n_pts = int(np.prod(shape))
    out = {"ux": np.empty(n_pts, np.float32), "uy": np.empty(n_pts, np.float32), "uz": np.empty(n_pts, np.float32),
           "cp": np.empty(n_pts, np.float32), "k": np.empty(n_pts, np.float32)}
    nyz = shape[1] * shape[2]
    for i in range(shape[0]):
        Y, Z = np.meshgrid(gy, gz, indexing="ij")
        P = np.stack([np.full(Y.size, gx[i]), Y.ravel(), Z.ravel()], 1)
        dist, idx = tree.query(P, k=k)
        if k == 1:
            dist, idx = dist[:, None], idx[:, None]
        w = 1.0 / np.maximum(dist, 1e-9) ** 2
        w /= w.sum(1, keepdims=True)
        s = slice(i * nyz, (i + 1) * nyz)
        Uv = np.einsum("ij,ijk->ik", w, data["U"][idx])
        out["ux"][s], out["uy"][s], out["uz"][s] = (Uv[:, c] / U_inf for c in range(3))
        out["cp"][s] = (w * data["p"][idx]).sum(1) / (0.5 * U_inf ** 2)
        out["k"][s] = (w * data["k"][idx]).sum(1)
    fields = {n: a.reshape(shape) for n, a in out.items()}
    solid = np.zeros(shape, bool)
    if solids:
        from ...geometry.analysis import voxelize
        for mesh in solids:
            solid |= voxelize(mesh, blo - 0.5 * dx, dx, shape)  # samples at grid nodes
    spd = np.sqrt(fields["ux"] ** 2 + fields["uy"] ** 2 + fields["uz"] ** 2)
    fields["speed"] = spd
    fields["cp_total"] = fields["cp"] + spd ** 2
    fields["turbulence_intensity"] = np.sqrt(2.0 * np.maximum(fields.pop("k"), 0) / 3.0) / U_inf
    for n in fields:
        fields[n] = np.where(solid, np.nan, fields[n]).astype(np.float32)
    g = FieldGrid(origin=blo, dx=dx, shape=shape, fields=fields, solid=solid, L=L, speed=U_inf,
                  source=f"OpenFOAM {case.dir} t={time}",
                  notes=["Resampled from cell centres (inverse-distance, k=%d) for display; forces use the native mesh." % k])
    g.ensure_vorticity()
    return g
