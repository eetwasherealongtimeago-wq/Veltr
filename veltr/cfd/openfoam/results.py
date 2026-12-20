"""Read OpenFOAM post-processing output (forceCoeffs, binned forces, VTK surfaces, streamlines, checkMesh)."""
from __future__ import annotations

import glob
import os
import re

import numpy as np


def _latest_dat(case_dir: str, fo: str, pattern: str = "*.dat") -> str | None:
    files = []
    for d in glob.glob(os.path.join(case_dir, "postProcessing", fo, "*")):
        files += glob.glob(os.path.join(d, pattern))
    if not files:
        return None
    return sorted(files, key=lambda p: (float(os.path.basename(os.path.dirname(p))) if re.match(r"^[0-9.eE+-]+$", os.path.basename(os.path.dirname(p))) else 0, p))[-1]


def read_table(path: str) -> dict:
    header = None
    rows = []
    with open(path) as fh:
        for line in fh:
            if line.startswith("#"):
                cols = line[1:].split()
                if cols and cols[0].lower() in ("time", "iteration"):
                    header = cols
                continue
            vals = line.replace("(", " ").replace(")", " ").split()
            if vals:
                try:
                    rows.append([float(v) for v in vals])
                except ValueError:
                    continue
    if not rows:
        return {}
    n = min(len(r) for r in rows)
    A = np.array([r[:n] for r in rows])
    header = header or [f"c{i}" for i in range(n)]
    return {h: A[:, i] for i, h in enumerate(header[:n])}


def force_coefficients(case_dir: str, avg_last: float = 0.2) -> dict:
    p = _latest_dat(case_dir, "forceCoeffs", "coefficient*.dat") or _latest_dat(case_dir, "forceCoeffs", "forceCoeffs*.dat")
    if not p:
        return {}
    t = read_table(p)
    out = {"history": {k: v.tolist() for k, v in t.items()}, "file": p}
    n = len(next(iter(t.values())))
    k0 = int(n * (1 - avg_last))
    for key in ("Cd", "Cl", "Cs", "CmPitch", "Cm", "Cl(f)", "Cl(r)", "CmRoll", "CmYaw"):
        if key in t:
            v = t[key][k0:]
            out[key] = float(v.mean())
            out[f"{key}_osc"] = float(v.std())
    return out


def residual_summary(monitors: dict) -> dict:
    out = {}
    for f, v in monitors.get("residuals", {}).items():
        if v:
            out[f] = {"initial": v[0], "final": v[-1], "orders_dropped": float(np.log10(max(v[0], 1e-30) / max(v[-1], 1e-30)))}
    return out


def read_vtk_legacy(path: str) -> dict:
    """Minimal legacy ASCII VTK reader (POLYDATA): points, polygons/lines, point/cell data."""
    with open(path) as fh:
        tok = fh.read().split()
    i = 0
    out = {"points": None, "polys": [], "lines": [], "point_data": {}, "cell_data": {}}
    mode = None
    n_pts = n_cells = 0
    while i < len(tok):
        t = tok[i].upper()
        if t == "POINTS":
            n = int(tok[i + 1])
            n_pts = n
            out["points"] = np.array(tok[i + 3:i + 3 + 3 * n], float).reshape(-1, 3)
            i += 3 + 3 * n
            continue
        if t in ("POLYGONS", "LINES"):
            n, size = int(tok[i + 1]), int(tok[i + 2])
            vals = np.array(tok[i + 3:i + 3 + size], int)
            j = 0
            lst = out["polys" if t == "POLYGONS" else "lines"]
            for _ in range(n):
                k = vals[j]
                lst.append(vals[j + 1:j + 1 + k])
                j += 1 + k
            if t == "POLYGONS":
                n_cells = n
            i += 3 + size
            continue
        if t == "POINT_DATA":
            mode = "point_data"
            i += 2
            continue
        if t == "CELL_DATA":
            mode = "cell_data"
            i += 2
            continue
        if t == "FIELD":
            nf = int(tok[i + 2])
            i += 3
            for _ in range(nf):
                name, nc, nt = tok[i], int(tok[i + 1]), int(tok[i + 2])
                vals = np.array(tok[i + 4:i + 4 + nc * nt], float).reshape(nt, nc)
                out[mode or "point_data"][name] = vals.squeeze()
                i += 4 + nc * nt
            continue
        if t in ("SCALARS", "VECTORS"):
            name = tok[i + 1]
            nc = 3 if t == "VECTORS" else 1
            j = i + 3
            if t == "SCALARS":
                if tok[j].isdigit():
                    nc = int(tok[j]); j += 1
                if tok[j].upper() == "LOOKUP_TABLE":
                    j += 2
            nt = n_pts if mode == "point_data" else n_cells
            vals = np.array(tok[j:j + nc * nt], float).reshape(nt, nc)
            out[mode or "point_data"][name] = vals.squeeze()
            i = j + nc * nt
            continue
        i += 1
    return out


def latest_surfaces(case_dir: str) -> dict:
    """Latest VTK outputs of the 'surfaces' function object, keyed by surface name."""
    base = os.path.join(case_dir, "postProcessing", "surfaces")
    times = [d for d in glob.glob(os.path.join(base, "*")) if os.path.isdir(d)]
    if not times:
        return {}
    latest = max(times, key=lambda d: float(os.path.basename(d)) if re.match(r"^[0-9.eE+-]+$", os.path.basename(d)) else -1)
    out = {}
    for f in glob.glob(os.path.join(latest, "*.vtk")):
        name = os.path.basename(f)[:-4]
        surf = name.split("_", 1)[-1] if name.startswith(("p_", "U_")) else name
        out.setdefault(surf, {})[name] = read_vtk_legacy(f)
    return out


def check_mesh_summary(case_dir: str) -> dict:
    p = os.path.join(case_dir, "log.checkMesh")
    if not os.path.exists(p):
        return {}
    txt = open(p).read()
    out = {}
    m = re.search(r"cells:\s+(\d+)", txt)
    if m:
        out["cells"] = int(m.group(1))
    m = re.search(r"Max non-orthogonality = ([0-9.]+)", txt)
    if m:
        out["max_non_orthogonality"] = float(m.group(1))
    m = re.search(r"Max skewness = ([0-9.]+)", txt)
    if m:
        out["max_skewness"] = float(m.group(1))
    out["mesh_ok"] = "Mesh OK" in txt
    m = re.search(r"Failed (\d+) mesh checks", txt)
    out["failed_checks"] = int(m.group(1)) if m else 0
    return out


def y_plus_summary(case_dir: str) -> dict:
    p = _latest_dat(case_dir, "yPlus", "yPlus*.dat")
    if not p:
        return {}
    rows = []
    for line in open(p):
        if line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 5:
            rows.append(parts)
    out = {}
    if rows:
        last_t = rows[-1][0]
        for r in rows:
            if r[0] == last_t:
                out[r[1]] = {"min": float(r[2]), "max": float(r[3]), "average": float(r[4])}
    return out
