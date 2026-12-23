"""Result files of a run and their viewport payloads.

surface.npz      body surfaces with per-vertex scalar/vector fields (Cp, y+, von Mises, temperature, mode shapes)
field.npz        FieldGrid (volume flow field) - slices, probes, streamlines and volumes are cut on demand
streamlines.npz  precomputed streamlines (polyline points + speed)
series.json      larger 1-D channels (lap telemetry, histories) that do not belong in run.json

Arrays go to the browser as base64 little-endian float32/uint32 inside JSON:
simple, cache-friendly and fast enough for the model sizes a laptop handles.
"""
from __future__ import annotations

import base64
import json
import os

import numpy as np

from .paths import jsonable, write_json_atomic

# display metadata for every field name the solvers produce
FIELD_INFO = {
    "cp": {"label": "Pressure coefficient Cp", "unit": "", "colormap": "diverging", "center": 0.0},
    "cp_total": {"label": "Total pressure coefficient", "unit": "", "colormap": "sequential"},
    "cf": {"label": "Skin-friction coefficient", "unit": "", "colormap": "sequential"},
    "y_plus": {"label": "Wall y+", "unit": "", "colormap": "sequential"},
    "speed": {"label": "Velocity magnitude / U∞", "unit": "", "colormap": "sequential"},
    "ux": {"label": "Streamwise velocity / U∞", "unit": "", "colormap": "diverging", "center": 0.0},
    "uy": {"label": "Lateral velocity / U∞", "unit": "", "colormap": "diverging", "center": 0.0},
    "uz": {"label": "Vertical velocity / U∞", "unit": "", "colormap": "diverging", "center": 0.0},
    "turbulence_intensity": {"label": "Turbulence intensity", "unit": "", "colormap": "sequential"},
    "vorticity": {"label": "Vorticity |ω|·L/U∞", "unit": "", "colormap": "sequential"},
    "von_mises": {"label": "von Mises stress", "unit": "Pa", "colormap": "sequential"},
    "max_principal": {"label": "Max principal stress", "unit": "Pa", "colormap": "diverging", "center": 0.0},
    "min_principal": {"label": "Min principal stress", "unit": "Pa", "colormap": "diverging", "center": 0.0},
    "displacement_magnitude": {"label": "Displacement", "unit": "m", "colormap": "sequential"},
    "safety_factor": {"label": "Safety factor", "unit": "", "colormap": "status", "thresholds": [1.0, 1.5, 3.0]},
    "axial_force": {"label": "Axial force (tension +)", "unit": "N", "colormap": "diverging", "center": 0.0},
    "buckling_factor": {"label": "Tube buckling factor (Euler)", "unit": "", "colormap": "status", "thresholds": [1.0, 1.5, 3.0]},
    "torsion_share": {"label": "Share of twist (torsion test)", "unit": "%", "colormap": "sequential"},
    "buckling_mode": {"label": "First buckling mode shape", "unit": "", "colormap": "sequential"},
    "temperature": {"label": "Temperature", "unit": "°C", "colormap": "sequential"},
    "peak_temperature": {"label": "Peak temperature over time", "unit": "°C", "colormap": "sequential"},
    "fatigue_life": {"label": "Fatigue life, log10(repeats)", "unit": "", "colormap": "sequential"},
    "drag_density": {"label": "Local drag contribution", "unit": "N/m²", "colormap": "diverging", "center": 0.0},
    "disp_x": {"label": "Displacement x", "unit": "m", "colormap": "diverging", "center": 0.0},
    "disp_y": {"label": "Displacement y", "unit": "m", "colormap": "diverging", "center": 0.0},
    "disp_z": {"label": "Displacement z", "unit": "m", "colormap": "diverging", "center": 0.0},
}


def field_info(name: str) -> dict:
    """Display metadata for a field name, including numbered mode shapes."""
    if name in FIELD_INFO:
        return FIELD_INFO[name]
    if name.startswith("mode") and name.endswith("_magnitude") and name[4:-10].isdigit():
        return {"label": f"Mode {name[4:-10]} shape (normalised amplitude)", "unit": "", "colormap": "sequential"}
    return {"label": name, "unit": ""}


def b64(a) -> str:
    return base64.b64encode(np.ascontiguousarray(a).astype(a.dtype.newbyteorder("<")).tobytes()).decode("ascii")


def _range(a: np.ndarray) -> list | None:
    v = np.asarray(a, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return None
    return [float(np.percentile(v, 1)), float(np.percentile(v, 99)), float(v.min()), float(v.max())]


# ------------------------------------------------------------------ surfaces
def write_surface(path: str, parts: list[dict]) -> dict:
    """parts: [{name, group?, vertices (N,3), faces (F,3), scalars: {name: (N,)}, vectors: {name: (N,3)}, modes?: (M,N,3)}]"""
    arrays, meta = {}, []
    for i, p in enumerate(parts):
        arrays[f"{i}_v"] = np.asarray(p["vertices"], np.float32)
        arrays[f"{i}_f"] = np.asarray(p["faces"], np.uint32)
        entry = {"name": p["name"], "group": p.get("group"), "n_vertices": len(p["vertices"]), "n_faces": len(p["faces"]),
                 "scalars": [], "vectors": []}
        for k, v in (p.get("scalars") or {}).items():
            arrays[f"{i}_s_{k}"] = np.asarray(v, np.float32)
            entry["scalars"].append(k)
        for k, v in (p.get("vectors") or {}).items():
            arrays[f"{i}_w_{k}"] = np.asarray(v, np.float32)
            entry["vectors"].append(k)
        meta.append(entry)
    ranges = {}
    for e_i, e in enumerate(meta):
        for k in e["scalars"]:
            ranges.setdefault(k, []).append(arrays[f"{e_i}_s_{k}"])
    rng = {k: _range(np.concatenate(v)) for k, v in ranges.items()}
    np.savez_compressed(path, **arrays)
    info = {"parts": meta, "ranges": rng, "fields": {k: field_info(k) for k in rng}}
    write_json_atomic(os.path.splitext(path)[0] + ".json", info)
    return info


def surface_payload(path: str, fields: list[str] | None = None, part: int | None = None) -> dict:
    with open(os.path.splitext(path)[0] + ".json", encoding="utf-8") as f:
        info = json.load(f)
    d = np.load(path)
    parts = []
    for i, e in enumerate(info["parts"]):
        if part is not None and i != part:
            continue
        out = {"name": e["name"], "group": e.get("group"), "positions": b64(d[f"{i}_v"]), "indices": b64(d[f"{i}_f"]),
               "n_vertices": e["n_vertices"], "n_faces": e["n_faces"], "scalars": {}, "vectors": {}}
        for k in e["scalars"]:
            if fields is None or k in fields:
                out["scalars"][k] = b64(d[f"{i}_s_{k}"])
        for k in e["vectors"]:
            if fields is None or k in fields:
                out["vectors"][k] = b64(d[f"{i}_w_{k}"])
        parts.append(out)
    return {"parts": parts, "ranges": info["ranges"], "fields": info["fields"]}


# ------------------------------------------------------------------ streamlines
def write_streamlines(path: str, lines: list[dict]) -> None:
    if not lines:
        np.savez_compressed(path, points=np.zeros((0, 3), np.float32), speed=np.zeros(0, np.float32), offsets=np.zeros(1, np.int64))
        return
    pts = np.concatenate([np.asarray(l["points"], np.float32) for l in lines])
    spd = np.concatenate([np.asarray(l["speed"], np.float32) for l in lines])
    off = np.concatenate([[0], np.cumsum([len(l["points"]) for l in lines])]).astype(np.int64)
    np.savez_compressed(path, points=pts, speed=spd, offsets=off)


def streamlines_payload(lines_or_path) -> dict:
    if isinstance(lines_or_path, str):
        d = np.load(lines_or_path)
        pts, spd, off = d["points"], d["speed"], d["offsets"]
    else:
        lines = lines_or_path
        pts = np.concatenate([l["points"] for l in lines]).astype(np.float32) if lines else np.zeros((0, 3), np.float32)
        spd = np.concatenate([l["speed"] for l in lines]).astype(np.float32) if lines else np.zeros(0, np.float32)
        off = np.concatenate([[0], np.cumsum([len(l["points"]) for l in lines])]).astype(np.int64)
    return {"points": b64(pts.astype(np.float32)), "speed": b64(spd.astype(np.float32)), "offsets": b64(off.astype(np.uint32)),
            "n_lines": int(len(off) - 1), "speed_range": _range(spd)}


# ------------------------------------------------------------------ field grid
def slice_payload(grid, axis: int, position: float, names: list[str]) -> dict:
    sl = grid.slice(axis, position, names)
    a = [0, 1, 2]
    a.remove(axis)
    shp = [grid.shape[a[0]], grid.shape[a[1]]]
    return {"axis": axis, "plane": sl["plane"], "index": sl["index"], "position": sl["position"], "origin": sl["origin"],
            "dx": grid.dx, "shape": shp, "T": np.asarray(grid.T).tolist(),
            "fields": {k: b64(v.astype(np.float32)) for k, v in sl["fields"].items()},
            "ranges": {k: _range(grid.fields[k]) for k in sl["fields"]},
            "info": {k: FIELD_INFO.get(k, {"label": k}) for k in sl["fields"]}}


def arrows_payload(d: dict) -> dict:
    """Vector glyphs: body-frame points and velocity / U (float32), with the speed range for the colour map."""
    return {"points": b64(np.asarray(d["points"], np.float32).reshape(-1)), "vectors": b64(np.asarray(d["vectors"], np.float32).reshape(-1)),
            "speed": b64(np.asarray(d["speed"], np.float32)), "n": int(len(d["speed"])), "spacing": d["spacing"],
            "speed_range": _range(d["speed"])}


def volume_payload(grid, name: str, max_dim: int = 128) -> dict:
    v = grid.volume(name, max_dim)
    return {**{k: v[k] for k in ("name", "shape", "dx", "origin", "T")}, "data": b64(v["data"]), "range": _range(v["data"]),
            "info": FIELD_INFO.get(name, {"label": name})}


def grid_info(grid) -> dict:
    return {"shape": list(grid.shape), "dx": grid.dx, "origin": np.asarray(grid.origin).tolist(), "T": np.asarray(grid.T).tolist(),
            "fields": {k: {**FIELD_INFO.get(k, {"label": k}), "range": _range(v)} for k, v in grid.fields.items()},
            "source": grid.source, "notes": grid.notes, "reference_length": grid.L, "speed": grid.speed}


# ------------------------------------------------------------------ series
def write_series(path: str, series: dict) -> None:
    write_json_atomic(path, jsonable(series), indent=None)


def chart(title: str, x_label: str, y_label: str, series: list[dict], **kw) -> dict:
    """Small chart description stored in run.json (the UI and the report draw it)."""
    out = {"title": title, "x_label": x_label, "y_label": y_label,
           "series": [{"name": s["name"], "x": np.asarray(s["x"], float).tolist(), "y": np.asarray(s["y"], float).tolist()}
                      for s in series]}
    out.update(kw)
    return jsonable(out)
