"""Uniform metric records and adapters from each solver's native results.

A Metric is one number with its unit, uncertainty, preferred direction and
provenance (solver, fidelity, verified simulation vs estimate). Comparisons,
insights, reports and the UI all work on these records, so every number on
screen can say where it came from and how sure it is.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np


@dataclass
class Metric:
    name: str
    value: float
    unit: str = ""
    label: str = ""
    uncertainty: float | None = None  # 1-sigma absolute (statistical/numerical, as stated in `basis`)
    basis: str = ""  # what the uncertainty covers
    direction: str | None = None  # min | max | None (no preference)
    group: str = ""
    source: dict = field(default_factory=dict)  # solver, fidelity, run id
    verified: bool = True  # False for surrogate/ROM estimates

    def to_dict(self):
        return asdict(self)


def _m(out, name, value, unit="", label="", **kw):
    if value is None:
        return
    try:
        v = float(value)
    except (TypeError, ValueError):
        return
    if not np.isfinite(v):
        return
    out[name] = Metric(name, v, unit, label or name, **kw)


def _aero_group(out, p, g, src, label_suffix=""):
    sfx = f" ({label_suffix})" if label_suffix else ""
    basis = ("statistical (batch means)" if g.get("averaged", True)
             else "none: the run stopped in its start-up transient, before averaging began")
    _m(out, p + "Cd", g["Cd"], "", "Drag coefficient" + sfx, uncertainty=g.get("uncertainty_Cd"), basis=basis, direction="min",
       group="aero", source=src)
    _m(out, p + "Cl", g["Cl"], "", "Lift coefficient (negative = downforce)" + sfx, uncertainty=g.get("uncertainty_Cl"),
       basis=basis, direction="min", group="aero", source=src)
    _m(out, p + "CdA", g["CdA"], "m²", "Drag area" + sfx, direction="min", group="aero", source=src)
    _m(out, p + "drag_N", g["drag_N"], "N", "Drag force" + sfx, direction="min", group="aero", source=src)
    _m(out, p + "downforce_N", g["downforce_N"], "N", "Downforce" + sfx, direction="max", group="aero", source=src)
    _m(out, p + "aero_balance_front", g.get("aero_balance_front"), "", "Aero balance (front share)" + sfx, group="aero", source=src)
    _m(out, p + "L_over_D", g.get("efficiency_L_over_D"), "", "Aero efficiency (-L/D)" + sfx, direction="max", group="aero", source=src)
    _m(out, p + "drag_power_kW", g.get("drag_power_kW"), "kW", "Power to overcome drag" + sfx, direction="min", group="aero", source=src)


def aero_lbm(result, run_id: str = "", subject: str | None = None) -> dict:
    """Metrics from an LBMResult.

    One body: unprefixed names (Cd, drag_N, ...). Several bodies: each group is
    prefixed with its name ("lead.Cd"), and the subject total (``result.totals
    ["subject"]``, summed over the subject's groups) also carries the unprefixed
    names, so studies and comparisons can target ``drag_N`` whatever the scene.
    """
    out = {}
    src = {"solver": "LBM (Veltr)", "fidelity": result.meta.get("fidelity", ""), "run": run_id}
    totals = getattr(result, "totals", None) or {}
    if len(result.groups) == 1:
        _aero_group(out, "", next(iter(result.groups.values())), src)
    else:
        for gname, g in result.groups.items():
            _aero_group(out, f"{gname}.", g, src, gname)
        if "subject" in totals:
            _aero_group(out, "", totals["subject"], src, subject or "subject")
    meta = result.meta
    _m(out, "blockage_ratio", meta.get("blockage_ratio"), "", "Blockage ratio", group="numerics", source=src)
    conv = meta.get("convergence", {})
    _m(out, "relative_standard_error", conv.get("relative_standard_error"), "", "Relative standard error of Cd", group="numerics", source=src)
    return out


def aero_openfoam(forces: dict, summary: dict | None = None, run_id: str = "") -> dict:
    """Metrics from post.wall_forces (+ post.summarize_history for window statistics)."""
    out = {}
    src = {"solver": "OpenFOAM simpleFoam k-omega SST", "fidelity": "high", "run": run_id}
    summ = summary or {}

    def stat(k):
        s = summ.get(k)
        if not s:
            return forces.get(k), None
        return s["mean"], s.get("std")

    cd, cd_u = stat("Cd")
    cl, cl_u = stat("Cl")
    q, A = forces["dynamic_pressure"], forces["ref_area"]
    basis = "window oscillation (1 sd)" if summ else ""
    _m(out, "Cd", cd, "", "Drag coefficient", uncertainty=cd_u, basis=basis, direction="min", group="aero", source=src)
    _m(out, "Cl", cl, "", "Lift coefficient (negative = downforce)", uncertainty=cl_u, basis=basis, direction="min", group="aero", source=src)
    _m(out, "CdA", cd * A, "m²", "Drag area", direction="min", group="aero", source=src)
    _m(out, "drag_N", cd * q * A, "N", "Drag force", direction="min", group="aero", source=src)
    _m(out, "downforce_N", -cl * q * A, "N", "Downforce", direction="max", group="aero", source=src)
    if forces.get("Cl_front") is not None:
        clf, clf_u = stat("Cl_front")
        clr, clr_u = stat("Cl_rear")
        _m(out, "Cl_front", clf, "", "Front axle lift coefficient", uncertainty=clf_u, basis=basis, group="aero", source=src)
        _m(out, "Cl_rear", clr, "", "Rear axle lift coefficient", uncertainty=clr_u, basis=basis, group="aero", source=src)
        if abs(cl) > 1e-9:
            _m(out, "aero_balance_front", clf / cl, "", "Aero balance (front share)", group="aero", source=src)
    if abs(cd) > 1e-9:
        _m(out, "L_over_D", -cl / cd, "", "Aero efficiency (-L/D)", direction="max", group="aero", source=src)
    yp = forces.get("y_plus") or {}
    _m(out, "y_plus_mean", yp.get("area_mean"), "", "Area-mean y+", group="numerics", source=src)
    _m(out, "y_plus_log_fraction", yp.get("fraction_in_log_layer"), "", "Wall area with y+ in 30-300", group="numerics", source=src)
    for name, p in forces.get("parts", {}).items():
        _m(out, f"{name}.Cd", p["Cd"], "", f"{name}: drag coefficient contribution", direction="min", group="aero.parts", source=src)
        _m(out, f"{name}.Cl", p["Cl"], "", f"{name}: lift coefficient contribution", group="aero.parts", source=src)
    return out


def structural_static(result, materials: list | None = None, run_id: str = "", solver: str = "Veltr FEM (tet10)") -> dict:
    out = {}
    src = {"solver": solver, "run": run_id}
    s = result.summary
    _m(out, "max_displacement_mm", s.get("max_displacement", np.nan) * 1e3, "mm", "Maximum displacement", direction="min", group="structural", source=src)
    _m(out, "max_von_mises_MPa", s.get("max_von_mises", np.nan) / 1e6, "MPa", "Peak von Mises stress", direction="min", group="structural", source=src)
    _m(out, "min_safety_factor", s.get("min_safety_factor"), "", "Minimum safety factor", direction="max", group="structural", source=src)
    _m(out, "mass_kg", s.get("mass"), "kg", "Mass", direction="min", group="structural", source=src)
    return out


def modal(result, run_id: str = "") -> dict:
    out = {}
    src = {"solver": "Veltr FEM modal", "run": run_id}
    for i, f in enumerate(np.asarray(result.frequencies)[:6]):
        _m(out, f"f{i + 1}_Hz", f, "Hz", f"Mode {i + 1} frequency", group="modal", source=src)
    return out


def lap(result, run_id: str = "") -> dict:
    out = {}
    src = {"solver": "QSS lap simulation", "fidelity": "quasi-steady", "run": run_id}
    s = result.summary
    _m(out, "lap_time_s", s["lap_time"], "s", "Lap time", direction="min", group="vehicle", source=src)
    _m(out, "v_max_kmh", s["v_max"] * 3.6, "km/h", "Top speed on lap", direction="max", group="vehicle", source=src)
    _m(out, "v_min_kmh", s["v_min"] * 3.6, "km/h", "Slowest corner speed", direction="max", group="vehicle", source=src)
    _m(out, "ay_max_g", s["ay_max_g"], "g", "Peak lateral acceleration", direction="max", group="vehicle", source=src)
    _m(out, "full_throttle_fraction", s["full_throttle_fraction"], "", "Full-throttle time share", group="vehicle", source=src)
    _m(out, "drive_energy_kJ", s["drive_energy_kJ"], "kJ", "Drive energy per lap", direction="min", group="vehicle", source=src)
    return out


def as_dicts(metrics: dict) -> dict:
    return {k: m.to_dict() for k, m in metrics.items()}
