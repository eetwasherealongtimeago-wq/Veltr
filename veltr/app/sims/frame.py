"""Tube frame (space frame / tube chassis): joints, round tubes, fixed joints and joint loads, solved with beam
elements. The frame lives in the setup (``setup["frame"]``), not in a 3D model."""
from __future__ import annotations

import numpy as np

from ...analytics.metrics import Metric
from ..results import write_surface
from . import Param, RunOutput, SimType, equilibrium_check, register


def frame_materials(project, desc: dict) -> dict:
    """Material id -> material for every material the tubes name (project materials first, then the library)."""
    from ...materials import get as get_material
    out = {}
    for t in desc.get("tubes") or []:
        mid = t.get("material")
        if mid and mid not in out:
            try:
                out[mid] = project.data["materials"].get(mid) or get_material(mid)
            except KeyError:
                pass
    return out


def _desc(setup: dict, params: dict) -> dict:
    """The setup's frame, with tubes that name no material given the default material."""
    d = dict(setup.get("frame") or {})
    default = params.get("default_material") or ""
    d["tubes"] = [{**t, "material": t.get("material") or default} for t in d.get("tubes") or []]
    return d


def estimate(project, setup, p):
    from ...structural.tubeframe import build, check
    d = check(_desc(setup, p))
    mats = frame_materials(project, d)
    fr, _ = build(d, mats, p["elements_per_tube"])  # raises with the tube to fix (e.g. an unknown material)
    dofs = 6 * fr.n_nodes
    return {"elements": len(fr.members), "dofs": dofs, "memory_bytes": 5e7 + dofs * 2e4,
            "seconds": 0.5 + 2e-5 * dofs * (1 + p["buckling_modes"])}


def frame_run(rc) -> RunOutput:
    from ...structural.tubeframe import analyse, tube_surface
    p = rc.params
    d = _desc(rc.setup, p)
    res = analyse(d, frame_materials(rc.project, d), n_sub=p["elements_per_tube"], self_weight=p["self_weight"],
                  k_factor=p["effective_length_factor"], buckling_modes=p["buckling_modes"],
                  progress=lambda f, s: rc.progress(0.05 + 0.8 * f, s))
    rc.progress(0.9, "Writing results")
    src = {"solver": "Veltr beam solver (Timoshenko)", "run": rc.run["id"]}
    tubes = res["tubes"]
    metrics = {"mass_kg": Metric("mass_kg", res["model"]["mass_kg"], "kg", "Mass", direction="min", group="structural", source=src),
               "tube_length_m": Metric("tube_length_m", sum(t["length_mm"] for t in tubes) / 1e3, "m", "Total tube length",
                                       group="structural", source=src)}
    ctx = {"target_safety_factor": p["target_safety_factor"], "weight_sensitive": True}
    if "static" in res:
        worst = min(tubes, key=lambda t: t["safety_factor"])
        metrics["max_displacement_mm"] = Metric("max_displacement_mm", res["static"]["max_displacement_m"] * 1e3, "mm",
                                                "Maximum displacement", direction="min", group="structural", source=src)
        metrics["max_von_mises_MPa"] = Metric("max_von_mises_MPa", max(t["von_mises_MPa"] for t in tubes), "MPa",
                                              "Peak tube stress (von Mises)", direction="min", group="structural", source=src)
        metrics["min_safety_factor"] = Metric("min_safety_factor", worst["safety_factor"], "", f"Minimum safety factor ({worst['name']})",
                                              direction="max", group="structural", source=src)
        bf = [t["buckling_factor"] for t in tubes if t.get("buckling_factor") is not None]
        if bf:
            wb = min((t for t in tubes if t.get("buckling_factor") is not None), key=lambda t: t["buckling_factor"])
            metrics["min_tube_buckling_factor"] = Metric("min_tube_buckling_factor", wb["buckling_factor"], "",
                                                         f"Lowest tube buckling factor ({wb['name']}, Euler)", direction="max",
                                                         group="structural", source=src,
                                                         basis=f"pi^2 E I / (K L)^2 over compression, K = {p['effective_length_factor']:g}")
        lf = (res.get("buckling") or {}).get("load_factors")
        if lf:
            metrics["buckling_load_factor"] = Metric("buckling_load_factor", lf[0], "", "Frame buckling load factor",
                                                     direction="max", group="structural", source=src,
                                                     basis="linear eigenvalue buckling of the whole frame")
        cands = ([lf[0]] if lf else []) + bf
        if cands:
            ctx["buckling_factor"] = min(cands)
        mid = [(np.array([j["x"], j["y"], j["z"]])) for j in d["joints"] if j["name"] in (worst["a"], worst["b"])]
        if len(mid) == 2:
            ctx["max_stress_location"] = ((mid[0] + mid[1]) / 2).tolist()
    if "torsion" in res:
        tr = res["torsion"]
        metrics["torsional_stiffness"] = Metric("torsional_stiffness", tr["stiffness_Nm_per_deg"], "N·m/deg", "Torsional stiffness",
                                                direction="max", group="structural", source=src, basis="chassis torsion test")
        if tr.get("specific_stiffness"):
            metrics["specific_torsional_stiffness"] = Metric("specific_torsional_stiffness", tr["specific_stiffness"], "N·m/deg/kg",
                                                             "Torsional stiffness per kg", direction="max", group="structural", source=src)
        metrics["twist_deg"] = Metric("twist_deg", tr["twist_deg"], "deg", f"Twist at {tr['torque_Nm']:g} N·m", direction="min",
                                      group="structural", source=src)
    parts = tube_surface(res)
    surf = write_surface(rc.path("surface.npz"), parts)
    summary = {"model": res["model"], "tubes": tubes,
               **{k: res[k] for k in ("static", "buckling", "torsion") if k in res}}
    shown = "the torsion test" if res.get("display_case") == "torsion" else "the load case"
    default = "safety_factor" if "static" in res else "torsion_share"
    notes = list(res["notes"]) + [f"The 3D view shows the displacement of {shown}."]
    return RunOutput(metrics=metrics, summary=summary, assumptions=res["assumptions"], files=["surface.npz", "surface.json"],
                     insight_ctx=ctx, notes=notes,
                     viewport={"surface": "surface.npz", "fields": surf["fields"], "default_field": default, "deform": "displacement",
                               "tubes": True},
                     checks=equilibrium_check((res.get("static") or {}).get("equilibrium"), "load case" if "torsion" in res else "")
                     + equilibrium_check((res.get("torsion") or {}).get("equilibrium"), "torsion test"))


register(SimType(
    id="structural.frame", name="Tube frame (space frame)", category="structural", run=frame_run,
    solver="Veltr beam solver (Timoshenko beams, rigid joints)",
    description="Tube chassis and space frames from joints and round tubes: stress, safety factor, movement and buckling per "
                "tube under joint forces and moments, plus the chassis torsion test (N·m/deg and each tube's share of the "
                "twist). Joints and tubes can be imported from and exported to CSV.",
    params=[
        Param("elements_per_tube", 4, "Beam elements per tube", kind="int", min=1, max=32, group="Model",
              help="Each tube is split into this many beam elements. 4 resolves tube buckling to within 0.1 % of Euler."),
        Param("self_weight", False, "Include the tubes' own weight", kind="bool", group="Loads",
              help="Adds 1 g downwards (-z) on every tube to the joint loads."),
        Param("effective_length_factor", 1.0, "Buckling length factor K", min=0.5, max=2.5, group="Assessment",
              help="Tube buckling factor uses K x tube length: 1.0 = pinned ends (conservative for welded joints), "
                   "0.65-0.8 for joints held by stiff neighbours, 2.0 for a free end."),
        Param("buckling_modes", 3, "Frame buckling modes", kind="int", min=0, max=10, group="Assessment",
              help="Linear buckling of the whole frame under the load case (0 = skip)."),
        Param("target_safety_factor", 1.5, "Target safety factor", min=1.0, max=10, group="Assessment"),
        Param("default_material", "steel_4130_n", "Material for tubes without one", kind="text", group="Model", advanced=True),
    ],
    presets={"preview": {"elements_per_tube": 2, "buckling_modes": 1}, "standard": {"elements_per_tube": 4},
             "high": {"elements_per_tube": 8, "buckling_modes": 6}},
    preset_notes={"preview": "Two elements per tube: stresses and stiffness exact for joint loads; buckling up to 1.5 % high.",
                  "standard": "Cantilever tube within 0.1 % of beam theory and pinned column buckling within 0.5 % of Euler in "
                              "the test suite; torsion test matches the closed form.",
                  "high": "Eight elements per tube: smoother deformed shape and buckling modes."},
    estimate=estimate, resource="light", needs=(), insight_kinds=("structural",), version="1",
    validation="Cantilever tube vs PL³/3EI (within 1 %), pinned column vs Euler, torsion test vs closed form "
               "(tests/test_frame.py); beam element vs closed forms (tests/test_structural.py).",
    status="validated"))
