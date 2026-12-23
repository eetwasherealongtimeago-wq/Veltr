"""Structural and thermal analyses on volume meshes of model components.

Boundary conditions reference surface patches (CAD faces, or STL regions split
at sharp edges). Each patch selection also stores the patch's geometric
signature (centroid, normal, area), so after a model update or remesh the
selection is re-matched to the nearest equivalent patch instead of breaking.
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np

from ...analytics.metrics import Metric, modal, structural_static
from ...meshing.tet import SolidMesh
from ..paths import jsonable
from ..results import chart, write_surface
from . import Param, RunOutput, SimType, equilibrium_check, register, solver_check

# ------------------------------------------------------------------ mesh cache
MESH_PARAMS = ("element_size", "element_order", "size_min_fraction", "refinements")


def _components(project, setup) -> list[tuple[dict, object]]:
    mid = setup.get("model")
    if not mid:
        raise ValueError("choose the model (and components) to analyse")
    keys = setup.get("components")
    out = []
    for c, m in project.model_meshes(mid):
        if keys:
            if c["key"] in keys:
                out.append((c, m))
        elif c.get("visible", True) and c.get("closed", True):
            out.append((c, m))
    if not out:
        raise ValueError("no closed (watertight) components selected - repair the model or pick components")
    return out


def mesh_key(project, setup, p) -> str:
    comps = _components(project, setup)
    h = hashlib.sha256()
    h.update(project.model_hash(setup["model"]).encode())
    h.update(json.dumps([c["key"] for c, _ in comps]).encode())
    h.update(json.dumps(jsonable({k: p.get(k) for k in MESH_PARAMS}), sort_keys=True).encode())
    return h.hexdigest()[:16]


def save_solid_mesh(path: str, m: SolidMesh) -> None:
    np.savez_compressed(path, nodes=m.nodes, elements=m.elements, element_region=m.element_region,
                        boundary_faces=m.boundary_faces, boundary_face_region=m.boundary_face_region,
                        boundary_face_element=m.boundary_face_element, boundary_face_local=m.boundary_face_local,
                        region_names=np.array(m.region_names), patch_names=np.array(m.patch_names),
                        meta=np.array(json.dumps(jsonable(m.meta))))


def load_solid_mesh(path: str) -> SolidMesh:
    d = np.load(path, allow_pickle=False)
    return SolidMesh(d["nodes"], d["elements"], d["element_region"], [str(s) for s in d["region_names"]],
                     boundary_faces=d["boundary_faces"], boundary_face_region=d["boundary_face_region"],
                     boundary_face_element=d["boundary_face_element"], boundary_face_local=d["boundary_face_local"],
                     patch_names=[str(s) for s in d["patch_names"]], meta=json.loads(str(d["meta"])))


def prepare_mesh(project, setup, p, progress=None, threads: int = 0) -> tuple[SolidMesh, dict]:
    """Volume mesh for a setup, cached per model revision + mesh parameters."""
    from ...meshing.tet import gmsh_mesh
    comps = _components(project, setup)
    key = mesh_key(project, setup, p)
    d = os.path.join(project.model_dir(setup["model"]), "meshes")
    os.makedirs(d, exist_ok=True)
    fn = os.path.join(d, f"solid-{key}.npz")
    if os.path.exists(fn):
        m = load_solid_mesh(fn)
        return m, {"cached": True, "key": key, "path": fn}
    lo = np.min([mm.bounds[0] for _, mm in comps], axis=0)
    hi = np.max([mm.bounds[1] for _, mm in comps], axis=0)
    diag = float(np.linalg.norm(hi - lo))
    size = p.get("element_size") or diag / 30.0
    m = gmsh_mesh([(c["name"], mm) for c, mm in comps], size=size, order=p.get("element_order", 2),
                  size_min=size * p.get("size_min_fraction", 0.2), progress=progress, threads=threads,
                  refinements=p.get("refinements") or None)
    m.meta.update({"components": [c["key"] for c, _ in comps], "element_size": size})
    save_solid_mesh(fn, m)
    return m, {"cached": False, "key": key, "path": fn}


def patch_table(m: SolidMesh) -> list[dict]:
    F = m.boundary_faces[:, :3]
    P = m.nodes[F]
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]) * 0.5
    a = np.linalg.norm(n, axis=1)
    c = P.mean(axis=1)
    out = []
    reg = m.element_region[m.boundary_face_element]
    for pid in np.unique(m.boundary_face_region):
        s = m.boundary_face_region == pid
        A = float(a[s].sum())
        nn = n[s].sum(0)
        out.append({"id": int(pid), "name": m.patch_names[pid] if pid < len(m.patch_names) else f"patch{pid}",
                    "region": int(np.bincount(reg[s]).argmax()), "area": A,
                    "centroid": (c[s] * a[s, None]).sum(0) / max(A, 1e-300), "normal": nn / max(np.linalg.norm(nn), 1e-300),
                    "faces": int(s.sum())})
    return jsonable(out)


def remap_selection(sel: dict, table: list[dict]) -> dict:
    """Patch selections carry signatures; match them to the current patches (mesh may have changed)."""
    if sel.get("kind") != "patch" or not sel.get("signatures"):
        return sel
    ids = []
    diag = max(np.ptp(np.array([t["centroid"] for t in table]), axis=0).max(), 1e-9) if table else 1.0
    for sig in sel["signatures"]:
        best, score = None, np.inf
        for t in table:
            dc = np.linalg.norm(np.subtract(t["centroid"], sig["centroid"])) / diag
            dn = 1.0 - float(np.dot(t["normal"], sig["normal"]))
            da = abs(np.log(max(t["area"], 1e-12) / max(sig["area"], 1e-12)))
            s = dc * 4 + dn + 0.5 * da
            if s < score:
                best, score = t["id"], s
        if best is not None and score < 1.0:
            ids.append(best)
    if not ids:
        raise ValueError(f"selection '{sel.get('label', 'patch')}' no longer matches any surface of the updated model - reselect it")
    return {**sel, "ids": sorted(set(ids))}


def _remap_all(items, table):
    return [{**it, "selection": remap_selection(it["selection"], table)} for it in items or []]


# ------------------------------------------------------------------ helpers
def _materials(rc, m: SolidMesh):
    comps = {c["name"]: c for c, _ in _components(rc.project, rc.setup)}
    mats = []
    for rname in m.region_names:
        c = comps.get(rname)
        mats.append(rc.material((c or {}).get("material") or rc.params.get("default_material") or None))
    return mats


def _surface(m: SolidMesh, scalars: dict, vectors: dict | None = None, modes=None) -> list[dict]:
    s = m.surface_trimesh()
    ids = s.meta["node_ids"]
    # displacement components are named disp_* so they are not confused with flow velocity components
    rename = {"ux": "disp_x", "uy": "disp_y", "uz": "disp_z"}
    part = {"name": "solid", "vertices": s.vertices, "faces": s.faces,
            "scalars": {rename.get(k, k): np.asarray(v)[ids] for k, v in scalars.items()},
            "vectors": {k: np.asarray(v)[ids] for k, v in (vectors or {}).items()}}
    if modes is not None:
        for i, ph in enumerate(modes):
            part["vectors"][f"mode{i + 1}"] = np.asarray(ph)[ids]
    return [part]


def _mesh_quality(m: SolidMesh) -> dict:
    q = m.quality()
    q.pop("per_element", None)
    return q


def _mesh_params():
    return [
        Param("element_size", 0.0, "Element size (0 = auto)", "m", min=0, group="Mesh",
              help="Auto = 1/30 of the model diagonal. Halve it in a mesh study to check convergence."),
        Param("element_order", 2, "Element order", kind="choice", choices=[1, 2], group="Mesh",
              help="Quadratic (10-node) tetrahedra are strongly recommended for stress."),
        Param("size_min_fraction", 0.2, "Minimum size (fraction)", min=0.01, max=1, group="Mesh", advanced=True),
        Param("refinements", [], "Local refinements", kind="json", group="Mesh", advanced=True,
              help='[{"type": "sphere", "center": [x,y,z], "radius": r, "size": h}]'),
        Param("default_material", "", "Material for unassigned components", kind="text", group="Materials", advanced=True),
    ]


MESH_PRESETS = {"preview": {"element_order": 1}, "standard": {"element_order": 2}, "high": {"element_order": 2, "size_min_fraction": 0.1}}


def _mesh_estimate(project, setup, p):
    comps = _components(project, setup)
    vol = sum(abs(mm.mass_properties().volume) for _, mm in comps if hasattr(mm, "mass_properties"))
    lo = np.min([mm.bounds[0] for _, mm in comps], axis=0)
    hi = np.max([mm.bounds[1] for _, mm in comps], axis=0)
    h = p.get("element_size") or float(np.linalg.norm(hi - lo)) / 30.0
    n_el = max(vol / (h ** 3 / 6.0 * 0.7), 1000) if vol else 50_000
    nodes = n_el * (1.4 if p.get("element_order", 2) == 2 else 0.2)
    dof = 3 * nodes
    return {"elements": int(n_el), "dofs": int(dof), "memory_bytes": dof * 2.5e3 * (1 if dof < 1e6 else 1.5),
            "seconds": 5 + dof ** 1.3 * 2e-6}


def _stage(rc, start: float, span: float):
    """Progress callback for a solve that runs from start to start + span of the run; stops it when cancelled."""
    def cb(frac: float, msg: str | None = None):
        rc.progress(start + span * frac, msg)
        if rc.cancelled():
            from ..jobs import Cancelled
            raise Cancelled()
    return cb


def _solver_notes(res) -> list[str]:
    note = (res.summary.get("solver") or {}).get("note")
    return [note] if note else []


# ------------------------------------------------------------------ static
def static_run(rc) -> RunOutput:
    from ...structural.fatigue import miner_life, rainflow, sn_curve_for, signed_von_mises
    from ...structural.solid import SolidModel
    p = rc.params
    rc.progress(0.02, "Meshing")
    m, minfo = prepare_mesh(rc.project, rc.setup, p, progress=lambda f, s: rc.progress(0.02 + 0.3 * f, s), threads=rc.threads)
    table = patch_table(m)
    mats = _materials(rc, m)
    model = SolidModel(m, mats)
    supports = _remap_all(rc.setup.get("supports"), table)
    loads = _remap_all(rc.setup.get("loads"), table)
    if not supports:
        raise ValueError("add supports (fixed faces) so the part cannot move as a rigid body")
    if not loads:
        raise ValueError("add at least one load")
    res = model.solve_static(supports, loads, progress=_stage(rc, 0.35, 0.55))
    rc.progress(0.92, "Post-processing")
    fields = res.fields()
    metrics = structural_static(res, mats, rc.run["id"])
    src = {"solver": "Veltr FEM (tet10)" if m.order == 2 else "Veltr FEM (tet4)", "run": rc.run["id"]}
    ctx = {"von_mises": res.von_mises, "max_stress_location": res.summary.get("max_von_mises_at"),
           "target_safety_factor": p["target_safety_factor"]}
    summary = {**res.summary, "mesh": {**m.summary(), **minfo, "quality": _mesh_quality(m)}}
    # torsional stiffness probe (chassis torsion test): two points across the axle + applied torque
    tp = p.get("torsion_probe") or {}
    if tp.get("left") and tp.get("right") and tp.get("torque_Nm"):
        a, b = np.asarray(tp["left"], float), np.asarray(tp["right"], float)
        ia = int(np.argmin(np.linalg.norm(m.nodes - a, axis=1)))
        ib = int(np.argmin(np.linalg.norm(m.nodes - b, axis=1)))
        dz = res.displacement[ia, 2] - res.displacement[ib, 2]
        span = float(np.linalg.norm(m.nodes[ia, :2] - m.nodes[ib, :2]))
        ang = np.degrees(np.arctan2(abs(dz), span))
        if ang > 0:
            metrics["torsional_stiffness"] = Metric("torsional_stiffness", tp["torque_Nm"] / ang, "N·m/deg", "Torsional stiffness",
                                                    direction="max", group="structural", source=src)
            summary["torsion"] = {"twist_deg": ang, "span_m": span}
    # fatigue (proportional loading): load-factor history -> rainflow -> Miner damage at every node
    fat = p.get("fatigue") or {}
    if fat.get("enabled"):
        hist = fat.get("history") or [-1.0, 1.0]
        cyc = rainflow(np.asarray(hist, float))
        svm = signed_von_mises(res.stress)
        life = np.full(m.n_nodes, np.inf)
        reg_nodes = [np.unique(m.elements[m.element_region == r].ravel()) for r in range(len(mats))]
        curves = []
        for r, mat in enumerate(mats):
            if not mat.get("uts"):
                continue
            sn = sn_curve_for(mat)
            curves.append({"material": mat.get("name"), **sn.to_dict()})
            ids = reg_nodes[r]
            L = miner_life(cyc, sn, svm[ids], mat["uts"], fat.get("mean_correction", "goodman"))["repeats_to_failure"]
            life[ids] = np.minimum(life[ids], L)
        fields["fatigue_life"] = np.log10(np.minimum(life, 1e15))
        lmin = float(np.min(life))
        metrics["fatigue_life_repeats"] = Metric("fatigue_life_repeats", lmin, "repeats", "Fatigue life (history repeats)",
                                                 direction="max", group="structural", source=src, basis="S-N + Miner; scatter 3-10x")
        ctx.update({"fatigue_life_cycles": lmin, "target_life_cycles": fat.get("target_repeats", 1e6)})
        summary["fatigue"] = {"cycles": [list(c) for c in cyc], "sn_curves": curves}
    surf = write_surface(rc.path("surface.npz"), _surface(m, fields, {"displacement": res.displacement}))
    assumptions = list(res.assumptions) + [f"Volume mesh from the tessellated surface; element size {m.meta.get('element_size', 0):.4g} m."]
    return RunOutput(metrics=metrics, summary=summary, assumptions=assumptions, files=["surface.npz", "surface.json"],
                     insight_ctx=ctx, viewport={"surface": "surface.npz", "fields": surf["fields"], "default_field": "von_mises",
                                                "deform": "displacement"}, notes=_solver_notes(res),
                     checks=solver_check(res.summary.get("solver")) + equilibrium_check(res.summary.get("equilibrium")))


register(SimType(
    id="structural.static", name="Linear static stress", category="structural", run=static_run, solver="Veltr FEM (quadratic tetrahedra)",
    description="Stress, strain, displacement and safety factor under static loads; optional torsional-stiffness probe and "
                "fatigue life from a load history. Supports isotropic and orthotropic/composite materials and thermal loads.",
    params=_mesh_params() + [
        Param("target_safety_factor", 1.5, "Target safety factor", min=1.0, max=10, group="Assessment"),
        Param("torsion_probe", {}, "Torsion probe", kind="json", group="Assessment", advanced=True,
              help='{"left": [x,y,z], "right": [x,y,z], "torque_Nm": 1000} - reports N·m/deg'),
        Param("fatigue", {"enabled": False, "history": [-1, 1], "target_repeats": 1e6, "mean_correction": "goodman"}, "Fatigue",
              kind="json", group="Assessment", advanced=True,
              help="Load-factor history applied to the static result (proportional loading)."),
    ],
    presets=MESH_PRESETS,
    preset_notes={"preview": "Linear tetrahedra: stiff and stress-poor - trends only.",
                  "standard": "Quadratic tetrahedra; cantilever tip deflection and root stress within 1% of beam theory in the test suite.",
                  "high": "Finer minimum size near features; check peak stresses with a mesh study."},
    estimate=_mesh_estimate, resource="heavy", needs=("model",), insight_kinds=("structural",), version="1",
    available=lambda: (bool(__import__("veltr.geometry.io", fromlist=["gmsh_available"]).gmsh_available()),
                       "gmsh is not installed (pip install gmsh)"),
    validation="Cantilever deflection/stress vs Timoshenko beam (1%), reaction balance, CalculiX cross-check when installed (tests/test_structural.py).",
    status="validated"))


# ------------------------------------------------------------------ modal
def modal_run(rc) -> RunOutput:
    from ...structural.solid import SolidModel
    p = rc.params
    m, minfo = prepare_mesh(rc.project, rc.setup, p, progress=lambda f, s: rc.progress(0.02 + 0.3 * f, s), threads=rc.threads)
    table = patch_table(m)
    mats = _materials(rc, m)
    model = SolidModel(m, mats)
    supports = _remap_all(rc.setup.get("supports"), table)
    res = model.solve_modal(supports, n_modes=p["n_modes"], progress=lambda f, s: rc.progress(0.35 + 0.6 * f, s))
    metrics = modal(res, rc.run["id"])
    shapes = np.asarray(res.shapes)
    norm = np.max(np.linalg.norm(shapes, axis=2), axis=1, keepdims=True)[:, :, None]
    shapes = shapes / np.maximum(norm, 1e-300)
    disp_mag = {f"mode{i + 1}_magnitude": np.linalg.norm(shapes[i], axis=1) for i in range(len(shapes))}
    surf = write_surface(rc.path("surface.npz"), _surface(m, disp_mag, modes=shapes))
    charts = {"modes": chart("Natural frequencies", "Mode", "Frequency (Hz)",
                             [{"name": "Frequency", "x": list(range(1, len(res.frequencies) + 1)), "y": res.frequencies}], kind="bar")}
    return RunOutput(metrics=metrics, summary={**res.summary, "participation": res.participation, "mesh": {**m.summary(), **minfo}},
                     assumptions=list(res.assumptions) + ([] if supports else ["Free-free: the first six (rigid-body) modes are skipped."]),
                     files=["surface.npz", "surface.json"], charts=charts, insight_ctx={},
                     viewport={"surface": "surface.npz", "fields": surf["fields"], "default_field": "mode1_magnitude", "modes": len(shapes)})


register(SimType(
    id="structural.modal", name="Modal (natural frequencies)", category="structural", run=modal_run, solver="Veltr FEM + Lanczos (ARPACK)",
    description="Natural frequencies, mode shapes and effective modal mass; flags modes inside typical vehicle excitation bands.",
    params=_mesh_params() + [Param("n_modes", 8, "Number of modes", kind="int", min=1, max=60)],
    presets=MESH_PRESETS, preset_notes={"standard": "Cantilever bending modes within 1% of Euler-Bernoulli in the test suite."},
    estimate=_mesh_estimate, resource="heavy", needs=("model",), insight_kinds=("structural",), version="1",
    validation="First two cantilever bending modes vs Euler-Bernoulli within 1% (tests/test_structural.py).", status="validated"))


# ------------------------------------------------------------------ buckling
def buckling_run(rc) -> RunOutput:
    from ...structural.solid import SolidModel
    p = rc.params
    m, minfo = prepare_mesh(rc.project, rc.setup, p, progress=lambda f, s: rc.progress(0.02 + 0.3 * f, s), threads=rc.threads)
    table = patch_table(m)
    mats = _materials(rc, m)
    model = SolidModel(m, mats)
    res = model.solve_buckling(_remap_all(rc.setup.get("supports"), table), _remap_all(rc.setup.get("loads"), table),
                               n_modes=p["n_modes"], progress=lambda f, s: rc.progress(0.35 + 0.6 * f, s))
    lf = np.asarray(res.load_factors)
    src = {"solver": "Veltr FEM linear buckling", "run": rc.run["id"]}
    metrics = {f"buckling_factor_{i + 1}": Metric(f"buckling_factor_{i + 1}", float(v), "", f"Buckling load factor {i + 1}",
                                                  direction="max", group="structural", source=src) for i, v in enumerate(lf)}
    shapes = np.asarray(res.shapes)
    surf = write_surface(rc.path("surface.npz"), _surface(m, {f"mode{i + 1}_magnitude": np.linalg.norm(s, axis=1) for i, s in enumerate(shapes)},
                                                          modes=shapes))
    pre = res.summary.get("prestress") or {}
    return RunOutput(metrics=metrics, summary={**res.summary, "mesh": {**m.summary(), **minfo}}, assumptions=list(res.assumptions),
                     files=["surface.npz", "surface.json"], insight_ctx={"buckling_factor": float(lf[0]) if len(lf) else None},
                     viewport={"surface": "surface.npz", "fields": surf["fields"], "default_field": "mode1_magnitude", "modes": len(shapes)},
                     checks=solver_check(pre.get("solver"), "load case") + equilibrium_check(pre.get("equilibrium"), "load case"))


register(SimType(
    id="structural.buckling", name="Linear buckling", category="structural", run=buckling_run, solver="Veltr FEM (geometric stiffness eigenproblem)",
    description="Load factors at which slender or thin-walled parts buckle under the applied loads, with buckled shapes.",
    params=_mesh_params() + [Param("n_modes", 4, "Number of modes", kind="int", min=1, max=20)],
    presets=MESH_PRESETS, preset_notes={"standard": "Euler column within 1% in the test suite; real collapse loads are lower (imperfections)."},
    estimate=_mesh_estimate, resource="heavy", needs=("model",), insight_kinds=("structural",), version="1",
    validation="Fixed-free Euler column vs closed form within 1% (tests/test_structural.py).", status="validated"))


# ------------------------------------------------------------------ thermal
def _thermal_bcs(rc, table):
    """Setup thermal BCs (temperatures in °C) -> solver BCs (kelvin), selections remapped to the current mesh."""
    bcs = []
    for b in rc.setup.get("thermal_bcs") or []:
        b = dict(b)
        if "selection" in b:
            b["selection"] = remap_selection(b["selection"], table)
        # setups store temperatures in °C (as the UI shows them); the solver works in kelvin
        if b["type"] == "temperature":
            b["value"] = float(b["value"]) + 273.15
        for k in ("t_inf", "t_amb"):
            if k in b:
                b[k] = float(b[k]) + 273.15
        bcs.append(b)
    if not bcs:
        raise ValueError("add thermal boundary conditions (temperature, heat flux/power, convection or radiation)")
    return bcs


def thermal_run(rc) -> RunOutput:
    from ...thermal.conduction import ThermalModel
    p = rc.params
    m, minfo = prepare_mesh(rc.project, rc.setup, p, progress=lambda f, s: rc.progress(0.02 + 0.25 * f, s), threads=rc.threads)
    table = patch_table(m)
    mats = _materials(rc, m)
    tm = ThermalModel(m, mats)
    bcs = _thermal_bcs(rc, table)
    t_init = p["initial_temperature_c"] + 273.15
    transient = p["mode"] == "transient"
    if transient:
        res = tm.solve_transient(bcs, p["end_time_s"], t_init=t_init, tol=p["step_tolerance_K"], rel_tol=p["step_rel_tolerance"],
                                 n_snapshots=p["snapshots"],
                                 probes=rc.setup.get("probes") or None, progress=lambda f, s: rc.progress(0.3 + 0.6 * f, s),
                                 cancel=rc.cancelled)
    else:
        res = tm.solve_steady(bcs, t_init=t_init, progress=lambda f, s: rc.progress(0.3 + 0.6 * f, s))
    T = np.asarray(res.temperature)
    Tpk = np.asarray(res.peak) if transient and res.peak is not None else T
    src = {"solver": "Veltr FEM heat conduction", "run": rc.run["id"]}
    metrics = {"max_temperature_C": Metric("max_temperature_C", float(Tpk.max() - 273.15), "°C",
                                           "Peak temperature (over time)" if transient else "Maximum temperature", direction="min",
                                           group="thermal", source=src),
               "min_temperature_C": Metric("min_temperature_C", float(T.min() - 273.15), "°C",
                                           "Minimum temperature at the end" if transient else "Minimum temperature", group="thermal", source=src)}
    if transient:
        metrics["final_max_temperature_C"] = Metric("final_max_temperature_C", float(T.max() - 273.15), "°C", "Maximum temperature at the end",
                                                    direction="min", group="thermal", source=src)
    for k, v in (res.summary.get("heat_balance") or {}).items():
        metrics[f"heat_{k}"] = Metric(f"heat_{k}", float(v), "W", f"Heat leaving through {k}", group="thermal", source=src)
    limits = [mat["t_max"] for mat in mats if mat.get("t_max")]  # K
    ctx = {"max_temperature": float(Tpk.max()), "temperature_limit": min(limits) if limits else None}
    fields = {"temperature": T - 273.15}
    if transient:
        fields["peak_temperature"] = Tpk - 273.15
    charts = {}
    if transient and res.times is not None and res.history is not None:
        H = np.asarray(res.history)
        charts["history"] = chart("Temperature vs time", "Time (s)", "Temperature (°C)",
                                  [{"name": "Maximum", "x": res.times, "y": H.max(1) - 273.15},
                                   {"name": "Mean", "x": res.times, "y": H.mean(1) - 273.15}])
        pt = np.asarray((res.probes or {}).get("t", []), float)
        every = max(1, len(pt) // 2000)
        for name, vals in (res.probes or {}).items():
            if name == "t":
                continue
            charts.setdefault("probes", chart("Probe temperatures", "Time (s)", "Temperature (°C)", []))["series"].append(
                {"name": name, "x": pt[::every].tolist(), "y": (np.asarray(vals, float)[::every] - 273.15).tolist()})
        # time-resolved surface animation: keep a bounded number of frames
        s = m.surface_trimesh()
        ids = s.meta["node_ids"]
        np.savez_compressed(rc.path("frames.npz"), times=np.asarray(res.times, np.float32), T=(H[:, ids] - 273.15).astype(np.float16))
    surf = write_surface(rc.path("surface.npz"), _surface(m, fields))
    files = ["surface.npz", "surface.json"] + (["frames.npz"] if transient else [])
    np.save(rc.path("temperature.npy"), T.astype(np.float32))
    files.append("temperature.npy")
    return RunOutput(metrics=metrics, summary={**res.summary, "mesh": {**m.summary(), **minfo}}, assumptions=list(res.assumptions),
                     files=files, charts=charts, insight_ctx=ctx,
                     viewport={"surface": "surface.npz", "fields": surf["fields"], "default_field": "temperature",
                               **({"frames": "frames.npz"} if transient else {})})


register(SimType(
    id="thermal.conduction", name="Heat transfer (conduction, convection, radiation)", category="thermal", run=thermal_run,
    solver="Veltr FEM heat conduction (BE + Richardson, Newton radiation)",
    description="Steady or transient temperatures in solids: brake discs, battery modules, heat sinks, engine parts. Convection "
                "coefficients come from correlations, the thermal ROMs or a CFD run.",
    params=_mesh_params() + [
        Param("mode", "steady", "Analysis", kind="choice", choices=["steady", "transient"]),
        Param("initial_temperature_c", 20.0, "Initial / reference temperature", "°C"),
        Param("end_time_s", 600.0, "End time", "s", min=0.001, group="Transient"),
        Param("step_tolerance_K", 0.05, "Time-step error tolerance", "K", min=1e-4, max=5, group="Transient", advanced=True),
        Param("step_rel_tolerance", 1e-3, "…or fraction of the temperature range", min=0, max=0.05, group="Transient", advanced=True,
              help="Each step's error may be this fraction of the temperature range reached so far, if larger than the K tolerance."),
        Param("snapshots", 60, "Stored frames", kind="int", min=2, max=500, group="Transient", advanced=True),
    ],
    presets={"preview": {"element_order": 1, "step_tolerance_K": 0.5, "step_rel_tolerance": 5e-3},
             "standard": {"element_order": 2, "step_tolerance_K": 0.05, "step_rel_tolerance": 1e-3},
             "high": {"element_order": 2, "size_min_fraction": 0.1, "step_tolerance_K": 0.01, "step_rel_tolerance": 2e-4}},
    preset_notes={"standard": "Fin, lumped-capacitance, radiation-equilibrium and radiative-cooling references reproduced in the test suite; "
                              "adaptive steps hold each step's error below 0.05 K or 0.1% of the temperature range."},
    estimate=_mesh_estimate, resource="heavy", needs=("model",), insight_kinds=("thermal",), version="1",
    validation="Fin with adiabatic tip (<0.1 K), lumped-capacitance transient (<0.05 K), radiation equilibrium (0.2%), "
               "nonlinear radiative + convective cooling vs ODE (0.5 K) (tests/test_thermal.py).", status="validated"))


# ------------------------------------------------------------------ thermal -> structural
def thermostructural_run(rc) -> RunOutput:
    from ...structural.solid import SolidModel
    from ...thermal.conduction import ThermalModel
    p = rc.params
    m, minfo = prepare_mesh(rc.project, rc.setup, p, progress=lambda f, s: rc.progress(0.02 + 0.2 * f, s), threads=rc.threads)
    table = patch_table(m)
    mats = _materials(rc, m)
    rc.progress(0.25, "Thermal solution")
    th = ThermalModel(m, mats).solve_steady(_thermal_bcs(rc, table), t_init=p["reference_temperature_c"] + 273.15)
    rc.progress(0.55, "Structural solution with thermal strain")
    model = SolidModel(m, mats)
    res = model.solve_static(_remap_all(rc.setup.get("supports"), table), _remap_all(rc.setup.get("loads"), table),
                             temperature=th.temperature, t_ref=p["reference_temperature_c"] + 273.15,
                             progress=_stage(rc, 0.55, 0.4))
    metrics = structural_static(res, mats, rc.run["id"])
    metrics["max_temperature_C"] = Metric("max_temperature_C", float(th.temperature.max() - 273.15), "°C", "Maximum temperature",
                                          group="thermal", source={"solver": "Veltr FEM", "run": rc.run["id"]})
    fields = {**res.fields(), "temperature": th.temperature - 273.15}
    surf = write_surface(rc.path("surface.npz"), _surface(m, fields, {"displacement": res.displacement}))
    return RunOutput(metrics=metrics, summary={**res.summary, "thermal": th.summary, "mesh": {**m.summary(), **minfo}},
                     assumptions=list(res.assumptions) + list(th.assumptions) + ["One-way coupling: deformation does not change the heat flow."],
                     files=["surface.npz", "surface.json"],
                     insight_ctx={"von_mises": res.von_mises, "max_stress_location": res.summary.get("max_von_mises_at")},
                     viewport={"surface": "surface.npz", "fields": surf["fields"], "default_field": "von_mises", "deform": "displacement"},
                     notes=_solver_notes(res),
                     checks=solver_check(res.summary.get("solver")) + equilibrium_check(res.summary.get("equilibrium")))


register(SimType(
    id="multiphysics.thermal_stress", name="Thermal stress (thermal → structural)", category="multiphysics", run=thermostructural_run,
    solver="Veltr FEM (sequential coupling)",
    description="Steady temperature field followed by a static stress analysis including thermal expansion.",
    params=_mesh_params() + [Param("reference_temperature_c", 20.0, "Stress-free temperature", "°C")],
    presets=MESH_PRESETS, preset_notes={"standard": "Free thermal expansion is stress-free with exact elongation in the test suite."},
    estimate=_mesh_estimate, resource="heavy", needs=("model",), insight_kinds=("structural", "thermal"), version="1",
    validation="Unconstrained thermal expansion: zero stress, exact elongation (tests/test_structural.py).", status="validated"))
