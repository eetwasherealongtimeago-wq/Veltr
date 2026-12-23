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
# Thin walls get elements no larger than their thickness divided by this: 4 thicknesses. On cantilever sheets 1 to 4 mm
# thick that is within 0.6 % (deflection and peak stress) of elements no larger than the wall, on a half to a tenth of
# the unknowns (tests/test_mesh_sizing.py).
WALL_LAYERS = 0.25
MESH_PARAMS = ("element_size", "element_order", "size_min_fraction", "wall_layers", "refinements")
MESHER = "3"  # mesher version, in the mesh cache key: 2 = Veltr's sizing of tessellated parts, 3 = their own patches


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
    h.update(MESHER.encode())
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


def _mesh_sizes(comps, p) -> tuple[float, float]:
    """(maximum, minimum) element size of a setup's volume mesh; the maximum defaults to 1/30 of the parts' diagonal."""
    lo = np.min([mm.bounds[0] for _, mm in comps], axis=0)
    hi = np.max([mm.bounds[1] for _, mm in comps], axis=0)
    diag = float(np.linalg.norm(hi - lo))
    size = p.get("element_size") or diag / 30.0
    return size, size * p.get("size_min_fraction", 0.2)


def _mesh_path(project, setup, p) -> str:
    return os.path.join(project.model_dir(setup["model"]), "meshes", f"solid-{mesh_key(project, setup, p)}.npz")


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
    size, size_min = _mesh_sizes(comps, p)
    m = gmsh_mesh([(c["name"], mm) for c, mm in comps], size=size, order=p.get("element_order", 2),
                  size_min=size_min, progress=progress, threads=threads,
                  refinements=p.get("refinements") or None, wall_layers=p.get("wall_layers", WALL_LAYERS))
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
def _material_problems(project, setup, p) -> list[str]:
    """Parts without a material, or with one Veltr does not know: found before the run is queued, not after meshing."""
    from ...materials import get as get_material
    default = p.get("default_material") or None
    mid = setup.get("model")
    if not mid or mid not in project.data["models"]:
        return []  # the estimate says what is missing
    keys = setup.get("components")
    comps = [c for c in project.data["models"][mid]["components"]
             if (c["key"] in keys if keys else c.get("visible", True) and c.get("closed", True))]
    missing, unknown = [], []
    for c in comps:
        mid = c.get("material") or default
        if not mid:
            missing.append(c["name"])
            continue
        if mid not in project.data["materials"]:
            try:
                get_material(mid)
            except KeyError:
                unknown.append(f"{c['name']} ({mid})")

    def names(xs):
        return ", ".join(xs[:6]) + (f" and {len(xs) - 6} more" if len(xs) > 6 else "")
    out = []
    if missing:
        out.append(f"No material is assigned to {names(missing)}. Assign one in Model > Materials, or set 'Material "
                   "for unassigned components' in this setup's Materials settings.")
    if unknown:
        out.append(f"Unknown material for {names(unknown)}: choose one from the library in Model > Materials.")
    return out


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
        Param("wall_layers", WALL_LAYERS, "Elements per thin-wall thickness", min=0, max=4, group="Mesh", advanced=True,
              help="Walls thinner than the element size get elements no larger than their thickness divided by this "
                   "(never below the minimum size). 0.25: up to 4 wall thicknesses, within about 0.6 % of finer meshes "
                   "on thin sheets. 1: no larger than the wall, to check convergence (several times the unknowns). "
                   "0: off, the element size everywhere."),
        Param("refinements", [], "Local refinements", kind="json", group="Mesh", advanced=True,
              help='[{"type": "sphere", "center": [x,y,z], "radius": r, "size": h}]'),
        Param("default_material", "", "Material for unassigned components", kind="text", group="Materials", advanced=True),
    ]


MESH_PRESETS = {"preview": {"element_order": 1}, "standard": {"element_order": 2}, "high": {"element_order": 2, "size_min_fraction": 0.1}}


# ------------------------------------------------------------------ run estimate
# Element counts: a volume mesh follows its surface mesh. Gmsh sizes the surface by curvature, which on a
# triangulated (STL or tessellated STEP) part refines towards the minimum size; a thin wall gets one or two
# elements through its thickness whatever the element size. So the count is predicted from the surface mesh the
# run makes first, and the volume:
#     n_tets = cbrt((1.5 n_surface)^3 + (V / (0.236 h^3))^3),  h = min(sqrt(A / (0.433 n_surface)), element size)
# (a single layer under a thin wall; Delaunay tets of size h in bulk). Checked against the real mesh on twelve
# parts (tube T-joint, tube, 2 and 4 mm plates, bracket, cylinders, box, thick tube, coarse and fine STL): within
# 17 %.
# Nodes: 1.32 n_tets + n_surface (quadratic), n_tets / 6 + n_surface / 4.5 (linear), within 3 %.
# Times and memory were measured on a 4-core PC: SuperLU, pyamg and the whole run.
PROBE_MAX_TRIANGLES = 80_000  # larger inputs take too long to surface-mesh for an estimate: geometric rule instead
_probes: dict[str, dict] = {}


def _surface_probe(project, setup, p, comps, size, size_min) -> dict | None:
    """Surface triangles per component, from the same surface mesh the run makes first (cached per mesh)."""
    import time

    from ...meshing.tet import surface_mesh_counts
    key = mesh_key(project, setup, p)
    if key in _probes:
        return _probes[key]
    if sum(mm.n_faces for _, mm in comps) > PROBE_MAX_TRIANGLES:
        return None
    t0 = time.time()
    try:
        counts = surface_mesh_counts([(c["name"], mm) for c, mm in comps], size=size, size_min=size_min,
                                     refinements=p.get("refinements") or None, wall_layers=p.get("wall_layers", WALL_LAYERS))
    except Exception:
        return None
    if counts is None or len(counts) != len(comps):  # Gmsh busy with a run, or one file holding several solids
        return None
    if len(_probes) > 64:
        _probes.clear()
    _probes[key] = {"counts": counts, "seconds": time.time() - t0}
    return _probes[key]


def _surface_count_rule(mm, size: float, size_min: float, wall_layers: float) -> float:
    """Surface triangles when no surface mesh is made: each input triangle's area over the area of a mesh triangle of
    the size the mesher will use there (the element size, finer on curved surfaces and thin walls:
    veltr.meshing.sizing)."""
    from ...meshing.sizing import face_sizes
    F = mm.faces if mm.signed_volume >= 0 else mm.faces[:, ::-1]
    h = face_sizes(mm.vertices, F, size, size_min, layers=wall_layers)
    a = 0.5 * np.linalg.norm(np.cross(mm.vertices[mm.faces[:, 1]] - mm.vertices[mm.faces[:, 0]],
                                      mm.vertices[mm.faces[:, 2]] - mm.vertices[mm.faces[:, 0]]), axis=1)
    return float((a / (0.433 * h ** 2)).sum())


def _direct_cost(n: int, thin: bool) -> tuple[float, float]:
    """(seconds, bytes) of a SuperLU solve of n unknowns (veltr.structural.solid.direct_cost)."""
    from ...structural.solid import direct_cost
    return direct_cost(n, thin)


def _solve_cost(n: int, thin: bool, one_layer: bool | None = None) -> tuple[float, float, str]:
    """(seconds, bytes, solver) of the static solve the run will use (linear_solve's automatic choice, which factorises
    walls one element thick, `one_layer`, while that fits in memory)."""
    from ...structural.solid import auto_method
    if auto_method(n, thin if one_layer is None else one_layer) == "direct":
        sec, mem = _direct_cost(n, thin)
        return sec, mem, "direct (SuperLU)"
    try:
        import pyamg  # noqa: F401
    except ImportError:
        return (1.2e-3 if thin else 6e-4) * n, 3.5e3 * n, "Jacobi-CG (pyamg is not installed)"
    # 287k unknowns of a 1.6 mm tube joint: 86 s; 313k of a box: 59 s; 503k of a thick tube: 75 s; 5.5 kB each
    return (3e-4 if thin else 1.5e-4) * n, 5.5e3 * n, "multigrid (pyamg)"


def _mesh_estimate(project, setup, p):
    comps = _components(project, setup)
    order = p.get("element_order", 2)
    size, size_min = _mesh_sizes(comps, p)
    vols = [abs(float(mm.volume)) for _, mm in comps]
    areas = [float(mm.area) for _, mm in comps]
    wall = 2 * sum(vols) / max(sum(areas), 1e-30)  # thickness of a wall with this volume and surface
    fn = _mesh_path(project, setup, p)
    mesh_s, basis = 0.0, None
    if os.path.exists(fn):  # meshed already (the run reuses it): exact counts
        with np.load(fn, allow_pickle=False) as d:
            n_el, nodes, n_surf = len(d["elements"]), len(d["nodes"]), len(d["boundary_faces"])
        basis = "Element count from this setup's mesh."
    else:
        probe = _surface_probe(project, setup, p, comps, size, size_min)
        if probe:
            n_surf_i = probe["counts"]
            mesh_s = probe["seconds"]
            basis = "Element count predicted from a surface mesh of the parts (the run's first meshing step); within about 20 %."
        else:
            n_surf_i = [_surface_count_rule(mm, size, size_min, p.get("wall_layers", WALL_LAYERS)) for _, mm in comps]
            mesh_s = 1e-4 * sum(mm.n_faces for _, mm in comps)
            basis = ("Element count from the part's volume, surfaces and wall thickness (rough: the part is too large "
                     "to surface-mesh for an estimate, or a mesh is being made).")
        n_el = 0.0
        for ns, v, a in zip(n_surf_i, vols, areas):
            hb = min(np.sqrt(a / (0.433 * max(ns, 1))), size)  # the inside is no coarser than the element size
            n_el += ((1.5 * ns) ** 3 + (v / (0.236 * hb ** 3)) ** 3) ** (1 / 3)
        n_surf = sum(n_surf_i)
        nodes = 1.32 * n_el + n_surf if order == 2 else n_el / 6 + n_surf / 4.5
        mesh_s += (2e-5 if order == 2 else 1e-5) * n_el + 0.3
    hs = float(np.sqrt(sum(areas) / (0.433 * max(n_surf, 1))))
    thin = wall < 3 * hs  # at most about three elements through the wall: fills in like a shell, not a solid
    one_layer = wall < 1.5 * hs  # one element through the wall: the direct solver is the faster one
    kind = setup.get("type", "structural.static")
    dofs = 3 * nodes
    if kind == "thermal.conduction":
        from ...thermal.conduction import solve_cost
        dofs = nodes
        sec, mem, solver = solve_cost(int(dofs), p.get("mode") == "transient", order)
    else:
        sec, mem, solver = _solve_cost(int(dofs), thin, one_layer)
        if kind in ("structural.modal", "structural.buckling"):  # eigen solves factorise the stiffness directly
            dsec, dmem = _direct_cost(int(dofs), thin)
            sec = (sec if kind == "structural.buckling" else 0) + 1.5 * dsec
            mem, solver = max(mem, dmem), "direct (SuperLU) + Lanczos"
        elif kind == "multiphysics.thermal_stress":
            from ...thermal.conduction import solve_cost
            tsec, tmem, _ = solve_cost(int(nodes), False, order)
            sec, mem = sec + tsec, max(mem, tmem)
    if thin and wall < 0.5 * size:  # walls thinner than the elements would be: the walls set the mesh
        basis += f" Thin walls (about {wall * 1e3:.1f} mm on average) set the element size."
    return {"elements": int(round(n_el)), "dofs": int(round(dofs)), "memory_bytes": float(mem),
            "seconds": float(2 + mesh_s + 1e-4 * n_el + sec), "solver": solver, "basis": basis}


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


def _corner(m: SolidMesh, res, metrics: dict, summary: dict, ctx: dict, notes: list, src: dict) -> None:
    """Peak stress on a sharp inside corner: say it may be a mesh effect, and report the stress a short distance away.
    Adds to the run's outputs; the solver's own results (peak, safety factor) are left as they are."""
    from ...structural.corners import corner_note, read_basis_text, sharp_corner_at_peak
    try:
        c = sharp_corner_at_peak(m, res.von_mises)
    except Exception:  # an advisory check must never lose a result
        import logging
        logging.getLogger(__name__).exception("sharp-corner check failed")
        return
    if not c:
        return
    summary["sharp_corner"] = c
    ctx["sharp_corner"] = c
    notes.append(corner_note(c))
    if c.get("stress_at_distance") is not None:
        metrics["von_mises_near_corner_MPa"] = Metric(
            "von_mises_near_corner_MPa", c["stress_at_distance"] / 1e6, "MPa", "von Mises near the sharp corner",
            direction="min", group="structural", source=src,
            basis=f"Highest surface value {c['read_distance'] * 1e3:.2g} to {1.5 * c['read_distance'] * 1e3:.2g} mm from the "
                  f"corner ({read_basis_text(c)}), away from the corner's mesh-dependent peak")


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
    notes = _solver_notes(res)
    _corner(m, res, metrics, summary, ctx, notes, src)
    return RunOutput(metrics=metrics, summary=summary, assumptions=assumptions, files=["surface.npz", "surface.json"],
                     insight_ctx=ctx, viewport={"surface": "surface.npz", "fields": surf["fields"], "default_field": "von_mises",
                                                "deform": "displacement"}, notes=notes,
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
    estimate=_mesh_estimate, check=_material_problems, resource="heavy", needs=("model",), insight_kinds=("structural",), version="1",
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
    estimate=_mesh_estimate, check=_material_problems, resource="heavy", needs=("model",), insight_kinds=("structural",), version="1",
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
    estimate=_mesh_estimate, check=_material_problems, resource="heavy", needs=("model",), insight_kinds=("structural",), version="1",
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
    estimate=_mesh_estimate, check=_material_problems, resource="heavy", needs=("model",), insight_kinds=("thermal",), version="1",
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
    summary = {**res.summary, "thermal": th.summary, "mesh": {**m.summary(), **minfo}}
    ctx = {"von_mises": res.von_mises, "max_stress_location": res.summary.get("max_von_mises_at")}
    notes = _solver_notes(res)
    _corner(m, res, metrics, summary, ctx, notes, {"solver": "Veltr FEM", "run": rc.run["id"]})
    return RunOutput(metrics=metrics, summary=summary,
                     assumptions=list(res.assumptions) + list(th.assumptions) + ["One-way coupling: deformation does not change the heat flow."],
                     files=["surface.npz", "surface.json"],
                     insight_ctx=ctx,
                     viewport={"surface": "surface.npz", "fields": surf["fields"], "default_field": "von_mises", "deform": "displacement"},
                     notes=notes,
                     checks=solver_check(res.summary.get("solver")) + equilibrium_check(res.summary.get("equilibrium")))


register(SimType(
    id="multiphysics.thermal_stress", name="Thermal stress (thermal → structural)", category="multiphysics", run=thermostructural_run,
    solver="Veltr FEM (sequential coupling)",
    description="Steady temperature field followed by a static stress analysis including thermal expansion.",
    params=_mesh_params() + [Param("reference_temperature_c", 20.0, "Stress-free temperature", "°C")],
    presets=MESH_PRESETS, preset_notes={"standard": "Free thermal expansion is stress-free with exact elongation in the test suite."},
    estimate=_mesh_estimate, check=_material_problems, resource="heavy", needs=("model",), insight_kinds=("structural", "thermal"), version="1",
    validation="Unconstrained thermal expansion: zero stress, exact elongation (tests/test_structural.py).", status="validated"))
