"""Tetrahedral volume meshes (straight-sided tet10 / tet4).

Node ordering follows Gmsh: corners 0-3, then edge mid-nodes
4:(0,1) 5:(1,2) 6:(2,0) 7:(3,0) 8:(3,2) 9:(3,1).

Second-order elements are generated with straight edges (Gmsh option
``Mesh.SecondOrderLinear``): geometry is piecewise linear while the field is
quadratic. This avoids invalid curved elements on thin CAD features and lets
element matrices use a constant Jacobian. Curved-boundary accuracy is then
governed by the surface mesh size, which the mesher reports.
"""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field

import numpy as np

from ..geometry.mesh import TriMesh

TET10_EDGES = np.array([[0, 1], [1, 2], [2, 0], [3, 0], [3, 2], [3, 1]])
# outward faces as tri6: corners a,b,c then mids (a,b),(b,c),(c,a)
TET10_FACES = np.array([[0, 2, 1, 6, 5, 4], [0, 1, 3, 4, 9, 7], [1, 2, 3, 5, 8, 9], [0, 3, 2, 7, 8, 6]])


@dataclass
class SolidMesh:
    nodes: np.ndarray  # (N,3)
    elements: np.ndarray  # (E,10) or (E,4)
    element_region: np.ndarray  # (E,) component index
    region_names: list[str]
    boundary_faces: np.ndarray = None  # (F,6) or (F,3) outward
    boundary_face_region: np.ndarray = None  # (F,) surface patch id
    boundary_face_element: np.ndarray = None
    boundary_face_local: np.ndarray = None  # local face index 0..3 (TET10_FACES order)
    patch_names: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.nodes = np.ascontiguousarray(self.nodes, float)
        self.elements = np.ascontiguousarray(self.elements, np.int64)
        self.element_region = np.asarray(self.element_region, np.int64)
        if self.boundary_faces is None:
            self.compute_boundary()

    @property
    def order(self) -> int:
        return 2 if self.elements.shape[1] == 10 else 1

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_elements(self) -> int:
        return len(self.elements)

    def compute_boundary(self, patch_angle_deg: float | None = None) -> None:
        E = self.elements
        if self.order == 2:
            faces = E[:, TET10_FACES].reshape(-1, 6)
        else:
            faces = E[:, TET10_FACES[:, :3]].reshape(-1, 3)
        key = np.sort(faces[:, :3], axis=1)
        _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        once = cnt[inv.reshape(-1)] == 1
        self.boundary_faces = faces[once]
        self.boundary_face_element = (np.arange(len(faces)) // 4)[once]
        self.boundary_face_local = (np.arange(len(faces)) % 4)[once]
        if self.boundary_face_region is None or len(self.boundary_face_region) != len(self.boundary_faces):
            self.boundary_face_region = self.element_region[self.boundary_face_element].copy()
            if not self.patch_names:
                self.patch_names = list(self.region_names)

    def corner_tets(self) -> np.ndarray:
        return self.elements[:, :4]

    def element_volumes(self) -> np.ndarray:
        x = self.nodes[self.elements[:, :4]]
        return np.einsum("ij,ij->i", x[:, 1] - x[:, 0], np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 0])) / 6.0

    def quality(self) -> dict:
        """Shape quality q = 12 (3V)^(2/3) / sum(l^2) (1 = regular tet, 0 = degenerate)."""
        x = self.nodes[self.elements[:, :4]]
        V = self.element_volumes()
        l2 = np.zeros(len(V))
        for a, b in TET10_EDGES:
            l2 += ((x[:, a] - x[:, b]) ** 2).sum(axis=1)
        q = 12 * np.cbrt(3 * np.abs(V)) ** 2 / np.maximum(l2, 1e-300)
        q[V <= 0] = 0.0
        hist, edges = np.histogram(q, bins=10, range=(0, 1))
        edge_len = np.sqrt(l2 / 6)
        return {"min": float(q.min()), "mean": float(q.mean()), "p01": float(np.percentile(q, 1)),
                "inverted": int((V <= 0).sum()), "poor_fraction": float((q < 0.2).mean()),
                "histogram": hist.tolist(), "bins": edges.tolist(),
                "edge_length_mean": float(edge_len.mean()), "edge_length_min": float(edge_len.min()),
                "per_element": q}

    def surface_trimesh(self) -> TriMesh:
        """Linear triangle surface of the boundary (for display), node indices kept global."""
        f = self.boundary_faces[:, :3]
        used, inv = np.unique(f.ravel(), return_inverse=True)
        m = TriMesh(self.nodes[used], inv.reshape(-1, 3), "fe_surface")
        m.meta["node_ids"] = used
        return m

    def summary(self) -> dict:
        return {"nodes": self.n_nodes, "elements": self.n_elements, "order": self.order,
                "type": "tet10" if self.order == 2 else "tet4", "regions": self.region_names,
                "boundary_faces": int(len(self.boundary_faces)), "patches": len(self.patch_names)}


def to_tet10(nodes: np.ndarray, tets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Add straight mid-edge nodes to a tet4 mesh."""
    e = tets[:, TET10_EDGES].reshape(-1, 2)
    key = np.sort(e, axis=1)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    mid = 0.5 * (nodes[uniq[:, 0]] + nodes[uniq[:, 1]])
    mids = inv.reshape(-1, 6) + len(nodes)
    return np.vstack([nodes, mid]), np.hstack([tets, mids])


def box_mesh(size=(1.0, 0.1, 0.1), divisions=(20, 2, 2), origin=(0, 0, 0), order: int = 2) -> SolidMesh:
    """Structured conforming tet mesh of a box (Kuhn subdivision, 6 tets per hex)."""
    nx, ny, nz = divisions
    xs = np.linspace(0, size[0], nx + 1) + origin[0]
    ys = np.linspace(0, size[1], ny + 1) + origin[1]
    zs = np.linspace(0, size[2], nz + 1) + origin[2]
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    nodes = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)

    def nid(i, j, k):
        return (i * (ny + 1) + j) * (nz + 1) + k

    I, J, K = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    I, J, K = I.ravel(), J.ravel(), K.ravel()
    v = [nid(I + a, J + b, K + c) for a, b, c in
         [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]]
    # Kuhn: 6 tets sharing the main diagonal v0-v6
    paths = [(0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6)]
    tets = np.concatenate([np.stack([v[a], v[b], v[c], v[d]], 1) for a, b, c, d in paths])
    x = nodes[tets]
    vol = np.einsum("ij,ij->i", x[:, 1] - x[:, 0], np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 0]))
    neg = vol < 0
    tets[neg] = tets[neg][:, [0, 2, 1, 3]]
    if order == 2:
        nodes, tets = to_tet10(nodes, tets)
    return SolidMesh(nodes, tets, np.zeros(len(tets), int), ["box"])


# ------------------------------------------------------------------- gmsh
def _gmsh_model(sources: list, size: float | None, order: int, size_min: float | None, optimize: bool, algorithm3d: int,
                threads: int, refinements: list[dict] | None, patch_angle_deg: float, tmpdir: str, sizing: str = "veltr",
                wall_layers: float = 1.0):
    """Load the sources into the current Gmsh session and set every sizing option: shared by gmsh_mesh and
    surface_mesh_counts, so an estimate meshes the surfaces exactly as the run will. Returns (region names, volume
    tags, element size, surface tag -> (source, face) for tessellated sources)."""
    import gmsh

    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("General.NumThreads", threads or os.cpu_count() or 1)
    gmsh.model.add("veltr")
    per_source: list[list[tuple[str, int]]] = [[] for _ in sources]  # (region name, volume tag) of each source
    face_of: dict[int, tuple[int, int]] = {}  # surface tag -> (source, face) for tessellated sources
    diag = 0.0
    discrete = [src for _, src in sources if isinstance(src, TriMesh)]
    if discrete:
        # all tessellated sources first, in one topology: each is split into faces and remeshable pieces
        # (veltr.meshing.patches) and added as discrete surfaces; Gmsh then builds the curves between them
        idx = [i for i, (_, src) in enumerate(sources) if isinstance(src, TriMesh)]
        tags = _add_tessellated(gmsh, discrete, patch_angle_deg)
        for i, (surfs, faces) in zip(idx, tags):
            src = sources[i][1]
            diag = max(diag, src.diagonal)
            for t, f in zip(surfs, faces):
                face_of[t] = (i, int(f))
            loop = gmsh.model.geo.addSurfaceLoop(surfs)
            per_source[i].append((sources[i][0], gmsh.model.geo.addVolume([loop])))
        gmsh.model.geo.synchronize()
    for i, (name, src) in enumerate(sources):
        if isinstance(src, TriMesh):
            continue
        gmsh.option.setString("Geometry.OCCTargetUnit", "M")
        ents = gmsh.model.occ.importShapes(str(src))
        gmsh.model.occ.synchronize()
        vols = [t for d, t in ents if d == 3]
        bb = gmsh.model.getBoundingBox(-1, -1)
        diag = max(diag, float(np.linalg.norm(np.array(bb[3:]) - np.array(bb[:3]))))
        if len(vols) > 1:  # one region per solid, keep names
            per_source[i] += [(gmsh.model.getEntityName(3, t) or f"{name}_{t}", t) for t in vols]
        else:
            per_source[i] += [(name, t) for t in vols]
    region_names = [n for regs in per_source for n, _ in regs]
    vol_tags = [t for regs in per_source for _, t in regs]
    size = size or diag / 30.0
    size_min = size_min or size / 10.0
    fields = []  # background size fields
    gmsh.option.setNumber("Mesh.MeshSizeMax", size)
    gmsh.option.setNumber("Mesh.MeshSizeMin", size_min)
    if discrete and sizing == "veltr":
        # Gmsh's curvature sizing misreads tessellated surfaces and refines them towards the minimum size; size them
        # from their own curvature and wall thickness instead (veltr.meshing.sizing). CAD sources in the same model
        # are then sized by the element size alone.
        from .sizing import surface_sizes, write_size_grid
        sets = []
        for src in discrete:
            F = src.faces if src.signed_volume >= 0 else src.faces[:, ::-1]  # outward faces
            sets += surface_sizes(src.vertices, F, size, size_min, layers=wall_layers, sharp_deg=patch_angle_deg)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        if any((h < size).any() for _, h in sets):  # curved or thin somewhere: otherwise the element size everywhere
            grid = os.path.join(tmpdir, "sizes.txt")
            write_size_grid(grid, sets, size, spacing=size_min)
            f = gmsh.model.mesh.field.add("Structured")
            gmsh.model.mesh.field.setString(f, "FileName", grid)
            gmsh.model.mesh.field.setNumber(f, "TextFormat", 1)
            gmsh.model.mesh.field.setNumber(f, "SetOutsideValue", 1)
            gmsh.model.mesh.field.setNumber(f, "OutsideValue", size)
            fields.append(f)
    else:
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 12)
    gmsh.option.setNumber("Mesh.Algorithm", 6)
    gmsh.option.setNumber("Mesh.Algorithm3D", algorithm3d)
    gmsh.option.setNumber("Mesh.ElementOrder", order)
    gmsh.option.setNumber("Mesh.SecondOrderLinear", 1)
    gmsh.option.setNumber("Mesh.Optimize", 1 if optimize else 0)
    if refinements:
        for r in refinements:
            f = gmsh.model.mesh.field.add("Ball")
            gmsh.model.mesh.field.setNumber(f, "Radius", r["radius"])
            c = r["center"]
            gmsh.model.mesh.field.setNumber(f, "XCenter", c[0])
            gmsh.model.mesh.field.setNumber(f, "YCenter", c[1])
            gmsh.model.mesh.field.setNumber(f, "ZCenter", c[2])
            gmsh.model.mesh.field.setNumber(f, "VIn", r["size"])
            gmsh.model.mesh.field.setNumber(f, "VOut", size)
            gmsh.model.mesh.field.setNumber(f, "Thickness", r.get("transition", r["radius"]))
            fields.append(f)
    if fields:
        fm = gmsh.model.mesh.field.add("Min")
        gmsh.model.mesh.field.setNumbers(fm, "FieldsList", fields)
        gmsh.model.mesh.field.setAsBackgroundMesh(fm)
    return region_names, vol_tags, size, face_of


def _add_tessellated(gmsh, parts: list, patch_angle_deg: float) -> list[tuple[list[int], np.ndarray]]:
    """Add closed triangle surfaces to the Gmsh model as discrete surfaces, one per remeshable piece
    (veltr.meshing.patches), with their curves and parametrisations. Returns (surface tags, face of each) per part.

    Each part gets its own surfaces: Gmsh's classifySurfaces reclassifies every triangle in the model, so with it a
    second part merged the first into one volume bounded by both shells, which Gmsh could not mesh."""
    from .patches import mesh_patches

    out = []
    node0 = int(gmsh.model.mesh.getMaxNodeTag())
    for src in parts:
        V = np.asarray(src.vertices, float)
        F = np.asarray(src.faces if src.signed_volume >= 0 else src.faces[:, ::-1], np.int64)  # outward
        piece, face = mesh_patches(V, F, sharp_deg=patch_angle_deg)
        owner = np.zeros(len(V), bool)
        surfs = []
        order = np.argsort(piece, kind="stable")
        cut = np.flatnonzero(np.r_[True, piece[order][1:] != piece[order][:-1], True])
        for k in range(len(cut) - 1):
            tri = F[order[cut[k]:cut[k + 1]]]
            tag = gmsh.model.addDiscreteEntity(2)
            vs = np.unique(tri)
            new = vs[~owner[vs]]
            owner[new] = True
            if len(new):
                gmsh.model.mesh.addNodes(2, tag, new + node0 + 1, V[new].ravel())
            gmsh.model.mesh.addElementsByType(tag, 2, [], (tri + node0 + 1).ravel())
            surfs.append(tag)
        node0 += len(V)
        out.append((surfs, face[piece[order[cut[:-1]]]]))
    gmsh.model.mesh.createTopology(False, True)  # curves and points between the pieces; pieces are already disks
    gmsh.model.mesh.createGeometry()
    return out


def gmsh_mesh(sources: list, size: float | None = None, order: int = 2, size_min: float | None = None,
              optimize: bool = True, algorithm3d: int = 1, threads: int = 0, progress=None,
              refinements: list[dict] | None = None, patch_angle_deg: float = 35.0, sizing: str = "veltr",
              wall_layers: float = 1.0) -> SolidMesh:
    """Volume-mesh one or more closed components with Gmsh.

    ``sources``: list of (name, TriMesh) or (name, path-to-STEP/IGES/BREP).
    Each source becomes a region; surface patches (CAD faces, or STL patches
    split at sharp edges) are kept for boundary-condition selection.
    ``refinements``: local size fields, e.g. {"type": "sphere", "center": [...],
    "radius": r, "size": h} for localised high detail.
    ``sizing``: "veltr" sizes tessellated sources from their curvature, as Gmsh sizes CAD, and from their wall
    thickness (``wall_layers`` elements through a thin wall; 0 = off) (veltr.meshing.sizing); "gmsh" leaves it to
    Gmsh's curvature sizing, which over-refines tessellated surfaces (kept for comparison).
    """
    import gmsh

    from ..geometry.io import GMSH_LOCK
    if progress:
        progress(0.02, "Initialising mesher")
    with GMSH_LOCK:
        return _gmsh_mesh_session(gmsh, sources, size, order, size_min, optimize, algorithm3d, threads, progress,
                                  refinements, patch_angle_deg, sizing, wall_layers)


def surface_mesh_counts(sources: list, size: float | None = None, size_min: float | None = None,
                        refinements: list[dict] | None = None, patch_angle_deg: float = 35.0, threads: int = 0,
                        wait: bool = False, wall_layers: float = 1.0) -> list[int] | None:
    """Surface triangles of each volume region, from the surface mesh gmsh_mesh makes as its first step (same
    sources, sizes and options): the base of a run's element-count estimate. A thin wall's volume mesh follows its
    surface mesh, whatever the element size. Returns None when Gmsh is busy (another mesh or import) and wait is
    False."""
    import shutil

    import gmsh

    from ..geometry.io import GMSH_LOCK
    if not GMSH_LOCK.acquire(blocking=wait):
        return None
    try:
        gmsh.initialize(interruptible=False)
        tmpdir = tempfile.mkdtemp(prefix="veltr_mesh_")
        try:
            _, vol_tags, _, _ = _gmsh_model(sources, size, 1, size_min, False, 1, threads, refinements,
                                            patch_angle_deg, tmpdir, wall_layers=wall_layers)
            gmsh.model.mesh.generate(2)
            counts = []
            for vt in vol_tags:
                n = 0
                for _, st in gmsh.model.getBoundary([(3, vt)], oriented=False):
                    _, tags, _ = gmsh.model.mesh.getElements(2, abs(st))
                    n += sum(len(t) for t in tags)
                counts.append(n)
            return counts
        finally:
            gmsh.finalize()
            shutil.rmtree(tmpdir, ignore_errors=True)
    finally:
        GMSH_LOCK.release()


def _gmsh_mesh_session(gmsh, sources, size, order, size_min, optimize, algorithm3d, threads, progress, refinements,
                       patch_angle_deg, sizing="veltr", wall_layers=1.0) -> SolidMesh:
    import shutil

    gmsh.initialize(interruptible=False)
    tmpdir = tempfile.mkdtemp(prefix="veltr_mesh_")
    try:
        region_names, vol_tags, size, face_of = _gmsh_model(sources, size, order, size_min, optimize, algorithm3d,
                                                            threads, refinements, patch_angle_deg, tmpdir, sizing,
                                                            wall_layers)
        if progress:
            progress(0.15, "Meshing surfaces")
        gmsh.model.mesh.generate(2)
        if progress:
            progress(0.35, "Meshing volume")
        gmsh.model.mesh.generate(3)
        if order == 2:
            gmsh.model.mesh.setOrder(2)
        if progress:
            progress(0.85, "Collecting mesh")
        ntags, coords, _ = gmsh.model.mesh.getNodes()
        ntags = np.asarray(ntags, np.int64)
        coords = np.asarray(coords).reshape(-1, 3)
        order_idx = np.argsort(ntags)
        ntags = ntags[order_idx]
        coords = coords[order_idx]
        etype = 11 if order == 2 else 4
        ftype = 9 if order == 2 else 2
        nper = 10 if order == 2 else 4
        elems, regs = [], []
        patch_faces, patch_ids, patch_names = [], [], []
        patch_of: dict = {}  # a tessellated part's face is one patch, whatever pieces Gmsh remeshed it in
        for ri, vt in enumerate(vol_tags):
            types, _, enodes = gmsh.model.mesh.getElements(3, vt)
            for t, nn in zip(types, enodes):
                if t == etype:
                    e = np.searchsorted(ntags, np.asarray(nn, np.int64)).reshape(-1, nper)
                    elems.append(e)
                    regs.append(np.full(len(e), ri))
            for d, st in gmsh.model.getBoundary([(3, vt)], oriented=False):
                st = abs(st)
                types, _, fnodes = gmsh.model.mesh.getElements(2, st)
                for t, nn in zip(types, fnodes):
                    if t == ftype:
                        rname = region_names[ri] if ri < len(region_names) else "solid"
                        key = (ri, face_of[st][1]) if st in face_of else (ri, -st)
                        if key not in patch_of:
                            patch_of[key] = len(patch_names)
                            patch_names.append(f"{rname}:face{st if st not in face_of else face_of[st][1] + 1}")
                        pid = patch_of[key]
                        f = np.searchsorted(ntags, np.asarray(nn, np.int64)).reshape(-1, 6 if order == 2 else 3)
                        patch_faces.append(f)
                        patch_ids.append(np.full(len(f), pid))
        if not elems:
            raise RuntimeError("Gmsh produced no volume elements (is the surface closed?)")
        E = np.concatenate(elems)
        R = np.concatenate(regs)
    finally:
        gmsh.finalize()
        shutil.rmtree(tmpdir, ignore_errors=True)
    # renumber nodes to those used by volume elements
    used, inv = np.unique(E.ravel(), return_inverse=True)
    E = inv.reshape(E.shape)
    nodes = coords[used]
    m = SolidMesh(nodes, E, R, region_names[: R.max() + 1] if region_names else ["solid"])
    # map gmsh surface patches onto computed boundary faces (by sorted corners)
    if patch_faces:
        remap = -np.ones(len(coords), np.int64)
        remap[used] = np.arange(len(used))
        pf = remap[np.concatenate(patch_faces)[:, :3]]
        pid = np.concatenate(patch_ids)
        ok = (pf >= 0).all(axis=1)
        pf, pid = pf[ok], pid[ok]
        key_b = np.sort(m.boundary_faces[:, :3], axis=1)
        key_p = np.sort(pf, axis=1)
        allk = np.concatenate([key_b, key_p])
        _, inv2 = np.unique(allk, axis=0, return_inverse=True)
        inv2 = inv2.reshape(-1)
        lookup = -np.ones(inv2.max() + 1, np.int64)
        lookup[inv2[len(key_b):]] = pid
        reg = lookup[inv2[: len(key_b)]]
        fallback = m.element_region[m.boundary_face_element]
        m.boundary_face_region = np.where(reg >= 0, reg, len(patch_names) + fallback)
        m.patch_names = patch_names + [f"{n}:other" for n in m.region_names]
    m.meta["target_size"] = size
    if progress:
        progress(1.0, "Mesh complete")
    return m
