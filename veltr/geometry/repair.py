"""Geometry repair and inspection.

Operations are conservative: each returns a new mesh plus a log entry, so the
UI can show exactly what was changed and the user can undo it.
"""
from __future__ import annotations

from collections import defaultdict, deque

import numpy as np

from .mesh import TriMesh, connected_components


def merge_vertices(mesh: TriMesh, tol: float | None = None) -> tuple[TriMesh, int]:
    tol = tol if tol is not None else max(mesh.diagonal, 1e-12) * 1e-7
    q = np.round(mesh.vertices / tol).astype(np.int64)
    _, idx, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    out = TriMesh(mesh.vertices[idx], inv[mesh.faces], mesh.name, dict(mesh.meta))
    return out, mesh.n_vertices - out.n_vertices


def remove_degenerate(mesh: TriMesh) -> tuple[TriMesh, int]:
    f = mesh.faces
    ok = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])
    a = mesh.face_areas()
    ok &= a > (max(mesh.diagonal, 1e-12) ** 2) * 1e-16
    out = TriMesh(mesh.vertices, f[ok], mesh.name, dict(mesh.meta))
    return out, int((~ok).sum())


def remove_duplicate_faces(mesh: TriMesh) -> tuple[TriMesh, int]:
    s = np.sort(mesh.faces, axis=1)
    _, idx = np.unique(s, axis=0, return_index=True)
    idx = np.sort(idx)
    return TriMesh(mesh.vertices, mesh.faces[idx], mesh.name, dict(mesh.meta)), mesh.n_faces - len(idx)


def remove_unreferenced(mesh: TriMesh) -> tuple[TriMesh, int]:
    used, inv = np.unique(mesh.faces.ravel(), return_inverse=True)
    out = TriMesh(mesh.vertices[used], inv.reshape(-1, 3), mesh.name, dict(mesh.meta))
    return out, mesh.n_vertices - len(used)


def orient_consistently(mesh: TriMesh) -> tuple[TriMesh, int]:
    """Make face winding consistent across shared manifold edges (BFS)."""
    f = mesh.faces.copy()
    nf = len(f)
    edge_faces: dict[tuple[int, int], list[int]] = defaultdict(list)
    for i, (a, b, c) in enumerate(f):
        for u, v in ((a, b), (b, c), (c, a)):
            edge_faces[(min(u, v), max(u, v))].append(i)
    visited = np.zeros(nf, bool)
    flipped = 0
    for seed in range(nf):
        if visited[seed]:
            continue
        visited[seed] = True
        dq = deque([seed])
        while dq:
            i = dq.popleft()
            a, b, c = f[i]
            for u, v in ((a, b), (b, c), (c, a)):
                nbrs = edge_faces[(min(u, v), max(u, v))]
                if len(nbrs) != 2:
                    continue
                j = nbrs[0] if nbrs[1] == i else nbrs[1]
                if visited[j]:
                    continue
                fj = f[j]
                # consistent if neighbour traverses the edge as (v,u)
                same = any((fj[k] == u and fj[(k + 1) % 3] == v) for k in range(3))
                if same:
                    f[j] = fj[::-1]
                    flipped += 1
                visited[j] = True
                dq.append(j)
    return TriMesh(mesh.vertices, f, mesh.name, dict(mesh.meta)), flipped


def winding_number(tris: np.ndarray, p: np.ndarray, chunk: int = 200_000) -> float:
    """Generalised winding number of the triangles (T, 3, 3) at point p: 1 inside a closed, outward-wound surface,
    -1 inside an inward-wound one, 0 outside (sum of signed solid angles, Van Oosterom and Strackee 1983)."""
    total = 0.0
    for i in range(0, len(tris), chunk):
        t = tris[i:i + chunk] - p
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        la, lb, lc = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1), np.linalg.norm(c, axis=1)
        num = np.einsum("ij,ij->i", a, np.cross(b, c))
        den = (la * lb * lc + np.einsum("ij,ij->i", a, b) * lc + np.einsum("ij,ij->i", a, c) * lb
               + np.einsum("ij,ij->i", b, c) * la)
        total += float(2.0 * np.arctan2(num, den).sum())
    return total / (4.0 * np.pi)


def _shell_stats(vertices: np.ndarray, faces: np.ndarray, groups: list[np.ndarray]) -> list[dict]:
    """Per shell, in one pass: closed (every edge shared by two of its faces), consistently wound (each edge used
    once each way), signed volume, bounding box and a point on it."""
    ng, nv = len(groups), len(vertices)
    lab = np.empty(len(faces), np.int64)
    for i, g in enumerate(groups):
        lab[g] = i
    used = np.zeros(len(faces), bool)
    for g in groups:
        used[g] = True
    fid = np.flatnonzero(used)
    F, L = faces[fid], lab[fid]
    u = np.concatenate([F[:, 0], F[:, 1], F[:, 2]]).astype(np.int64)
    v = np.concatenate([F[:, 1], F[:, 2], F[:, 0]]).astype(np.int64)
    el = np.concatenate([L, L, L])
    und = np.minimum(u, v) * nv + np.maximum(u, v)
    _, inv, cnt = np.unique(und, return_inverse=True, return_counts=True)
    open_e = np.bincount(el, weights=(cnt[inv] != 2), minlength=ng) > 0
    _, dinv, dcnt = np.unique(u * nv + v, return_inverse=True, return_counts=True)
    dup = np.bincount(el, weights=(dcnt[dinv] > 1), minlength=ng) > 0
    t = vertices[F]
    vol = np.bincount(L, weights=np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])), minlength=ng) / 6.0
    tmin, tmax = t.min(axis=1), t.max(axis=1)
    lo, hi = np.full((ng, 3), np.inf), np.full((ng, 3), -np.inf)
    np.minimum.at(lo, L, tmin)
    np.maximum.at(hi, L, tmax)
    out = []
    for i, g in enumerate(groups):
        closed = len(g) > 0 and not open_e[i]
        out.append({"closed": bool(closed), "consistent": bool(closed and not dup[i]), "vol": float(vol[i]),
                    "lo": lo[i], "hi": hi[i], "point": vertices[faces[g[0]]].mean(0) if len(g) else np.zeros(3)})
    return out


def cavity_shells(vertices: np.ndarray, faces: np.ndarray, groups: list[np.ndarray],
                  nested_are_cavities: bool = False) -> dict[int, int]:
    """Closed shells that bound a hollow space inside another shell: {cavity group: enclosing group}.

    ``groups`` are the face index arrays of the connected shells; ``faces`` index ``vertices`` with shared vertices
    merged (closure is checked on them). A closed shell lying inside another closed shell is a cavity:
    - always, with ``nested_are_cavities`` (the shells of one CAD solid: its inner shells are voids by definition);
    - otherwise (meshes: STL, OBJ...) when the file winds it the other way round from the shell around it, as CAD
      exporters write a void. A closed part sitting inside a closed body (a seat inside a car body) is wound like
      the body and stays a part.
    A shell inside a cavity is a solid again (an island)."""
    if len(groups) < 2:
        return {}
    info = _shell_stats(vertices, faces, groups)
    eligible = [i for i, s in enumerate(info) if s["closed"] and (nested_are_cavities or s["consistent"])]
    if len(eligible) < 2:
        return {}
    tol = 1e-9 * max(float(np.linalg.norm(vertices.max(0) - vertices.min(0))), 1e-12)
    parent: dict[int, int] = {}
    for i in eligible:
        si, best = info[i], None
        for j in eligible:
            sj = info[j]
            if i == j or abs(sj["vol"]) <= abs(si["vol"]):
                continue
            if not nested_are_cavities and np.sign(si["vol"]) == np.sign(sj["vol"]):
                continue  # wound alike: a part inside a body, not its cavity (an island's enclosing cavity is opposite)
            if not (np.all(si["lo"] >= sj["lo"] - tol) and np.all(si["hi"] <= sj["hi"] + tol)):
                continue
            if abs(winding_number(vertices[faces[groups[j]]], si["point"])) < 0.5:
                continue
            if best is None or abs(sj["vol"]) < abs(info[best]["vol"]):
                best = j
        if best is not None:
            parent[i] = best
    cavity: dict[int, int] = {}
    for i in sorted(parent, key=lambda k: -abs(info[k]["vol"])):  # enclosing shells first
        j = parent[i]
        if j in cavity:  # inside a cavity: an island, a solid of its own
            continue
        cavity[i] = j
    return cavity


def orient_outward(mesh: TriMesh, nested_are_cavities: bool = False) -> TriMesh:
    """Consistent winding, then wind each closed shell outward from the material: a solid's outer shell to
    positive volume, a cavity's shell (see cavity_shells) to negative, so the mesh's volume is the material's."""
    m, _ = orient_consistently(mesh)
    f = m.faces.copy()
    comps = connected_components(m)
    cav = cavity_shells(m.vertices, m.faces, comps, nested_are_cavities) if len(comps) > 1 else {}
    for k, comp in enumerate(comps):
        t = m.vertices[f[comp]]
        vol = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum()
        if (vol < 0) != (k in cav):
            f[comp] = f[comp][:, ::-1]
    return TriMesh(m.vertices, f, m.name, dict(m.meta))


def boundary_loops(mesh: TriMesh) -> list[np.ndarray]:
    """Ordered vertex loops along boundary (open) edges."""
    d = np.concatenate([mesh.faces[:, [0, 1]], mesh.faces[:, [1, 2]], mesh.faces[:, [2, 0]]])
    key = np.sort(d, axis=1)
    _, inv, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    bd = d[counts[inv.reshape(-1)] == 1]
    nxt: dict[int, list[int]] = defaultdict(list)
    for a, b in bd:
        nxt[int(b)].append(int(a))  # walk opposite to face winding so the fill is consistent
    loops = []
    used = set()
    for a, b in bd:
        start = int(b)
        if (int(b), int(a)) in used:
            continue
        loop = [start]
        cur = start
        guard = 0
        while guard < len(bd) + 5:
            guard += 1
            cands = [n for n in nxt[cur] if (cur, n) not in used]
            if not cands:
                break
            n = cands[0]
            used.add((cur, n))
            if n == start:
                break
            loop.append(n)
            cur = n
        if len(loop) >= 3:
            loops.append(np.array(loop))
    return loops


def fill_holes(mesh: TriMesh, max_edges: int = 500) -> tuple[TriMesh, int]:
    loops = boundary_loops(mesh)
    V = [mesh.vertices]
    F = [mesh.faces]
    nv = mesh.n_vertices
    filled = 0
    for loop in loops:
        if len(loop) > max_edges:
            continue
        c = mesh.vertices[loop].mean(axis=0)
        V.append(c[None])
        ring = loop
        F.append(np.stack([np.full(len(ring), nv), ring, np.roll(ring, -1)], 1))
        nv += 1
        filled += 1
    out = TriMesh(np.concatenate(V), np.concatenate(F), mesh.name, dict(mesh.meta))
    return out, filled


def repair(mesh: TriMesh, fill: bool = True, max_hole_edges: int = 500) -> tuple[TriMesh, list[dict]]:
    """Standard repair pipeline. Returns (mesh, log)."""
    log = []
    before = mesh.topology_report()
    m, n = merge_vertices(mesh)
    log.append({"step": "merge_vertices", "changed": n, "detail": f"merged {n} duplicate vertices"})
    m, n = remove_degenerate(m)
    log.append({"step": "remove_degenerate", "changed": n, "detail": f"removed {n} degenerate faces"})
    m, n = remove_duplicate_faces(m)
    log.append({"step": "remove_duplicate_faces", "changed": n, "detail": f"removed {n} duplicate faces"})
    m, n = remove_unreferenced(m)
    log.append({"step": "remove_unreferenced", "changed": n, "detail": f"removed {n} unused vertices"})
    if fill:
        m, n = fill_holes(m, max_hole_edges)
        log.append({"step": "fill_holes", "changed": n, "detail": f"closed {n} hole(s)"})
    m2 = orient_outward(m)
    flips = int((np.any(m2.faces != m.faces, axis=1)).sum())
    log.append({"step": "orient_outward", "changed": flips, "detail": f"re-oriented {flips} faces"})
    after = m2.topology_report()
    log.append({"step": "summary", "before": before, "after": after})
    return m2, log


def inspect(mesh: TriMesh) -> dict:
    """Inspection report with plain-language issues for the Model workspace."""
    r = mesh.topology_report()
    issues = []
    if r["boundary_edges"]:
        issues.append({"severity": "warning", "code": "open_edges",
                       "text": f"{r['boundary_edges']} open edges: the surface is not closed. Solid FEA, mass "
                               "properties and voxel CFD need a closed body. Use Repair > Fill holes, or re-export as a solid."})
    if r["nonmanifold_edges"]:
        issues.append({"severity": "warning", "code": "nonmanifold",
                       "text": f"{r['nonmanifold_edges']} non-manifold edges (shared by more than two faces)."})
    if not r["consistently_oriented"]:
        issues.append({"severity": "info", "code": "orientation",
                       "text": "Face orientation is inconsistent; Repair will re-orient outward."})
    if r["degenerate_faces"]:
        issues.append({"severity": "info", "code": "degenerate",
                       "text": f"{r['degenerate_faces']} zero-area faces."})
    if r["signed_volume"] < 0 and r["watertight"]:
        issues.append({"severity": "info", "code": "inverted", "text": "Normals point inward; Repair will flip them."})
    ext = mesh.extents
    if mesh.n_vertices and ext.max() > 50:
        issues.append({"severity": "warning", "code": "scale",
                       "text": f"Model is {ext.max():.1f} m long; check the import unit (mm vs m)."})
    if mesh.n_vertices and 0 < ext.max() < 1e-3:
        issues.append({"severity": "warning", "code": "scale",
                       "text": f"Model is only {ext.max() * 1e3:.3f} mm across; check the import unit."})
    r["issues"] = issues
    return r
