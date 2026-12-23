"""Element sizes for volume meshes of tessellated parts (STL, or CAD imported as triangles).

Gmsh's own curvature sizing works on CAD surfaces, but on a tessellated surface it reads curvature from the
triangulation and refines towards the minimum size almost everywhere (a flat L-bracket got 123 times the elements of
the same part meshed from CAD, a plate with a hole 70 times). For tessellated parts Veltr turns Gmsh's curvature
sizing off and sets the size itself, as the smaller of:

* curvature: Gmsh's rule for CAD, ``per_circle`` elements around a full circle of the local radius, read from the
  tessellation's vertex normals within each smooth patch (sharp edges are part boundaries and do not refine);
* thin walls: the wall thickness divided by ``layers``, found by marching inward from points spread over the
  surface until an opposite-facing surface is reached. A thin-walled tube T-joint meshed at the element size
  (11 mm on a 1.6 mm wall) was 6.7 % too stiff; with elements no larger than the wall it was within about 1 % of a
  converged mesh.

always between the minimum and the element size. Gmsh interpolates the sizes from a regular grid that holds, at
each node, the size of the nearest vertex and of the nearest surface sample (veltr.meshing.tet).
"""
from __future__ import annotations

import numpy as np

PER_CIRCLE = 12  # elements around a full circle (Gmsh's MeshSizeFromCurvature for CAD)
SHARP_DEG = 35.0  # edges sharper than this are part boundaries (the patch angle)


def curvature_radius(V: np.ndarray, F: np.ndarray, sharp_deg: float = SHARP_DEG) -> np.ndarray:
    """Smallest radius of curvature at each vertex (inf where the surface is flat).

    Faces joined across edges smoother than ``sharp_deg`` form patches. Each vertex gets one normal per patch it
    touches (the corner-angle-weighted mean of that patch's faces), and each edge (i, j) of a face gives the normal
    curvature along it, (n_i - n_j) . (x_i - x_j) / |x_i - x_j|^2, with the normals of that face's patch: exact for
    points on a circle or a sphere, whatever the triangles' shape (CAD tessellations put long thin strips on
    cylinders and fillets). Sharp edges keep each side's own curvature: a hole's rim is curved on the hole's side and
    flat on the face's."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    nf = len(F)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = np.cross(b - a, c - a)
    L = np.linalg.norm(n, axis=1)
    ok = L > 0
    n[ok] /= L[ok, None]
    # patches: faces joined across smooth edges
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    fid = np.tile(np.arange(nf), 3)
    key = np.sort(E, axis=1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    key, fo = key[order], fid[order]
    pair = np.flatnonzero((key[1:] == key[:-1]).all(1))
    f1, f2 = fo[pair], fo[pair + 1]
    cos = (n[f1] * n[f2]).sum(1)
    smooth = ok[f1] & ok[f2] & (cos > np.cos(np.radians(sharp_deg)))
    G = coo_matrix((np.ones(int(smooth.sum())), (f1[smooth], f2[smooth])), shape=(nf, nf))
    _, patch = connected_components(G, directed=False)
    # one normal per (vertex, patch), weighted by the face's corner angle at the vertex
    P = V[F]  # (nf, 3, 3)
    w = np.empty((nf, 3))
    for k in range(3):
        u = P[:, (k + 1) % 3] - P[:, k]
        v = P[:, (k + 2) % 3] - P[:, k]
        nu, nv = np.linalg.norm(u, axis=1), np.linalg.norm(v, axis=1)
        w[:, k] = np.arccos(np.clip((u * v).sum(1) / np.maximum(nu * nv, 1e-300), -1.0, 1.0))
    w[~ok] = 0.0
    npatch = int(patch.max()) + 1
    vk = F * npatch + patch[:, None]  # (vertex, patch) keys per face corner
    uniq, inv = np.unique(vk.ravel(), return_inverse=True)
    N = np.zeros((len(uniq), 3))
    np.add.at(N, inv, (w[:, :, None] * n[:, None, :]).reshape(-1, 3))
    NL = np.linalg.norm(N, axis=1)
    N[NL > 0] /= NL[NL > 0, None]
    inv = inv.reshape(nf, 3)
    kmax = np.zeros(len(V))
    for i, j in ((0, 1), (1, 2), (2, 0)):
        d = V[F[:, i]] - V[F[:, j]]
        dd = (d * d).sum(1)
        kap = np.abs(((N[inv[:, i]] - N[inv[:, j]]) * d).sum(1)) / np.maximum(dd, 1e-300)
        kap[~ok | (dd <= 0)] = 0.0
        np.maximum.at(kmax, F[:, i], kap)
        np.maximum.at(kmax, F[:, j], kap)
    with np.errstate(divide="ignore"):
        return np.where(kmax > 1e-12, 1.0 / np.maximum(kmax, 1e-300), np.inf)


def vertex_sizes(V: np.ndarray, F: np.ndarray, size: float, size_min: float, per_circle: float = PER_CIRCLE,
                 sharp_deg: float = SHARP_DEG) -> np.ndarray:
    """Element size at each vertex of a tessellated surface."""
    r = curvature_radius(np.asarray(V, float), np.asarray(F, np.int64), sharp_deg)
    return np.clip(2 * np.pi * r / per_circle, size_min, size)


WALL_SAMPLES_MAX = 400_000


def wall_samples(V: np.ndarray, F: np.ndarray, size: float, size_min: float, layers: float = 1.0):
    """Points spread over the surface, the face each lies on, and the element size there from the wall thickness:
    thickness / layers, between the minimum and the element size (walls thicker than ``size * layers`` are not
    refined). The thickness is found by stepping inward from each point along its face's normal until the nearest
    surface point faces back (normals within 60 degrees of opposite); faces meeting at an angle (the side of a
    plate, near its edge) do not count as the other side of a wall. Faces must point out of the part."""
    from scipy.spatial import cKDTree
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    if layers <= 0 or not len(F):
        return np.zeros((0, 3)), np.zeros(0, np.int64), np.zeros(0)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = np.cross(b - a, c - a)
    L = np.linalg.norm(n, axis=1)
    ok = L > 0
    n[ok] /= L[ok, None]
    area = 0.5 * L
    spacing = 0.75 * size_min
    total = float(area[ok].sum()) / spacing ** 2
    if total > WALL_SAMPLES_MAX:
        spacing *= np.sqrt(total / WALL_SAMPLES_MAX)
    counts = np.where(ok, np.ceil(area / spacing ** 2), 0).astype(np.int64)
    fi = np.repeat(np.arange(len(F)), counts)
    rng = np.random.default_rng(0)  # the same points, so the same mesh, every time
    r1 = np.sqrt(rng.random(len(fi)))[:, None]
    r2 = rng.random(len(fi))[:, None]
    S = (1 - r1) * a[fi] + r1 * (1 - r2) * b[fi] + r1 * r2 * c[fi]
    N = n[fi]
    tree = cKDTree(S)
    t = np.full(len(S), np.inf)
    active = np.arange(len(S))
    step = 0.5 * spacing
    for k in range(1, int(np.ceil(size * layers / step)) + 2):
        if not len(active):
            break
        dist, j = tree.query(S[active] - (k * step) * N[active], distance_upper_bound=1.5 * spacing)
        found = np.isfinite(dist)
        j = np.where(found, j, 0)
        hit = found & ((N[j] * N[active]).sum(1) < -0.5)
        t[active[hit]] = np.maximum(((S[active[hit]] - S[j[hit]]) * N[active[hit]]).sum(1), 0.0)
        active = active[~hit]
    return S, fi, np.clip(t / layers, size_min, size)


def surface_sizes(V: np.ndarray, F: np.ndarray, size: float, size_min: float, layers: float = 1.0,
                  sharp_deg: float = SHARP_DEG) -> list:
    """The (points, sizes) sets for the size grid: the vertices with their curvature sizes, and surface samples with
    their wall sizes. Faces must point out of the part."""
    S, _, hw = wall_samples(V, F, size, size_min, layers)
    return [(np.asarray(V, float), vertex_sizes(V, F, size, size_min, sharp_deg=sharp_deg)), (S, hw)]


def face_sizes(V: np.ndarray, F: np.ndarray, size: float, size_min: float, layers: float = 1.0,
               sharp_deg: float = SHARP_DEG) -> np.ndarray:
    """The element size on each input triangle (for estimates): the smaller of its vertices' mean curvature size and
    its samples' mean wall size."""
    F = np.asarray(F, np.int64)
    h = vertex_sizes(V, F, size, size_min, sharp_deg=sharp_deg)[F].mean(1)
    _, fi, hw = wall_samples(V, F, size, size_min, layers)
    if len(fi):
        sw = np.bincount(fi, hw, minlength=len(F))
        cw = np.bincount(fi, minlength=len(F))
        has = cw > 0
        h[has] = np.minimum(h[has], sw[has] / cw[has])
    return h


GRID_MAX_NODES = 2_000_000


def write_size_grid(path: str, sets: list, size: float, spacing: float) -> None:
    """Write the sizes as a Gmsh "Structured" field file (text): a regular grid over the parts whose nodes hold the
    smallest, over the (points, sizes) sets, of the size of the nearest point within two element sizes (the element
    size further away). Gmsh interpolates it trilinearly in its own code: 3 to 4 times faster than a Python size
    callback, which holds Gmsh's threads on Python's lock."""
    from scipy.spatial import cKDTree
    sets = [(np.asarray(P, float), np.asarray(h, float)) for P, h in sets if len(P)]
    allp = np.concatenate([P for P, _ in sets])
    lo, hi = allp.min(0) - spacing, allp.max(0) + spacing
    d = max(spacing, float(np.prod(hi - lo) / GRID_MAX_NODES) ** (1 / 3))
    n = np.maximum(np.ceil((hi - lo) / d).astype(int) + 1, 2)
    axes = [lo[k] + d * np.arange(n[k]) for k in range(3)]
    G = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)  # z fastest, as Gmsh reads it
    v = np.full(len(G), float(size))
    for P, h in sets:
        dist, i = cKDTree(P).query(G, distance_upper_bound=2.0 * size)
        near = np.isfinite(dist)
        v[near] = np.minimum(v[near], h[i[near]])
    with open(path, "w") as f:
        f.write(" ".join(repr(float(x)) for x in lo) + "\n" + " ".join([repr(float(d))] * 3) + "\n"
                + " ".join(str(int(k)) for k in n) + "\n")
        np.savetxt(f, v[None, :], fmt="%.6g")
