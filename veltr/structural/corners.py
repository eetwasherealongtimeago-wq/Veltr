"""Peak stress on a sharp inside corner.

Linear elasticity has no finite stress at a sharp re-entrant (inside) corner: the stress there grows without
limit as the mesh is refined (about r^-0.46 for a 90 degree inside corner), so a peak that sits on one says more
about the element size than about the part. Engineers then read the stress a short distance from the corner, or
model the real fillet radius. This module finds that case and gives the reading.
"""
from __future__ import annotations

import numpy as np

SHARP_TURN_DEG = 40.0  # the faces' normals turn by at least this across the edge (a kink, not a meshed fillet)
READ_AT_THICKNESS = 0.5  # read the stress this fraction of the local wall thickness from the corner...
READ_AT = 2.0  # ...but at least this many local element sizes away, where the elements resolve the field


def _segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance from points p (n, 3) to each segment a-b (m, 3): (n, m)."""
    ab = b - a
    L2 = np.maximum((ab * ab).sum(1), 1e-300)
    ap = p[:, None, :] - a[None, :, :]
    t = np.clip((ap * ab[None]).sum(2) / L2[None], 0.0, 1.0)
    d = ap - t[..., None] * ab[None]
    return np.sqrt((d * d).sum(2))


def _first_hit(origin: np.ndarray, direction: np.ndarray, A: np.ndarray, B: np.ndarray, C: np.ndarray,
               skip: float) -> float | None:
    """Distance along a ray to the nearest triangle beyond ``skip`` (Moller-Trumbore), or None."""
    e1, e2 = B - A, C - A
    pv = np.cross(direction, e2)
    det = (e1 * pv).sum(1)
    ok = np.abs(det) > 1e-30
    inv = np.zeros_like(det)
    inv[ok] = 1.0 / det[ok]
    tv = origin - A
    u = (tv * pv).sum(1) * inv
    qv = np.cross(tv, e1)
    v = (qv * direction).sum(1) * inv
    t = (qv * e2).sum(1) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > skip)
    return float(t[hit].min()) if hit.any() else None


def _min_segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray, chunk: int = 2048) -> np.ndarray:
    out = np.empty(len(p))
    step = max(1, chunk * 64 // max(len(a), 1))
    for i in range(0, len(p), step):
        out[i:i + step] = _segment_distance(p[i:i + step], a, b).min(1)
    return out


def sharp_corner_at_peak(mesh, von_mises, min_turn_deg: float = SHARP_TURN_DEG, read_at: float = READ_AT,
                         read_distance: float | None = None) -> dict | None:
    """When the peak von Mises stress sits on a sharp inside edge of the surface, where it may be a mesh effect,
    return where, the angle between the faces there, and the stress ``read_at`` local element sizes away.

    Returns None when the peak is elsewhere (a convex edge, a smooth surface, inside the part). ``read_distance`` (m)
    fixes the reading's distance, for comparing meshes."""
    vm = np.asarray(von_mises, float)
    if vm.size == 0 or not np.isfinite(vm).any():
        return None
    ip = int(np.nanargmax(vm))
    X = mesh.nodes
    F = mesh.boundary_faces[:, :3]
    if len(F) < 4:
        return None
    a, b, c = X[F[:, 0]], X[F[:, 1]], X[F[:, 2]]
    n = np.cross(b - a, c - a)
    area2 = np.linalg.norm(n, axis=1)
    ok = area2 > 0
    n[ok] /= area2[ok, None]
    # outward: away from the owning element's centre (independent of how the faces happen to be wound)
    g = X[mesh.elements[mesh.boundary_face_element, :4]].mean(axis=1)
    n[(n * (g - a)).sum(1) > 0] *= -1.0
    cen = (a + b + c) / 3.0

    # surface edges shared by exactly two faces
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    fid = np.tile(np.arange(len(F)), 3)
    key = np.sort(E, axis=1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    key, fid = key[order], fid[order]
    same = (key[1:] == key[:-1]).all(1)
    first = np.flatnonzero(same)
    if not len(first):
        return None
    # keep only edges with exactly two faces (a third would make 'same' true twice in a row)
    single = np.ones(len(first), bool)
    if len(first) > 1:
        run = np.diff(first) == 1
        single[1:] &= ~run
        single[:-1] &= ~run
    first = first[single]
    e = key[first]
    f1, f2 = fid[first], fid[first + 1]
    turn = np.degrees(np.arccos(np.clip((n[f1] * n[f2]).sum(1), -1.0, 1.0)))
    concave = (n[f1] * (cen[f2] - cen[f1])).sum(1) > 0
    sharp = concave & (turn >= min_turn_deg) & ok[f1] & ok[f2]
    if not sharp.any():
        return None
    se, sturn = e[sharp], turn[sharp]
    A, B = X[se[:, 0]], X[se[:, 1]]

    # local element size: surface edges at the surface corner node nearest the peak
    surf_nodes = np.unique(F)
    inear = surf_nodes[np.argmin(np.linalg.norm(X[surf_nodes] - X[ip], axis=1))]
    at_near = (e == inear).any(1)
    h = float(np.linalg.norm(X[e[at_near, 0]] - X[e[at_near, 1]], axis=1).mean()) if at_near.any() else 0.0
    if not h > 0:
        return None
    d_peak = _segment_distance(X[ip][None], A, B)[0]
    k = int(np.argmin(d_peak))
    if d_peak[k] > 0.6 * h:
        return None  # the peak is not in the elements along a sharp inside edge (quadratic elements often put it
        # on a mid-edge node half an element from the corner line)

    # the corner line through the peak: the connected run of sharp inside edges it lies on
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    ids, inv = np.unique(se.ravel(), return_inverse=True)
    inv = inv.reshape(-1, 2)
    G = coo_matrix((np.ones(len(inv)), (inv[:, 0], inv[:, 1])), shape=(len(ids), len(ids)))
    _, lab = connected_components(G, directed=False)
    line = lab[inv[:, 0]] == lab[inv[k, 0]]

    # wall thickness at the corner: through the material from each of the two faces that meet there
    ek = sharp.nonzero()[0][k]
    walls = [_first_hit(cen[f], -n[f], a, b, c, 1e-6 * h) for f in (f1[ek], f2[ek])]
    walls = [w for w in walls if w]
    wall = min(walls) if walls else None

    # stress a short distance away, on the surface: the highest value between d and 1.5 d from the corner line
    d = read_distance or max(read_at * h, READ_AT_THICKNESS * wall if wall else 0.0)
    cand = np.unique(mesh.boundary_faces)
    lo = np.minimum(A[line], B[line]).min(0) - 1.5 * d
    hi = np.maximum(A[line], B[line]).max(0) + 1.5 * d
    cand = cand[((X[cand] >= lo) & (X[cand] <= hi)).all(1)]
    dist = _min_segment_distance(X[cand], A[line], B[line])
    ring = (dist >= d) & (dist <= 1.5 * d)
    reading = None
    if ring.any():
        j = cand[ring][int(np.argmax(vm[cand[ring]]))]
        reading = {"stress": float(vm[j]), "point": X[j].tolist(), "distance": float(dist[ring][int(np.argmax(vm[cand[ring]]))])}
    basis = ("given" if read_distance else "wall" if wall and READ_AT_THICKNESS * wall >= read_at * h else "elements")
    return {"point": X[ip].tolist(), "peak": float(vm[ip]), "opening_deg": float(180.0 - sturn[k]), "element_size": h,
            "wall_thickness": wall, "read_distance": d, "read_basis": basis, "stress_at_distance": reading["stress"] if reading else None,
            "reading_point": reading["point"] if reading else None,
            "corner_length": float(np.linalg.norm(B[line] - A[line], axis=1).sum())}


def read_basis_text(c: dict) -> str:
    """Why the stress was read at that distance."""
    if c.get("read_basis") == "wall":
        return f"half the {c['wall_thickness'] * 1e3:.2g} mm wall there"
    if c.get("read_basis") == "elements":
        return (f"{READ_AT:.0f} element sizes, more than half the {c['wall_thickness'] * 1e3:.2g} mm wall: a finer mesh "
                "there would read closer in" if c.get("wall_thickness") else f"{READ_AT:.0f} element sizes")
    return "as asked"


def corner_note(c: dict) -> str:
    """The note shown with the results when the peak sits on a sharp inside corner."""
    p = np.asarray(c["point"]) * 1e3
    s = (f"The peak stress ({c['peak'] / 1e6:.4g} MPa) sits on a sharp inside corner (faces meeting at about "
         f"{c['opening_deg']:.0f}°) at ({p[0]:.1f}, {p[1]:.1f}, {p[2]:.1f}) mm. It may be a mesh effect: at a sharp "
         "inside corner the computed stress keeps rising as the mesh is refined, so the peak and the safety factor "
         "taken from it depend on the element size.")
    if c.get("stress_at_distance") is not None:
        s += f" {c['read_distance'] * 1e3:.2g} mm from the corner ({read_basis_text(c)}) it is {c['stress_at_distance'] / 1e6:.4g} MPa."
    return s + " Model the real fillet radius (or a weld's shape) for a trustworthy peak."
