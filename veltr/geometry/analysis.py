"""Geometric analysis: sections, projected (frontal) area, clearance,
interference, voxelisation and display decimation."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from ..core.jit import HAVE_NUMBA, njit, prange
from .mesh import TriMesh


# ------------------------------------------------------------- cross sections
def section(mesh: TriMesh, origin, normal) -> list[np.ndarray]:
    """Intersect the mesh with a plane; returns ordered polylines (closed loops repeat the first point)."""
    o = np.asarray(origin, float)
    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    d = (mesh.vertices - o) @ n
    tri_d = d[mesh.faces]
    sgn = np.sign(tri_d)
    crosses = (sgn.min(axis=1) < 0) & (sgn.max(axis=1) > 0)
    segs = []
    keys = []
    for fi in np.flatnonzero(crosses):
        f = mesh.faces[fi]
        dd = tri_d[fi]
        pts, ks = [], []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            if (dd[a] < 0) != (dd[b] < 0):
                t = dd[a] / (dd[a] - dd[b])
                p = mesh.vertices[f[a]] + t * (mesh.vertices[f[b]] - mesh.vertices[f[a]])
                pts.append(p)
                ks.append((min(f[a], f[b]), max(f[a], f[b])))
        if len(pts) == 2:
            segs.append(pts)
            keys.append(ks)
    # chain segments via shared edge keys
    adj: dict[tuple, list[int]] = defaultdict(list)
    for i, ks in enumerate(keys):
        for k in ks:
            adj[k].append(i)
    used = np.zeros(len(segs), bool)
    lines = []
    for s0 in range(len(segs)):
        if used[s0]:
            continue
        used[s0] = True
        chain_pts = [segs[s0][0], segs[s0][1]]
        chain_keys = [keys[s0][0], keys[s0][1]]
        for direction in (1, 0):
            while True:
                k = chain_keys[-1] if direction else chain_keys[0]
                nxt = [j for j in adj[k] if not used[j]]
                if not nxt:
                    break
                j = nxt[0]
                used[j] = True
                kk = keys[j]
                other = 1 if kk[0] == k else 0
                if direction:
                    chain_pts.append(segs[j][other]); chain_keys.append(kk[other])
                else:
                    chain_pts.insert(0, segs[j][other]); chain_keys.insert(0, kk[other])
        lines.append(np.array(chain_pts))
    return lines


def section_properties(lines: list[np.ndarray], origin, normal) -> dict:
    """Area, centroid and perimeter of closed section loops (nested loops via even-odd)."""
    n = np.asarray(normal, float)
    n /= np.linalg.norm(n)
    u = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    o = np.asarray(origin, float)
    total_a, cx, cy, perim = 0.0, 0.0, 0.0, 0.0
    loops = []
    for L in lines:
        if len(L) < 3:
            continue
        closed = np.linalg.norm(L[0] - L[-1]) < 1e-9 * max(1.0, np.abs(L).max())
        p = np.stack([(L - o) @ u, (L - o) @ v], 1)
        x, y = p[:, 0], p[:, 1]
        cr = x * np.roll(y, -1) - np.roll(x, -1) * y
        a = 0.5 * cr.sum()
        loops.append({"area": float(abs(a)), "closed": bool(closed), "signed": float(a),
                      "cx": float(((x + np.roll(x, -1)) * cr).sum() / (6 * a)) if a else 0.0,
                      "cy": float(((y + np.roll(y, -1)) * cr).sum() / (6 * a)) if a else 0.0})
        perim += float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
    # even-odd rule: a loop inside an odd number of other loops is a hole
    polys = []
    for L in lines:
        if len(L) >= 3:
            polys.append(np.stack([(L - o) @ u, (L - o) @ v], 1))
    for i, li in enumerate(loops):
        depth = sum(1 for j, pj in enumerate(polys) if j != i and _point_in_poly(polys[i][0], pj))
        sign = -1.0 if depth % 2 else 1.0
        total_a += sign * li["area"]
        cx += sign * li["area"] * li["cx"]
        cy += sign * li["area"] * li["cy"]
    c3 = o + (cx / total_a) * u + (cy / total_a) * v if total_a > 0 else o
    return {"area": total_a, "perimeter": perim, "centroid": c3.tolist(), "loops": len(loops)}


def _point_in_poly(pt, poly) -> bool:
    x, y = pt
    xs, ys = poly[:, 0], poly[:, 1]
    xj, yj = np.roll(xs, 1), np.roll(ys, 1)
    cond = ((ys > y) != (yj > y)) & (x < (xj - xs) * (y - ys) / np.where(yj - ys == 0, 1e-300, yj - ys) + xs)
    return bool(cond.sum() % 2)


# ----------------------------------------------------- projected / frontal area
@njit(parallel=False)
def _raster_tris(p2, faces, x0, y0, h, nx, ny, img):
    for f in range(faces.shape[0]):
        ax, ay = p2[faces[f, 0], 0], p2[faces[f, 0], 1]
        bx, by = p2[faces[f, 1], 0], p2[faces[f, 1], 1]
        cx, cy = p2[faces[f, 2], 0], p2[faces[f, 2], 1]
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-300:
            continue
        i0 = max(int((min(ax, bx, cx) - x0) / h), 0)
        i1 = min(int((max(ax, bx, cx) - x0) / h) + 1, nx - 1)
        j0 = max(int((min(ay, by, cy) - y0) / h), 0)
        j1 = min(int((max(ay, by, cy) - y0) / h) + 1, ny - 1)
        for i in range(i0, i1 + 1):
            px = x0 + (i + 0.5) * h
            for j in range(j0, j1 + 1):
                if img[i, j]:
                    continue
                py = y0 + (j + 0.5) * h
                l1 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) / den
                l2 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / den
                l3 = 1.0 - l1 - l2
                if l1 >= 0 and l2 >= 0 and l3 >= 0:
                    img[i, j] = True


def projected_area(meshes: list[TriMesh], direction=(1.0, 0.0, 0.0), resolution: int = 800) -> dict:
    """Silhouette area seen along ``direction`` (frontal area for aero when direction=flow)."""
    d = np.asarray(direction, float)
    d /= np.linalg.norm(d)
    u = np.cross(d, [0, 0, 1.0] if abs(d[2]) < 0.9 else [0, 1.0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    pts = [np.stack([m.vertices @ u, m.vertices @ v], 1) for m in meshes]
    allp = np.concatenate(pts)
    lo, hi = allp.min(0), allp.max(0)
    span = (hi - lo).max()
    h = span / resolution
    nx = int((hi[0] - lo[0]) / h) + 2
    ny = int((hi[1] - lo[1]) / h) + 2
    img = np.zeros((nx, ny), dtype=np.bool_)
    for m, p2 in zip(meshes, pts):
        _raster_tris(p2, m.faces, lo[0] - h * 0.5, lo[1] - h * 0.5, h, nx, ny, img)
    area = float(img.sum() * h * h)
    return {"area": area, "pixel_size": h, "resolution_error_estimate": float(2 * (nx + ny) * h * h * 0.5),
            "u_axis": u.tolist(), "v_axis": v.tolist()}


# ------------------------------------------------------ point / triangle distance
@njit
def _closest_on_tri(p, a, b, c):
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = ab @ ap
    d2 = ac @ ap
    if d1 <= 0 and d2 <= 0:
        return a
    bp = p - b
    d3 = ab @ bp
    d4 = ac @ bp
    if d3 >= 0 and d4 <= d3:
        return b
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        return a + (d1 / (d1 - d3)) * ab
    cp = p - c
    d5 = ab @ cp
    d6 = ac @ cp
    if d6 >= 0 and d5 <= d6:
        return c
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        return a + (d2 / (d2 - d6)) * ac
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return b + w * (c - b)
    den = 1.0 / (va + vb + vc)
    v = vb * den
    w = vc * den
    return a + ab * v + ac * w


@njit(parallel=True)
def _min_dist_points(P, V, F, cand):
    n = P.shape[0]
    best = np.full(n, 1e300)
    bestp = np.zeros((n, 3))
    for i in prange(n):
        for k in range(cand.shape[1]):
            f = cand[i, k]
            if f < 0:
                continue
            q = _closest_on_tri(P[i], V[F[f, 0]], V[F[f, 1]], V[F[f, 2]])
            dd = np.sqrt(((P[i] - q) ** 2).sum())
            if dd < best[i]:
                best[i] = dd
                bestp[i] = q
    return best, bestp


def point_distances(points: np.ndarray, mesh: TriMesh, k: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Approximate unsigned distance from points to a mesh using KD-tree candidate faces."""
    from scipy.spatial import cKDTree

    cen = mesh.face_centers()
    tree = cKDTree(cen)
    k = min(k, mesh.n_faces)
    _, idx = tree.query(points, k=k)
    idx = np.asarray(idx).reshape(len(points), -1).astype(np.int64)
    return _min_dist_points(np.ascontiguousarray(points, float), mesh.vertices, mesh.faces, idx)


def clearance(a: TriMesh, b: TriMesh, max_samples: int = 200000) -> dict:
    """Minimum distance between two components (symmetric, vertex-to-surface)."""
    def one(src, dst):
        P = src.vertices
        if len(P) > max_samples:
            P = P[np.random.default_rng(0).choice(len(P), max_samples, replace=False)]
        d, q = point_distances(P, dst)
        i = int(np.argmin(d))
        return float(d[i]), P[i], q[i]

    d1, p1, q1 = one(a, b)
    d2, p2, q2 = one(b, a)
    if d1 <= d2:
        return {"distance": d1, "point_a": p1.tolist(), "point_b": q1.tolist()}
    return {"distance": d2, "point_a": q2.tolist(), "point_b": p2.tolist()}


# -------------------------------------------------------------- voxelisation
@njit(parallel=True)
def _parity_fill(V, F, origin, h, nx, ny, nz, axis, out_count):
    """Ray-parity voxelisation along ``axis``; increments out_count where inside."""
    # map axes: a = ray axis, b, c = the two transverse axes
    a = axis
    b = (axis + 1) % 3
    c = (axis + 2) % 3
    dims = np.array([nx, ny, nz])
    nb = dims[b]
    nc = dims[c]
    na = dims[a]
    # per-column hit lists via two-pass counting
    counts = np.zeros(nb * nc, np.int64)
    eps_b = 1.234567e-4 * h
    eps_c = 2.345678e-4 * h
    nf = F.shape[0]
    for f in range(nf):
        p0 = V[F[f, 0]]
        p1 = V[F[f, 1]]
        p2 = V[F[f, 2]]
        bmin = min(p0[b], p1[b], p2[b])
        bmax = max(p0[b], p1[b], p2[b])
        cmin = min(p0[c], p1[c], p2[c])
        cmax = max(p0[c], p1[c], p2[c])
        j0 = max(int(np.ceil((bmin - origin[b] - eps_b) / h - 0.5)), 0)
        j1 = min(int(np.floor((bmax - origin[b] - eps_b) / h - 0.5)), nb - 1)
        k0 = max(int(np.ceil((cmin - origin[c] - eps_c) / h - 0.5)), 0)
        k1 = min(int(np.floor((cmax - origin[c] - eps_c) / h - 0.5)), nc - 1)
        for j in range(j0, j1 + 1):
            for k in range(k0, k1 + 1):
                counts[j * nc + k] += 1
    offs = np.zeros(nb * nc + 1, np.int64)
    for i in range(nb * nc):
        offs[i + 1] = offs[i] + counts[i]
    hits = np.full(offs[-1], np.nan)
    fillc = np.zeros(nb * nc, np.int64)
    for f in range(nf):
        p0 = V[F[f, 0]]
        p1 = V[F[f, 1]]
        p2 = V[F[f, 2]]
        bmin = min(p0[b], p1[b], p2[b])
        bmax = max(p0[b], p1[b], p2[b])
        cmin = min(p0[c], p1[c], p2[c])
        cmax = max(p0[c], p1[c], p2[c])
        j0 = max(int(np.ceil((bmin - origin[b] - eps_b) / h - 0.5)), 0)
        j1 = min(int(np.floor((bmax - origin[b] - eps_b) / h - 0.5)), nb - 1)
        k0 = max(int(np.ceil((cmin - origin[c] - eps_c) / h - 0.5)), 0)
        k1 = min(int(np.floor((cmax - origin[c] - eps_c) / h - 0.5)), nc - 1)
        for j in range(j0, j1 + 1):
            pb = origin[b] + (j + 0.5) * h + eps_b
            for k in range(k0, k1 + 1):
                pc = origin[c] + (k + 0.5) * h + eps_c
                # 2D barycentric in (b,c)
                d = (p1[c] - p2[c]) * (p0[b] - p2[b]) + (p2[b] - p1[b]) * (p0[c] - p2[c])
                if abs(d) < 1e-300:
                    continue
                l0 = ((p1[c] - p2[c]) * (pb - p2[b]) + (p2[b] - p1[b]) * (pc - p2[c])) / d
                l1 = ((p2[c] - p0[c]) * (pb - p2[b]) + (p0[b] - p2[b]) * (pc - p2[c])) / d
                l2 = 1.0 - l0 - l1
                if l0 >= 0 and l1 >= 0 and l2 >= 0:
                    col = j * nc + k
                    hits[offs[col] + fillc[col]] = l0 * p0[a] + l1 * p1[a] + l2 * p2[a]
                    fillc[col] += 1
    for col in prange(nb * nc):
        n = fillc[col]
        if n < 2:
            continue
        hs = np.sort(hits[offs[col]:offs[col] + n])
        j = col // nc
        k = col % nc
        for q in range(0, n - 1, 2):
            s0 = int(np.ceil((hs[q] - origin[a]) / h - 0.5))
            s1 = int(np.floor((hs[q + 1] - origin[a]) / h - 0.5))
            s0 = max(s0, 0)
            s1 = min(s1, na - 1)
            for s in range(s0, s1 + 1):
                if a == 0:
                    out_count[s, j, k] += 1
                elif a == 1:
                    out_count[k, s, j] += 1
                else:
                    out_count[j, k, s] += 1


def voxelize(mesh: TriMesh, origin, spacing: float, shape, robust: bool = True) -> np.ndarray:
    """Solid voxelisation of a closed mesh on a regular grid (cell centres).

    With ``robust`` the parity test is run along all three axes and a cell is
    solid if at least two agree, which tolerates small holes / bad facets.
    """
    nx, ny, nz = (int(s) for s in shape)
    origin = np.asarray(origin, float)
    cnt = np.zeros((nx, ny, nz), np.int8)
    axes = (0, 1, 2) if robust else (0,)
    for ax in axes:
        _parity_fill(mesh.vertices, mesh.faces, origin, float(spacing), nx, ny, nz, ax, cnt)
    return cnt >= (2 if robust else 1)


@njit(parallel=True)
def _surface_mark(V, F, origin, h, nx, ny, nz, out):
    for f in prange(F.shape[0]):
        p0 = V[F[f, 0]]
        p1 = V[F[f, 1]]
        p2 = V[F[f, 2]]
        l = max(np.sqrt(((p1 - p0) ** 2).sum()), np.sqrt(((p2 - p0) ** 2).sum()), np.sqrt(((p2 - p1) ** 2).sum()))
        n = int(l / (0.5 * h)) + 2
        for i in range(n + 1):
            for j in range(n + 1 - i):
                u = i / n
                v = j / n
                p = p0 + u * (p1 - p0) + v * (p2 - p0)
                ix = int((p[0] - origin[0]) / h)
                iy = int((p[1] - origin[1]) / h)
                iz = int((p[2] - origin[2]) / h)
                if 0 <= ix < nx and 0 <= iy < ny and 0 <= iz < nz:
                    out[ix, iy, iz] = True


def voxelize_surface(mesh: TriMesh, origin, spacing: float, shape) -> np.ndarray:
    """Mark cells touched by the surface (for thin / open geometry such as panels)."""
    nx, ny, nz = (int(s) for s in shape)
    out = np.zeros((nx, ny, nz), np.bool_)
    _surface_mark(mesh.vertices, mesh.faces, np.asarray(origin, float), float(spacing), nx, ny, nz, out)
    return out


def interference(a: TriMesh, b: TriMesh, spacing: float | None = None) -> dict:
    """Overlap volume between two closed components (voxel estimate)."""
    lo = np.maximum(a.bounds[0], b.bounds[0])
    hi = np.minimum(a.bounds[1], b.bounds[1])
    if np.any(hi <= lo):
        return {"interferes": False, "volume": 0.0, "spacing": spacing}
    spacing = spacing or float(min(a.extents.min(), b.extents.min())) / 60.0
    shape = np.maximum(np.ceil((hi - lo) / spacing).astype(int), 1)
    va = voxelize(a, lo, spacing, shape)
    vb = voxelize(b, lo, spacing, shape)
    both = va & vb
    vol = float(both.sum() * spacing ** 3)
    center = None
    if both.any():
        idx = np.argwhere(both)
        center = (lo + (idx.mean(0) + 0.5) * spacing).tolist()
    return {"interferes": vol > 0, "volume": vol, "spacing": spacing, "center": center,
            "uncertainty": float(spacing ** 3 * max(1, both.sum()) ** (2 / 3) * 6)}


# ---------------------------------------------------------------- decimation
def decimate(mesh: TriMesh, target_faces: int) -> TriMesh:
    """Fast vertex-clustering decimation for display LOD (not for analysis)."""
    if mesh.n_faces <= target_faces:
        return mesh
    ext = mesh.extents
    vol_proxy = max(ext.prod(), 1e-30)
    # pick cell size so that about target/2 vertices remain
    cell = (vol_proxy / max(target_faces / 2, 1)) ** (1 / 3)
    for _ in range(12):
        q = np.floor((mesh.vertices - mesh.bounds[0]) / cell).astype(np.int64)
        _, inv = np.unique(q, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        f = inv[mesh.faces]
        ok = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
        if ok.sum() <= target_faces * 1.15:
            break
        cell *= 1.25
    nv = inv.max() + 1
    acc = np.zeros((nv, 3))
    cnt = np.zeros(nv)
    np.add.at(acc, inv, mesh.vertices)
    np.add.at(cnt, inv, 1)
    V = acc / cnt[:, None]
    F = np.unique(np.sort(f[ok], axis=1), axis=0, return_index=True)[1]
    F = f[ok][np.sort(F)]
    out = TriMesh(V, F, mesh.name, dict(mesh.meta))
    out.meta["decimated_from"] = mesh.n_faces
    return out
