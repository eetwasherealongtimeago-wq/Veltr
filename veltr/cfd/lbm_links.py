"""Wall-distance fractions for interpolated bounce-back.

For every link between a fluid lattice node x and a solid node x - c_i the
fraction q in (0, 1] is the distance from x to the true surface along -c_i,
in units of the link length. Plain half-way bounce-back assumes q = 1/2
everywhere, which turns curved surfaces into staircases. The interpolated
scheme of Bouzidi, Firdaouss & Lallemand (2001) uses q to place the wall
where the mesh says it is.

Links are ray-cast against the triangles of all bodies (in lattice
coordinates) through a uniform bin grid. A link whose ray finds no triangle
(the voxelisation and the mesh disagree, e.g. at a crack in the mesh) keeps
q = 1/2, that is plain bounce-back.
"""
from __future__ import annotations

import numpy as np

from ..core.jit import njit, prange
from .lbm_kernels import C

BIN = 4  # bin edge in lattice cells


@njit(parallel=True)
def _boundary_nodes(solid, out):
    nx, ny, nz = solid.shape
    for x in prange(nx):
        for y in range(ny):
            for z in range(nz):
                if solid[x, y, z]:
                    continue
                for i in range(1, 19):
                    xs = x - C[i, 0]
                    ys = y - C[i, 1]
                    zs = z - C[i, 2]
                    if 0 <= xs < nx and 0 <= ys < ny and 0 <= zs < nz and solid[xs, ys, zs]:
                        out[x, y, z] = True
                        break


@njit
def _bin_triangles(V, F, nbx, nby, nbz):
    nt = F.shape[0]
    counts = np.zeros(nbx * nby * nbz + 1, np.int64)
    for t in range(nt):
        lo = np.minimum(np.minimum(V[F[t, 0]], V[F[t, 1]]), V[F[t, 2]])
        hi = np.maximum(np.maximum(V[F[t, 0]], V[F[t, 1]]), V[F[t, 2]])
        b0 = np.maximum((lo - 1.0) // BIN, 0).astype(np.int64)
        b1 = (hi + 1.0) // BIN
        for bx in range(b0[0], min(int(b1[0]), nbx - 1) + 1):
            for by in range(b0[1], min(int(b1[1]), nby - 1) + 1):
                for bz in range(b0[2], min(int(b1[2]), nbz - 1) + 1):
                    counts[(bx * nby + by) * nbz + bz + 1] += 1
    start = np.cumsum(counts)
    fill = start[:-1].copy()
    items = np.empty(start[-1], np.int64)
    for t in range(nt):
        lo = np.minimum(np.minimum(V[F[t, 0]], V[F[t, 1]]), V[F[t, 2]])
        hi = np.maximum(np.maximum(V[F[t, 0]], V[F[t, 1]]), V[F[t, 2]])
        b0 = np.maximum((lo - 1.0) // BIN, 0).astype(np.int64)
        b1 = (hi + 1.0) // BIN
        for bx in range(b0[0], min(int(b1[0]), nbx - 1) + 1):
            for by in range(b0[1], min(int(b1[1]), nby - 1) + 1):
                for bz in range(b0[2], min(int(b1[2]), nbz - 1) + 1):
                    k = (bx * nby + by) * nbz + bz
                    items[fill[k]] = t
                    fill[k] += 1
    return start, items


@njit(fastmath=False)
def _ray_tri(ox, oy, oz, dx, dy, dz, a, b, c):
    """Moller-Trumbore: parameter t of the hit along o + t d, or -1."""
    e1x, e1y, e1z = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    e2x, e2y, e2z = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    px = dy * e2z - dz * e2y
    py = dz * e2x - dx * e2z
    pz = dx * e2y - dy * e2x
    det = e1x * px + e1y * py + e1z * pz
    if abs(det) < 1e-14:
        return -1.0
    inv = 1.0 / det
    tx, ty, tz = ox - a[0], oy - a[1], oz - a[2]
    u = (tx * px + ty * py + tz * pz) * inv
    if u < -1e-9 or u > 1.0 + 1e-9:
        return -1.0
    qx = ty * e1z - tz * e1y
    qy = tz * e1x - tx * e1z
    qz = tx * e1y - ty * e1x
    v = (dx * qx + dy * qy + dz * qz) * inv
    if v < -1e-9 or u + v > 1.0 + 1e-9:
        return -1.0
    return (e2x * qx + e2y * qy + e2z * qz) * inv


@njit(parallel=True)
def _fractions(solid, nodes, V, F, start, items, nby, nbz, nbx, qtab, misses):
    nx, ny, nz = solid.shape
    for b in prange(nodes.shape[0]):
        x, y, z = nodes[b, 0], nodes[b, 1], nodes[b, 2]
        for i in range(19):
            qtab[b, i] = 0.0
        for i in range(1, 19):
            cx, cy, cz = C[i, 0], C[i, 1], C[i, 2]
            xs, ys, zs = x - cx, y - cy, z - cz
            if not (0 <= xs < nx and 0 <= ys < ny and 0 <= zs < nz) or not solid[xs, ys, zs]:
                continue
            best = 2.0
            # bins overlapped by the link's bounding box
            bx0 = max(min(x, xs) // BIN, 0)
            bx1 = min(max(x, xs) // BIN, nbx - 1)
            by0 = max(min(y, ys) // BIN, 0)
            by1 = min(max(y, ys) // BIN, nby - 1)
            bz0 = max(min(z, zs) // BIN, 0)
            bz1 = min(max(z, zs) // BIN, nbz - 1)
            for bx in range(bx0, bx1 + 1):
                for by in range(by0, by1 + 1):
                    for bz in range(bz0, bz1 + 1):
                        k = (bx * nby + by) * nbz + bz
                        for j in range(start[k], start[k + 1]):
                            t = items[j]
                            h = _ray_tri(float(x), float(y), float(z), float(-cx), float(-cy), float(-cz),
                                         V[F[t, 0]], V[F[t, 1]], V[F[t, 2]])
                            if 0.0 <= h <= 1.0 + 1e-9 and h < best:
                                best = h
            if best <= 1.0 + 1e-9:
                qtab[b, i] = min(max(best, 1e-3), 1.0)
            else:
                qtab[b, i] = 0.5
                misses[b] += 1


def link_fractions(solid: np.ndarray, meshes_lattice: list, q_min: float = 0.0) -> tuple[np.ndarray, np.ndarray, dict]:
    """(bidx, qtab, info): bidx[x,y,z] is the row of qtab for boundary fluid nodes (-1 elsewhere); qtab[row, i]
    is q for direction i when x - c_i is solid (0 otherwise)."""
    nx, ny, nz = solid.shape
    bnd = np.zeros(solid.shape, np.bool_)
    _boundary_nodes(solid, bnd)
    nodes = np.argwhere(bnd).astype(np.int64)
    bidx = np.full(solid.shape, -1, np.int32)
    bidx[bnd] = np.arange(len(nodes), dtype=np.int32)
    qtab = np.zeros((len(nodes), 19), np.float32)
    if len(nodes) == 0:
        return bidx, qtab, {"boundary_nodes": 0, "links": 0, "missed_links": 0}
    V = np.concatenate([m[0] for m in meshes_lattice]).astype(np.float64)
    offs = np.cumsum([0] + [len(m[0]) for m in meshes_lattice])
    F = np.concatenate([m[1] + o for m, o in zip(meshes_lattice, offs[:-1])]).astype(np.int64)
    nbx, nby, nbz = (nx + BIN - 1) // BIN, (ny + BIN - 1) // BIN, (nz + BIN - 1) // BIN
    start, items = _bin_triangles(V, F, nbx, nby, nbz)
    misses = np.zeros(len(nodes), np.int64)
    _fractions(solid, nodes, V, F, start, items, nby, nbz, nbx, qtab, misses)
    links = int((qtab > 0).sum())
    q = qtab[qtab > 0]
    n_small = int((q < q_min).sum())
    if q_min > 0:
        np.maximum(qtab, np.where(qtab > 0, np.float32(q_min), np.float32(0)), out=qtab)
    return bidx, qtab, {"boundary_nodes": int(len(nodes)), "links": links, "missed_links": int(misses.sum()),
                        "q_mean": float(q.mean()) if len(q) else None,
                        "q_min": q_min, "links_below_q_min": n_small}
