"""Surface patches of a tessellated part that Gmsh can remesh.

Gmsh remeshes a tessellated (discrete) surface by mapping each surface patch onto a disk. A patch that is not a disk,
or that turns too far, maps with extreme distortion and the remeshed surface is wrong: a round bar exported as
full-length strips (as CAD exporters tessellate cylinders) kept 250 mm edges at a 7 mm element size, and the volume
mesher then looped for ever on it (tests/test_mesh_patches.py). Gmsh's own classification keeps such a patch whole,
because it accepts patches with holes.

``mesh_patches`` splits a part's surface at its sharp edges (the faces a user picks for loads and supports) and then
splits each face further until every piece is a topological disk (or flat) that turns at most ``max_turn_deg``. The
pieces are what Gmsh remeshes; the faces stay what the user sees.
"""

from __future__ import annotations

import numpy as np

MAX_TURN_DEG = 100.0  # largest angle between a piece's mean normal and any of its triangles
COS_PLANAR = np.cos(np.radians(0.1))  # a face whose triangles all lie within 0.1 degrees of its mean normal is flat


def _edges(F: np.ndarray):
    """Unique edges of F, and for each triangle its three edge ids (edge k joins corners k and k+1)."""
    E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    uniq, inv = np.unique(E, axis=0, return_inverse=True)
    return uniq, inv.ravel().reshape(3, len(F)).T


def _face_pairs(fe: np.ndarray, keep: np.ndarray | None = None):
    """Pairs of triangles (rows of fe, their edge ids) that share an edge used by exactly two of them, optionally only
    across edges where keep[edge id] is True."""
    f = np.repeat(np.arange(len(fe)), 3)
    e = fe.ravel()
    o = np.argsort(e, kind="stable")
    e, f = e[o], f[o]
    start = np.flatnonzero(np.r_[True, e[1:] != e[:-1]])
    count = np.diff(np.r_[start, len(e)])
    two = start[count == 2]
    a, b, eid = f[two], f[two + 1], e[two]
    if keep is not None:
        s = keep[eid]
        a, b = a[s], b[s]
    return a, b


def _components(n: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    g = coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    return connected_components(g, directed=False)[1]


def _euler(F: np.ndarray) -> int:
    """V - E + F of a triangle set: 1 for a disk, 0 for an annulus (a tube), 2 for a closed surface."""
    v = len(np.unique(F))
    e = len(np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0))
    return v - e + len(F)


def _split(V, F, n, area, cen):
    """Two sides of a piece that is not a disk or turns too far, as a boolean per triangle (True = one side)."""
    w = area / area.sum()
    nm = (n * w[:, None]).sum(0)
    if _euler(F) != 1:
        # a tube, ring or closed surface: cut through its centroid, across the second principal direction of its
        # extent, which is along a tube's length or across a ring's width, so both halves are disks
        c0 = (cen * w[:, None]).sum(0)
        d = cen - c0
        C = (d * w[:, None]).T @ d
        _, vec = np.linalg.eigh(C)
        return d @ vec[:, 1] > 0
    # turns too far: split by normal direction, across the direction its normals vary most
    m = nm / max(np.linalg.norm(nm), 1e-300)
    dn = n - m
    C = (dn * w[:, None]).T @ dn
    _, vec = np.linalg.eigh(C)
    return dn @ vec[:, 2] > 0


def mesh_patches(V: np.ndarray, F: np.ndarray, sharp_deg: float = 35.0, max_turn_deg: float = MAX_TURN_DEG):
    """(piece per triangle, face per piece): faces are the surface split at edges sharper than ``sharp_deg``; pieces
    split each face further into disks that turn at most ``max_turn_deg`` (see the module docstring). A piece that
    cannot be split further (one side would be empty) is kept as it is."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    nt = len(F)
    uniq, fe = _edges(F)
    cr = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    area = 0.5 * np.linalg.norm(cr, axis=1)
    n = cr / np.maximum(2 * area, 1e-300)[:, None]
    cen = V[F].mean(axis=1)
    cos_sharp = np.cos(np.radians(sharp_deg))
    # an edge is smooth when the two triangles on it turn less than sharp_deg (edges on 1 or 3+ triangles: sharp)
    smooth_e = np.zeros(len(uniq), bool)
    f = np.repeat(np.arange(nt), 3)
    e = fe.ravel()
    o = np.argsort(e, kind="stable")
    es, fs = e[o], f[o]
    st = np.flatnonzero(np.r_[True, es[1:] != es[:-1]])
    cnt = np.diff(np.r_[st, len(es)])
    two = st[cnt == 2]
    smooth_e[es[two]] = (n[fs[two]] * n[fs[two + 1]]).sum(1) >= cos_sharp
    a, b = _face_pairs(fe, smooth_e)
    face = _components(nt, a, b)
    cos_turn = np.cos(np.radians(max_turn_deg))
    piece = np.full(nt, -1, np.int64)
    parent: list[int] = []
    order = np.argsort(face, kind="stable")
    bounds = np.flatnonzero(np.r_[True, face[order][1:] != face[order][:-1], True])
    todo = [(int(face[order[bounds[i]]]), order[bounds[i]:bounds[i + 1]]) for i in range(len(bounds) - 1)]
    while todo:
        fid, t = todo.pop()
        ok = len(t) < 2
        if not ok:
            w = area[t]
            nm = (n[t] * w[:, None]).sum(0)
            ln = np.linalg.norm(nm)
            cos = n[t] @ (nm / max(ln, 1e-300))
            turned = ln < 1e-12 * w.sum() or (cos < cos_turn).any()
            # planar: Gmsh maps it by projection, holes and all; a cut through it would zig-zag along the input
            # triangles (CAD fans them out from a hole) and drag the mesh down to their size
            ok = not turned and (cos.min() > COS_PLANAR or _euler(F[t]) == 1)
        if not ok:
            side = _split(V, F[t], n[t], area[t], cen[t])
            if side.all() or not side.any():
                ok = True
        if ok:
            piece[t] = len(parent)
            parent.append(fid)
            continue
        la, lb = _face_pairs(fe[t], smooth_e)  # each side's connected parts, within this piece
        same = side[la] == side[lb]
        comp = _components(len(t), la[same], lb[same])
        for c in np.unique(comp):
            todo.append((fid, t[comp == c]))
    return piece, np.asarray(parent, np.int64)
