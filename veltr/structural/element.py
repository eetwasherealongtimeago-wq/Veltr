"""Isoparametric tetrahedral elements (tet4 / tet10), quadrature and
vectorised element matrices shared by the structural and thermal solvers."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from ..meshing.tet import TET10_EDGES


# --------------------------------------------------------------- quadrature
@lru_cache(maxsize=None)
def tet_quadrature(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Collapsed Gauss-Legendre rule on the unit tetrahedron (n^3 points).

    Exact for polynomials of total degree <= 2n-3 (plus Jacobian), always
    positive weights. Points are (xi, eta, zeta).
    """
    g, w = np.polynomial.legendre.leggauss(n)
    g = 0.5 * (g + 1)
    w = 0.5 * w
    pts, wts = [], []
    for a, wa in zip(g, w):
        for b, wb in zip(g, w):
            for c, wc in zip(g, w):
                xi = a
                eta = b * (1 - a)
                zeta = c * (1 - a) * (1 - b)
                pts.append((xi, eta, zeta))
                wts.append(wa * wb * wc * (1 - a) ** 2 * (1 - b))
    return np.array(pts), np.array(wts)


def keast4() -> tuple[np.ndarray, np.ndarray]:
    a, b = 0.5854101966249685, 0.1381966011250105
    pts = np.array([[b, b, b], [a, b, b], [b, a, b], [b, b, a]])
    return pts, np.full(4, 1 / 24)


@lru_cache(maxsize=None)
def tri_quadrature(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Collapsed Gauss rule on the unit triangle, points (s, t)."""
    g, w = np.polynomial.legendre.leggauss(n)
    g = 0.5 * (g + 1)
    w = 0.5 * w
    pts, wts = [], []
    for a, wa in zip(g, w):
        for b, wb in zip(g, w):
            pts.append((a, b * (1 - a)))
            wts.append(wa * wb * (1 - a))
    return np.array(pts), np.array(wts)


# ------------------------------------------------------------ shape functions
def tet_shape(pts: np.ndarray, order: int) -> tuple[np.ndarray, np.ndarray]:
    """Shape functions N (Q, n) and natural derivatives dN (Q, n, 3)."""
    pts = np.atleast_2d(pts)
    xi, eta, zeta = pts[:, 0], pts[:, 1], pts[:, 2]
    L = np.stack([1 - xi - eta - zeta, xi, eta, zeta], 1)
    dL = np.array([[-1, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    Q = len(pts)
    if order == 1:
        return L, np.broadcast_to(dL, (Q, 4, 3)).copy()
    N = np.zeros((Q, 10))
    dN = np.zeros((Q, 10, 3))
    for i in range(4):
        N[:, i] = L[:, i] * (2 * L[:, i] - 1)
        dN[:, i, :] = (4 * L[:, i] - 1)[:, None] * dL[i]
    for k, (a, b) in enumerate(TET10_EDGES):
        N[:, 4 + k] = 4 * L[:, a] * L[:, b]
        dN[:, 4 + k, :] = 4 * (L[:, b][:, None] * dL[a] + L[:, a][:, None] * dL[b])
    return N, dN


def tri_shape(pts: np.ndarray, order: int) -> np.ndarray:
    s, t = pts[:, 0], pts[:, 1]
    L = np.stack([1 - s - t, s, t], 1)
    if order == 1:
        return L
    N = np.zeros((len(pts), 6))
    for i in range(3):
        N[:, i] = L[:, i] * (2 * L[:, i] - 1)
    for k, (a, b) in enumerate([(0, 1), (1, 2), (2, 0)]):
        N[:, 3 + k] = 4 * L[:, a] * L[:, b]
    return N


NODE_NATURAL = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
                         [0.5, 0, 0], [0.5, 0.5, 0], [0, 0.5, 0], [0, 0, 0.5], [0, 0.5, 0.5], [0.5, 0, 0.5]], float)


# ----------------------------------------------------------------- geometry
def jacobians(nodes: np.ndarray, elems: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Constant Jacobian of straight-sided tets: J (E,3,3) [dx/dxi], invJ, detJ."""
    x = nodes[elems[:, :4]]
    J = np.stack([x[:, 1] - x[:, 0], x[:, 2] - x[:, 0], x[:, 3] - x[:, 0]], axis=2)
    det = np.linalg.det(J)
    inv = np.linalg.inv(J)
    return J, inv, det


def grad_N(dN_nat: np.ndarray, invJ: np.ndarray) -> np.ndarray:
    """Physical gradients: (E,Q,n,3) from natural (Q,n,3) and invJ (E,3,3)."""
    return np.einsum("qnk,eki->eqni", dN_nat, invJ)


def B_matrices(G: np.ndarray) -> np.ndarray:
    """Strain-displacement B (E,Q,6,3n) from gradients G (E,Q,n,3)."""
    E, Q, n, _ = G.shape
    B = np.zeros((E, Q, 6, 3 * n))
    gx, gy, gz = G[..., 0], G[..., 1], G[..., 2]
    B[:, :, 0, 0::3] = gx
    B[:, :, 1, 1::3] = gy
    B[:, :, 2, 2::3] = gz
    B[:, :, 3, 0::3] = gy
    B[:, :, 3, 1::3] = gx
    B[:, :, 4, 1::3] = gz
    B[:, :, 4, 2::3] = gy
    B[:, :, 5, 0::3] = gz
    B[:, :, 5, 2::3] = gx
    return B


def stiffness_rule(order: int):
    return keast4() if order == 2 else (np.array([[0.25, 0.25, 0.25]]), np.array([1 / 6]))


def mass_rule(order: int):
    return tet_quadrature(4 if order == 2 else 2)


def dof_indices(elems: np.ndarray, ndof: int = 3) -> np.ndarray:
    n = elems.shape[1]
    idx = (elems[:, :, None] * ndof + np.arange(ndof)[None, None, :]).reshape(len(elems), n * ndof)
    return idx


def assemble(idx: np.ndarray, Ke: np.ndarray, size: int):
    """Sum element matrices (E,k,k) into a CSR matrix."""
    from scipy.sparse import coo_matrix

    E, k = idx.shape
    rows = np.broadcast_to(idx[:, :, None], (E, k, k)).ravel()
    cols = np.broadcast_to(idx[:, None, :], (E, k, k)).ravel()
    A = coo_matrix((Ke.ravel(), (rows, cols)), shape=(size, size)).tocsr()
    A.sum_duplicates()
    return A


def chunks(n: int, size: int):
    for s in range(0, n, size):
        yield slice(s, min(n, s + size))
