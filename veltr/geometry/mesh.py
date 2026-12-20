"""Triangle surface mesh: the geometric currency of Veltr.

All geometry is stored in SI units (metres). Importers convert on load and
remember the source unit so values can be displayed in the user's units.
"""
from __future__ import annotations

import base64
import hashlib
from dataclasses import dataclass, field

import numpy as np


@dataclass
class MassProperties:
    volume: float
    mass: float
    center_of_mass: np.ndarray
    inertia: np.ndarray  # 3x3 about the centre of mass, kg m^2
    principal_moments: np.ndarray
    principal_axes: np.ndarray  # columns are axes
    surface_area: float

    def to_dict(self) -> dict:
        return {
            "volume": float(self.volume),
            "mass": float(self.mass),
            "center_of_mass": self.center_of_mass.tolist(),
            "inertia": self.inertia.tolist(),
            "principal_moments": self.principal_moments.tolist(),
            "principal_axes": self.principal_axes.T.tolist(),
            "surface_area": float(self.surface_area),
        }


@dataclass
class TriMesh:
    vertices: np.ndarray
    faces: np.ndarray
    name: str = "mesh"
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.vertices = np.ascontiguousarray(self.vertices, dtype=np.float64).reshape(-1, 3)
        self.faces = np.ascontiguousarray(self.faces, dtype=np.int64).reshape(-1, 3)

    # ------------------------------------------------------------------ basics
    @property
    def n_vertices(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def n_faces(self) -> int:
        return int(self.faces.shape[0])

    def copy(self, name: str | None = None) -> "TriMesh":
        return TriMesh(self.vertices.copy(), self.faces.copy(), name or self.name, dict(self.meta))

    @property
    def triangles(self) -> np.ndarray:
        return self.vertices[self.faces]

    def face_cross(self) -> np.ndarray:
        t = self.triangles
        return np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])

    def face_areas(self) -> np.ndarray:
        return 0.5 * np.linalg.norm(self.face_cross(), axis=1)

    def face_normals(self) -> np.ndarray:
        c = self.face_cross()
        n = np.linalg.norm(c, axis=1, keepdims=True)
        n[n == 0] = 1.0
        return c / n

    def face_centers(self) -> np.ndarray:
        return self.triangles.mean(axis=1)

    def vertex_normals(self) -> np.ndarray:
        c = self.face_cross()  # area weighted
        vn = np.zeros_like(self.vertices)
        for k in range(3):
            np.add.at(vn, self.faces[:, k], c)
        n = np.linalg.norm(vn, axis=1, keepdims=True)
        n[n == 0] = 1.0
        return vn / n

    @property
    def area(self) -> float:
        return float(self.face_areas().sum())

    @property
    def signed_volume(self) -> float:
        t = self.triangles
        return float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6.0)

    @property
    def volume(self) -> float:
        return abs(self.signed_volume)

    @property
    def bounds(self) -> np.ndarray:
        if self.n_vertices == 0:
            return np.zeros((2, 3))
        return np.array([self.vertices.min(axis=0), self.vertices.max(axis=0)])

    @property
    def extents(self) -> np.ndarray:
        b = self.bounds
        return b[1] - b[0]

    @property
    def diagonal(self) -> float:
        return float(np.linalg.norm(self.extents))

    # -------------------------------------------------------------- transforms
    def transformed(self, matrix: np.ndarray) -> "TriMesh":
        m = np.asarray(matrix, dtype=np.float64)
        v = self.vertices @ m[:3, :3].T + m[:3, 3]
        out = TriMesh(v, self.faces.copy(), self.name, dict(self.meta))
        if np.linalg.det(m[:3, :3]) < 0:
            out.faces = out.faces[:, ::-1].copy()
        return out

    def translated(self, offset) -> "TriMesh":
        return TriMesh(self.vertices + np.asarray(offset, float), self.faces.copy(), self.name, dict(self.meta))

    def scaled(self, s) -> "TriMesh":
        s = np.broadcast_to(np.asarray(s, float), (3,))
        out = TriMesh(self.vertices * s, self.faces.copy(), self.name, dict(self.meta))
        if np.prod(s) < 0:
            out.faces = out.faces[:, ::-1].copy()
        return out

    # ---------------------------------------------------------------- topology
    def edges_unique(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (unique undirected edges (E,2), number of faces using each)."""
        e = np.concatenate([self.faces[:, [0, 1]], self.faces[:, [1, 2]], self.faces[:, [2, 0]]])
        e.sort(axis=1)
        uniq, counts = np.unique(e, axis=0, return_counts=True)
        return uniq, counts

    def topology_report(self) -> dict:
        if self.n_faces == 0:
            return {"faces": 0, "vertices": self.n_vertices, "watertight": False}
        edges, counts = self.edges_unique()
        boundary = int((counts == 1).sum())
        nonmanifold = int((counts > 2).sum())
        d_edges = np.concatenate([self.faces[:, [0, 1]], self.faces[:, [1, 2]], self.faces[:, [2, 0]]])
        # consistent orientation: each directed edge appears at most once
        _, dcounts = np.unique(d_edges, axis=0, return_counts=True)
        inconsistent = int((dcounts > 1).sum())
        areas = self.face_areas()
        degenerate = int((areas <= 1e-14 * max(self.diagonal, 1e-12) ** 2).sum())
        n_comp = len(connected_components(self))
        euler = self.n_vertices - len(edges) + self.n_faces
        return {
            "vertices": self.n_vertices,
            "faces": self.n_faces,
            "edges": int(len(edges)),
            "boundary_edges": boundary,
            "nonmanifold_edges": nonmanifold,
            "inconsistent_edges": inconsistent,
            "degenerate_faces": degenerate,
            "components": n_comp,
            "watertight": boundary == 0 and nonmanifold == 0,
            "consistently_oriented": inconsistent == 0,
            "euler_characteristic": int(euler),
            "signed_volume": self.signed_volume,
            "area": self.area,
        }

    # ----------------------------------------------------------- mass, inertia
    def mass_properties(self, density: float = 1.0) -> MassProperties:
        """Exact solid mass properties of a closed, outward-oriented mesh.

        Uses the divergence-theorem formulation of D. Eberly, "Polyhedral Mass
        Properties (Revisited)", 2002.
        """
        t = self.triangles
        x0, y0, z0 = t[:, 0, 0], t[:, 0, 1], t[:, 0, 2]
        x1, y1, z1 = t[:, 1, 0], t[:, 1, 1], t[:, 1, 2]
        x2, y2, z2 = t[:, 2, 0], t[:, 2, 1], t[:, 2, 2]
        d = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])

        def sub(w0, w1, w2):
            temp0 = w0 + w1
            f1 = temp0 + w2
            temp1 = w0 * w0
            temp2 = temp1 + w1 * temp0
            f2 = temp2 + w2 * f1
            f3 = w0 * temp1 + w1 * temp2 + w2 * f2
            g0 = f2 + w0 * (f1 + w0)
            g1 = f2 + w1 * (f1 + w1)
            g2 = f2 + w2 * (f1 + w2)
            return f1, f2, f3, g0, g1, g2

        f1x, f2x, f3x, g0x, g1x, g2x = sub(x0, x1, x2)
        f1y, f2y, f3y, g0y, g1y, g2y = sub(y0, y1, y2)
        f1z, f2z, f3z, g0z, g1z, g2z = sub(z0, z1, z2)
        intg = np.array([
            (d[:, 0] * f1x).sum() / 6.0,
            (d[:, 0] * f2x).sum() / 24.0,
            (d[:, 1] * f2y).sum() / 24.0,
            (d[:, 2] * f2z).sum() / 24.0,
            (d[:, 0] * f3x).sum() / 60.0,
            (d[:, 1] * f3y).sum() / 60.0,
            (d[:, 2] * f3z).sum() / 60.0,
            (d[:, 0] * (y0 * g0x + y1 * g1x + y2 * g2x)).sum() / 120.0,
            (d[:, 1] * (z0 * g0y + z1 * g1y + z2 * g2y)).sum() / 120.0,
            (d[:, 2] * (x0 * g0z + x1 * g1z + x2 * g2z)).sum() / 120.0,
        ])
        vol = intg[0]
        sign = 1.0 if vol >= 0 else -1.0
        intg = intg * sign
        vol = abs(vol)
        if vol < 1e-30:
            raise ValueError("Mesh encloses no volume: is it closed and consistently oriented?")
        cm = intg[1:4] / vol
        ixx = intg[5] + intg[6] - vol * (cm[1] ** 2 + cm[2] ** 2)
        iyy = intg[4] + intg[6] - vol * (cm[2] ** 2 + cm[0] ** 2)
        izz = intg[4] + intg[5] - vol * (cm[0] ** 2 + cm[1] ** 2)
        ixy = -(intg[7] - vol * cm[0] * cm[1])
        iyz = -(intg[8] - vol * cm[1] * cm[2])
        ixz = -(intg[9] - vol * cm[2] * cm[0])
        inertia = density * np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])
        w, v = np.linalg.eigh(inertia)
        return MassProperties(vol, vol * density, cm, inertia, w, v, self.area)

    def shell_mass_properties(self, thickness: float, density: float) -> MassProperties:
        """Mass properties treating the surface as a thin shell of given thickness."""
        areas = self.face_areas()
        t = self.triangles
        m_f = areas * thickness * density
        mass = m_f.sum()
        c = t.mean(axis=1)
        cm = (m_f[:, None] * c).sum(axis=0) / mass
        # second moments of each triangle (exact for linear triangles)
        rel = t - cm
        # covariance of a triangle: A/12 * (sum vi vi^T + (sum vi)(sum vi)^T)
        s = rel.sum(axis=1)
        cov = (np.einsum("fki,fkj->fij", rel, rel) + np.einsum("fi,fj->fij", s, s)) / 12.0
        cov = (cov * m_f[:, None, None]).sum(axis=0)
        inertia = np.trace(cov) * np.eye(3) - cov
        w, v = np.linalg.eigh(inertia)
        return MassProperties(float(areas.sum() * thickness), float(mass), cm, inertia, w, v, float(areas.sum()))

    # ------------------------------------------------------------ fingerprint
    def content_hash(self) -> str:
        h = hashlib.sha1()
        h.update(np.round(self.vertices, 9).astype(np.float64).tobytes())
        h.update(self.faces.astype(np.int64).tobytes())
        return h.hexdigest()[:16]

    # ------------------------------------------------------------ serialisation
    def to_payload(self, scalars: dict | None = None) -> dict:
        """Compact JSON payload for the viewport (base64 float32 / uint32)."""
        out = {
            "name": self.name,
            "positions": b64(self.vertices.astype(np.float32)),
            "indices": b64(self.faces.astype(np.uint32)),
            "n_vertices": self.n_vertices,
            "n_faces": self.n_faces,
            "bounds": self.bounds.tolist(),
        }
        if scalars:
            out["scalars"] = {k: b64(np.asarray(v, dtype=np.float32)) for k, v in scalars.items()}
        return out


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def merge_meshes(meshes: list[TriMesh], name: str = "merged") -> TriMesh:
    verts, faces, off = [], [], 0
    for m in meshes:
        verts.append(m.vertices)
        faces.append(m.faces + off)
        off += m.n_vertices
    if not verts:
        return TriMesh(np.zeros((0, 3)), np.zeros((0, 3), int), name)
    return TriMesh(np.concatenate(verts), np.concatenate(faces), name)


def connected_components(mesh: TriMesh) -> list[np.ndarray]:
    """Face index arrays of each connected component (faces sharing vertices)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components as cc

    nf, nv = mesh.n_faces, mesh.n_vertices
    if nf == 0:
        return []
    rows = np.repeat(np.arange(nf), 3)
    cols = mesh.faces.ravel() + nf
    a = coo_matrix((np.ones(rows.size), (rows, cols)), shape=(nf + nv, nf + nv))
    _, labels = cc(a, directed=False)
    flab = labels[:nf]
    order = np.argsort(flab, kind="stable")
    splits = np.flatnonzero(np.diff(flab[order])) + 1
    return [np.sort(g) for g in np.split(order, splits)]


def submesh(mesh: TriMesh, face_ids: np.ndarray, name: str | None = None) -> TriMesh:
    f = mesh.faces[face_ids]
    used, inv = np.unique(f.ravel(), return_inverse=True)
    return TriMesh(mesh.vertices[used], inv.reshape(-1, 3), name or mesh.name, dict(mesh.meta))


def split_components(mesh: TriMesh, min_faces: int = 1) -> list[TriMesh]:
    comps = connected_components(mesh)
    out = []
    for i, c in enumerate(sorted(comps, key=len, reverse=True)):
        if len(c) >= min_faces:
            out.append(submesh(mesh, c, f"{mesh.name}_{i + 1}"))
    return out
