"""Linear solid mechanics on tet10/tet4 meshes.

Analyses
  * linear static (mechanical + thermal loads, gravity / acceleration)
  * modal (natural frequencies, mode shapes, effective modal mass)
  * linear buckling (eigenvalue, from a reference static stress state)

Assumptions (reported with every result): small displacements and strains,
linear elastic (isotropic or orthotropic) materials, no contact, perfectly
bonded regions sharing nodes. For plasticity, contact or large deformation,
export the same model to CalculiX (see ``calculix.py``).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .. import materials as matlib
from ..meshing.tet import SolidMesh
from .element import (B_matrices, assemble, chunks, dof_indices, grad_N, jacobians, mass_rule, stiffness_rule,
                      tet_shape, tri_quadrature, tri_shape, NODE_NATURAL)

ASSUMPTIONS = [
    "Linear elastic material response (no plasticity, no damage).",
    "Small displacements and rotations (geometrically linear).",
    "No contact: touching parts only interact where they share nodes.",
    "Straight-sided second-order tetrahedra; curved surfaces are faceted at the surface mesh size.",
]


# -------------------------------------------------------------- selections
def select_faces(mesh: SolidMesh, sel: dict) -> np.ndarray:
    """Boundary-face indices for a selection dict.

    kinds: patch (ids), region (ids), plane (point, normal, tol), box (min,max),
    sphere (center, radius), cylinder (point, axis, radius, tol), all.
    Geometric selections test face centroids.
    """
    k = sel.get("kind", "patch")
    F = mesh.boundary_faces
    if k == "all":
        return np.arange(len(F))
    if k == "patch":
        return np.flatnonzero(np.isin(mesh.boundary_face_region, sel["ids"]))
    if k == "region":
        return np.flatnonzero(np.isin(mesh.element_region[mesh.boundary_face_element], sel["ids"]))
    c = mesh.nodes[F[:, :3]].mean(axis=1)
    if k == "plane":
        n = np.asarray(sel["normal"], float)
        n /= np.linalg.norm(n)
        d = (c - np.asarray(sel["point"], float)) @ n
        tol = sel.get("tol", 1e-6 * _diag(mesh))
        return np.flatnonzero(np.abs(d) <= tol)
    if k == "box":
        lo, hi = np.asarray(sel["min"], float), np.asarray(sel["max"], float)
        return np.flatnonzero(np.all((c >= lo) & (c <= hi), axis=1))
    if k == "sphere":
        return np.flatnonzero(np.linalg.norm(c - np.asarray(sel["center"], float), axis=1) <= sel["radius"])
    if k == "cylinder":
        p = np.asarray(sel["point"], float)
        a = np.asarray(sel["axis"], float)
        a /= np.linalg.norm(a)
        r = c - p
        rad = np.linalg.norm(r - np.outer(r @ a, a), axis=1)
        return np.flatnonzero(np.abs(rad - sel["radius"]) <= sel.get("tol", 0.02 * sel["radius"]))
    raise ValueError(f"unknown selection kind {k}")


def select_nodes(mesh: SolidMesh, sel: dict) -> np.ndarray:
    if sel.get("kind") == "nodes":
        return np.asarray(sel["ids"], np.int64)
    if sel.get("kind") == "node_box":
        lo, hi = np.asarray(sel["min"], float), np.asarray(sel["max"], float)
        return np.flatnonzero(np.all((mesh.nodes >= lo) & (mesh.nodes <= hi), axis=1))
    f = select_faces(mesh, sel)
    return np.unique(mesh.boundary_faces[f].ravel())


def _diag(mesh):
    return float(np.linalg.norm(mesh.nodes.max(0) - mesh.nodes.min(0)))


# ------------------------------------------------------------------ results
@dataclass
class StaticResult:
    displacement: np.ndarray
    stress: np.ndarray  # nodal (N,6)
    von_mises: np.ndarray
    principal: np.ndarray  # (N,3) descending
    safety_factor: np.ndarray
    reactions: dict
    summary: dict
    stress_q: np.ndarray | None = None  # (E,Q,6) at stiffness quadrature points (for buckling)
    assumptions: list = field(default_factory=lambda: list(ASSUMPTIONS))

    def fields(self) -> dict:
        return {"displacement_magnitude": np.linalg.norm(self.displacement, axis=1), "von_mises": self.von_mises,
                "max_principal": self.principal[:, 0], "min_principal": self.principal[:, 2],
                "safety_factor": self.safety_factor, "ux": self.displacement[:, 0], "uy": self.displacement[:, 1],
                "uz": self.displacement[:, 2]}


@dataclass
class ModalResult:
    frequencies: np.ndarray
    shapes: np.ndarray  # (n_modes, N, 3) mass-normalised
    participation: list
    summary: dict
    assumptions: list = field(default_factory=lambda: list(ASSUMPTIONS))


@dataclass
class BucklingResult:
    load_factors: np.ndarray
    shapes: np.ndarray
    summary: dict
    assumptions: list = field(default_factory=lambda: list(ASSUMPTIONS) + [
        "Linear (eigenvalue) buckling: imperfections and pre-buckling nonlinearity are ignored; real collapse "
        "loads are typically lower. Apply a knock-down factor for shells and slender members."])


# -------------------------------------------------------------------- model
class SolidModel:
    def __init__(self, mesh: SolidMesh, region_materials: list[dict], orientations: list | None = None):
        self.mesh = mesh
        self.mats = region_materials
        nreg = int(mesh.element_region.max()) + 1
        if len(region_materials) < nreg:
            raise ValueError(f"mesh has {nreg} regions but {len(region_materials)} materials were given")
        ors = orientations or [None] * len(region_materials)
        self.D = np.array([matlib.D_matrix(m, o) for m, o in zip(region_materials, ors)])
        self.alpha_v = np.array([matlib.thermal_strain_vector(m, o) for m, o in zip(region_materials, ors)])
        self.rho = np.array([m["density"] for m in region_materials])
        self.order = mesh.order
        self.nn = mesh.n_nodes
        self.ndof = 3 * self.nn
        self.J, self.invJ, self.detJ = jacobians(mesh.nodes, mesh.elements)
        if (self.detJ <= 0).any():
            raise ValueError(f"{int((self.detJ <= 0).sum())} inverted elements in mesh")
        self.idx = dof_indices(mesh.elements, 3)
        self.qp, self.qw = stiffness_rule(self.order)
        _, self.dNq = tet_shape(self.qp, self.order)
        self._K = None
        self._M = None

    # --------------------------------------------------------------- matrices
    def element_B(self, sl: slice) -> np.ndarray:
        G = grad_N(self.dNq, self.invJ[sl])
        return B_matrices(G)

    def stiffness(self) -> sp.csr_matrix:
        if self._K is not None:
            return self._K
        K = None
        reg = self.mesh.element_region
        for sl in chunks(self.mesh.n_elements, 8000):
            B = self.element_B(sl)
            D = self.D[reg[sl]]
            w = self.qw[None, :] * self.detJ[sl, None]
            Ke = np.einsum("eq,eqai,eab,eqbj->eij", w, B, D, B, optimize=True)
            part = assemble(self.idx[sl], Ke, self.ndof)
            K = part if K is None else K + part
        self._K = K
        return K

    def mass(self) -> sp.csr_matrix:
        if self._M is not None:
            return self._M
        p, w = mass_rule(self.order)
        N, _ = tet_shape(p, self.order)
        Mref = np.einsum("q,qa,qb->ab", w, N, N)  # scalar reference mass (unit det)
        n = N.shape[1]
        rho = self.rho[self.mesh.element_region]
        Me_s = (rho * self.detJ)[:, None, None] * Mref[None]
        # expand to 3 dof per node
        Me = np.zeros((len(Me_s), 3 * n, 3 * n))
        for d in range(3):
            Me[:, d::3, d::3] = Me_s
        self._M = assemble(self.idx, Me, self.ndof)
        return self._M

    def total_mass(self) -> float:
        p, w = mass_rule(self.order)
        rho = self.rho[self.mesh.element_region]
        return float((rho * self.detJ).sum() * w.sum())

    def geometric_stiffness(self, stress_q: np.ndarray) -> sp.csr_matrix:
        """Initial-stress stiffness from quadrature-point stresses (E,Q,6)."""
        Kg = None
        n = self.mesh.elements.shape[1]
        for sl in chunks(self.mesh.n_elements, 8000):
            G = grad_N(self.dNq, self.invJ[sl])  # (e,q,n,3)
            s = stress_q[sl]
            S = np.zeros(s.shape[:2] + (3, 3))
            S[..., 0, 0], S[..., 1, 1], S[..., 2, 2] = s[..., 0], s[..., 1], s[..., 2]
            S[..., 0, 1] = S[..., 1, 0] = s[..., 3]
            S[..., 1, 2] = S[..., 2, 1] = s[..., 4]
            S[..., 0, 2] = S[..., 2, 0] = s[..., 5]
            w = self.qw[None, :] * self.detJ[sl, None]
            H = np.einsum("eq,eqai,eqij,eqbj->eab", w, G, S, G, optimize=True)
            Ke = np.zeros((H.shape[0], 3 * n, 3 * n))
            for d in range(3):
                Ke[:, d::3, d::3] = H
            part = assemble(self.idx[sl], Ke, self.ndof)
            Kg = part if Kg is None else Kg + part
        return Kg

    # ------------------------------------------------------------------ loads
    def face_integrals(self, faces: np.ndarray):
        """For boundary faces (F,6|3): nodal weights int(N dA) (F,n), unit normals, areas."""
        X = self.mesh.nodes[faces[:, :3]]
        cr = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0])
        area = 0.5 * np.linalg.norm(cr, axis=1)
        nrm = cr / np.maximum(2 * area, 1e-300)[:, None]
        p, w = tri_quadrature(3)
        N = tri_shape(p, self.order)
        wN = (w[:, None] * N).sum(0) * 2  # integral over unit triangle times 2 -> fraction of area
        return area[:, None] * wN[None, :], nrm, area

    def load_vector(self, loads: list[dict], temperature: np.ndarray | None = None, t_ref: float = 293.15) -> np.ndarray:
        f = np.zeros(self.ndof)
        m = self.mesh
        for ld in loads:
            t = ld["type"]
            if t in ("force", "pressure", "traction", "moment", "remote_force"):
                fi = select_faces(m, ld["selection"])
                if len(fi) == 0:
                    raise ValueError(f"load '{ld.get('name', t)}' selects no faces")
                faces = m.boundary_faces[fi]
                W, nrm, area = self.face_integrals(faces)
                if t == "pressure":
                    # positive pressure pushes into the surface
                    vec = -ld["value"] * nrm  # (F,3)
                    for d in range(3):
                        np.add.at(f, faces * 3 + d, W * vec[:, d:d + 1])
                elif t in ("force", "traction"):
                    F = np.asarray(ld["value"], float)
                    tr = F / area.sum() if t == "force" else F
                    for d in range(3):
                        np.add.at(f, faces * 3 + d, W * tr[d])
                else:
                    # moment / remote force: rigid-like distribution over the face set
                    nodes_w = np.zeros(m.n_nodes)
                    np.add.at(nodes_w, faces.ravel(), W.ravel())
                    ids = np.flatnonzero(nodes_w > 0)
                    wts = nodes_w[ids]
                    c = (m.nodes[ids] * wts[:, None]).sum(0) / wts.sum()
                    Mvec = np.zeros(3)
                    if t == "moment":
                        Mvec = np.asarray(ld["value"], float)
                    else:
                        F = np.asarray(ld["value"], float)
                        if np.shape(ld.get("point")) != (3,):
                            raise ValueError(f"remote force '{ld.get('name', t)}' needs the point it acts at: [x, y, z] in m")
                        pt = np.asarray(ld["point"], float)
                        Mvec = np.cross(pt - c, F)
                        fn = wts[:, None] * F[None, :] / wts.sum()
                        for d in range(3):
                            np.add.at(f, ids * 3 + d, fn[:, d])
                    if np.linalg.norm(Mvec) > 0:
                        r = m.nodes[ids] - c
                        Iw = (wts[:, None, None] * ((r * r).sum(1)[:, None, None] * np.eye(3) - r[:, :, None] * r[:, None, :])).sum(0)
                        alpha = np.linalg.pinv(Iw) @ Mvec
                        fn = wts[:, None] * np.cross(alpha[None, :], r)
                        for d in range(3):
                            np.add.at(f, ids * 3 + d, fn[:, d])
            elif t == "nodal_force":
                ids = select_nodes(m, ld["selection"])
                F = np.asarray(ld["value"], float) / len(ids)
                for d in range(3):
                    np.add.at(f, ids * 3 + d, F[d])
            elif t == "acceleration":
                # body force = -rho * a for an accelerating frame; "gravity" uses g vector directly
                a = np.asarray(ld["value"], float)
                p, w = mass_rule(self.order)
                N, _ = tet_shape(p, self.order)
                intN = (w[:, None] * N).sum(0)  # (n,)
                rho = self.rho[m.element_region]
                fe = (rho * self.detJ)[:, None] * intN[None, :]
                for d in range(3):
                    np.add.at(f, m.elements * 3 + d, fe * a[d])
            elif t == "temperature":
                pass  # handled through the temperature argument
            else:
                raise ValueError(f"unknown load type {t}")
        if temperature is not None:
            f += self.thermal_load(temperature, t_ref)
        return f

    def _dT_q(self, temperature, t_ref, sl):
        N, _ = tet_shape(self.qp, self.order)
        Te = temperature[self.mesh.elements[sl]]
        return Te @ N.T - t_ref  # (e,q)

    def thermal_load(self, temperature: np.ndarray, t_ref: float) -> np.ndarray:
        f = np.zeros(self.ndof)
        reg = self.mesh.element_region
        for sl in chunks(self.mesh.n_elements, 8000):
            B = self.element_B(sl)
            dT = self._dT_q(temperature, t_ref, sl)
            eps = self.alpha_v[reg[sl]][:, None, :] * dT[:, :, None]  # (e,q,6)
            sig = np.einsum("eab,eqb->eqa", self.D[reg[sl]], eps)
            w = self.qw[None, :] * self.detJ[sl, None]
            fe = np.einsum("eq,eqai,eqa->ei", w, B, sig)
            np.add.at(f, self.idx[sl], fe)
        return f

    # -------------------------------------------------------- constraints
    def constrained_dofs(self, supports: list[dict]) -> tuple[np.ndarray, np.ndarray]:
        fixed = {}
        for s in supports:
            ids = select_nodes(self.mesh, s["selection"])
            if len(ids) == 0:
                raise ValueError(f"support '{s.get('name', '')}' selects no nodes")
            dofs = s.get("dofs", [1, 1, 1])
            val = s.get("value", [0, 0, 0])
            for d in range(3):
                if dofs[d]:
                    for i in ids:
                        fixed[3 * i + d] = val[d]
        keys = np.array(sorted(fixed), np.int64)
        vals = np.array([fixed[k] for k in keys], float)
        return keys, vals

    @property
    def thin_walled(self) -> bool:
        """At least THIN_SHARE of the elements' corner nodes on the surface, i.e. walls one element thick (sheets, thin
        tubes): the stiffness matrix fills in little when factorised, and multigrid converges slowly or not at all.
        Bulky parts have 40-70 % there, sheets two elements thick about 78 %."""
        corners = np.unique(self.mesh.elements[:, :4])
        surface = np.unique(self.mesh.boundary_faces[:, :3])
        return bool(len(corners) and len(surface) >= THIN_SHARE * len(corners))

    # ---------------------------------------------------------------- solves
    def solve_static(self, supports: list[dict], loads: list[dict], temperature: np.ndarray | None = None,
                     t_ref: float = 293.15, solver: str = "auto", progress=None) -> StaticResult:
        t0 = time.time()
        if progress:
            progress(0.05, "Assembling stiffness")
        K = self.stiffness()
        f = self.load_vector(loads, temperature, t_ref)
        cd, cv = self.constrained_dofs(supports)
        if len(cd) < 6:
            raise ValueError("Model is under-constrained: add supports that remove all rigid-body motion.")
        free = np.setdiff1d(np.arange(self.ndof), cd)
        u = np.zeros(self.ndof)
        u[cd] = cv
        rhs = f[free] - K[free][:, cd] @ cv
        Kff = K[free][:, free]
        if progress:
            progress(0.25, f"Solving {len(free):,} equations")
        uf, info = linear_solve(Kff, rhs, method=solver, coords=self.mesh.nodes, free=free, thin=self.thin_walled,
                                progress=(lambda fr, msg: progress(0.25 + 0.55 * fr, msg)) if progress else None)
        u[free] = uf
        if progress:
            progress(0.8, "Recovering stresses")
        react = K @ u - f
        R = react.reshape(-1, 3)
        res_nodes = np.unique(cd // 3)
        Rs = np.zeros_like(R)
        Rs[res_nodes] = R[res_nodes]
        eq = equilibrium(self.mesh.nodes, f.reshape(-1, 3), Rs)
        if not eq["ok"]:
            raise SolveError(equilibrium_error(eq))
        stress_q = self.stress_at_quadrature(u, temperature, t_ref)
        nodal = self.nodal_stress(u, temperature, t_ref)
        vm = von_mises(nodal)
        pr = principal(nodal)
        sf = self.safety_factor(vm, pr)
        disp = u.reshape(-1, 3)
        dmag = np.linalg.norm(disp, axis=1)
        imax = int(np.argmax(dmag))
        ivm = int(np.argmax(vm))
        energy = 0.5 * float(u @ (K @ u))
        summary = {
            "max_displacement": float(dmag[imax]), "max_displacement_at": self.mesh.nodes[imax].tolist(),
            "max_von_mises": float(vm[ivm]), "max_von_mises_at": self.mesh.nodes[ivm].tolist(),
            "min_safety_factor": float(np.nanmin(sf)) if np.isfinite(sf).any() else None,
            "min_safety_factor_at": self.mesh.nodes[int(np.nanargmin(np.where(np.isfinite(sf), sf, np.inf)))].tolist()
            if np.isfinite(sf).any() else None,
            "reaction_force": R[res_nodes].sum(0).tolist(),
            "applied_force": f.reshape(-1, 3).sum(0).tolist(),
            "strain_energy": energy,
            "mass": self.total_mass(),
            "dofs": int(self.ndof), "free_dofs": int(len(free)), "elements": int(self.mesh.n_elements),
            "solver": info, "solve_time_s": time.time() - t0,
            "equilibrium": eq,
        }
        if progress:
            progress(1.0, "Done")
        return StaticResult(disp, nodal, vm, pr, sf, {"nodes": res_nodes, "forces": R[res_nodes]}, summary, stress_q)

    def stress_at_quadrature(self, u, temperature=None, t_ref=293.15) -> np.ndarray:
        reg = self.mesh.element_region
        out = np.zeros((self.mesh.n_elements, len(self.qw), 6))
        for sl in chunks(self.mesh.n_elements, 8000):
            B = self.element_B(sl)
            ue = u[self.idx[sl]]
            eps = np.einsum("eqai,ei->eqa", B, ue)
            if temperature is not None:
                eps = eps - self.alpha_v[reg[sl]][:, None, :] * self._dT_q(temperature, t_ref, sl)[:, :, None]
            out[sl] = np.einsum("eab,eqb->eqa", self.D[reg[sl]], eps)
        return out

    def nodal_stress(self, u, temperature=None, t_ref=293.15) -> np.ndarray:
        """Volume-weighted average of element stresses evaluated at element nodes."""
        n = self.mesh.elements.shape[1]
        _, dNn = tet_shape(NODE_NATURAL[:n], self.order)
        Nn, _ = tet_shape(NODE_NATURAL[:n], self.order)
        acc = np.zeros((self.nn, 6))
        wsum = np.zeros(self.nn)
        reg = self.mesh.element_region
        for sl in chunks(self.mesh.n_elements, 8000):
            G = grad_N(dNn, self.invJ[sl])
            B = B_matrices(G)  # (e,n,6,3n)
            ue = u[self.idx[sl]]
            eps = np.einsum("eqai,ei->eqa", B, ue)
            if temperature is not None:
                Te = temperature[self.mesh.elements[sl]]
                dT = Te @ Nn.T - t_ref
                eps = eps - self.alpha_v[reg[sl]][:, None, :] * dT[:, :, None]
            sig = np.einsum("eab,eqb->eqa", self.D[reg[sl]], eps)
            w = np.abs(self.detJ[sl])[:, None] * np.ones((1, n))
            el = self.mesh.elements[sl]
            for d in range(6):
                np.add.at(acc[:, d], el, sig[:, :, d] * w)
            np.add.at(wsum, el, w)
        return acc / np.maximum(wsum, 1e-300)[:, None]

    def safety_factor(self, vm, pr) -> np.ndarray:
        """Nodal safety factor: yield/von Mises for ductile, UTS/max principal for brittle regions."""
        sf = np.full(self.nn, np.inf)
        for r, m in enumerate(self.mats):
            ids = np.unique(self.mesh.elements[self.mesh.element_region == r].ravel())
            if m.get("yield") and not m.get("brittle"):
                sf[ids] = np.minimum(sf[ids], m["yield"] / np.maximum(vm[ids], 1e-9))
            elif m.get("uts"):
                sf[ids] = np.minimum(sf[ids], m["uts"] / np.maximum(pr[ids, 0], 1e-9))
        return sf

    def solve_modal(self, supports: list[dict], n_modes: int = 10, progress=None) -> ModalResult:
        t0 = time.time()
        if progress:
            progress(0.05, "Assembling stiffness and mass")
        K = self.stiffness()
        M = self.mass()
        cd, _ = self.constrained_dofs(supports) if supports else (np.array([], np.int64), None)
        free = np.setdiff1d(np.arange(self.ndof), cd)
        Kff, Mff = K[free][:, free], M[free][:, free]
        if progress:
            progress(0.3, "Solving eigenproblem")
        k = min(n_modes + (6 if len(cd) == 0 else 0), len(free) - 2)
        # shift-invert about -1: (K + M) is positive definite also for a part without supports
        lu = factorize_spd(Kff + Mff)
        OPinv = spla.LinearOperator(Kff.shape, matvec=lu.solve, dtype=float)
        lam, vec = spla.eigsh(Kff.tocsc(), k=k, M=Mff.tocsc(), sigma=-1.0, which="LM", OPinv=OPinv)
        order = np.argsort(lam)
        lam, vec = lam[order], vec[:, order]
        rigid = lam < 1e-3 * max(lam.max(), 1.0) * 1e-4 if len(cd) == 0 else np.zeros_like(lam, bool)
        if len(cd) == 0:
            rigid = np.abs(lam) < 1.0  # < ~0.16 Hz treated as rigid body motion
        lam, vec = lam[~rigid][:n_modes], vec[:, ~rigid][:, :n_modes]
        freqs = np.sqrt(np.maximum(lam, 0)) / (2 * np.pi)
        shapes = np.zeros((len(freqs), self.ndof))
        shapes[:, free] = vec.T
        # effective modal mass (translations)
        part = []
        total = self.total_mass()
        for i in range(len(freqs)):
            phi = shapes[i]
            Mphi = M @ phi
            gm = float(phi @ Mphi)
            row = {"mode": i + 1, "frequency": float(freqs[i])}
            for d, ax in enumerate("xyz"):
                r = np.zeros(self.ndof)
                r[d::3] = 1.0
                L = float(r @ Mphi)
                row[f"meff_{ax}"] = L * L / gm / total if total > 0 else 0.0
            part.append(row)
        summary = {"frequencies": freqs.tolist(), "mass": total, "solve_time_s": time.time() - t0,
                   "free_dofs": int(len(free)), "constrained": bool(len(cd))}
        if progress:
            progress(1.0, "Done")
        return ModalResult(freqs, shapes.reshape(len(freqs), -1, 3), part, summary)

    def solve_buckling(self, supports: list[dict], loads: list[dict], n_modes: int = 4, progress=None) -> BucklingResult:
        t0 = time.time()
        st = self.solve_static(supports, loads, progress=None)
        if progress:
            progress(0.4, "Assembling geometric stiffness")
        Kg = self.geometric_stiffness(st.stress_q)
        K = self.stiffness()
        cd, _ = self.constrained_dofs(supports)
        free = np.setdiff1d(np.arange(self.ndof), cd)
        Kff = K[free][:, free].tocsc()
        Gff = (-Kg[free][:, free]).tocsc()
        if progress:
            progress(0.6, "Solving buckling eigenproblem")
        # (-Kg) phi = mu K phi ; load factor = 1/mu for the largest positive mu
        k = min(n_modes * 2 + 2, len(free) - 2)
        lu = factorize_spd(Kff)
        Kinv = spla.LinearOperator(Kff.shape, matvec=lu.solve, dtype=float)
        mu, vec = spla.eigsh(Gff, k=k, M=Kff, Minv=Kinv, which="LA")
        pos = mu > 1e-12
        mu, vec = mu[pos], vec[:, pos]
        order = np.argsort(-mu)[:n_modes]
        lf = 1.0 / mu[order]
        vec = vec[:, order]
        shapes = np.zeros((len(lf), self.ndof))
        shapes[:, free] = vec.T
        for i in range(len(lf)):
            shapes[i] /= np.abs(shapes[i]).max() or 1.0
        summary = {"load_factors": lf.tolist(), "critical_load_factor": float(lf[0]) if len(lf) else None,
                   "solve_time_s": time.time() - t0,
                   "prestress": {"solver": st.summary["solver"], "equilibrium": st.summary["equilibrium"]}}
        if progress:
            progress(1.0, "Done")
        return BucklingResult(lf, shapes.reshape(len(lf), -1, 3), summary)


# ------------------------------------------------------------------ helpers
def von_mises(s: np.ndarray) -> np.ndarray:
    sx, sy, sz, txy, tyz, tzx = s.T
    return np.sqrt(0.5 * ((sx - sy) ** 2 + (sy - sz) ** 2 + (sz - sx) ** 2) + 3 * (txy ** 2 + tyz ** 2 + tzx ** 2))


def principal(s: np.ndarray) -> np.ndarray:
    T = np.zeros((len(s), 3, 3))
    T[:, 0, 0], T[:, 1, 1], T[:, 2, 2] = s[:, 0], s[:, 1], s[:, 2]
    T[:, 0, 1] = T[:, 1, 0] = s[:, 3]
    T[:, 1, 2] = T[:, 2, 1] = s[:, 4]
    T[:, 0, 2] = T[:, 2, 0] = s[:, 5]
    return np.linalg.eigvalsh(T)[:, ::-1]


def rigid_body_modes(coords: np.ndarray) -> np.ndarray:
    n = len(coords)
    c = coords - coords.mean(0)
    B = np.zeros((3 * n, 6))
    for d in range(3):
        B[d::3, d] = 1
    x, y, z = c.T
    B[0::3, 3], B[1::3, 3] = -y, x
    B[1::3, 4], B[2::3, 4] = -z, y
    B[0::3, 5], B[2::3, 5] = z, -x
    return B


class SolveError(RuntimeError):
    """A linear solve that did not produce a usable answer (not converged, or the equations are not satisfied)."""


# "auto" solver choice, from SuperLU and pyamg on 4 cores (tests/test_solver_speed.py has the table): below
# DIRECT_MAX_DOFS unknowns the direct solver; above, multigrid (a 124k-unknown block: 17.5 s and 1 GB against 85 s
# and 2.9 GB direct), except on walls one element thick (SolidModel.thin_walled) while the direct solver needs at most
# DIRECT_MEMORY_SHARE of the RAM: there it is 3 times faster (a 141k-unknown tube joint: 12 s against 43 s; a
# 217k-unknown sheet: 25 s and 2.1 GB against 73 s and 0.9 GB) and multigrid does not always converge.
# When an iterative solve fails, the direct solver is tried if it needs at most FALLBACK_MEMORY_SHARE of the RAM.
DIRECT_MAX_DOFS = 20_000
THIN_SHARE = 0.9
DIRECT_MEMORY_SHARE = 0.25
FALLBACK_MEMORY_SHARE = 0.6
AMG_MAXITER = 400
CG_MAXITER = 20_000
RESIDUAL_LIMIT = 1e-6  # relative residual |A x - b| / |b| a solution must meet, whatever the method...
# ...unless what is left is rounding: the backward error |A x - b| / (|A| |x| + |b|) (infinity norms) is at rounding
# level and the residual is still small. A thin sheet's stiffness matrix is so ill-conditioned that its exact answer,
# rounded to double precision, leaves a relative residual of about 5e-6 (400 x 200 x 1.5 mm plate; backward error
# 6e-16, and a step of iterative refinement changes the answer by 2e-7 of itself); every solver was refused on it.
# A part free to move leaves a backward error just as small, but a relative residual of about 2.
ROUNDING_RESIDUAL_LIMIT = 1e-3
BACKWARD_LIMIT = 1e-14
EQUILIBRIUM_TOL = 0.01  # support reactions must balance the applied loads within 1 %

def _advice(method: str) -> str:
    out = ("The displacements and stresses would be wrong, so no result was kept. Check that the supports hold the "
           "part in every direction and that every part is connected")
    if method == "cg":
        return out + "; for a very large model, install pyamg (multigrid) or use a coarser mesh (larger element size)."
    if method == "amg":
        return out + "; or use a coarser mesh (larger element size)."
    return out + "."


def _residuals(A, x, b, anorm: float | None = None) -> tuple[float, float]:
    """(relative residual |A x - b| / |b|, backward error |A x - b| / (|A| |x| + |b|) in infinity norms)."""
    if x is None or not np.all(np.isfinite(x)):
        return float("inf"), float("inf")
    r = A @ x - b
    nb = float(np.linalg.norm(b))
    rr = float(np.linalg.norm(r)) / nb if nb > 0 else float(np.linalg.norm(r))
    if anorm is None:
        anorm = float(abs(A).sum(axis=1).max())
    den = anorm * float(np.abs(x).max()) + float(np.abs(b).max())
    be = float(np.abs(r).max()) / den if den > 0 else (0.0 if not r.any() else float("inf"))
    return (rr if np.isfinite(rr) else float("inf")), be


def solution_ok(rr: float, be: float) -> bool:
    """Does a solve's answer satisfy the equations: a relative residual within RESIDUAL_LIMIT, or within
    ROUNDING_RESIDUAL_LIMIT with the rest rounding (backward error within BACKWARD_LIMIT)?"""
    return bool(rr <= RESIDUAL_LIMIT or (rr <= ROUNDING_RESIDUAL_LIMIT and be <= BACKWARD_LIMIT))


LIMIT_TEXT = f"at most {RESIDUAL_LIMIT:.0e}, or {ROUNDING_RESIDUAL_LIMIT:.0e} where the rest is rounding error"


class _Progress:
    """Throttled progress reports from inside a solve: progress(fraction of the solve, message)."""

    def __init__(self, cb, n: int, tol: float, label: str):
        self.cb, self.n, self.tol, self.label = cb, n, tol, label
        self.last = 0.0

    def iteration(self, k: int, rel_residual: float | None):
        if not self.cb:
            return
        now = time.time()
        if now - self.last < 0.5:
            return
        self.last = now
        frac = 0.0
        if rel_residual is not None and rel_residual > 0:
            frac = min(max(np.log(1.0 / rel_residual) / np.log(1.0 / self.tol), 0.0), 0.99)
        res = f", residual {rel_residual:.1e}" if rel_residual is not None else ""
        self.cb(frac, f"Solving {self.n:,} equations ({self.label}): iteration {k:,}{res}")


class _Stalled(Exception):
    pass


class _Best:
    """Follows an iterative solve: keeps the iterate with the lowest true residual |A x - b| / |b| (checked every
    `every` iterations) and stops the solve once that has stopped improving after satisfying the equations
    (solution_ok).

    CG reaches a floor set by rounding, about 1e-8 for a thin-walled quadratic mesh, below the 1e-9 target, and
    can then drift back up (to 1e-4 on a tube joint by iteration 400). Without this the last, drifted iterate was
    returned."""

    def __init__(self, A, b, every: int, stall: int):
        self.A, self.b, self.every, self.stall = A, b, every, stall
        self.anorm = float(abs(A).sum(axis=1).max())
        self.k, self.rr, self.be, self.x, self.k_best = 0, float("inf"), float("inf"), None, 0
        self.mark_rr, self.mark_k = float("inf"), 0
        self.last_rr = None

    def residuals(self, x) -> tuple[float, float]:
        return _residuals(self.A, x, self.b, self.anorm)

    def step(self, x) -> None:
        self.k += 1
        if self.k % self.every:
            return
        rr, be = self.residuals(x)
        self.last_rr = rr
        if rr < self.rr:
            self.rr, self.be, self.x, self.k_best = rr, be, x.copy(), self.k
        if rr < 0.5 * self.mark_rr:
            self.mark_rr, self.mark_k = rr, self.k
        elif self.k - self.mark_k >= self.stall and solution_ok(self.rr, self.be):
            raise _Stalled()

    def result(self, x, converged: bool):
        """(x, relative residual, backward error, iteration, how it stopped): the solver's own answer when it
        converged, otherwise the better of its last iterate and the best one seen."""
        if converged and x is not None:
            return (x, *self.residuals(x), self.k, "converged")
        rr, be = self.residuals(x)
        if self.x is not None and self.rr < rr:
            return self.x, self.rr, self.be, self.k_best, "best iterate"
        return x, rr, be, self.k, "last iterate"


def direct_cost(n: int, thin: bool) -> tuple[float, float]:
    """(seconds, bytes) of a SuperLU solve (factorize_spd) of n unknowns of tet10 elasticity, on 4 cores. Thin-walled
    meshes fill in far less than bulky ones. Measured: sheets and a tube joint, 14.5k-217k unknowns, 0.8-25 s and
    0.13-2.1 GB; a 200 x 50 x 50 block and a round bar, 20k-208k, 2.0-177 s and 0.2-5.5 GB; a cube, 73k and 141k, 64 s
    and 245 s, 1.9 and 4.9 GB. Bulky parts: time between the elongated parts and the cube, memory as the cube (1.6 times
    the elongated parts), because it decides whether to factorise at all."""
    r = n / 14_000
    if thin:
        return 0.7 * r ** 1.35, 2.7e3 * n + 0.085e9 * r ** 1.1
    return 1.4 * r ** 2.0, 2.7e3 * n + 0.15e9 * r ** 1.5


def _ram() -> float:
    try:
        from ..app.system import memory
        total = memory()["total"]
    except Exception:  # noqa: BLE001 (any failure to read it: assume the target machine)
        total = 0
    return float(total) or 16e9


def auto_method(n: int, thin: bool) -> str:
    """The solver "auto" uses for n unknowns: "direct" or "amg" (see DIRECT_MAX_DOFS)."""
    if n < DIRECT_MAX_DOFS:
        return "direct"
    if thin and direct_cost(n, True)[1] <= DIRECT_MEMORY_SHARE * _ram():
        return "direct"
    return "amg"


def _with_heartbeat(fn, cb, n: int, label: str, thin: bool = False):
    """Run fn() (a direct solve, which reports nothing itself) while reporting the time spent every second."""
    if not cb:
        return fn()
    import threading

    done = threading.Event()
    est = max(1.0, direct_cost(n, thin)[0])
    t0 = time.time()

    def beat():
        while not done.wait(1.0):
            el = time.time() - t0
            try:
                cb(min(0.9, el / est), f"Solving {n:,} equations ({label}): {el:.0f} s")
            except Exception:  # a report must never break the solve
                pass
    th = threading.Thread(target=beat, daemon=True)
    th.start()
    try:
        return fn()
    finally:
        done.set()


def linear_solve(A, b, method: str = "auto", coords=None, free=None, tol: float = 1e-9, progress=None,
                 thin: bool = False):
    """Solve SPD system. auto: auto_method (direct for small and thin-walled models, AMG-CG for large bulky ones;
    Jacobi-CG if pyamg is missing), and the direct solver when an iterative solve fails and it fits in memory.

    progress(fraction, message), optional, is called during the solve (iterations and residual for iterative
    methods, time spent for direct ones); it may raise to stop the solve. Iterative methods aim for `tol`; when
    rounding stops them short of it, the best iterate is kept (see _Best). Raises SolveError when the answer does not
    satisfy the equations (solution_ok), whatever the method. The returned info carries the method, iterations (for
    iterative methods), how an iterative solve stopped, the relative residual |A x - b| / |b| and the backward
    error."""
    n = A.shape[0]
    auto = method == "auto"
    if auto:
        method = auto_method(n, thin)
    if method in ("amg", "cg"):
        try:
            return _iterative_solve(A, b, method, auto, coords, free, tol, progress, n)
        except SolveError as e:
            if not auto or direct_cost(n, thin)[1] > FALLBACK_MEMORY_SHARE * _ram():
                raise
            why = str(e).split(". ")[0]
            if progress:
                progress(0.0, f"Solving {n:,} equations: the iterative solver did not converge, solving directly")
            x, info = _direct_solve(A, b, progress, n, thin)
            return x, {**info, "note": f"{why}. The direct solver was used instead."}
    return _direct_solve(A, b, progress, n, thin)


def _iterative_solve(A, b, method, auto, coords, free, tol, progress, n):
    note = None
    if method == "amg":
        try:
            import pyamg
        except ImportError:
            method = "cg"
            if auto:
                note = (f"pyamg is not installed, so this model ({n:,} unknowns) was solved with the slower "
                        "Jacobi-preconditioned CG. The Veltr app includes pyamg; from source, pip install pyamg.")
        else:
            Bm = None
            if coords is not None and free is not None:
                Bfull = rigid_body_modes(coords)
                Bm = Bfull[free]
            if progress:
                progress(0.0, f"Solving {n:,} equations (multigrid): building the hierarchy")
            ml = pyamg.smoothed_aggregation_solver(A.tocsr(), B=Bm, max_coarse=500)
            res = []
            maxiter = AMG_MAXITER
            rep = _Progress(progress, n, tol, "multigrid")
            best = _Best(A, b, every=5, stall=50)

            def _step(xk):
                best.step(xk)
                rep.iteration(best.k, best.last_rr if best.last_rr is not None else
                              (res[-1] / max(res[0], 1e-300) if res else None))
            x = None
            try:
                x = ml.solve(b, tol=tol, accel="cg", maxiter=maxiter, residuals=res, callback=_step)
            except _Stalled:
                pass
            converged = x is not None and len(res) > 0 and res[-1] <= tol * max(res[0], 1e-300)
            x, rr, be, it, how = best.result(x, converged)
            info = {"method": "pyamg SA-AMG + CG", "iterations": it, "stopped": how}
            if not solution_ok(rr, be):
                raise SolveError(f"The multigrid solver (pyamg AMG-CG) did not converge: after {best.k} iterations the "
                                 f"remaining error (relative residual) is {rr:.1e}; it must be {LIMIT_TEXT}. "
                                 + _advice("amg"))
            return x, _accepted(info, rr, be, "amg")
    if method == "cg":
        d = A.diagonal()
        Mi = spla.LinearOperator(A.shape, matvec=lambda v: v / d)
        rep = _Progress(progress, n, tol, "Jacobi CG")
        best = _Best(A, b, every=20, stall=1000)

        def _step(xk):
            best.step(xk)
            if best.k % 20 == 0:
                rep.iteration(best.k, best.last_rr)
        maxiter = CG_MAXITER
        x, info = None, 1
        try:
            x, info = spla.cg(A, b, M=Mi, rtol=tol, maxiter=maxiter, callback=_step)
        except _Stalled:
            pass
        x, rr, be, it, how = best.result(x, info == 0)
        if not solution_ok(rr, be):
            why = (f"stopped after {best.k:,} iterations without converging" if info >= 0
                   else "broke down (the stiffness matrix is not positive definite: the part can probably move freely)")
            raise SolveError(f"The iterative solver (Jacobi-preconditioned CG) {why}: the remaining error (relative "
                             f"residual) is {rr:.1e}; it must be {LIMIT_TEXT}. " + _advice("cg"))
        out = _accepted({"method": "Jacobi-PCG", "info": int(info), "iterations": it, "stopped": how}, rr, be, "cg")
        return x, ({**out, "note": note} if note else out)
    raise ValueError(f"unknown iterative method {method!r}")


def factorize_spd(A):
    """SuperLU factorisation of a symmetric positive-definite matrix, ordered as one (minimum degree on A + A^T, in
    symmetric mode, pivoting on the diagonal unless it is under 0.001 of its column) rather than with SuperLU's
    default for unsymmetric matrices (COLAMD, partial pivoting). Without the small pivot threshold symmetric mode
    pivots off the diagonal and the fill grows instead (a 94k-unknown sheet: 278 M entries in 209 s, against 56 M in
    6.5 s with it and 116 M in 18 s with the default). The answers agree to rounding (tests/test_solver_speed.py)."""
    return spla.splu(sp.csc_matrix(A), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.001,
                     options={"SymmetricMode": True})


def _direct_solve(A, b, progress, n, thin):
    try:
        import pypardiso  # type: ignore

        x = _with_heartbeat(lambda: pypardiso.spsolve(A.tocsr(), b), progress, n, "direct, PARDISO", thin)
        return x, _accepted({"method": "PARDISO (MKL)"}, *_residuals(A, x, b))
    except ImportError:
        pass
    def _superlu():
        try:
            return factorize_spd(A).solve(np.asarray(b, float))
        except RuntimeError:  # exactly singular: refused below with the solver's advice
            return np.full(A.shape[0], np.nan)
    x = _with_heartbeat(_superlu, progress, n, "direct", thin)
    return x, _accepted({"method": "SuperLU direct"}, *_residuals(A, x, b))


def _accepted(info: dict, rr: float, be: float, method: str = "direct") -> dict:
    """The solve's info with its residuals, or SolveError if the equations are not satisfied (solution_ok)."""
    if not solution_ok(rr, be):
        raise SolveError(f"The {info['method']} solve did not satisfy the equations: the relative residual is "
                         f"{rr:.1e} ({LIMIT_TEXT}). This usually means the part can move freely in some "
                         "direction (a rigid-body motion the supports do not hold) or a part is not connected to the "
                         "rest. " + _advice(method))
    return {**info, "relative_residual": rr, "backward_error": be}


def equilibrium(nodes, loads, reactions, moments=None, reaction_moments=None, tol: float = EQUILIBRIUM_TOL) -> dict:
    """Do the support reactions balance the applied loads?

    nodes (n,3); loads and reactions (n,3) nodal forces (reactions zero away from the supports); optional nodal
    moments (n,3) for beam models. Sums forces, and moments about the centroid of the nodes, of loads plus reactions.
    The out-of-balance force is relative to the net applied force, the moment to the net applied moment; where the
    loads (nearly) cancel, to 1 % of the gross load (sum of nodal load magnitudes, and of their moments)."""
    x = np.asarray(nodes, float)
    F = np.asarray(loads, float).reshape(-1, 3)
    R = np.asarray(reactions, float).reshape(-1, 3)
    r = x - x.mean(0)
    Ma = np.cross(r, F).sum(0) + (np.asarray(moments, float).reshape(-1, 3).sum(0) if moments is not None else 0.0)
    Mr = np.cross(r, R).sum(0) + (np.asarray(reaction_moments, float).reshape(-1, 3).sum(0) if reaction_moments is not None else 0.0)
    Fa, Fr = F.sum(0), R.sum(0)
    dF, dM = Fa + Fr, Ma + Mr
    gross_F = float(np.linalg.norm(F, axis=1).sum())
    gross_M = float((np.linalg.norm(r, axis=1) * np.linalg.norm(F, axis=1)).sum())
    if moments is not None:
        gross_M += float(np.linalg.norm(np.asarray(moments, float).reshape(-1, 3), axis=1).sum())
    size = float(np.linalg.norm(x.max(0) - x.min(0))) if len(x) else 0.0
    basis_F = max(float(np.linalg.norm(Fa)), 0.01 * gross_F)
    basis_M = max(float(np.linalg.norm(Ma)), 0.01 * gross_M, 0.01 * basis_F * size)
    if basis_F <= 0 and basis_M <= 0:
        rel_F = rel_M = 0.0  # no load at all
    else:
        tiny = 1e-300
        rel_F = float(np.linalg.norm(dF)) / max(basis_F, tiny) if basis_F > 0 else 0.0
        rel_M = float(np.linalg.norm(dM)) / max(basis_M, tiny) if basis_M > 0 else 0.0
    rel = max(rel_F, rel_M)
    return {"applied_force_N": Fa.tolist(), "reaction_force_N": Fr.tolist(), "force_imbalance_N": dF.tolist(),
            "applied_moment_Nm": Ma.tolist(), "reaction_moment_Nm": Mr.tolist(), "moment_imbalance_Nm": dM.tolist(),
            "moment_about": x.mean(0).tolist(),
            "relative_force": rel_F, "relative_moment": rel_M, "relative": rel, "tolerance": tol, "ok": bool(rel <= tol)}


def equilibrium_error(eq: dict) -> str:
    return (f"The support reactions do not balance the loads: the out-of-balance {'force' if eq['relative_force'] >= eq['relative_moment'] else 'moment'} "
            f"is {eq['relative'] * 100:.3g} % of the applied load (limit {eq['tolerance'] * 100:.3g} %). "
            "The solve is not trustworthy, so no result was kept. Check that the supports hold the part and that "
            "every part is connected.")
