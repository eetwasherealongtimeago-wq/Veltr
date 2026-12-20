"""3D frame (space-frame / tube chassis) solver with Timoshenko beam elements.

Analyses: linear static, modal, linear buckling, and the standard chassis
torsional and bending stiffness tests. Joints are rigid unless member end
releases are specified; welded tube joints are typically somewhat less stiff
than rigid, so measured stiffness is often 5-20% below a rigid-joint model.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .element import assemble

ASSUMPTIONS = [
    "Timoshenko beam elements (shear deformation included), linear elastic.",
    "Rigid joints at nodes (no joint flexibility, no weld/heat-affected-zone effects).",
    "Small displacements; buckling is linear (eigenvalue) without imperfections.",
    "Member stresses combine axial, bending and torsional shear at the extreme fibre (von Mises).",
]


# ----------------------------------------------------------------- sections
def section_properties(sec: dict) -> dict:
    t = sec["type"]
    if t == "round_tube":
        Do, th = sec["od"], sec["t"]
        Di = Do - 2 * th
        A = np.pi / 4 * (Do ** 2 - Di ** 2)
        I = np.pi / 64 * (Do ** 4 - Di ** 4)
        return {"A": A, "Iy": I, "Iz": I, "J": 2 * I, "ky": 0.5, "kz": 0.5, "cy": Do / 2, "cz": Do / 2, "r_t": Do / 2, "round": True}
    if t == "round_bar":
        d = sec["d"]
        I = np.pi * d ** 4 / 64
        return {"A": np.pi * d * d / 4, "Iy": I, "Iz": I, "J": 2 * I, "ky": 0.9, "kz": 0.9, "cy": d / 2, "cz": d / 2, "r_t": d / 2, "round": True}
    if t == "rect_tube":
        b, h, th = sec["b"], sec["h"], sec["t"]
        A = b * h - (b - 2 * th) * (h - 2 * th)
        Iy = (b * h ** 3 - (b - 2 * th) * (h - 2 * th) ** 3) / 12
        Iz = (h * b ** 3 - (h - 2 * th) * (b - 2 * th) ** 3) / 12
        J = 2 * th * (b - th) ** 2 * (h - th) ** 2 / ((b - th) + (h - th))
        return {"A": A, "Iy": Iy, "Iz": Iz, "J": J, "ky": 2 * th * b / A, "kz": 2 * th * h / A, "cy": b / 2, "cz": h / 2,
                "r_t": max(b, h) / 2, "round": False, "t": th}
    if t == "rect_bar":
        b, h = sec["b"], sec["h"]
        a, c = max(b, h), min(b, h)
        J = a * c ** 3 * (1 / 3 - 0.21 * (c / a) * (1 - c ** 4 / (12 * a ** 4)))
        return {"A": b * h, "Iy": b * h ** 3 / 12, "Iz": h * b ** 3 / 12, "J": J, "ky": 5 / 6, "kz": 5 / 6, "cy": b / 2,
                "cz": h / 2, "r_t": c / 2, "round": False}
    if t == "custom":
        d = {"ky": 5 / 6, "kz": 5 / 6, "round": False}
        d.update(sec)
        d.setdefault("cy", np.sqrt(d["Iz"] / d["A"]) * 2)
        d.setdefault("cz", np.sqrt(d["Iy"] / d["A"]) * 2)
        d.setdefault("r_t", max(d["cy"], d["cz"]))
        return d
    raise ValueError(f"unknown section type {t}")


# ------------------------------------------------------------------- model
@dataclass
class Frame:
    nodes: np.ndarray  # (N,3)
    members: list[dict]  # {"i","j","section","material","ref":[x,y,z] optional, "name", "group"}
    sections: dict[str, dict]
    materials: dict[str, dict]
    node_names: list[str] | None = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.nodes = np.asarray(self.nodes, float)
        self._props = {k: section_properties(v) for k, v in self.sections.items()}

    @property
    def n_nodes(self):
        return len(self.nodes)

    def member_frames(self):
        out = []
        for m in self.members:
            xi, xj = self.nodes[m["i"]], self.nodes[m["j"]]
            ex = xj - xi
            L = np.linalg.norm(ex)
            ex /= L
            ref = np.asarray(m.get("ref", [0, 0, 1.0]), float)
            if abs(ex @ ref / np.linalg.norm(ref)) > 0.999:
                ref = np.array([0, 1.0, 0]) if abs(ex[1]) < 0.9 else np.array([1.0, 0, 0])
            ez = np.cross(ex, ref)
            ez /= np.linalg.norm(ez)
            ey = np.cross(ez, ex)
            out.append((L, np.array([ex, ey, ez])))
        return out

    def mass(self) -> float:
        tot = 0.0
        for m, (L, _) in zip(self.members, self.member_frames()):
            tot += self._props[m["section"]]["A"] * L * self.materials[m["material"]]["density"]
        return tot

    # ------------------------------------------------------------ matrices
    def _local(self, m, L, kind="K", P=0.0):
        p = self._props[m["section"]]
        mat = self.materials[m["material"]]
        E, nu = mat["E"], mat["nu"]
        G = E / (2 * (1 + nu))
        A, Iy, Iz, J = p["A"], p["Iy"], p["Iz"], p["J"]
        k = np.zeros((12, 12))
        if kind == "K":
            py = 12 * E * Iz / (G * p["ky"] * A * L * L)
            pz = 12 * E * Iy / (G * p["kz"] * A * L * L)
            ea = E * A / L
            k[np.ix_([0, 6], [0, 6])] = ea * np.array([[1, -1], [-1, 1]])
            gj = G * J / L
            k[np.ix_([3, 9], [3, 9])] = gj * np.array([[1, -1], [-1, 1]])
            c = E * Iz / ((1 + py) * L ** 3)
            idx = [1, 5, 7, 11]
            k[np.ix_(idx, idx)] = c * np.array([[12, 6 * L, -12, 6 * L], [6 * L, (4 + py) * L * L, -6 * L, (2 - py) * L * L],
                                                [-12, -6 * L, 12, -6 * L], [6 * L, (2 - py) * L * L, -6 * L, (4 + py) * L * L]])
            c = E * Iy / ((1 + pz) * L ** 3)
            idx = [2, 4, 8, 10]
            k[np.ix_(idx, idx)] = c * np.array([[12, -6 * L, -12, -6 * L], [-6 * L, (4 + pz) * L * L, 6 * L, (2 - pz) * L * L],
                                                [-12, 6 * L, 12, 6 * L], [-6 * L, (2 - pz) * L * L, 6 * L, (4 + pz) * L * L]])
        elif kind == "M":
            mm = mat["density"] * A * L
            k[np.ix_([0, 6], [0, 6])] = mm / 6 * np.array([[2, 1], [1, 2]])
            ip = mat["density"] * (Iy + Iz) * L
            k[np.ix_([3, 9], [3, 9])] = ip / 6 * np.array([[2, 1], [1, 2]])
            idx = [1, 5, 7, 11]
            k[np.ix_(idx, idx)] = mm / 420 * np.array([[156, 22 * L, 54, -13 * L], [22 * L, 4 * L * L, 13 * L, -3 * L * L],
                                                       [54, 13 * L, 156, -22 * L], [-13 * L, -3 * L * L, -22 * L, 4 * L * L]])
            idx = [2, 4, 8, 10]
            k[np.ix_(idx, idx)] = mm / 420 * np.array([[156, -22 * L, 54, 13 * L], [-22 * L, 4 * L * L, -13 * L, -3 * L * L],
                                                       [54, -13 * L, 156, 22 * L], [13 * L, -3 * L * L, 22 * L, 4 * L * L]])
        elif kind == "G":
            c = P / (30 * L)
            idx = [1, 5, 7, 11]
            k[np.ix_(idx, idx)] = c * np.array([[36, 3 * L, -36, 3 * L], [3 * L, 4 * L * L, -3 * L, -L * L],
                                                [-36, -3 * L, 36, -3 * L], [3 * L, -L * L, -3 * L, 4 * L * L]])
            idx = [2, 4, 8, 10]
            k[np.ix_(idx, idx)] = c * np.array([[36, -3 * L, -36, -3 * L], [-3 * L, 4 * L * L, 3 * L, -L * L],
                                                [-36, 3 * L, 36, 3 * L], [-3 * L, -L * L, 3 * L, 4 * L * L]])
            k[np.ix_([3, 9], [3, 9])] = P * (Iy + Iz) / (A * L) * np.array([[1, -1], [-1, 1]])
        return k

    @staticmethod
    def _T(lam):
        T = np.zeros((12, 12))
        for b in range(4):
            T[3 * b:3 * b + 3, 3 * b:3 * b + 3] = lam
        return T

    def global_matrix(self, kind="K", forces=None):
        ndof = 6 * self.n_nodes
        Ks, idxs = [], []
        for e, (m, (L, lam)) in enumerate(zip(self.members, self.member_frames())):
            P = 0.0 if forces is None else forces[e]
            kl = self._local(m, L, kind, P)
            T = self._T(lam)
            Ks.append(T.T @ kl @ T)
            i, j = m["i"], m["j"]
            idxs.append(np.r_[6 * i:6 * i + 6, 6 * j:6 * j + 6])
        return assemble(np.array(idxs), np.array(Ks), ndof)

    # -------------------------------------------------------------- solving
    def _fixed(self, supports):
        cd = []
        vals = []
        for s in supports:
            n = s["node"]
            for d, flag in enumerate(s.get("dofs", [1, 1, 1, 1, 1, 1])):
                if flag:
                    cd.append(6 * n + d)
                    vals.append(s.get("value", [0] * 6)[d])
        cd = np.array(cd, np.int64)
        order = np.argsort(cd)
        return cd[order], np.array(vals, float)[order]

    def load_vector(self, loads: list[dict]) -> np.ndarray:
        f = np.zeros(6 * self.n_nodes)
        frames = self.member_frames()
        for ld in loads:
            if ld["type"] == "nodal":
                n = ld["node"]
                f[6 * n:6 * n + 3] += np.asarray(ld.get("force", [0, 0, 0]), float)
                f[6 * n + 3:6 * n + 6] += np.asarray(ld.get("moment", [0, 0, 0]), float)
            elif ld["type"] in ("gravity", "acceleration"):
                g = np.asarray(ld["value"], float)
                for m, (L, lam) in zip(self.members, frames):
                    w = self._props[m["section"]]["A"] * self.materials[m["material"]]["density"]
                    self._udl(f, m, L, lam, w * g)
            elif ld["type"] == "member_udl":
                m = self.members[ld["member"]]
                L, lam = frames[ld["member"]]
                self._udl(f, m, L, lam, np.asarray(ld["value"], float))
        return f

    def _udl(self, f, m, L, lam, wg):
        """Consistent nodal loads for a uniform load per length (global vector)."""
        wl = lam @ wg
        fl = np.zeros(12)
        fl[0] = fl[6] = wl[0] * L / 2
        fl[1] = fl[7] = wl[1] * L / 2
        fl[5], fl[11] = wl[1] * L * L / 12, -wl[1] * L * L / 12
        fl[2] = fl[8] = wl[2] * L / 2
        fl[4], fl[10] = -wl[2] * L * L / 12, wl[2] * L * L / 12
        fg = self._T(lam).T @ fl
        i, j = m["i"], m["j"]
        f[6 * i:6 * i + 6] += fg[:6]
        f[6 * j:6 * j + 6] += fg[6:]

    def solve_static(self, supports, loads, mpcs: list | None = None) -> dict:
        """mpcs: linear multi-point constraints [{"dofs": [...], "coef": [...]}] meaning sum(c*u)=0 (penalty)."""
        K = self.global_matrix("K")
        f = self.load_vector(loads)
        K_solve = K
        if mpcs:
            alpha = 1e5 * K.diagonal().max()
            rows, cols, vals = [], [], []
            for c in mpcs:
                d = np.asarray(c["dofs"])
                cf = np.asarray(c["coef"], float)
                rows.extend(np.repeat(d, len(d)))
                cols.extend(np.tile(d, len(d)))
                vals.extend((alpha * np.outer(cf, cf)).ravel())
            K_solve = K + sp.csr_matrix((vals, (rows, cols)), shape=K.shape)
        cd, cv = self._fixed(supports)
        free = np.setdiff1d(np.arange(K.shape[0]), cd)
        u = np.zeros(K.shape[0])
        u[cd] = cv
        Kff = K_solve[free][:, free].tocsc()
        u[free] = spla.spsolve(Kff, f[free] - K_solve[free][:, cd] @ cv)
        if not np.all(np.isfinite(u)):
            raise ValueError("Frame is a mechanism or under-constrained (singular stiffness).")
        react = (K @ u - f).reshape(-1, 6)
        members = self.member_results(u)
        d = u.reshape(-1, 6)
        dmag = np.linalg.norm(d[:, :3], axis=1)
        sf = [m["safety_factor"] for m in members]
        return {"displacement": d, "members": members, "reactions": react,
                "summary": {"max_displacement": float(dmag.max()), "max_displacement_node": int(dmag.argmax()),
                            "max_von_mises": float(max(m["von_mises"] for m in members)),
                            "min_safety_factor": float(min(sf)), "critical_member": int(np.argmin(sf)),
                            "mass": self.mass(), "strain_energy": 0.5 * float(u @ (K @ u))},
                "u": u, "assumptions": ASSUMPTIONS}

    def member_results(self, u) -> list[dict]:
        out = []
        for e, (m, (L, lam)) in enumerate(zip(self.members, self.member_frames())):
            T = self._T(lam)
            i, j = m["i"], m["j"]
            ue = np.r_[u[6 * i:6 * i + 6], u[6 * j:6 * j + 6]]
            fl = self._local(m, L, "K") @ (T @ ue)
            p = self._props[m["section"]]
            mat = self.materials[m["material"]]
            N = -fl[0]  # tension positive
            T_ = max(abs(fl[3]), abs(fl[9]))
            My = np.array([fl[4], -fl[10]])
            Mz = np.array([fl[5], -fl[11]])
            if p["round"]:
                Mb = np.sqrt(My ** 2 + Mz ** 2).max()
                sb = Mb * p["cy"] / p["Iy"]
            else:
                sb = (np.abs(My) * p["cz"] / p["Iy"] + np.abs(Mz) * p["cy"] / p["Iz"]).max()
            sa = N / p["A"]
            tau = T_ * p["r_t"] / p["J"] if p["round"] else T_ / (2 * p.get("t", p["cy"]) * (2 * p["cy"]) * (2 * p["cz"]))
            vm = np.sqrt((abs(sa) + sb) ** 2 + 3 * tau ** 2)
            sy = mat.get("yield") or mat.get("uts")
            out.append({"member": e, "name": m.get("name", f"M{e}"), "axial": float(N), "torsion": float(T_),
                        "moment_max": float(max(np.abs(My).max(), np.abs(Mz).max())), "axial_stress": float(sa),
                        "bending_stress": float(sb), "shear_stress": float(tau), "von_mises": float(vm),
                        "safety_factor": float(sy / vm) if vm > 0 else float("inf"), "length": float(L)})
        return out

    def solve_modal(self, supports, n_modes=8) -> dict:
        K = self.global_matrix("K")
        M = self.global_matrix("M")
        cd, _ = self._fixed(supports) if supports else (np.array([], np.int64), None)
        free = np.setdiff1d(np.arange(K.shape[0]), cd)
        k = min(n_modes + (6 if len(cd) == 0 else 0), len(free) - 2)
        lam, vec = spla.eigsh(K[free][:, free].tocsc(), k=k, M=M[free][:, free].tocsc(), sigma=-1.0)
        o = np.argsort(lam)
        lam, vec = lam[o], vec[:, o]
        keep = lam > 1.0 if len(cd) == 0 else np.ones(len(lam), bool)
        lam, vec = lam[keep][:n_modes], vec[:, keep][:, :n_modes]
        shapes = np.zeros((len(lam), K.shape[0]))
        shapes[:, free] = vec.T
        return {"frequencies": (np.sqrt(np.maximum(lam, 0)) / (2 * np.pi)).tolist(), "shapes": shapes.reshape(len(lam), -1, 6)}

    def solve_buckling(self, supports, loads, n_modes=4) -> dict:
        st = self.solve_static(supports, loads)
        axial = np.array([m["axial"] for m in st["members"]])
        Kg = self.global_matrix("G", forces=axial)
        K = self.global_matrix("K")
        cd, _ = self._fixed(supports)
        free = np.setdiff1d(np.arange(K.shape[0]), cd)
        Kff = K[free][:, free].tocsc()
        lu = spla.splu(Kff)
        mu, vec = spla.eigsh((-Kg[free][:, free]).tocsc(), k=min(n_modes * 2 + 2, len(free) - 2), M=Kff,
                             Minv=spla.LinearOperator(Kff.shape, matvec=lu.solve), which="LA")
        pos = mu > 1e-14
        mu, vec = mu[pos], vec[:, pos]
        o = np.argsort(-mu)[:n_modes]
        shapes = np.zeros((len(o), K.shape[0]))
        shapes[:, free] = vec[:, o].T
        return {"load_factors": (1 / mu[o]).tolist(), "shapes": shapes.reshape(len(o), -1, 6)}


# ------------------------------------------------- chassis stiffness tests
def torsional_stiffness(frame: Frame, front_left: int, front_right: int, rear_left: int, rear_right: int,
                        torque: float = 1000.0) -> dict:
    """Standard chassis torsion test.

    Rear suspension mounts are supported vertically (plus longitudinal and
    lateral restraint to remove rigid-body motion); the front axle pivots
    about its centre line and a couple is applied with equal and opposite
    vertical forces at the front mounts. Twist = atan((dz_L - dz_R)/track).
    Returns Nm/deg.
    """
    track = abs(frame.nodes[front_left, 1] - frame.nodes[front_right, 1])
    F = torque / track
    supports = [{"node": rear_left, "dofs": [1, 1, 1, 0, 0, 0]},
                {"node": rear_right, "dofs": [1, 0, 1, 0, 0, 0]}]
    loads = [{"type": "nodal", "node": front_left, "force": [0, 0, F]},
             {"type": "nodal", "node": front_right, "force": [0, 0, -F]}]
    # front axle pivots about its centre: z_FL + z_FR = 0 (removes pitch without restraining twist)
    mpcs = [{"dofs": [6 * front_left + 2, 6 * front_right + 2], "coef": [1.0, 1.0]}]
    res = frame.solve_static(supports, loads, mpcs)
    d = res["displacement"]
    tw_front = np.degrees(np.arctan2(d[front_left, 2] - d[front_right, 2], track))
    rtrack = abs(frame.nodes[rear_left, 1] - frame.nodes[rear_right, 1])
    tw_rear = np.degrees(np.arctan2(d[rear_left, 2] - d[rear_right, 2], rtrack))
    twist = tw_front - tw_rear
    k = torque / twist if twist else float("inf")
    mass = frame.mass()
    return {"stiffness_Nm_per_deg": float(k), "twist_deg": float(twist), "torque_Nm": torque, "mass_kg": mass,
            "specific_stiffness": float(k / mass) if mass else None, "static": res}


def bending_stiffness(frame: Frame, supports_nodes: list[int], load_nodes: list[int], total_load: float = 10000.0) -> dict:
    """Simple bending test: vertical supports at axle nodes, downward load shared by load nodes."""
    sup = []
    for k, n in enumerate(supports_nodes):
        sup.append({"node": n, "dofs": [1 if k == 0 else 0, 1 if k < 2 else 0, 1, 0, 0, 0]})
    loads = [{"type": "nodal", "node": n, "force": [0, 0, -total_load / len(load_nodes)]} for n in load_nodes]
    res = frame.solve_static(sup, loads)
    dz = -res["displacement"][load_nodes, 2].mean()
    return {"stiffness_N_per_mm": float(total_load / (dz * 1e3)) if dz else float("inf"), "deflection_mm": float(dz * 1e3), "static": res}
