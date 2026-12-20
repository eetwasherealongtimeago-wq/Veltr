"""Material library, elasticity matrices and classical laminate theory.

Voigt order used throughout Veltr's solid solvers:
    [xx, yy, zz, xy, yz, zx]  with engineering shear strains (gamma = 2*eps).
"""
from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass

import numpy as np

from .data import FLUIDS, MATERIALS

_BUILTIN = {m["id"]: m for m in MATERIALS}
_USER_PATH = os.path.join(os.path.expanduser("~"), ".veltr", "materials.json")


def user_library_path() -> str:
    return os.environ.get("VELTR_MATERIALS", _USER_PATH)


def load_user_materials() -> dict[str, dict]:
    p = user_library_path()
    if os.path.exists(p):
        with open(p) as fh:
            return {m["id"]: m for m in json.load(fh)}
    return {}


def save_user_material(mat: dict) -> None:
    p = user_library_path()
    os.makedirs(os.path.dirname(p), exist_ok=True)
    lib = load_user_materials()
    m = dict(mat)
    m.setdefault("source", "user defined")
    m["user"] = True
    lib[m["id"]] = m
    with open(p, "w") as fh:
        json.dump(list(lib.values()), fh, indent=1)


def all_materials(extra: dict | None = None) -> dict[str, dict]:
    lib = copy.deepcopy(_BUILTIN)
    lib.update(load_user_materials())
    if extra:
        lib.update(extra)
    return lib


def get(mid: str, extra: dict | None = None) -> dict:
    lib = all_materials(extra)
    if mid not in lib:
        raise KeyError(f"Unknown material '{mid}'")
    return lib[mid]


def fluids() -> dict[str, dict]:
    return {f["id"]: f for f in FLUIDS}


# --------------------------------------------------------------- elasticity
def isotropic_D(E: float, nu: float) -> np.ndarray:
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[0, 0] = D[1, 1] = D[2, 2] = lam + 2 * mu
    D[3, 3] = D[4, 4] = D[5, 5] = mu
    return D


def orthotropic_D_local(m: dict) -> np.ndarray:
    E1, E2, E3 = m["E1"], m["E2"], m["E3"]
    n12, n13, n23 = m["nu12"], m["nu13"], m["nu23"]
    G12, G13, G23 = m["G12"], m["G13"], m["G23"]
    S = np.zeros((6, 6))
    S[0, 0], S[1, 1], S[2, 2] = 1 / E1, 1 / E2, 1 / E3
    S[0, 1] = S[1, 0] = -n12 / E1
    S[0, 2] = S[2, 0] = -n13 / E1
    S[1, 2] = S[2, 1] = -n23 / E2
    S[3, 3] = 1 / G12  # xy (12)
    S[4, 4] = 1 / G23  # yz (23)
    S[5, 5] = 1 / G13  # zx (13)
    return np.linalg.inv(S)


_PAIRS = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0)]


def _voigt_to_strain_tensor(e):
    t = np.zeros((3, 3))
    for k, (i, j) in enumerate(_PAIRS):
        v = e[k] if k < 3 else e[k] / 2
        t[i, j] += v
        if i != j:
            t[j, i] += v
    return t


def _stress_tensor_to_voigt(s):
    return np.array([s[i, j] for i, j in _PAIRS])


def rotate_D(D_local: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Global stiffness for a material whose axes are the columns of R (global coords)."""
    R = np.asarray(R, float)
    Dg = np.zeros((6, 6))
    for c in range(6):
        e = np.zeros(6)
        e[c] = 1.0
        eg = _voigt_to_strain_tensor(e)
        el = R.T @ eg @ R
        ev = np.array([el[0, 0], el[1, 1], el[2, 2], 2 * el[0, 1], 2 * el[1, 2], 2 * el[2, 0]])
        sl = D_local @ ev
        st = np.zeros((3, 3))
        for k, (i, j) in enumerate(_PAIRS):
            st[i, j] = sl[k]
            st[j, i] = sl[k]
        sg = R @ st @ R.T
        Dg[:, c] = _stress_tensor_to_voigt(sg)
    return 0.5 * (Dg + Dg.T)


def D_matrix(m: dict, orientation: np.ndarray | None = None) -> np.ndarray:
    if m.get("kind") == "orthotropic":
        Dl = orthotropic_D_local(m)
        return rotate_D(Dl, np.eye(3) if orientation is None else orientation)
    return isotropic_D(m["E"], m["nu"])


def thermal_strain_vector(m: dict, orientation: np.ndarray | None = None) -> np.ndarray:
    """Thermal strain per kelvin in Voigt form."""
    if m.get("kind") == "orthotropic":
        a = np.diag([m["alpha"], m.get("alpha_transverse", m["alpha"]), m.get("alpha_transverse", m["alpha"])])
        R = np.eye(3) if orientation is None else orientation
        ag = R @ a @ R.T
        return np.array([ag[0, 0], ag[1, 1], ag[2, 2], 2 * ag[0, 1], 2 * ag[1, 2], 2 * ag[2, 0]])
    a = m["alpha"]
    return np.array([a, a, a, 0, 0, 0])


def conductivity_tensor(m: dict, orientation: np.ndarray | None = None) -> np.ndarray:
    if m.get("kind") == "orthotropic":
        k = np.diag([m["k"], m.get("k_transverse", m["k"]), m.get("k_transverse", m["k"])])
        R = np.eye(3) if orientation is None else orientation
        return R @ k @ R.T
    return np.eye(3) * m["k"]


# ------------------------------------------------- classical laminate theory
@dataclass
class Ply:
    material: dict
    angle_deg: float
    thickness: float


def lamina_Q(m: dict) -> np.ndarray:
    E1, E2, n12, G12 = m["E1"], m["E2"], m["nu12"], m["G12"]
    n21 = n12 * E2 / E1
    d = 1 - n12 * n21
    return np.array([[E1 / d, n12 * E2 / d, 0], [n12 * E2 / d, E2 / d, 0], [0, 0, G12]])


def lamina_Qbar(m: dict, angle_deg: float) -> np.ndarray:
    th = np.radians(angle_deg)
    c, s = np.cos(th), np.sin(th)
    # stress transformation (global -> material) T and Reuter matrix for engineering strains
    T = np.array([[c * c, s * s, 2 * c * s], [s * s, c * c, -2 * c * s], [-c * s, c * s, c * c - s * s]])
    Rm = np.diag([1, 1, 2.0])
    Q = lamina_Q(m)
    Ti = np.linalg.inv(T)
    return Ti @ Q @ Rm @ T @ np.linalg.inv(Rm)


def _T(angle_deg):
    th = np.radians(angle_deg)
    c, s = np.cos(th), np.sin(th)
    return np.array([[c * c, s * s, 2 * c * s], [s * s, c * c, -2 * c * s], [-c * s, c * s, c * c - s * s]])


class Laminate:
    """Classical laminate theory (Kirchhoff plate kinematics, plane stress plies)."""

    def __init__(self, plies: list[Ply]):
        self.plies = plies
        self.h = sum(p.thickness for p in plies)
        z = [-self.h / 2]
        for p in plies:
            z.append(z[-1] + p.thickness)
        self.z = np.array(z)
        A = np.zeros((3, 3))
        B = np.zeros((3, 3))
        D = np.zeros((3, 3))
        for k, p in enumerate(plies):
            Qb = lamina_Qbar(p.material, p.angle_deg)
            z0, z1 = self.z[k], self.z[k + 1]
            A += Qb * (z1 - z0)
            B += Qb * (z1 ** 2 - z0 ** 2) / 2
            D += Qb * (z1 ** 3 - z0 ** 3) / 3
        self.A, self.B, self.D = A, B, D
        self.ABD = np.block([[A, B], [B, D]])

    @property
    def symmetric(self) -> bool:
        return bool(np.allclose(self.B, 0, atol=1e-9 * np.abs(self.A).max()))

    def engineering_constants(self) -> dict:
        a = np.linalg.inv(self.ABD)[:3, :3]  # membrane compliance including coupling
        h = self.h
        return {"Ex": 1 / (h * a[0, 0]), "Ey": 1 / (h * a[1, 1]), "Gxy": 1 / (h * a[2, 2]),
                "nuxy": -a[0, 1] / a[0, 0], "nuyx": -a[0, 1] / a[1, 1], "thickness": h,
                "areal_mass": sum(p.thickness * p.material["density"] for p in self.plies),
                "symmetric": self.symmetric}

    def bending_stiffness(self) -> dict:
        d = np.linalg.inv(self.ABD)[3:, 3:]
        h = self.h
        return {"Efx": 12 / (h ** 3 * d[0, 0]), "Efy": 12 / (h ** 3 * d[1, 1]), "D11": self.D[0, 0], "D22": self.D[1, 1],
                "D66": self.D[2, 2]}

    def ply_results(self, N=(0, 0, 0), M=(0, 0, 0)) -> list[dict]:
        """Ply stresses (material axes) at top/bottom of each ply and failure indices."""
        load = np.concatenate([np.asarray(N, float), np.asarray(M, float)])
        defo = np.linalg.solve(self.ABD, load)
        e0, kap = defo[:3], defo[3:]
        out = []
        for k, p in enumerate(self.plies):
            res = {"ply": k, "angle": p.angle_deg, "material": p.material["id"], "points": []}
            Qb = lamina_Qbar(p.material, p.angle_deg)
            for z in (self.z[k], self.z[k + 1]):
                eg = e0 + z * kap
                sg = Qb @ eg
                s12 = _T(p.angle_deg) @ sg
                res["points"].append({"z": float(z), "sigma_global": sg.tolist(), "sigma_12": s12.tolist(),
                                      **failure_indices(p.material, s12)})
            res["tsai_wu_max"] = max(pt["tsai_wu"] for pt in res["points"])
            res["strength_ratio_min"] = min(pt["strength_ratio_tw"] for pt in res["points"])
            out.append(res)
        return out

    def first_ply_failure(self, N=(0, 0, 0), M=(0, 0, 0)) -> dict:
        plies = self.ply_results(N, M)
        r = min(p["strength_ratio_min"] for p in plies)
        crit = min(plies, key=lambda p: p["strength_ratio_min"])
        return {"load_factor": r, "critical_ply": crit["ply"], "critical_angle": crit["angle"], "criterion": "Tsai-Wu"}


def failure_indices(m: dict, s12) -> dict:
    s1, s2, t12 = s12
    Xt, Xc, Yt, Yc, S = m["Xt"], m["Xc"], m["Yt"], m["Yc"], m["S"]
    ms = max(s1 / Xt if s1 >= 0 else -s1 / Xc, s2 / Yt if s2 >= 0 else -s2 / Yc, abs(t12) / S)
    X = Xt if s1 >= 0 else Xc
    Y = Yt if s2 >= 0 else Yc
    th = s1 ** 2 / X ** 2 - s1 * s2 / X ** 2 + s2 ** 2 / Y ** 2 + t12 ** 2 / S ** 2
    F1 = 1 / Xt - 1 / Xc
    F2 = 1 / Yt - 1 / Yc
    F11 = 1 / (Xt * Xc)
    F22 = 1 / (Yt * Yc)
    F66 = 1 / S ** 2
    F12 = -0.5 * np.sqrt(F11 * F22)
    a = F11 * s1 ** 2 + F22 * s2 ** 2 + F66 * t12 ** 2 + 2 * F12 * s1 * s2
    b = F1 * s1 + F2 * s2
    tw = a + b
    # strength ratio R: a R^2 + b R = 1
    if a > 1e-300:
        R = (-b + np.sqrt(b * b + 4 * a)) / (2 * a)
    elif b > 0:
        R = 1 / b
    else:
        R = np.inf
    return {"max_stress": float(ms), "tsai_hill": float(th), "tsai_wu": float(tw), "strength_ratio_tw": float(R)}


def laminate_to_orthotropic(lam: Laminate, name: str = "laminate") -> dict:
    """Homogenised in-plane properties as a 3D orthotropic material for solid FEA."""
    ec = lam.engineering_constants()
    rho = ec["areal_mass"] / lam.h
    p0 = lam.plies[0].material
    E3 = p0.get("E3", p0["E2"])
    return {"id": name, "name": name, "category": "Composite", "kind": "orthotropic", "density": rho,
            "E1": ec["Ex"], "E2": ec["Ey"], "E3": E3, "nu12": ec["nuxy"], "nu13": 0.3, "nu23": 0.3,
            "G12": ec["Gxy"], "G13": p0.get("G23", 3e9), "G23": p0.get("G23", 3e9),
            "Xt": None, "Xc": None, "Yt": None, "Yc": None, "S": None,
            "k": p0["k"], "k_transverse": p0.get("k_transverse", p0["k"]), "cp": p0["cp"],
            "alpha": p0["alpha"], "alpha_transverse": p0.get("alpha_transverse", p0["alpha"]),
            "E": ec["Ex"], "nu": ec["nuxy"], "yield": None, "uts": None, "brittle": True,
            "source": "homogenised from laminate (CLT)", "t_max": p0["t_max"], "emissivity": 0.85}
