"""Vortex lattice method (VLM) for wings, multi-element aerofoils and ground effect.

Potential-flow, small-angle, attached-flow model:
  * horseshoe vortices on the mean camber surface (nc x ns panels per surface)
  * ground effect via mirror images about z = 0 (fixed ground; for a car the
    moving-ground boundary layer is not modelled)
  * lift and moments from Kutta-Joukowski at bound vortices
  * induced drag from a Trefftz-plane analysis
  * profile drag *estimated* from flat-plate skin friction with a thickness
    form factor (flagged as estimate)

Valid up to the onset of separation. Each section's lift coefficient is
compared with an estimated stall limit and a warning is raised above it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..geometry.primitives import naca4_camber

FOUR_PI = 4 * np.pi
ASSUMPTIONS = [
    "Inviscid, incompressible potential flow (vortex lattice); valid for attached flow only.",
    "Wake is planar and aligned with the x axis (small angle of attack).",
    "Ground effect by mirror images: ground is a fixed inviscid plane.",
    "Profile drag is an empirical estimate (flat-plate skin friction x thickness form factor).",
]


@dataclass
class WingSection:
    le: tuple  # leading-edge point (x,y,z), m
    chord: float
    twist_deg: float = 0.0  # incidence, positive nose up
    airfoil: str = "0012"  # NACA 4-digit
    inverted: bool = False


@dataclass
class LiftingSurface:
    name: str
    sections: list[WingSection]  # ordered by increasing y
    n_chord: int = 8
    n_span: int = 20
    mirror: bool = False  # mirror about y=0 (define one half)
    spacing: str = "cosine"


@dataclass
class VLMResult:
    CL: float
    CDi: float
    CD0: float
    Cm: float
    CY: float
    lift: float
    drag: float
    downforce: float
    side_force: float
    pitch_moment: float
    span_efficiency: float
    center_of_pressure_x: float
    strips: dict
    panels: dict
    warnings: list = field(default_factory=list)
    assumptions: list = field(default_factory=lambda: list(ASSUMPTIONS))

    def to_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k not in ("panels",)}
        return d


# ------------------------------------------------------------- Biot-Savart
def _segment(P, A, B, core=1e-8):
    """Velocity at points P (M,3) from unit segments A->B (N,3): returns (M,N,3)."""
    r1 = P[:, None, :] - A[None, :, :]
    r2 = P[:, None, :] - B[None, :, :]
    c = np.cross(r1, r2)
    c2 = (c * c).sum(-1)
    n1 = np.linalg.norm(r1, axis=-1)
    n2 = np.linalg.norm(r2, axis=-1)
    r0 = (B - A)[None, :, :]
    dot = (r0 * (r1 / np.maximum(n1, 1e-30)[..., None] - r2 / np.maximum(n2, 1e-30)[..., None])).sum(-1)
    L2 = (r0 * r0).sum(-1)
    k = np.where(c2 > core * L2, dot / (FOUR_PI * np.maximum(c2, 1e-300)), 0.0)
    return c * k[..., None]


def _semi_inf(P, A, d, core=1e-8):
    """Velocity from unit semi-infinite vortices starting at A going to infinity along d."""
    r1 = P[:, None, :] - A[None, :, :]
    dc = np.cross(d[None, None, :], r1)
    dc2 = (dc * dc).sum(-1)
    n1 = np.linalg.norm(r1, axis=-1)
    k = np.where(dc2 > core, (1 + (r1 @ d) / np.maximum(n1, 1e-30)) / (FOUR_PI * np.maximum(dc2, 1e-300)), 0.0)
    return dc * k[..., None]


def horseshoe_velocity(P, A, B, d, ground: bool = False):
    v = _segment(P, A, B) + _semi_inf(P, B, d) - _semi_inf(P, A, d)
    if ground:
        m = np.array([1, 1, -1.0])
        Ai, Bi = A * m, B * m
        v -= _segment(P, Ai, Bi) + _semi_inf(P, Bi, d) - _semi_inf(P, Ai, d)
    return v


# ---------------------------------------------------------------- lattice
def _spacing(n, kind):
    t = np.linspace(0, 1, n + 1)
    if kind == "cosine":
        return 0.5 * (1 - np.cos(np.pi * t))
    return t


def build_lattice(surfaces: list[LiftingSurface]) -> dict:
    corners, strip_of, surf_of = [], [], []
    strips = []
    for si, s in enumerate(surfaces):
        secs = list(s.sections)
        if s.mirror:
            mir = [WingSection((p.le[0], -p.le[1], p.le[2]), p.chord, p.twist_deg, p.airfoil, p.inverted)
                   for p in reversed(secs) if abs(p.le[1]) > 1e-12]
            secs = mir + secs
        ys = np.array([p.le[1] for p in secs])
        span_len = np.cumsum(np.r_[0, np.linalg.norm(np.diff(np.array([p.le for p in secs]), axis=0), axis=1)])
        eta = _spacing(s.n_span, s.spacing)
        tgt = eta * span_len[-1]
        xc = _spacing(s.n_chord, "uniform")

        def surf_point(sv, cv):
            # interpolate section properties along span parameter sv (distance)
            k = int(np.clip(np.searchsorted(span_len, sv) - 1, 0, len(secs) - 2))
            t = (sv - span_len[k]) / max(span_len[k + 1] - span_len[k], 1e-12)
            a, b = secs[k], secs[k + 1]
            le = (1 - t) * np.array(a.le) + t * np.array(b.le)
            ch = (1 - t) * a.chord + t * b.chord
            tw = np.radians((1 - t) * a.twist_deg + t * b.twist_deg)
            yc, _ = naca4_camber(a.airfoil if t < 0.5 else b.airfoil, np.array([cv]))
            zc = float(yc[0]) * (-1 if (a.inverted if t < 0.5 else b.inverted) else 1)
            # rotate (cv*ch, zc*ch) by twist about the leading edge (nose up positive)
            x = cv * ch * np.cos(tw) + zc * ch * np.sin(tw)
            z = -cv * ch * np.sin(tw) + zc * ch * np.cos(tw)
            return le + np.array([x, 0.0, z]), ch

        for j in range(s.n_span):
            s0, s1 = tgt[j], tgt[j + 1]
            ch_mid = surf_point(0.5 * (s0 + s1), 0.0)[1]
            strips.append({"surface": s.name, "chord": ch_mid})
            for i in range(s.n_chord):
                p00, _ = surf_point(s0, xc[i])
                p01, _ = surf_point(s1, xc[i])
                p10, _ = surf_point(s0, xc[i + 1])
                p11, _ = surf_point(s1, xc[i + 1])
                corners.append([p00, p01, p11, p10])  # LE-A, LE-B, TE-B, TE-A
                strip_of.append(len(strips) - 1)
                surf_of.append(si)
    C = np.array(corners)
    LE_A, LE_B, TE_B, TE_A = C[:, 0], C[:, 1], C[:, 2], C[:, 3]
    A = LE_A + 0.25 * (TE_A - LE_A)
    B = LE_B + 0.25 * (TE_B - LE_B)
    cpA = LE_A + 0.75 * (TE_A - LE_A)
    cpB = LE_B + 0.75 * (TE_B - LE_B)
    cp = 0.5 * (cpA + cpB)
    chord_v = 0.5 * ((TE_A - LE_A) + (TE_B - LE_B))
    span_v = 0.5 * ((LE_B - LE_A) + (TE_B - TE_A))
    n = np.cross(chord_v, span_v)
    area = np.linalg.norm(n, axis=1)
    n = n / area[:, None]
    return {"A": A, "B": B, "cp": cp, "n": n, "area": area, "strip": np.array(strip_of), "surface": np.array(surf_of),
            "corners": C, "strips": strips}


def profile_drag_estimate(chord: float, V: float, nu: float, t_c: float) -> float:
    Re = max(V * chord / nu, 1e4)
    cf = 0.074 / Re ** 0.2 if Re > 5e5 else 1.328 / np.sqrt(Re)
    return 2 * cf * (1 + 2 * t_c + 60 * t_c ** 4)


def solve(surfaces: list[LiftingSurface], V: float = 50.0, alpha_deg: float = 0.0, beta_deg: float = 0.0,
          rho: float = 1.225, nu: float = 1.5e-5, ground: bool = False, s_ref: float | None = None,
          c_ref: float | None = None, moment_ref=(0.0, 0.0, 0.0)) -> VLMResult:
    lat = build_lattice(surfaces)
    a, b = np.radians(alpha_deg), np.radians(beta_deg)
    Vinf = V * np.array([np.cos(a) * np.cos(b), -np.sin(b), np.sin(a) * np.cos(b)])
    d = np.array([1.0, 0, 0])
    if ground and lat["corners"][..., 2].min() <= 0:
        raise ValueError("Ground effect requires the whole lifting surface above z = 0.")
    AIC = horseshoe_velocity(lat["cp"], lat["A"], lat["B"], d, ground)
    M = np.einsum("ijk,ik->ij", AIC, lat["n"])
    rhs = -lat["n"] @ Vinf
    G = np.linalg.solve(M, rhs)
    # near-field forces at bound-vortex midpoints
    mid = 0.5 * (lat["A"] + lat["B"])
    Vmid = Vinf + np.einsum("ijk,j->ik", horseshoe_velocity(mid, lat["A"], lat["B"], d, ground), G)
    l = lat["B"] - lat["A"]
    F = rho * G[:, None] * np.cross(Vmid, l)
    S = s_ref or float(lat["area"].sum() if not any(s.mirror for s in surfaces) else lat["area"].sum())
    # project to wind axes
    e_drag = Vinf / V
    e_lift = np.cross(e_drag, np.array([0, 1.0, 0]))
    e_lift = -e_lift / np.linalg.norm(e_lift) if e_lift[2] < 0 else e_lift / np.linalg.norm(e_lift)
    Ftot = F.sum(0)
    q = 0.5 * rho * V * V
    L = float(Ftot @ e_lift)
    Y = float(Ftot[1])
    r = mid - np.asarray(moment_ref, float)
    Mom = np.cross(r, F).sum(0)
    c_ref = c_ref or float(np.mean([s["chord"] for s in lat["strips"]]))
    # strips
    ns = len(lat["strips"])
    Gs = np.bincount(lat["strip"], weights=G, minlength=ns)
    yA = np.array([lat["A"][lat["strip"] == k][0] for k in range(ns)])
    yB = np.array([lat["B"][lat["strip"] == k][0] for k in range(ns)])
    width = np.linalg.norm((yB - yA)[:, 1:], axis=1)
    chords = np.array([s["chord"] for s in lat["strips"]])
    cl = 2 * Gs / (V * chords)
    # Trefftz-plane induced drag. Strip circulations are resampled onto a
    # fine cosine-spaced trailing sheet per surface (Gamma = 0 at the tips),
    # which removes most of the coarse-lattice tip error.
    A_f, B_f, G_f = [], [], []
    surf_of_strip = np.array([lat["surface"][lat["strip"] == k][0] for k in range(ns)])
    for si in np.unique(surf_of_strip):
        ks = np.flatnonzero(surf_of_strip == si)
        ea, eb = yA[ks][:, 1:], yB[ks][:, 1:]
        edges = np.r_[ea[:1], eb]  # polyline of strip edges (y,z)
        seg = np.linalg.norm(np.diff(edges, axis=0), axis=1)
        s_e = np.r_[0, np.cumsum(seg)]
        s_c = 0.5 * (s_e[1:] + s_e[:-1])
        nf = 600
        s_f = s_e[-1] * 0.5 * (1 - np.cos(np.linspace(0, np.pi, nf + 1)))
        yz_f = np.stack([np.interp(s_f, s_e, edges[:, 0]), np.interp(s_f, s_e, edges[:, 1])], 1)
        g_f = np.interp(0.5 * (s_f[1:] + s_f[:-1]), np.r_[0, s_c, s_e[-1]], np.r_[0, Gs[ks], 0])
        A_f.append(yz_f[:-1])
        B_f.append(yz_f[1:])
        G_f.append(g_f)
    A_f, B_f, G_f = np.concatenate(A_f), np.concatenate(B_f), np.concatenate(G_f)
    pts = np.r_[A_f, B_f]
    gam = np.r_[-G_f, G_f]
    if ground:
        pts = np.r_[pts, pts * [1, -1]]
        gam = np.r_[gam, -gam]
    ctr = 0.5 * (A_f + B_f)
    dy = ctr[:, None, 0] - pts[None, :, 0]
    dz = ctr[:, None, 1] - pts[None, :, 1]
    r2 = np.maximum(dy * dy + dz * dz, 1e-14)
    vy = (-gam[None, :] * dz / (2 * np.pi * r2)).sum(1)
    vz = (gam[None, :] * dy / (2 * np.pi * r2)).sum(1)
    sv = B_f - A_f
    wf = np.linalg.norm(sv, axis=1)
    nrm = np.stack([-sv[:, 1], sv[:, 0]], 1) / np.maximum(wf, 1e-14)[:, None]
    wn = vy * nrm[:, 0] + vz * nrm[:, 1]
    Di = float(-0.5 * rho * (G_f * wn * wf).sum())
    # profile drag estimate
    cd0_strip = []
    for k, sdef in enumerate(lat["strips"]):
        surf = next(s for s in surfaces if s.name == sdef["surface"])
        tc = int(surf.sections[0].airfoil[2:]) / 100.0
        cd0_strip.append(profile_drag_estimate(chords[k], V, nu, tc))
    D0 = float(q * (np.array(cd0_strip) * chords * width).sum())
    CL = L / (q * S)
    CDi = Di / (q * S)
    span = float(np.r_[yA[:, 1], yB[:, 1]].max() - np.r_[yA[:, 1], yB[:, 1]].min())
    AR = span ** 2 / S
    e = CL ** 2 / (np.pi * AR * CDi) if CDi > 1e-12 else float("nan")
    xcp = float((mid[:, 0] * (F @ e_lift)).sum() / (F @ e_lift).sum()) if abs(L) > 1e-12 else float("nan")
    warnings = []
    for k, sdef in enumerate(lat["strips"]):
        surf = next(s for s in surfaces if s.name == sdef["surface"])
        m = int(surf.sections[0].airfoil[0]) / 100.0
        clmax = 1.2 + 6 * m  # rough estimate for NACA 4-digit at Re ~ 1e6
        if abs(cl[k]) > clmax:
            warnings.append(f"{sdef['surface']}: section cl {cl[k]:.2f} exceeds estimated cl_max {clmax:.2f}; "
                            "flow separation is likely and VLM results are not valid there.")
            break
    return VLMResult(CL=float(CL), CDi=float(CDi), CD0=float(D0 / (q * S)), Cm=float(Mom[1] / (q * S * c_ref)),
                     CY=float(Y / (q * S)), lift=L, drag=Di + D0, downforce=-L, side_force=Y, pitch_moment=float(Mom[1]),
                     span_efficiency=float(e), center_of_pressure_x=xcp,
                     strips={"y": (0.5 * (yA[:, 0 + 1] + yB[:, 1])).tolist(), "cl": cl.tolist(), "chord": chords.tolist(),
                             "circulation": Gs.tolist(), "surface": [s["surface"] for s in lat["strips"]]},
                     panels={"corners": lat["corners"], "gamma": G, "cp_delta": (np.linalg.norm(F, axis=1) / (q * lat["area"])) * np.sign(F @ e_lift)},
                     warnings=warnings)


# ------------------------------------------------------------- builders
def rectangular_wing(span, chord, airfoil="0012", incidence=0.0, height=0.0, inverted=False, n_chord=6, n_span=30,
                     x_le=0.0, name="wing", taper=1.0, sweep_deg=0.0) -> LiftingSurface:
    tip_x = x_le + span / 2 * np.tan(np.radians(sweep_deg))
    return LiftingSurface(name, [WingSection((x_le, 0.0, height), chord, incidence, airfoil, inverted),
                                 WingSection((tip_x, span / 2, height), chord * taper, incidence, airfoil, inverted)],
                          n_chord=n_chord, n_span=n_span, mirror=True)


def elliptic_wing(span, root_chord, n_sec=41, airfoil="0012", incidence=0.0, height=0.0, n_chord=4, n_span=40) -> LiftingSurface:
    th = np.linspace(0, np.pi / 2, n_sec)
    ys = span / 2 * np.sin(th)
    secs = []
    for y in ys:
        c = max(root_chord * np.sqrt(max(1 - (2 * y / span) ** 2, 0)), 1e-4 * root_chord)
        secs.append(WingSection((0.25 * (root_chord - c), y, height), c, incidence, airfoil))
    return LiftingSurface("elliptic", secs, n_chord=n_chord, n_span=n_span, mirror=True)
