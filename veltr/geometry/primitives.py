"""Procedural geometry: primitives, airfoils, benchmark bodies and example vehicles.

Used for validation cases (Ahmed body, spheres, beams) and example projects.
Coordinate convention for vehicles: x rearward (flow direction +x),
y to the left, z up, ground plane at z = 0.
"""
from __future__ import annotations

import numpy as np

from .mesh import TriMesh, merge_meshes


# ----------------------------------------------------------------- utilities
def _grid_faces(nu: int, nv: int, wrap_v: bool = True) -> np.ndarray:
    """Quad grid (nu rows x nv columns) triangulated; v wraps around if requested."""
    faces = []
    cols = nv if wrap_v else nv - 1
    for i in range(nu - 1):
        for j in range(cols):
            a = i * nv + j
            b = i * nv + (j + 1) % nv
            c = (i + 1) * nv + (j + 1) % nv
            d = (i + 1) * nv + j
            faces.append((a, b, c))
            faces.append((a, c, d))
    return np.array(faces, dtype=np.int64)


def _cap(center_idx: int, ring: np.ndarray, flip: bool) -> np.ndarray:
    n = len(ring)
    f = np.stack([np.full(n, center_idx), ring, np.roll(ring, -1)], axis=1)
    return f[:, ::-1] if flip else f


def loft(sections: list[np.ndarray], cap_start: bool = True, cap_end: bool = True, name: str = "loft") -> TriMesh:
    """Loft closed section rings (each (n,3), same n) into a closed surface."""
    secs = np.asarray(sections, dtype=float)
    nu, nv, _ = secs.shape
    verts = secs.reshape(-1, 3)
    faces = [_grid_faces(nu, nv, True)]
    extra = []
    if cap_start:
        extra.append(secs[0].mean(axis=0))
        faces.append(_cap(len(verts), np.arange(nv), flip=True))
    if cap_end:
        extra.append(secs[-1].mean(axis=0))
        idx = len(verts) + len(extra) - 1
        faces.append(_cap(idx, np.arange((nu - 1) * nv, nu * nv), flip=False))
    if extra:
        verts = np.vstack([verts, np.array(extra)])
    m = TriMesh(verts, np.concatenate(faces), name)
    if m.signed_volume < 0:
        m.faces = m.faces[:, ::-1].copy()
    return m


# ---------------------------------------------------------------- primitives
def box(size=(1.0, 1.0, 1.0), center=(0.0, 0.0, 0.0), name: str = "box") -> TriMesh:
    sx, sy, sz = np.asarray(size, float) / 2
    v = np.array([[-sx, -sy, -sz], [sx, -sy, -sz], [sx, sy, -sz], [-sx, sy, -sz],
                  [-sx, -sy, sz], [sx, -sy, sz], [sx, sy, sz], [-sx, sy, sz]]) + np.asarray(center, float)
    f = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                  [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
    return TriMesh(v, f, name)


def icosphere(radius: float = 1.0, subdivisions: int = 3, center=(0, 0, 0), name: str = "sphere") -> TriMesh:
    t = (1.0 + 5 ** 0.5) / 2.0
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t],
                  [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4],
                  [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8],
                  [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    for _ in range(subdivisions):
        edges = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        uniq, inv = np.unique(edges, axis=0, return_inverse=True)
        mid = v[uniq].mean(axis=1)
        mid /= np.linalg.norm(mid, axis=1, keepdims=True)
        m = inv.reshape(3, -1).T + len(v)
        a, b, c = f[:, 0], f[:, 1], f[:, 2]
        ab, bc, ca = m[:, 0], m[:, 1], m[:, 2]
        f = np.concatenate([np.stack([a, ab, ca], 1), np.stack([b, bc, ab], 1),
                            np.stack([c, ca, bc], 1), np.stack([ab, bc, ca], 1)])
        v = np.vstack([v, mid])
    return TriMesh(v * radius + np.asarray(center, float), f, name)


def cylinder(radius: float = 0.5, height: float = 1.0, segments: int = 48, axis: str = "z",
             center=(0, 0, 0), name: str = "cylinder") -> TriMesh:
    th = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    rings = []
    for z in (-height / 2, height / 2):
        rings.append(np.stack([radius * np.cos(th), radius * np.sin(th), np.full_like(th, z)], 1))
    m = loft(rings, name=name)
    return _orient_axis(m, axis).translated(center)


def revolve(profile, segments: int = 72, axis: str = "z", center=(0, 0, 0), name: str = "revolved") -> TriMesh:
    """Revolve a closed (radius, axial) profile polygon about an axis into a closed solid surface.

    profile: (n, 2) points, radius > 0 everywhere (the profile must not touch the axis),
    not repeating the first point. Brake discs, hubs, rings, pulleys.
    """
    pr = np.asarray(profile, float)
    if np.any(pr[:, 0] <= 0):
        raise ValueError("revolve: every profile radius must be > 0 (use a hole at the axis)")
    th = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    r, a = pr[:, 0][None, :], pr[:, 1][None, :]
    c, s_ = np.cos(th)[:, None], np.sin(th)[:, None]
    if axis == "z":
        V = np.stack([r * c, r * s_, np.broadcast_to(a, (segments, len(pr)))], -1)
    elif axis == "y":
        V = np.stack([r * c, np.broadcast_to(a, (segments, len(pr))), r * s_], -1)
    else:
        V = np.stack([np.broadcast_to(a, (segments, len(pr))), r * c, r * s_], -1)
    n = len(pr)
    i = np.arange(segments)[:, None]
    j = np.arange(n)[None, :]
    a00 = (i * n + j).ravel()
    a10 = (((i + 1) % segments) * n + j).ravel()
    a01 = (i * n + (j + 1) % n).ravel()
    a11 = (((i + 1) % segments) * n + (j + 1) % n).ravel()
    F = np.concatenate([np.stack([a00, a10, a11], 1), np.stack([a00, a11, a01], 1)])
    m = TriMesh(V.reshape(-1, 3), F, name)
    if m.signed_volume < 0:
        m.faces = m.faces[:, ::-1].copy()
    return m.translated(center)


def _orient_axis(m: TriMesh, axis: str) -> TriMesh:
    if axis == "z":
        return m
    if axis == "y":
        r = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
    else:
        r = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float)
    t = np.eye(4)
    t[:3, :3] = r
    return m.transformed(t)


def wheel(radius: float = 0.33, width: float = 0.245, center=(0, 0, 0), segments: int = 64,
          name: str = "wheel") -> TriMesh:
    """Tyre-like body of revolution about the y axis with rounded shoulders."""
    # profile in (r, y): rounded rectangle
    sh = min(0.35 * width, 0.25 * radius)
    rim_r = radius - 0.42 * radius
    n_arc = 8
    prof = []
    prof.append((rim_r, -width / 2))
    for k in range(n_arc + 1):
        a = k / n_arc * (np.pi / 2)
        prof.append((radius - sh + sh * np.sin(a), -width / 2 + sh - sh * np.cos(a)))
    for k in range(n_arc + 1):
        a = k / n_arc * (np.pi / 2)
        prof.append((radius - sh + sh * np.cos(a), width / 2 - sh + sh * np.sin(a)))
    prof.append((rim_r, width / 2))
    prof = np.array(prof)
    th = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    # revolve: rings along the profile, closed by inner caps (rim faces)
    secs = []
    for r, y in prof:
        secs.append(np.stack([r * np.cos(th), np.full_like(th, y), r * np.sin(th)], 1))
    m = loft(secs, name=name)
    return m.translated(center)


# ------------------------------------------------------------------- airfoils
def naca4(code: str = "2412", n: int = 60) -> np.ndarray:
    """Closed NACA 4-digit airfoil (unit chord) as (2n-1, 2) points, TE -> upper -> LE -> lower -> TE."""
    m = int(code[0]) / 100.0
    p = int(code[1]) / 10.0
    t = int(code[2:]) / 100.0
    beta = np.linspace(0, np.pi, n)
    x = 0.5 * (1 - np.cos(beta))
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 - 0.1036 * x ** 4)
    yc, dyc = naca4_camber(code, x)
    th = np.arctan(dyc)
    xu, yu = x - yt * np.sin(th), yc + yt * np.cos(th)
    xl, yl = x + yt * np.sin(th), yc - yt * np.cos(th)
    upper = np.stack([xu[::-1], yu[::-1]], 1)
    lower = np.stack([xl[1:], yl[1:]], 1)
    pts = np.vstack([upper, lower])
    return pts


def naca4_camber(code: str, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = int(code[0]) / 100.0
    p = int(code[1]) / 10.0
    x = np.asarray(x, float)
    yc = np.zeros_like(x)
    dyc = np.zeros_like(x)
    if m > 0 and p > 0:
        f = x < p
        yc[f] = m / p ** 2 * (2 * p * x[f] - x[f] ** 2)
        dyc[f] = 2 * m / p ** 2 * (p - x[f])
        b = ~f
        yc[b] = m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x[b] - x[b] ** 2)
        dyc[b] = 2 * m / (1 - p) ** 2 * (p - x[b])
    return yc, dyc


def wing(span: float = 1.0, chord_root: float = 0.3, chord_tip: float | None = None, airfoil: str = "4412",
         aoa_deg: float = 0.0, sweep_deg: float = 0.0, inverted: bool = False, n_span: int = 12,
         n_chord: int = 40, center=(0, 0, 0), name: str = "wing") -> TriMesh:
    """Closed straight-tapered wing spanning y in [-span/2, span/2], chord along +x.

    ``aoa_deg`` rotates about the quarter chord, positive nose up (for an
    inverted wing, positive angle increases downforce).
    """
    chord_tip = chord_root if chord_tip is None else chord_tip
    prof = naca4(airfoil, n_chord)
    if inverted:
        prof = prof.copy()
        prof[:, 1] *= -1
        prof = prof[::-1]
    ys = np.linspace(-span / 2, span / 2, n_span)
    a = np.radians(aoa_deg) * (-1 if inverted else 1)
    secs = []
    for y in ys:
        eta = abs(y) / (span / 2)
        c = chord_root + (chord_tip - chord_root) * eta
        xo = abs(y) * np.tan(np.radians(sweep_deg))
        px = (prof[:, 0] - 0.25) * c
        pz = prof[:, 1] * c
        # rotate nose-up by aoa about quarter chord (nose at -x: nose up -> z increases at x<0)
        rx = px * np.cos(a) + pz * np.sin(a)
        rz = -px * np.sin(a) + pz * np.cos(a)
        secs.append(np.stack([rx + 0.25 * c + xo, np.full_like(rx, y), rz], 1))
    # drop duplicated trailing-edge point closure: profile is open ring with TE at both ends
    m = loft(secs, name=name)
    return m.translated(center)


# ------------------------------------------------------------ benchmark bodies
def ahmed_body(slant_deg: float = 25.0, length: float = 1.044, width: float = 0.389, height: float = 0.288,
               radius: float = 0.100, slant_length: float = 0.222, clearance: float = 0.050,
               n_x: int = 90, n_ring: int = 64, name: str = "ahmed_body") -> TriMesh:
    """Ahmed reference body (Ahmed, Ramm & Faltin 1984), without stilts.

    Nose at x=0, flow along +x, ground at z=0.
    """
    xs_front = radius * (1 - np.cos(np.linspace(0, np.pi / 2, 16)))  # cluster near nose
    x_slant = length - slant_length * np.cos(np.radians(slant_deg))
    xs_mid = np.linspace(radius, x_slant, max(4, n_x // 3))[1:]
    xs_rear = np.linspace(x_slant, length, max(4, n_x // 3))[1:]
    xs = np.concatenate([xs_front[1:], xs_mid, xs_rear])
    xs = np.concatenate([[1e-4 * length], xs])
    secs = []
    for x in xs:
        d = radius - np.sqrt(max(radius ** 2 - (radius - x) ** 2, 0.0)) if x < radius else 0.0
        w = width - 2 * d
        z0 = clearance + d
        z1 = clearance + height - d
        if x > x_slant:
            z1 -= (x - x_slant) * np.tan(np.radians(slant_deg))
        cr = min(max(radius - d, 0.0), 0.5 * min(w, z1 - z0)) * 0.6 + 1e-4
        secs.append(_rounded_rect_section(x, w, z0, z1, cr, n_ring))
    return loft(secs, name=name)


def _rounded_rect_section(x: float, w: float, z0: float, z1: float, r: float, n: int) -> np.ndarray:
    """Ring of n points of a rounded rectangle in the y-z plane at station x (CCW seen from +x)."""
    hy = w / 2
    zc = 0.5 * (z0 + z1)
    hz = 0.5 * (z1 - z0)
    r = min(r, hy * 0.999, hz * 0.999)
    # parametrise by angle with superellipse-like rounded rectangle via corner arcs
    t = np.linspace(0, 2 * np.pi, n, endpoint=False) + np.pi / n
    pts = []
    for a in t:
        dy, dz = np.cos(a), np.sin(a)
        # ray from centre intersects rounded rectangle
        sy = (hy - r)
        sz = (hz - r)
        # point on the box at that direction
        k = min(hy / max(abs(dy), 1e-12), hz / max(abs(dz), 1e-12))
        py, pz = dy * k, dz * k
        if abs(py) > sy and abs(pz) > sz:
            # corner region: project onto arc
            cy, cz = np.sign(py) * sy, np.sign(pz) * sz
            # solve |c + s*d| ... use direction from corner centre
            # intersect ray from origin with circle around (cy,cz)
            b = dy * cy + dz * cz
            c = cy * cy + cz * cz - r * r
            disc = max(b * b - c, 0.0)
            s = b + np.sqrt(disc)
            py, pz = dy * s, dz * s
        pts.append((x, py, zc + pz))
    return np.array(pts)


# ----------------------------------------------------------------- vehicles
def concept_car(length: float = 4.50, width: float = 1.95, height: float = 1.18, ride_height: float = 0.10,
                wheelbase: float = 2.70, track: float = 1.66, wheel_radius: float = 0.34,
                rear_wing: bool = True, wing_aoa: float = 8.0, n_x: int = 110, n_ring: int = 72) -> list[TriMesh]:
    """Original parametric GT-style concept vehicle used by Veltr example projects.

    Returns separate components: body, 4 wheels, optional rear wing (+ endplates
    merged). Nose at x=0, flow along +x, ground at z=0.
    """
    xs = np.linspace(0, 1, n_x)
    xs = 0.5 * (1 - np.cos(np.pi * xs))  # cluster at nose and tail
    secs = []
    for s in xs:
        x = s * length
        # plan-view half width: rounded nose, full body, slight tail taper
        wfac = np.clip(np.sin(np.clip(s / 0.16, 0, 1) * np.pi / 2) ** 0.55, 0.06, 1.0)
        wfac *= 1.0 - 0.10 * np.clip((s - 0.78) / 0.22, 0, 1) ** 1.6
        w = width * wfac
        # floor: flat with a rear diffuser upsweep and a nose rise
        zb = ride_height + 0.06 * np.clip(1 - s / 0.05, 0, 1) ** 2
        zb += 0.16 * np.clip((s - 0.80) / 0.20, 0, 1) ** 1.5
        # top profile: nose, bonnet, screen, roof, fastback, kamm tail
        nose = 0.36
        prof_pts = np.array([[0.0, 0.30], [0.03, nose + 0.05], [0.10, 0.62], [0.28, 0.75], [0.36, 0.86],
                             [0.47, height], [0.58, height - 0.02], [0.74, 0.93], [0.92, 0.84], [1.0, 0.80]])
        zt = np.interp(s, prof_pts[:, 0], prof_pts[:, 1])
        zt = max(zt, zb + 0.08)
        # cabin narrower than body: upper section narrower at roof
        n_top = 2.6 if 0.30 < s < 0.80 else 3.2
        secs.append(_car_section(x, w, zb, zt, n_ring, n_top, cabin=np.clip((zt - 0.80) / (height - 0.8), 0, 1)))
    body = loft(secs, name="body")
    parts = [body]
    x_f = 0.80
    x_r = x_f + wheelbase
    ww = 0.255
    # vehicle frame: x rearward, y to the driver's right, z up -> left wheels at y < 0
    for nm, x, y in (("wheel_FL", x_f, -track / 2), ("wheel_FR", x_f, track / 2),
                     ("wheel_RL", x_r, -track / 2), ("wheel_RR", x_r, track / 2)):
        parts.append(wheel(wheel_radius, ww, center=(x, y, wheel_radius), name=nm))
    if rear_wing:
        span = width * 0.82
        wg = wing(span=span, chord_root=0.30, airfoil="6412", aoa_deg=wing_aoa, inverted=True, n_span=10,
                  center=(length - 0.36, 0, 1.16), name="rear_wing")
        plates = []
        for sgn in (1, -1):
            plates.append(box((0.40, 0.012, 0.22), center=(length - 0.22, sgn * (span / 2 + 0.006), 1.14)))
            plates.append(box((0.06, 0.02, 0.24), center=(length - 0.30, sgn * 0.35, 1.0)))
        parts.append(merge_meshes([wg] + plates, name="rear_wing"))
    return parts


def _car_section(x, w, zb, zt, n, n_top, cabin):
    """Superelliptic section with flat floor and narrower glasshouse."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    hy = w / 2
    zc = zb + 0.30 * (zt - zb)  # belt-line height
    hz_top = zt - zc
    hz_bot = zc - zb
    pts = []
    for a in t:
        c, s = np.cos(a), np.sin(a)
        if s >= 0:
            e = 2.0 / n_top
            y = hy * np.sign(c) * abs(c) ** e
            z = zc + hz_top * abs(s) ** e
            # glasshouse tumblehome: narrow the upper part
            y *= 1.0 - 0.28 * cabin * abs(s) ** 1.5
        else:
            e = 2.0 / 6.0  # flat floor
            y = hy * np.sign(c) * abs(c) ** e
            z = zc - hz_bot * abs(s) ** e
        pts.append((x, y, z))
    return np.array(pts)


def cantilever_box(length=1.0, b=0.05, h=0.1) -> TriMesh:
    return box((length, b, h), center=(length / 2, 0, 0), name="beam")
