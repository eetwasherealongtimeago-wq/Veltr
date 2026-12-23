"""Part tools: separate bodies, find wheels, orient vehicles.

Everything here works on triangle meshes, so it applies to every import format.

Bodies
    A *body* is a set of faces connected through shared vertex positions (welded
    to a small tolerance, so seams from texture or normal splits do not break a
    body apart). Exports that put a whole assembly into one mesh, such as one
    STL of a complete car, keep each CAD body as its own closed shell, so
    splitting by connectivity gives back the bodies.

Wheels
    A wheel is found from shape and position, not from its name: a round, disc
    shaped body (two equal extents, a smaller third one, no material in the
    corners of its bounding box) whose centre sits about one radius above the
    lowest point of the model. Rims, brake discs and other parts inside the
    wheel's envelope are attached to that wheel.
"""
from __future__ import annotations

import hashlib

import numpy as np

from .mesh import TriMesh, merge_meshes, submesh

AXES = "xyz"


# ------------------------------------------------------------------ bodies
def body_face_groups(mesh: TriMesh, tol: float | None = None, cavities: list | None = None) -> list[np.ndarray]:
    """Face index arrays, one per body, largest first (by face count, then position). A body is a connected shell
    together with the shells of the hollow spaces inside it (see repair.cavity_shells): a sealed tube is one body,
    not a tube plus a solid core. ``cavities``, if given, receives one entry per cavity kept inside its body."""
    nf = mesh.n_faces
    if nf == 0:
        return []
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    tol = tol if tol is not None else max(mesh.diagonal, 1e-12) * 1e-6
    q = np.round(mesh.vertices / tol).astype(np.int64)
    _, inv = np.unique(q, axis=0, return_inverse=True)
    F = inv.reshape(-1)[mesh.faces]
    nv = int(F.max()) + 1
    rows = np.repeat(np.arange(nf), 3)
    a = coo_matrix((np.ones(rows.size, np.int8), (rows, F.ravel() + nf)), shape=(nf + nv, nf + nv))
    _, labels = connected_components(a, directed=False)
    flab = labels[:nf]
    order = np.argsort(flab, kind="stable")
    splits = np.flatnonzero(np.diff(flab[order])) + 1
    groups = [np.sort(g) for g in np.split(order, splits)]
    if len(groups) > 1:
        from .repair import cavity_shells
        Vq = np.empty((nv, 3))
        Vq[F.ravel()] = mesh.vertices[mesh.faces.ravel()]  # one position per merged vertex
        cav = cavity_shells(Vq, F, groups)
        if cav:
            root = {}
            for i in range(len(groups)):
                j = i
                while j in cav:
                    j = cav[j]
                root[i] = j
            merged: dict[int, list[np.ndarray]] = {}
            for i, g in enumerate(groups):
                merged.setdefault(root[i], []).append(g)
            groups = [np.sort(np.concatenate(gs)) for gs in merged.values()]
            if cavities is not None:
                cavities.extend(sorted(cav))
    cen = mesh.face_centers()
    return sorted(groups, key=lambda g: (-len(g), *np.round(cen[g].mean(0), 6)))


def body_key(mesh: TriMesh) -> str:
    """Short id from a body's bounding box (0.1 mm grid): stable for the same geometry in the same place."""
    lo, hi = mesh.bounds
    q = np.round(np.concatenate([lo, hi]) * 1e4).astype(np.int64)
    return hashlib.sha1(q.tobytes()).hexdigest()[:8]


def split_bodies(mesh: TriMesh) -> list[TriMesh]:
    return [submesh(mesh, g, mesh.name) for g in body_face_groups(mesh)]


def limit_parts(parts: list[tuple[str, TriMesh]], max_parts: int) -> tuple[list[tuple[str, TriMesh, int]], int]:
    """Keep at most ``max_parts`` parts.

    The largest parts (by bounding-box diagonal) are kept. Each smaller one is
    merged into the smallest kept part whose bounding box contains its centre
    (bolts into wheels, clips into panels); the rest go into one "Small parts".
    Returns ([(name, mesh, index of the kept input part or -1)], number merged away).
    """
    if len(parts) <= max_parts:
        return [(n, m, i) for i, (n, m) in enumerate(parts)], 0
    diag = np.array([m.diagonal for _, m in parts])
    order = np.argsort(-diag, kind="stable")
    keep = list(order[: max_parts - 1])
    keep_set = {int(i) for i in keep}
    boxes = {int(i): parts[i][1].bounds for i in keep}
    absorbed: dict[int, list[TriMesh]] = {}
    leftover: list[TriMesh] = []
    for i in order[max_parts - 1:]:
        lo, hi = parts[i][1].bounds
        c = 0.5 * (lo + hi)
        best, best_d = None, np.inf
        for j, (blo, bhi) in boxes.items():
            pad = 0.02 * (bhi - blo).max()
            if np.all(c >= blo - pad) and np.all(c <= bhi + pad) and diag[j] < best_d:
                best, best_d = j, diag[j]
        if best is None:
            leftover.append(parts[i][1])
        else:
            absorbed.setdefault(best, []).append(parts[i][1])
    out = []
    for i in range(len(parts)):
        if i not in keep_set:
            continue
        name, m = parts[i]
        if i in absorbed:
            m = merge_meshes([m] + absorbed[i], name=m.name)
        out.append((name, m, i))
    if leftover:
        out.append(("Small parts", merge_meshes(leftover, name="Small parts"), -1))
    return out, len(parts) - len(out)


# ------------------------------------------------------------------ wheels
def _disc(mesh: TriMesh) -> dict | None:
    """Disc-shape test on the axis-aligned bounding box. Returns axis, centre, diameter, width."""
    if mesh.n_faces < 8:
        return None
    lo, hi = mesh.bounds
    e = hi - lo
    ax = int(np.argmin(e))
    o = [k for k in range(3) if k != ax]
    d1, d2 = float(e[o[0]]), float(e[o[1]])
    D = max(d1, d2)
    if D <= 0 or abs(d1 - d2) > 0.12 * D or e[ax] > 0.9 * D:
        return None
    c = 0.5 * (lo + hi)
    r = np.linalg.norm(mesh.vertices[:, o] - c[o], axis=1)
    if r.max() > 0.56 * D:  # material in the bounding-box corners: a square, not a disc
        return None
    return {"axis": ax, "center": c, "D": D, "width": float(e[ax]), "lo": lo, "hi": hi}


def _rotation_to_vehicle(axle: int, up: int, up_sign: int, flip: bool) -> np.ndarray:
    """Rotation taking the model's (longitudinal, axle, up) axes to the vehicle frame (x, y, z).

    The longitudinal direction keeps its sense (towards +x) unless ``flip``;
    the lateral sense follows from a proper (right-handed) rotation.
    """
    lon = 3 - axle - up
    R = np.zeros((3, 3))
    R[0, lon] = -1.0 if flip else 1.0
    R[2, up] = float(up_sign)
    lat = np.cross(R[2], R[0])  # y = z x x
    R[1] = lat
    return R


def euler_zyx(R: np.ndarray) -> list[float]:
    """(rx, ry, rz) in degrees for R = Rz @ Ry @ Rx (the convention of project.rotation_matrix)."""
    sy = -float(R[2, 0])
    sy = max(-1.0, min(1.0, sy))
    ry = np.arcsin(sy)
    if abs(sy) < 1 - 1e-9:
        rx = np.arctan2(R[2, 1], R[2, 2])
        rz = np.arctan2(R[1, 0], R[0, 0])
    else:  # gimbal lock: put everything into rz
        rx = 0.0
        rz = np.arctan2(-R[0, 1], R[1, 1])
    out = [float(np.degrees(a)) for a in (rx, ry, rz)]
    return [0.0 if abs(a) < 1e-9 else round(a, 9) for a in out]


def find_wheels(units: list[dict], flip: bool = False) -> dict:
    """Find road wheels among bodies.

    ``units``: [{"ref": any, "mesh": TriMesh, "name": str}] in the model frame
    (with the model's placement applied). Returns wheels with the refs of the
    bodies that belong to each, the vehicle axes found, the rotation that
    stands the model in the vehicle frame and basic measurements.
    """
    units = [u for u in units if u["mesh"].n_faces]
    if not units:
        return {"found": False, "wheels": [], "message": "The model has no geometry."}
    lo_all = np.min([u["mesh"].bounds[0] for u in units], axis=0)
    hi_all = np.max([u["mesh"].bounds[1] for u in units], axis=0)
    L = float((hi_all - lo_all).max())
    discs = []
    for i, u in enumerate(units):
        d = _disc(u["mesh"])
        if d and 0.05 * L <= d["D"] <= 0.5 * L:
            d["i"] = i
            discs.append(d)
    if not discs:
        return {"found": False, "wheels": [], "message":
                "No round, separate wheel bodies were found. If the wheels are fused to the body in the CAD file, "
                "export them as separate bodies (or components) and import again."}
    discs.sort(key=lambda d: -d["D"])
    Dmax = discs[0]["D"]
    big = [d for d in discs if d["D"] >= 0.45 * Dmax]
    # axle axis: the most common disc axis among the big discs, weighted by size
    w = np.zeros(3)
    for d in big:
        w[d["axis"]] += d["D"]
    axle = int(np.argmax(w))
    big = [d for d in big if d["axis"] == axle]

    # up axis and sense: wheel centres sit about one radius above the lowest point
    best = None
    for up in (k for k in (2, 1, 0) if k != axle):
        for sgn in (1, -1):
            ratios = [((d["center"][up] - lo_all[up]) if sgn > 0 else (hi_all[up] - d["center"][up])) / (0.5 * d["D"]) for d in big]
            ok = [abs(r - 1) for r in ratios if 0.75 <= r <= 1.6]
            score = (len(ok), -float(np.median(ok)) if ok else -9)
            if best is None or score > best[0]:
                best = (score, up, sgn)
    (n_ok, _), up, up_sign = best
    if n_ok == 0:
        return {"found": False, "wheels": [], "message":
                "Round parts were found, but none of them stands on the lowest level of the model, so they do not look "
                "like road wheels. Check the model's placement, or assign wheel roles by hand."}
    ground = lo_all[up] if up_sign > 0 else hi_all[up]

    def height(d):
        return (d["center"][up] - ground) * up_sign / (0.5 * d["D"])

    road = [d for d in big if 0.75 <= height(d) <= 1.6]
    # one wheel per location: the largest disc at each centre (tyre over rim over brake disc)
    wheels: list[dict] = []
    for d in sorted(road, key=lambda d: -d["D"]):
        o = [k for k in range(3) if k != axle]
        if any(np.linalg.norm(d["center"][o] - wh["center"][o]) < 0.35 * wh["D"] and abs(d["center"][axle] - wh["center"][axle]) < wh["D"] for wh in wheels):
            continue
        wheels.append(dict(d))
    R = _rotation_to_vehicle(axle, up, up_sign, flip)

    # attach every body inside a wheel's envelope to that wheel
    o = [k for k in range(3) if k != axle]
    taken: dict[int, int] = {}
    for wi, wh in enumerate(wheels):
        wh["members"] = [wh["i"]]
        taken[wh["i"]] = wi
    for i, u in enumerate(units):
        if i in taken:
            continue
        V = u["mesh"].vertices
        for wi, wh in enumerate(wheels):
            Rr = 0.5 * wh["D"]
            a0, a1 = wh["lo"][axle], wh["hi"][axle]
            pad = 0.35 * (a1 - a0) + 0.02 * Rr
            vlo, vhi = u["mesh"].bounds
            if vlo[axle] < a0 - pad or vhi[axle] > a1 + pad:
                continue
            if np.any(vhi[o] < wh["center"][o] - Rr) or np.any(vlo[o] > wh["center"][o] + Rr):
                continue
            if np.linalg.norm(V[:, o] - wh["center"][o], axis=1).max() <= 1.03 * Rr:
                wh["members"].append(i)
                taken[i] = wi
                break

    # names in the vehicle frame: axles front to rear, sides left/right (y to the driver's right)
    cv = np.array([R @ wh["center"] for wh in wheels])
    xs = cv[:, 0]
    order = np.argsort(xs)
    axles: list[list[int]] = []
    for k in order:
        if axles and abs(xs[k] - np.mean([xs[j] for j in axles[-1]])) < 0.5 * wheels[k]["D"]:
            axles[-1].append(int(k))
        else:
            axles.append([int(k)])
    names = ["F", "R"] if len(axles) == 2 else ["F", "M", "R"] if len(axles) == 3 else [f"A{n + 1}" for n in range(len(axles))]
    if len(axles) == 1:
        names = ["F"]
    y_mid = float(np.mean(cv[:, 1]))
    for ai, members in enumerate(axles):
        for k in members:
            if len(members) == 1:
                side = ""
            else:
                side = "L" if cv[k, 1] < y_mid else "R"
            wheels[k]["pos"] = names[ai] + side
    # duplicate positions (dual wheels): number them
    seen: dict[str, int] = {}
    for wh in sorted(wheels, key=lambda w: abs(float((R @ w["center"])[1]))):
        p = wh["pos"]
        if p in seen:
            seen[p] += 1
            wh["pos"] = f"{p}{seen[p]}"
        else:
            seen[p] = 1

    out_wheels = []
    for wh in sorted(wheels, key=lambda w: (float((R @ w["center"])[0]), float((R @ w["center"])[1]))):
        members = []
        for i in wh["members"]:
            u = units[i]
            lo, hi = u["mesh"].bounds
            cc = 0.5 * (lo + hi)
            coaxial = np.linalg.norm(cc[o] - wh["center"][o]) < 0.1 * wh["D"]
            nm = (u.get("name") or "").lower()
            role = "brake" if ("caliper" in nm or not coaxial) else "wheel"
            members.append({"ref": u["ref"], "name": u.get("name"), "role": role, "main": i == wh["i"]})
        out_wheels.append({"pos": wh["pos"], "center": wh["center"].tolist(), "radius": 0.5 * wh["D"], "width": wh["width"],
                           "axis": AXES[axle], "members": members})

    # measurements in the vehicle frame
    meas: dict = {"wheels": len(out_wheels), "axles": len(axles)}
    if len(axles) >= 2:
        f_ax, r_ax = axles[0], axles[-1]
        meas["wheelbase"] = float(np.mean(xs[r_ax]) - np.mean(xs[f_ax]))

        def track(ax_):
            ys = cv[ax_, 1]
            return float(ys.max() - ys.min()) if len(ax_) >= 2 else None
        meas["track_front"] = track(f_ax)
        meas["track_rear"] = track(r_ax)
        meas["radius_front"] = float(np.mean([0.5 * wheels[k]["D"] for k in f_ax]))
        meas["radius_rear"] = float(np.mean([0.5 * wheels[k]["D"] for k in r_ax]))
    corners = np.array([[a, b, c] for a in (lo_all[0], hi_all[0]) for b in (lo_all[1], hi_all[1]) for c in (lo_all[2], hi_all[2])])
    cvb = corners @ R.T
    ext = cvb.max(0) - cvb.min(0)
    meas.update({"length": float(ext[0]), "width": float(ext[1]), "height": float(ext[2])})
    oriented = bool(np.allclose(R, np.eye(3)))
    msg = f"Found {len(out_wheels)} wheel{'s' if len(out_wheels) != 1 else ''} on {len(axles)} axle{'s' if len(axles) != 1 else ''}."
    if not oriented:
        msg += (f" The wheels turn about {AXES[axle]} and the model stands on {'+-'[up_sign < 0]}{AXES[up]}, so it is not "
                "in the vehicle frame (x rearward, y to the right, z up). Apply the orientation to fix it.")
    return {"found": True, "wheels": out_wheels, "message": msg,
            "frame": {"axle_axis": AXES[axle], "up_axis": ("+" if up_sign > 0 else "-") + AXES[up],
                      "long_axis": AXES[3 - axle - up], "oriented": oriented, "rotation": R.tolist(), "flipped": flip},
            "ground": float(ground), "measure": meas}
