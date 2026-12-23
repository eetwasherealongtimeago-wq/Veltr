"""Tube frames described the way chassis are drawn: named joints, round tubes between them (outside diameter, wall,
material), fixed joints and joint forces and moments. Solved with the Timoshenko beam solver in ``frame.py``.

Each tube is split into ``n_sub`` beam elements, so member buckling, mid-tube bending under the tubes' own weight
and the deformed shape are resolved, while the joints stay the nodes the user named. Joints are rigid (welded).

Per tube the analysis reports the peak von Mises stress and safety factor, axial force, the largest movement, the
Euler buckling factor of the tube as a column, the tube's own torsional stiffness G·J/L and, with a chassis torsion
test, the tube's share of the twist: its share of the strain energy stored when the frame is twisted. That share is
also the first-order sensitivity of the frame's torsional stiffness to the tube: making one tube 10 % stiffer raises
the frame's torsional stiffness by about share x 10 %.

Coordinates are stored in metres; CSV files carry their unit in the column names (x_mm, od_in, ...).
"""
from __future__ import annotations

import csv
import io
import math

import numpy as np

from .frame import ASSUMPTIONS as FRAME_ASSUMPTIONS
from .frame import Frame, section_properties, torsional_stiffness
from .solid import equilibrium

UNITS = {"m": 1.0, "cm": 1e-2, "mm": 1e-3, "in": 0.0254}
DOFS = ("x", "y", "z", "rx", "ry", "rz")
TEST_JOINTS = ("front_left", "front_right", "rear_left", "rear_right")
ASSUMPTIONS = FRAME_ASSUMPTIONS + [
    "Round tubes only; each tube is straight between its two joints and its wall is uniform.",
    "Tube buckling factor: Euler load of the tube as a column (effective length factor K times its length) divided "
    "by its compressive force. It ignores imperfections and the yield limit, so short stocky tubes show high factors "
    "that the material cannot reach.",
    "Shear stress from transverse forces is not included in the tube stress (small for slender tubes).",
]


class FrameError(ValueError):
    """The frame description cannot be analysed (the message says what to fix)."""


# ----------------------------------------------------------------- description
def _num(v, what: str) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise FrameError(f"{what}: '{v}' is not a number") from None
    if not math.isfinite(x):
        raise FrameError(f"{what}: '{v}' is not a finite number")
    return x


def empty() -> dict:
    return {"joints": [], "tubes": [], "supports": [], "loads": [], "torsion_test": None}


def check(desc: dict | None, need_analysis: bool = True) -> dict:
    """Validate a frame description; returns it normalised (lengths in metres, six DOF flags per support).

    ``need_analysis``: also require something to analyse (loads with supports, or a torsion test).
    Raises FrameError with a message that names the joint or tube to fix.
    """
    d = {**empty(), **(desc or {})}
    joints, names = [], {}
    for i, j in enumerate(d["joints"] or []):
        name = str(j.get("name", "")).strip()
        if not name:
            raise FrameError(f"joint {i + 1} has no name")
        if name in names:
            raise FrameError(f"two joints are named '{name}'")
        names[name] = len(joints)
        joints.append({"name": name, **{a: _num(j.get(a), f"joint {name} {a}") for a in "xyz"}})
    tubes, seen = [], set()
    for i, t in enumerate(d["tubes"] or []):
        name = str(t.get("name") or f"T{i + 1}").strip()
        if name in seen:
            raise FrameError(f"two tubes are named '{name}'")
        seen.add(name)
        a, b = str(t.get("a", "")).strip(), str(t.get("b", "")).strip()
        for end in (a, b):
            if end not in names:
                raise FrameError(f"tube {name}: no joint named '{end}'")
        if a == b:
            raise FrameError(f"tube {name} starts and ends at joint {a}")
        od, wall = _num(t.get("od"), f"tube {name} outside diameter"), _num(t.get("wall"), f"tube {name} wall")
        if od <= 0 or wall <= 0:
            raise FrameError(f"tube {name}: outside diameter and wall must be positive")
        if 2 * wall > od * (1 + 1e-9):
            raise FrameError(f"tube {name}: the wall ({wall * 1e3:.3g} mm) is more than half the outside diameter "
                             f"({od * 1e3:.3g} mm)")
        pa = np.array([joints[names[a]][k] for k in "xyz"])
        pb = np.array([joints[names[b]][k] for k in "xyz"])
        if np.linalg.norm(pb - pa) < 1e-6:
            raise FrameError(f"tube {name}: joints {a} and {b} are at the same place")
        tube = {"name": name, "a": a, "b": b, "od": od, "wall": min(wall, od / 2), "material": str(t.get("material") or "").strip()}
        if t.get("group"):
            tube["group"] = str(t["group"])
        tubes.append(tube)
    used = {t["a"] for t in tubes} | {t["b"] for t in tubes}
    supports = []
    for s in d["supports"] or []:
        jn = str(s.get("joint", "")).strip()
        if jn not in used:
            raise FrameError(f"fixed joint '{jn}' is not " + ("the end of any tube" if jn in names else "a joint"))
        dofs = [1 if x else 0 for x in (list(s.get("dofs") or [1] * 6) + [0] * 6)[:6]]
        if not any(dofs):
            raise FrameError(f"fixed joint {jn} has no fixed direction")
        supports.append({"joint": jn, "dofs": dofs})
    loads = []
    for ld in d["loads"] or []:
        jn = str(ld.get("joint", "")).strip()
        if jn not in used:
            raise FrameError(f"load on '{jn}': it is not " + ("the end of any tube" if jn in names else "a joint"))
        f = [_num(v, f"load on {jn} force") for v in (list(ld.get("force") or [0, 0, 0]) + [0, 0, 0])[:3]]
        m = [_num(v, f"load on {jn} moment") for v in (list(ld.get("moment") or [0, 0, 0]) + [0, 0, 0])[:3]]
        loads.append({"joint": jn, "force": f, "moment": m})
    tt = d.get("torsion_test") or None
    if tt and any(tt.get(k) for k in TEST_JOINTS):
        for k in TEST_JOINTS:
            if str(tt.get(k, "")).strip() not in used:
                raise FrameError(f"torsion test: choose the {k.replace('_', ' ')} joint (a joint at the end of a tube)")
        tt = {**{k: str(tt[k]).strip() for k in TEST_JOINTS}, "torque_Nm": _num(tt.get("torque_Nm", 1000.0), "torsion test torque")}
        if len({tt[k] for k in TEST_JOINTS}) < 4:
            raise FrameError("torsion test: the four joints must be different")
        if tt["torque_Nm"] <= 0:
            raise FrameError("torsion test: the torque must be positive")
        for l, r in (("front_left", "front_right"), ("rear_left", "rear_right")):
            if abs(joints[names[tt[l]]]["y"] - joints[names[tt[r]]]["y"]) < 1e-6:
                raise FrameError(f"torsion test: {tt[l]} and {tt[r]} must be apart across the car (in y)")
    else:
        tt = None
    out = {"joints": joints, "tubes": tubes, "supports": supports, "loads": loads, "torsion_test": tt}
    if need_analysis:
        if not tubes:
            raise FrameError("add tubes between joints")
        if not (loads and supports) and not tt:
            raise FrameError("add fixed joints and joint loads, or a torsion test" if not loads and not supports else
                             "add fixed joints so the frame cannot move as a whole" if loads else "add joint loads")
        _check_connected(out)
    return out


def _check_connected(desc: dict) -> None:
    """Every tube must be connected to the part of the frame that is held (supports or the torsion test)."""
    parent: dict[str, str] = {}

    def root(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for t in desc["tubes"]:
        parent[root(t["a"])] = root(t["b"])
    groups: dict[str, list[str]] = {}
    for t in desc["tubes"]:
        groups.setdefault(root(t["a"]), []).append(t["name"])
    if len(groups) == 1:
        return
    tt = desc["torsion_test"]
    if tt:  # the torsion test holds the frame only at its four joints: everything must hang together
        main = root(tt["front_left"])
        loose = [n for r, n in groups.items() if r != main] or [groups[main]]
    else:  # a load case: every separate piece needs its own fixed joint
        held = {root(s["joint"]) for s in desc["supports"]}
        loose = [n for r, n in groups.items() if r not in held]
    if loose:
        part = min(loose, key=len)
        raise FrameError(f"tube{'s' if len(part) > 1 else ''} {', '.join(part[:6])}{' ...' if len(part) > 6 else ''} "
                         f"{'are' if len(part) > 1 else 'is'} not connected to the rest of the frame"
                         + ("" if tt else " and not held by a fixed joint"))


def stats(desc: dict, materials: dict | None = None) -> dict:
    """Counts, total tube length and (with materials) mass of a checked description."""
    pos = {j["name"]: np.array([j["x"], j["y"], j["z"]]) for j in desc["joints"]}
    length, mass, missing = 0.0, 0.0, set()
    for t in desc["tubes"]:
        L = float(np.linalg.norm(pos[t["b"]] - pos[t["a"]]))
        length += L
        mat = (materials or {}).get(t["material"])
        if mat:
            mass += _area(t) * L * mat["density"]
        else:
            missing.add(t["material"] or "(none)")
    return {"joints": len(desc["joints"]), "tubes": len(desc["tubes"]), "tube_length_m": length,
            "mass_kg": mass if materials is not None and not missing else None, "unknown_materials": sorted(missing) if materials is not None else []}


def _area(t: dict) -> float:
    di = t["od"] - 2 * t["wall"]
    return math.pi / 4 * (t["od"] ** 2 - di ** 2)


# ----------------------------------------------------------------- CSV
JOINT_COLS = {"name": ("name", "joint", "id", "node"), "x": ("x",), "y": ("y",), "z": ("z",)}
TUBE_COLS = {"name": ("name", "tube", "id", "member"), "a": ("a", "joint_a", "from", "start", "node_a", "i", "end_a"),
             "b": ("b", "joint_b", "to", "end", "node_b", "j", "end_b"),
             "od": ("od", "outside_diameter", "outer_diameter", "diameter", "d"), "wall": ("wall", "t", "thickness", "wall_thickness"),
             "material": ("material", "mat"), "group": ("group", "set", "layer")}
LENGTHS = {"x", "y", "z", "od", "wall"}


def _split_header(h: str) -> tuple[str, str | None]:
    k = h.strip().lower().replace(" ", "_").replace("(", "_").replace(")", "").replace("[", "_").replace("]", "").strip("_")
    for u in UNITS:
        if k.endswith("_" + u):
            return k[: -len(u) - 1].rstrip("_"), u
    return k, None


def parse_csv(text: str, what: str, unit: str = "mm") -> tuple[list[dict], list[str]]:
    """Joints (name, x, y, z) or tubes (name, a, b, od, wall, material, group) from CSV text.

    Column names may carry their unit (x_mm, od_in); others use ``unit``. Comma, semicolon and tab separators work;
    with semicolons a decimal comma is read too. Returns (rows in metres, notes)."""
    if what not in ("joints", "tubes"):
        raise FrameError("what must be 'joints' or 'tubes'")
    if unit not in UNITS:
        raise FrameError(f"unit must be one of {', '.join(UNITS)}")
    text = text.lstrip("\ufeff")
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        raise FrameError("the CSV file is empty")
    sample = "\n".join(lines[:20])
    delim = max([",", ";", "\t"], key=lambda c: sample.count(c))
    rows = list(csv.reader(lines, delimiter=delim))
    cols = JOINT_COLS if what == "joints" else TUBE_COLS
    header = [_split_header(h) for h in rows[0]]
    idx, units = {}, {}
    for key, aliases in cols.items():
        for n, (h, u) in enumerate(header):
            if h in aliases:
                idx[key], units[key] = n, u or unit
                break
    need = ("name", "x", "y", "z") if what == "joints" else ("a", "b", "od", "wall")
    missing = [k for k in need if k not in idx]
    if missing:
        raise FrameError(f"the {what} CSV needs the columns {', '.join(need)} in its first row; missing: {', '.join(missing)}. "
                         f"Found: {', '.join(rows[0])}")
    out, notes = [], []
    for r_i, r in enumerate(rows[1:], start=2):
        if not any(c.strip() for c in r):
            continue
        row = {}
        for key, n in idx.items():
            v = r[n].strip() if n < len(r) else ""
            if key in LENGTHS:
                if v == "":
                    raise FrameError(f"row {r_i}: {key} is empty")
                if delim == ";":
                    v = v.replace(",", ".")
                row[key] = _num(v, f"row {r_i} {key}") * UNITS[units[key]]
            elif v:
                row[key] = v
        if what == "tubes" and "name" not in row:
            row["name"] = f"T{len(out) + 1}"
        if what == "joints" and "name" not in row:
            raise FrameError(f"row {r_i}: the joint has no name")
        out.append(row)
    used_units = sorted({units[k] for k in units if k in LENGTHS})
    notes.append(f"Read {len(out)} {what} (lengths in {', '.join(used_units)}).")
    return out, notes


def to_csv(desc: dict, what: str) -> str:
    """Joints or tubes as CSV in millimetres (the unit is in the column names)."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    f = lambda v: f"{v * 1e3:.6g}"  # noqa: E731
    if what == "joints":
        w.writerow(["name", "x_mm", "y_mm", "z_mm"])
        for j in desc.get("joints") or []:
            w.writerow([j["name"], f(j["x"]), f(j["y"]), f(j["z"])])
    elif what == "tubes":
        w.writerow(["name", "joint_a", "joint_b", "od_mm", "wall_mm", "material", "group"])
        for t in desc.get("tubes") or []:
            w.writerow([t.get("name", ""), t["a"], t["b"], f(t["od"]), f(t["wall"]), t.get("material", ""), t.get("group", "")])
    else:
        raise FrameError("what must be 'joints' or 'tubes'")
    return buf.getvalue()


# ----------------------------------------------------------------- model
def build(desc: dict, materials: dict, n_sub: int = 4) -> tuple[Frame, dict]:
    """Beam model of a checked description. Returns the Frame and the maps from joints and tubes to its nodes and
    elements: {"joint_node": {name: node}, "tube_nodes": [[node, ...]], "tube_elems": [[elem, ...]]}."""
    n_sub = max(1, int(n_sub))
    used = []
    for t in desc["tubes"]:
        for e in (t["a"], t["b"]):
            if e not in used:
                used.append(e)
    pos = {j["name"]: [j["x"], j["y"], j["z"]] for j in desc["joints"]}
    nodes = [pos[n] for n in used]
    joint_node = {n: i for i, n in enumerate(used)}
    sections, members, tube_nodes, tube_elems = {}, [], [], []
    for t in desc["tubes"]:
        if t["material"] not in materials:
            raise FrameError(f"tube {t['name']}: " + (f"unknown material '{t['material']}'" if t["material"] else "no material"))
        key = f"{t['od']:.9g}x{t['wall']:.9g}"
        if key not in sections:
            sections[key] = ({"type": "round_bar", "d": t["od"]} if 2 * t["wall"] >= t["od"] * (1 - 1e-9)
                             else {"type": "round_tube", "od": t["od"], "t": t["wall"]})
        pa, pb = np.array(pos[t["a"]]), np.array(pos[t["b"]])
        ids = [joint_node[t["a"]]]
        for k in range(1, n_sub):
            nodes.append((pa + (pb - pa) * k / n_sub).tolist())
            ids.append(len(nodes) - 1)
        ids.append(joint_node[t["b"]])
        els = []
        for k in range(n_sub):
            els.append(len(members))
            members.append({"i": ids[k], "j": ids[k + 1], "section": key, "material": t["material"], "name": f"{t['name']}#{k + 1}"})
        tube_nodes.append(ids)
        tube_elems.append(els)
    mats = {k: materials[k] for k in {t["material"] for t in desc["tubes"]}}
    fr = Frame(np.array(nodes, float), members, sections, mats, node_names=used + [""] * (len(nodes) - len(used)))
    return fr, {"joint_node": joint_node, "tube_nodes": tube_nodes, "tube_elems": tube_elems}


def _element_energy(fr: Frame, u: np.ndarray) -> np.ndarray:
    """Strain energy 0.5 u_e' K_e u_e of every element for the displacement vector u."""
    out = np.zeros(len(fr.members))
    for e, (m, (L, lam)) in enumerate(zip(fr.members, fr.member_frames())):
        T = fr._T(lam)
        i, j = m["i"], m["j"]
        ul = T @ np.r_[u[6 * i:6 * i + 6], u[6 * j:6 * j + 6]]
        out[e] = 0.5 * float(ul @ fr._local(m, L, "K") @ ul)
    return out


def _solve_checked(fr: Frame, supports, loads, mpcs=None) -> dict:
    """frame.solve_static, plus a check that the solution satisfies the equations (a mechanism or an unsupported
    part shows as a large residual rather than as numbers that look like a result)."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            res = fr.solve_static(supports, loads, mpcs)
        except (ValueError, RuntimeError) as e:
            raise FrameError(f"{e} Fix more joints, or check for tubes that can turn about their own axis.") from None
    f = fr.load_vector(loads)
    cd, _ = fr._fixed(supports)
    free = np.setdiff1d(np.arange(6 * fr.n_nodes), cd)
    r = (res["reactions"].ravel())[free]  # K u - f on the free equations (penalty springs aside)
    scale = max(float(np.abs(f).max()), 1e-12)
    # A nearly singular system can still give a small residual, with a free motion (say a tube spinning about its
    # own axis) at a huge but finite amplitude. Energy catches it: the work of the loads must equal the strain energy
    # the tubes store (Clapeyron); a motion that bends no tube stores none.
    work = 0.5 * float(f @ res["u"])
    energy = float(_element_energy(fr, res["u"]).sum())
    if (not mpcs and float(np.abs(r).max()) > 1e-6 * scale) or abs(work - energy) > 1e-3 * max(abs(work), abs(energy), 1e-300):
        raise FrameError("The frame can move without bending a tube (a mechanism): fix more joint directions, or "
                         "brace the frame so every joint is held.")
    return res


def analyse(desc: dict, materials: dict, n_sub: int = 4, self_weight: bool = False, g: float = 9.81,
            k_factor: float = 1.0, buckling_modes: int = 3, progress=None) -> dict:
    """Static load case, frame buckling and the chassis torsion test of a frame description.

    ``materials``: material id -> material dict (E, nu, density, yield). Returns per-tube results and the frame's
    summary; every number comes from the beam solution or closed-form section properties."""
    d = check(desc)
    fr, mp = build(d, materials, n_sub)
    jn = mp["joint_node"]
    disp = np.zeros((fr.n_nodes, 6))
    notes: list[str] = []
    out: dict = {"model": {"joints": len(jn), "tubes": len(d["tubes"]), "nodes": fr.n_nodes, "elements": len(fr.members),
                           "elements_per_tube": max(1, int(n_sub)), "mass_kg": fr.mass()}}
    members = None
    axial = np.zeros(len(fr.members))
    sup = [{"node": jn[s["joint"]], "dofs": s["dofs"]} for s in d["supports"]]
    lds = [{"type": "nodal", "node": jn[ld["joint"]], "force": ld["force"], "moment": ld["moment"]} for ld in d["loads"]]
    if self_weight and lds:
        lds.append({"type": "gravity", "value": [0.0, 0.0, -g]})
    if lds and sup:
        if progress:
            progress(0.1, "Solving the load case")
        st = _solve_checked(fr, sup, lds)
        members = st["members"]
        disp = st["displacement"]
        axial = np.array([m["axial"] for m in members])
        f = fr.load_vector(lds).reshape(-1, 6)
        R = st["reactions"]
        sup_nodes = sorted({s["node"] for s in sup})
        eq = equilibrium(fr.nodes, f[:, :3], R[:, :3], f[:, 3:], R[:, 3:])
        if not eq["ok"]:
            raise FrameError(f"The support reactions do not balance the loads ({eq['relative'] * 100:.3g} % out of "
                             "balance): the solve is not trustworthy. Fix more joint directions or brace the frame.")
        out["static"] = {"max_displacement_m": float(np.linalg.norm(disp[:, :3], axis=1).max()),
                         "applied_force_N": f[:, :3].sum(0).tolist(), "reaction_force_N": R[sup_nodes, :3].sum(0).tolist(),
                         "strain_energy_J": st["summary"]["strain_energy"], "equilibrium": eq,
                         "reactions": [{"joint": fr.node_names[n], "force_N": R[n, :3].tolist(), "moment_Nm": R[n, 3:].tolist()}
                                       for n in sup_nodes]}
        if self_weight:
            notes.append("The load case includes the tubes' own weight (1 g down, -z).")
        if buckling_modes > 0 and (axial < -1e-9 * max(1.0, float(np.abs(axial).max()))).any():
            if progress:
                progress(0.4, "Frame buckling")
            try:
                bk = fr.solve_buckling(sup, lds, n_modes=int(buckling_modes))
                if bk["load_factors"]:
                    out["buckling"] = {"load_factors": [float(x) for x in bk["load_factors"]]}
                    shape = np.linalg.norm(bk["shapes"][0][:, :3], axis=1)
                    out["_buckling_shape"] = shape / (shape.max() or 1.0)
            except Exception as e:  # eigen solver did not converge: say so, keep the static result
                notes.append(f"Frame buckling was not computed: {type(e).__name__}: {e}")
    elif lds and not sup:
        raise FrameError("add fixed joints so the frame cannot move as a whole")
    share = None
    tt = d["torsion_test"]
    if tt:
        if progress:
            progress(0.6, "Torsion test")
        res = _torsion(fr, [jn[tt[k]] for k in TEST_JOINTS], tt["torque_Nm"])
        energy = _element_energy(fr, res["static"]["u"])
        share = energy / max(energy.sum(), 1e-300)
        out["torsion"] = {"stiffness_Nm_per_deg": res["stiffness_Nm_per_deg"], "twist_deg": res["twist_deg"],
                          "torque_Nm": tt["torque_Nm"], "specific_stiffness": res["specific_stiffness"],
                          "joints": {k: tt[k] for k in TEST_JOINTS}, "equilibrium": res["equilibrium"],
                          "max_displacement_m": float(np.linalg.norm(res["static"]["displacement"][:, :3], axis=1).max())}
        if members is None:
            disp = res["static"]["displacement"]
            out["display_case"] = "torsion"
    if progress:
        progress(0.85, "Tube results")
    tubes = []
    for ti, t in enumerate(d["tubes"]):
        mat = materials[t["material"]]
        els, ids = mp["tube_elems"][ti], mp["tube_nodes"][ti]
        props = fr._props[fr.members[els[0]]["section"]]
        L = float(np.linalg.norm(fr.nodes[ids[-1]] - fr.nodes[ids[0]]))
        G = mat["E"] / (2 * (1 + mat["nu"]))
        row = {"name": t["name"], "a": t["a"], "b": t["b"], "od_mm": t["od"] * 1e3, "wall_mm": t["wall"] * 1e3,
               "material": t["material"], "length_mm": L * 1e3, "mass_kg": props["A"] * L * mat["density"],
               "torsional_stiffness_Nm_per_deg": G * props["J"] / L * math.pi / 180}
        if t.get("group"):
            row["group"] = t["group"]
        row["max_displacement_mm"] = float(np.linalg.norm(disp[ids, :3], axis=1).max() * 1e3)
        if members is not None:
            ms = [members[e] for e in els]
            vm = max(m["von_mises"] for m in ms)
            row.update({"von_mises_MPa": vm / 1e6, "safety_factor": min(m["safety_factor"] for m in ms),
                        "axial_force_N": float(axial[els][np.argmax(np.abs(axial[els]))]) + 0.0,  # no "-0"
                        "bending_moment_Nm": max(m["moment_max"] for m in ms), "torque_Nm": max(m["torsion"] for m in ms)})
            comp = float(max(0.0, -axial[els].min()))
            p_cr = math.pi ** 2 * mat["E"] * min(props["Iy"], props["Iz"]) / (k_factor * L) ** 2
            row["euler_load_N"] = p_cr
            row["buckling_factor"] = p_cr / comp if comp > 1e-9 * max(1.0, float(np.abs(axial).max())) else None
        if share is not None:
            row["torsion_share_pct"] = float(share[els].sum() * 100)
        tubes.append(row)
    out["tubes"] = tubes
    out["notes"] = notes
    out["_frame"], out["_map"], out["_disp"], out["_members"] = fr, mp, disp, members
    out["assumptions"] = list(ASSUMPTIONS) + [f"Effective length factor K = {k_factor:g} for every tube."]
    return out


def _torsion(fr: Frame, nodes: list[int], torque: float) -> dict:
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = torsional_stiffness(fr, *nodes, torque=torque)
    if not np.isfinite(res["stiffness_Nm_per_deg"]) or not np.all(np.isfinite(res["static"]["u"])):
        raise FrameError("The torsion test found a mechanism: the frame twists without bending a tube. Brace it.")
    # the same loads as frame.torsional_stiffness: a vertical couple at the front mounts
    fl, fr_, _, _ = nodes
    F = torque / abs(fr.nodes[fl, 1] - fr.nodes[fr_, 1])
    f = fr.load_vector([{"type": "nodal", "node": fl, "force": [0, 0, F]},
                        {"type": "nodal", "node": fr_, "force": [0, 0, -F]}])
    u = res["static"]["u"]
    work, energy = 0.5 * float(f @ u), float(_element_energy(fr, u).sum())
    if abs(work - energy) > 1e-3 * max(abs(work), abs(energy), 1e-300):
        raise FrameError("The torsion test found a mechanism: the frame twists without bending a tube. Brace it.")
    # reactions include the front pivot (a penalty constraint), so K u - f over all joints
    R = res["static"]["reactions"]
    f6 = f.reshape(-1, 6)
    res["equilibrium"] = equilibrium(fr.nodes, f6[:, :3], R[:, :3], f6[:, 3:], R[:, 3:])
    if not res["equilibrium"]["ok"]:
        raise FrameError("The torsion test reactions do not balance the applied torque: the solve is not trustworthy. "
                         "Brace the frame.")
    return res


# ----------------------------------------------------------------- 3D surface for the result view
def tube_surface(res: dict, segments: int = 16) -> list[dict]:
    """Tubes as cylinders, one surface part per tube, with per-element colours and joint displacements.

    Each beam element gets its own ring pair, so stresses show element by element along the tube; ring vertices
    carry the displacement of their node (for the deformed shape)."""
    fr, mp, disp, members = res["_frame"], res["_map"], res["_disp"], res["_members"]
    shape = res.get("_buckling_shape")
    ang = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    parts = []
    for ti, row in enumerate(res["tubes"]):
        ids, els = mp["tube_nodes"][ti], mp["tube_elems"][ti]
        p0, p1 = fr.nodes[ids[0]], fr.nodes[ids[-1]]
        ax = (p1 - p0) / np.linalg.norm(p1 - p0)
        ref = np.array([0.0, 0.0, 1.0]) if abs(ax[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u = np.cross(ax, ref)
        u /= np.linalg.norm(u)
        v = np.cross(ax, u)
        r = row["od_mm"] / 2e3
        ring = r * (np.outer(np.cos(ang), u) + np.outer(np.sin(ang), v))
        V, F, D, S = [], [], [], {k: [] for k in ("von_mises", "safety_factor", "axial_force", "displacement_magnitude",
                                                   "buckling_factor", "torsion_share", "buckling_mode")}
        for k, e in enumerate(els):
            a, b = ids[k], ids[k + 1]
            base = len(V) * segments
            V.append(fr.nodes[a] + ring)
            V.append(fr.nodes[b] + ring)
            D.append(np.repeat(disp[a:a + 1, :3], segments, 0))
            D.append(np.repeat(disp[b:b + 1, :3], segments, 0))
            for s in range(segments):
                s2 = (s + 1) % segments
                F.append([base + s, base + s2, base + segments + s2])
                F.append([base + s, base + segments + s2, base + segments + s])
            m = members[e] if members is not None else None
            dm = np.linalg.norm(disp[[a, b], :3], axis=1)
            vals = {"von_mises": m["von_mises"] if m else np.nan, "safety_factor": m["safety_factor"] if m else np.nan,
                    "axial_force": m["axial"] if m else np.nan,
                    "buckling_factor": row.get("buckling_factor") if row.get("buckling_factor") is not None else np.nan,
                    "torsion_share": row.get("torsion_share_pct", np.nan),
                    "buckling_mode": None if shape is None else shape[[a, b]]}
            for key, val in vals.items():
                if key == "buckling_mode":
                    S[key].append(np.repeat(val, segments) if val is not None else np.full(2 * segments, np.nan))
                else:
                    S[key].append(np.full(2 * segments, val, float))
            S["displacement_magnitude"].append(np.repeat(dm, segments))
        parts.append({"name": row["name"], "vertices": np.concatenate(V),
                      "faces": np.array(F, np.int64), "scalars": {k: np.concatenate(v) for k, v in S.items()},
                      "vectors": {"displacement": np.concatenate(D)}})
    # keep a field on every tube if any tube has a value (others show as "no value"), drop fields nobody has
    keep = [k for k in parts[0]["scalars"] if any(np.isfinite(p["scalars"][k]).any() for p in parts)] if parts else []
    for p in parts:
        p["scalars"] = {k: p["scalars"][k] for k in keep}
    return parts
