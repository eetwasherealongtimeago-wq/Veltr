"""Geometry import / export.

Supported import formats
  * STL (ASCII and binary, multi-solid ASCII files become components)
  * OBJ (groups / objects become components; ``usemtl`` names are kept)
  * PLY (ASCII and binary little/big endian, triangle/polygon faces)
  * OFF
  * STEP / STP, IGES / IGS, BREP via Gmsh's OpenCASCADE kernel (optional
    ``gmsh`` dependency). Assembly structure, part names, colours and units
    are preserved where the file provides them.
  * 3MF (zip + XML, units honoured)

Everything is converted to metres on import. Formats without units (STL, OBJ,
PLY, OFF) use the unit the caller passes, or a size-based guess that is
reported back so the user can confirm it.
"""
from __future__ import annotations

import os
import re
import struct
import zipfile
from dataclasses import dataclass, field
from xml.etree import ElementTree

import numpy as np

from .mesh import TriMesh

UNIT_SCALE = {"m": 1.0, "mm": 1e-3, "cm": 1e-2, "in": 0.0254, "ft": 0.3048, "um": 1e-6}

SUPPORTED_EXTENSIONS = (".stl", ".obj", ".ply", ".off", ".step", ".stp", ".iges", ".igs", ".brep", ".3mf")


@dataclass
class ImportedComponent:
    name: str
    mesh: TriMesh
    color: tuple | None = None
    material_hint: str | None = None
    source_id: str | None = None  # stable id inside the source file (for re-import matching)
    parent: str | None = None  # assembly path


@dataclass
class ImportResult:
    path: str
    format: str
    components: list[ImportedComponent]
    source_unit: str
    unit_guessed: bool
    warnings: list[str] = field(default_factory=list)
    has_brep: bool = False  # exact CAD geometry available for volume meshing

    def summary(self) -> dict:
        return {
            "path": self.path,
            "format": self.format,
            "source_unit": self.source_unit,
            "unit_guessed": self.unit_guessed,
            "has_brep": self.has_brep,
            "warnings": self.warnings,
            "components": [
                {"name": c.name, "faces": c.mesh.n_faces, "vertices": c.mesh.n_vertices,
                 "parent": c.parent, "color": c.color, "material_hint": c.material_hint}
                for c in self.components
            ],
        }


def guess_unit(extent_raw: float) -> str:
    """Guess file unit from the largest raw extent.

    Engineering exports (Fusion default) are usually millimetres. A part whose
    raw size is above 20 is almost certainly not in metres.
    """
    if extent_raw > 20.0:
        return "mm"
    return "m"


def load(path: str, unit: str | None = None, mesh_size: float | None = None, angular_deflection: float = 0.2) -> ImportResult:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".stl":
        comps = _read_stl(path)
        fmt = "STL"
    elif ext == ".obj":
        comps = _read_obj(path)
        fmt = "OBJ"
    elif ext == ".ply":
        comps = _read_ply(path)
        fmt = "PLY"
    elif ext == ".off":
        comps = _read_off(path)
        fmt = "OFF"
    elif ext == ".3mf":
        return _read_3mf(path)
    elif ext in (".step", ".stp", ".iges", ".igs", ".brep"):
        return _read_cad(path, mesh_size=mesh_size, angular_deflection=angular_deflection)
    else:
        raise ValueError(f"Unsupported file type: {ext}")

    raw_extent = max((float(c.mesh.extents.max()) for c in comps if c.mesh.n_vertices), default=0.0)
    guessed = unit is None
    unit = unit or guess_unit(raw_extent)
    s = UNIT_SCALE[unit]
    for c in comps:
        c.mesh.vertices *= s
    warnings = []
    if guessed:
        warnings.append(f"{fmt} files carry no units; assumed '{unit}' from model size. Confirm in Model > Units.")
    return ImportResult(path, fmt, comps, unit, guessed, warnings)


# ----------------------------------------------------------------------- STL
def _read_stl(path: str) -> list[ImportedComponent]:
    with open(path, "rb") as fh:
        data = fh.read()
    base = os.path.splitext(os.path.basename(path))[0]
    if len(data) >= 84:
        n = struct.unpack("<I", data[80:84])[0]
        if 84 + 50 * n == len(data):
            return [ImportedComponent(base, _stl_binary(data, n, base))]
    text = data.decode("utf-8", errors="replace")
    if text.lstrip().lower().startswith("solid"):
        return _stl_ascii(text, base)
    raise ValueError("Unrecognised STL file")


def _stl_binary(data: bytes, n: int, name: str) -> TriMesh:
    dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    rec = np.frombuffer(data, dtype=dt, count=n, offset=84)
    tri = rec["v"].astype(np.float64)
    return _dedupe(tri, name)


def _stl_ascii(text: str, base: str) -> list[ImportedComponent]:
    comps = []
    for m in re.finditer(r"solid\s*(.*?)\n(.*?)endsolid", text, flags=re.S | re.I):
        nm = m.group(1).strip() or base
        nums = re.findall(r"vertex\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)", m.group(2))
        if not nums:
            continue
        tri = np.array(nums, dtype=np.float64).reshape(-1, 3, 3)
        comps.append(ImportedComponent(nm, _dedupe(tri, nm), source_id=nm))
    if not comps:
        raise ValueError("ASCII STL contains no facets")
    return comps


def _dedupe(tri: np.ndarray, name: str) -> TriMesh:
    v = tri.reshape(-1, 3)
    uniq, inv = np.unique(v, axis=0, return_inverse=True)
    return TriMesh(uniq, inv.reshape(-1, 3), name)


def write_stl(path: str, mesh: TriMesh, scale: float = 1.0, solid_name: str | None = None, ascii: bool = False) -> None:
    tri = mesh.triangles * scale
    nrm = mesh.face_normals()
    if ascii:
        with open(path, "w") as fh:
            nm = solid_name or mesh.name
            fh.write(f"solid {nm}\n")
            for t, n in zip(tri, nrm):
                fh.write(f" facet normal {n[0]:e} {n[1]:e} {n[2]:e}\n  outer loop\n")
                for p in t:
                    fh.write(f"   vertex {p[0]:.9e} {p[1]:.9e} {p[2]:.9e}\n")
                fh.write("  endloop\n endfacet\n")
            fh.write(f"endsolid {nm}\n")
        return
    rec = np.zeros(mesh.n_faces, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")]))
    rec["n"] = nrm
    rec["v"] = tri
    with open(path, "wb") as fh:
        header = (b"Veltr STL " + (solid_name or mesh.name).encode()[:60]).ljust(80, b" ")
        fh.write(header)
        fh.write(struct.pack("<I", mesh.n_faces))
        fh.write(rec.tobytes())


# ----------------------------------------------------------------------- OBJ
def _read_obj(path: str) -> list[ImportedComponent]:
    base = os.path.splitext(os.path.basename(path))[0]
    verts: list[list[float]] = []
    groups: dict[str, list[list[int]]] = {}
    mats: dict[str, str] = {}
    current = base
    mtl = None
    with open(path, "r", errors="replace") as fh:
        for line in fh:
            if not line or line[0] == "#":
                continue
            parts = line.split()
            if not parts:
                continue
            tag = parts[0]
            if tag == "v":
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif tag in ("o", "g"):
                current = " ".join(parts[1:]) or base
            elif tag == "usemtl":
                mtl = " ".join(parts[1:])
                mats.setdefault(current, mtl)
            elif tag == "f":
                idx = []
                for p in parts[1:]:
                    i = int(p.split("/")[0])
                    idx.append(i - 1 if i > 0 else len(verts) + i)
                for k in range(1, len(idx) - 1):  # fan triangulation
                    groups.setdefault(current, []).append([idx[0], idx[k], idx[k + 1]])
    V = np.array(verts, dtype=np.float64)
    comps = []
    for name, faces in groups.items():
        f = np.array(faces, dtype=np.int64)
        used, inv = np.unique(f.ravel(), return_inverse=True)
        comps.append(ImportedComponent(name, TriMesh(V[used], inv.reshape(-1, 3), name),
                                       material_hint=mats.get(name), source_id=name))
    return comps


def write_obj(path: str, meshes: list[TriMesh], scale: float = 1.0) -> None:
    off = 1
    with open(path, "w") as fh:
        fh.write("# Veltr export\n")
        for m in meshes:
            fh.write(f"o {m.name}\n")
            for v in m.vertices * scale:
                fh.write(f"v {v[0]:.9g} {v[1]:.9g} {v[2]:.9g}\n")
            for f in m.faces + off:
                fh.write(f"f {f[0]} {f[1]} {f[2]}\n")
            off += m.n_vertices


# ----------------------------------------------------------------------- PLY
def _read_ply(path: str) -> list[ImportedComponent]:
    base = os.path.splitext(os.path.basename(path))[0]
    with open(path, "rb") as fh:
        header = []
        while True:
            line = fh.readline().decode("ascii", errors="replace").strip()
            header.append(line)
            if line == "end_header":
                break
        body = fh.read()
    fmt = next(l.split()[1] for l in header if l.startswith("format"))
    elements = []
    for l in header:
        p = l.split()
        if p and p[0] == "element":
            elements.append({"name": p[1], "count": int(p[2]), "props": []})
        elif p and p[0] == "property":
            elements[-1]["props"].append(p[1:])
    tmap = {"char": "i1", "uchar": "u1", "short": "i2", "ushort": "u2", "int": "i4", "uint": "u4",
            "float": "f4", "double": "f8", "int8": "i1", "uint8": "u1", "int16": "i2", "uint16": "u2",
            "int32": "i4", "uint32": "u4", "float32": "f4", "float64": "f8"}
    V = None
    faces = []
    if fmt == "ascii":
        tokens = body.decode("ascii", errors="replace").split()
        pos = 0
        for el in elements:
            for _ in range(el["count"]):
                row = []
                for pr in el["props"]:
                    if pr[0] == "list":
                        n = int(tokens[pos]); pos += 1
                        row.append([int(float(t)) for t in tokens[pos:pos + n]]); pos += n
                    else:
                        row.append(float(tokens[pos])); pos += 1
                if el["name"] == "vertex":
                    if V is None:
                        V = []
                    V.append(row[:3])
                elif el["name"] == "face":
                    faces.append(row[0])
        V = np.array(V, float)
    else:
        end = "<" if "little" in fmt else ">"
        off = 0
        for el in elements:
            if all(pr[0] != "list" for pr in el["props"]):
                dt = np.dtype([(pr[1], end + tmap[pr[0]]) for pr in el["props"]])
                arr = np.frombuffer(body, dtype=dt, count=el["count"], offset=off)
                off += dt.itemsize * el["count"]
                if el["name"] == "vertex":
                    V = np.stack([arr["x"], arr["y"], arr["z"]], 1).astype(float)
            else:
                pr = el["props"][0]
                ct, it = end + tmap[pr[1]], end + tmap[pr[2]]
                cs, isz = np.dtype(ct).itemsize, np.dtype(it).itemsize
                for _ in range(el["count"]):
                    n = int(np.frombuffer(body, ct, 1, off)[0]); off += cs
                    idx = np.frombuffer(body, it, n, off).astype(int); off += isz * n
                    if el["name"] == "face":
                        faces.append(list(idx))
    tris = []
    for f in faces:
        for k in range(1, len(f) - 1):
            tris.append([f[0], f[k], f[k + 1]])
    return [ImportedComponent(base, TriMesh(V, np.array(tris, int), base))]


def _read_off(path: str) -> list[ImportedComponent]:
    base = os.path.splitext(os.path.basename(path))[0]
    tokens = [t for line in open(path) for t in line.split("#")[0].split()]
    assert tokens[0].upper().endswith("OFF")
    nv, nf = int(tokens[1]), int(tokens[2])
    pos = 4
    V = np.array(tokens[pos:pos + 3 * nv], float).reshape(-1, 3)
    pos += 3 * nv
    tris = []
    for _ in range(nf):
        n = int(tokens[pos]); idx = [int(t) for t in tokens[pos + 1:pos + 1 + n]]; pos += 1 + n
        for k in range(1, n - 1):
            tris.append([idx[0], idx[k], idx[k + 1]])
    return [ImportedComponent(base, TriMesh(V, np.array(tris, int), base))]


# ----------------------------------------------------------------------- 3MF
def _read_3mf(path: str) -> ImportResult:
    ns = {"m": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.lower().endswith(".model"))
        root = ElementTree.fromstring(z.read(name))
    unit = root.get("unit", "millimeter")
    umap = {"micron": "um", "millimeter": "mm", "centimeter": "cm", "inch": "in", "foot": "ft", "meter": "m"}
    u = umap.get(unit, "mm")
    comps = []
    for obj in root.iter("{%s}object" % ns["m"]):
        mesh = obj.find("m:mesh", ns)
        if mesh is None:
            continue
        V = np.array([[float(v.get("x")), float(v.get("y")), float(v.get("z"))]
                      for v in mesh.find("m:vertices", ns)], float) * UNIT_SCALE[u]
        F = np.array([[int(t.get("v1")), int(t.get("v2")), int(t.get("v3"))]
                      for t in mesh.find("m:triangles", ns)], int)
        nm = obj.get("name") or f"object_{obj.get('id')}"
        comps.append(ImportedComponent(nm, TriMesh(V, F, nm), source_id=obj.get("id")))
    return ImportResult(path, "3MF", comps, u, False)


# --------------------------------------------------------------- STEP / IGES
def gmsh_available() -> bool:
    try:
        import gmsh  # noqa: F401
        return True
    except Exception:
        return False


def _read_cad(path: str, mesh_size: float | None = None, angular_deflection: float = 0.2) -> ImportResult:
    """Import exact CAD (STEP/IGES/BREP) via Gmsh + OpenCASCADE.

    Each OCC solid becomes a component. Names from the STEP product structure
    (XDE labels) are used when present, e.g. ``Assembly/Chassis/Upright_FL``.
    The tessellation is surface-only (for display, CFD surfaces, voxelisation);
    volume meshing for FEA is done later directly from the BREP.
    """
    try:
        import gmsh
    except Exception as e:  # pragma: no cover
        raise RuntimeError("STEP/IGES import needs the optional 'gmsh' package (pip install gmsh)") from e

    warnings: list[str] = []
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("Geometry.OCCImportLabels", 1)
        gmsh.option.setString("Geometry.OCCTargetUnit", "M")
        gmsh.model.add("import")
        ents = gmsh.model.occ.importShapes(path, highestDimOnly=False)
        gmsh.model.occ.synchronize()
        vols = gmsh.model.getEntities(3)
        surfs_all = gmsh.model.getEntities(2)
        bbox = gmsh.model.getBoundingBox(-1, -1)
        diag = float(np.linalg.norm(np.array(bbox[3:]) - np.array(bbox[:3]))) or 1.0
        size = mesh_size or diag / 120.0
        gmsh.option.setNumber("Mesh.MeshSizeMax", size)
        gmsh.option.setNumber("Mesh.MeshSizeMin", size / 40.0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 16)
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        gmsh.model.mesh.generate(2)

        def surf_mesh(surf_tags):
            tris, nodes_all = [], {}
            for s in surf_tags:
                et, _, enodes = gmsh.model.mesh.getElements(2, s)
                for t, nn in zip(et, enodes):
                    if t == 2:
                        tris.append(np.asarray(nn, dtype=np.int64).reshape(-1, 3))
                ntags, coords, _ = gmsh.model.mesh.getNodes(2, s, includeBoundary=True)
                for tg, c in zip(ntags, np.asarray(coords).reshape(-1, 3)):
                    nodes_all[int(tg)] = c
            if not tris:
                return None
            F = np.concatenate(tris)
            keys = np.array(sorted(nodes_all))
            V = np.array([nodes_all[k] for k in keys])
            F = np.searchsorted(keys, F)
            return TriMesh(V, F)

        comps: list[ImportedComponent] = []
        used_surfs = set()
        for dim, tag in vols:
            name = gmsh.model.getEntityName(dim, tag) or f"solid_{tag}"
            bnd = gmsh.model.getBoundary([(dim, tag)], oriented=False, recursive=False)
            stags = [abs(t) for d, t in bnd if d == 2]
            used_surfs.update(stags)
            m = surf_mesh(stags)
            if m is None:
                continue
            # orient outward
            from .repair import orient_outward
            m = orient_outward(m)
            parts = name.split("/")
            leaf = parts[-1] if parts[-1] else f"solid_{tag}"
            if "STEP translator" in leaf or "IGES" in leaf or not leaf.strip():
                leaf = f"Solid {tag}"
            try:
                r, g, b, _a = gmsh.model.getColor(dim, tag)
                color = (r / 255, g / 255, b / 255) if (r, g, b) != (0, 0, 255) else None
            except Exception:
                color = None
            m.name = leaf
            comps.append(ImportedComponent(leaf, m, color=color, source_id=name,
                                           parent="/".join(parts[:-1]) or None))
        free = [t for _, t in surfs_all if t not in used_surfs]
        if free:
            m = surf_mesh(free)
            if m is not None:
                m.name = "surfaces"
                comps.append(ImportedComponent("surfaces", m, source_id="free_surfaces"))
                warnings.append(f"{len(free)} surface(s) are not part of a closed solid; imported as a surface body.")
        # make names unique (assemblies often repeat part names)
        seen: dict[str, int] = {}
        for c in comps:
            if c.name in seen:
                seen[c.name] += 1
                c.name = f"{c.name}_{seen[c.name]}"
                c.mesh.name = c.name
            else:
                seen[c.name] = 1
    finally:
        gmsh.finalize()
    fmt = {".step": "STEP", ".stp": "STEP", ".iges": "IGES", ".igs": "IGES", ".brep": "BREP"}[os.path.splitext(path)[1].lower()]
    if not comps:
        raise ValueError("No geometry found in CAD file")
    return ImportResult(path, fmt, comps, "m", False, warnings, has_brep=True)
