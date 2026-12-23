"""Geometry import / export.

Supported import formats
  * STL (ASCII and binary, multi-solid ASCII files become components)
  * OBJ (groups / objects become components; ``usemtl`` names are kept)
  * PLY (ASCII and binary little/big endian, triangle/polygon faces)
  * OFF
  * STEP / STP, IGES / IGS, BREP via Gmsh's OpenCASCADE kernel (optional
    ``gmsh`` dependency). Assembly structure, part names, colours and units
    are preserved where the file provides them.
  * 3MF (zip + XML, units honoured; components, instances and transforms)
  * glTF 2.0 / GLB (node hierarchy, instances, materials; Y-up converted to Z-up)

Files that put a whole assembly into one mesh (one STL of a complete car, an
OBJ without groups) are split into their separate bodies: see
``veltr.geometry.parts``.

Everything is converted to metres on import. Formats without units (STL, OBJ,
PLY, OFF) use the unit the caller passes, or a size-based guess that is
reported back so the user can confirm it.
"""
from __future__ import annotations

import os
import re
import struct
import threading
import zipfile
from dataclasses import dataclass, field
from xml.etree import ElementTree

import numpy as np

from .mesh import TriMesh

UNIT_SCALE = {"m": 1.0, "mm": 1e-3, "cm": 1e-2, "in": 0.0254, "ft": 0.3048, "um": 1e-6}

SUPPORTED_EXTENSIONS = (".stl", ".obj", ".ply", ".off", ".step", ".stp", ".iges", ".igs", ".brep", ".3mf", ".gltf", ".glb")
SPLIT_MODES = ("auto", "all", "none")
MAX_PARTS = 400


@dataclass
class ImportedComponent:
    name: str
    mesh: TriMesh
    color: tuple | None = None
    material_hint: str | None = None
    source_id: str | None = None  # stable id inside the source file (for re-import matching)
    parent: str | None = None  # assembly path
    auto_name: bool = False  # name made up by the importer ("Body 3"), not from the file


@dataclass
class ImportResult:
    path: str
    format: str
    components: list[ImportedComponent]
    source_unit: str
    unit_guessed: bool
    warnings: list[str] = field(default_factory=list)
    has_brep: bool = False  # exact CAD geometry available for volume meshing
    notes: list[str] = field(default_factory=list)  # what the importer did (not problems)

    def summary(self) -> dict:
        return {
            "path": self.path,
            "format": self.format,
            "source_unit": self.source_unit,
            "unit_guessed": self.unit_guessed,
            "has_brep": self.has_brep,
            "warnings": self.warnings,
            "notes": self.notes,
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


def load(path: str, unit: str | None = None, mesh_size: float | None = None, angular_deflection: float = 0.2,
         split: str = "auto", max_parts: int = MAX_PARTS) -> ImportResult:
    """Read a geometry file. ``split``: "auto" splits files that hold one mesh into their separate bodies,
    "all" splits every part into its bodies, "none" keeps the file's parts as they are."""
    if split not in SPLIT_MODES:
        raise ValueError(f"split must be one of {SPLIT_MODES}")
    res = _load(path, unit, mesh_size, angular_deflection)
    if split != "none":
        _split_result(res, every=split == "all")
    if len(res.components) > max_parts:
        _limit(res, max_parts)
    return res


def _load(path: str, unit: str | None, mesh_size: float | None, angular_deflection: float) -> ImportResult:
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
    elif ext in (".gltf", ".glb"):
        return _read_gltf(path)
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
    return ImportResult(path, fmt, comps, unit, guessed, [])


def split_component(c: ImportedComponent, single: bool) -> list[ImportedComponent]:
    """Separate bodies of one imported part. ``single``: the part is the whole file (names become "Body n")."""
    from .mesh import submesh
    from .parts import body_face_groups, body_key
    cav: list = []
    groups = body_face_groups(c.mesh, cavities=cav)
    if cav:
        c.mesh.meta["cavities"] = len(cav)
    if len(groups) <= 1:
        return [c]
    out = []
    base = c.source_id or c.name
    for n, g in enumerate(groups, start=1):
        nm = f"Body {n}" if single else f"{c.name} {n}"
        m = submesh(c.mesh, g, nm)
        out.append(ImportedComponent(nm, m, color=c.color, material_hint=c.material_hint, auto_name=True,
                                     source_id=f"{base}#{body_key(m)}", parent=c.parent if single else (c.parent + "/" if c.parent else "") + c.name))
    return out


def _split_result(res: ImportResult, every: bool) -> None:
    if res.has_brep:
        return  # CAD solids are bodies already
    if not every and len(res.components) != 1:
        return
    out = []
    for c in res.components:
        out.extend(split_component(c, single=len(res.components) == 1))
    n_cav = sum(c.mesh.meta.pop("cavities", 0) for c in res.components)
    if n_cav:
        res.notes.append(f"Kept {n_cav} sealed inner cavit{'ies' if n_cav != 1 else 'y'} as hollow space inside "
                         f"{'their parts' if n_cav != 1 else 'its part'} (the surface around the space is wound "
                         "inward), so volume and weight leave the space out.")
    if len(out) > len(res.components):
        res.notes.append(f"Separated {len(out)} bodies from {len(res.components)} mesh{'es' if len(res.components) != 1 else ''} in the file.")
        res.components = out


def _limit(res: ImportResult, max_parts: int) -> None:
    from .parts import limit_parts
    kept, merged = limit_parts([(c.name, c.mesh) for c in res.components], max_parts)
    comps = []
    for name, m, i in kept:
        if i < 0:
            comps.append(ImportedComponent(name, m, source_id="small_parts"))
        else:
            src = res.components[i]
            comps.append(ImportedComponent(src.name, m, color=src.color, material_hint=src.material_hint,
                                           source_id=src.source_id, parent=src.parent))
    res.components = comps
    res.notes.append(f"The file has more than {max_parts} parts: {merged} small ones were merged into the part around them "
                     "(or into 'Small parts').")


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
    """OBJ: each object (``o``) / group (``g``) becomes a part; the first ``usemtl`` of a part is kept as a hint."""
    base = os.path.splitext(os.path.basename(path))[0]
    verts: list[list[float]] = []
    groups: dict[tuple[str, str], list[list[int]]] = {}
    mats: dict[tuple[str, str], str] = {}
    obj, grp = "", ""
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
            elif tag == "o":
                obj, grp = " ".join(parts[1:]), ""
            elif tag == "g":
                grp = " ".join(parts[1:])
            elif tag == "usemtl":
                mats.setdefault((obj, grp), " ".join(parts[1:]))
            elif tag == "f":
                idx = []
                for p in parts[1:]:
                    i = int(p.split("/")[0])
                    idx.append(i - 1 if i > 0 else len(verts) + i)
                g = groups.setdefault((obj, grp), [])
                for k in range(1, len(idx) - 1):  # fan triangulation
                    g.append([idx[0], idx[k], idx[k + 1]])
    V = np.array(verts, dtype=np.float64).reshape(-1, 3)
    objs_with_groups = {o for (o, g) in groups if g and g.lower() != "default"}
    comps = []
    for (o, g), faces in groups.items():
        if not faces:
            continue
        g_ok = g and g.lower() != "default"
        name = g if g_ok else (o or base)
        parent = o if (g_ok and o and o != g) else None
        sid = f"{o}/{g}" if (o and g_ok and o in objs_with_groups) else name
        f = np.array(faces, dtype=np.int64)
        used, inv = np.unique(f.ravel(), return_inverse=True)
        comps.append(ImportedComponent(name, TriMesh(V[used], inv.reshape(-1, 3), name),
                                       material_hint=mats.get((o, g)), source_id=sid, parent=parent))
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
_NS_3MF = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
_NS_3MF_PROD = "http://schemas.microsoft.com/3dmanufacturing/production/2015/06"


def _3mf_matrix(t: str | None) -> np.ndarray:
    """3MF transforms are 3x4 row-vector matrices ("m00 m01 m02 m10 ... m32"); return the 4x4 column form."""
    T = np.eye(4)
    if t:
        m = np.array([float(x) for x in t.split()], float).reshape(4, 3)
        T[:3, :3] = m[:3].T
        T[:3, 3] = m[3]
    return T


def _read_3mf(path: str) -> ImportResult:
    """3MF core + production extension: build items, component trees, instances and their transforms."""
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        root_name = None
        if "_rels/.rels" in names:
            rels = ElementTree.fromstring(z.read("_rels/.rels"))
            for r in rels:
                if r.get("Type", "").endswith("/3dmodel"):
                    root_name = r.get("Target", "").lstrip("/")
        if not root_name or root_name not in names:
            root_name = next(n for n in names if n.lower().endswith(".model"))
        docs: dict[str, ElementTree.Element] = {}

        def doc(name: str) -> ElementTree.Element:
            name = name.lstrip("/")
            if name not in docs:
                docs[name] = ElementTree.fromstring(z.read(name))
            return docs[name]
        root = doc(root_name)
        unit = root.get("unit", "millimeter")
        umap = {"micron": "um", "millimeter": "mm", "centimeter": "cm", "inch": "in", "foot": "ft", "meter": "m"}
        u = umap.get(unit, "mm")
        scale = UNIT_SCALE[u]
        objects: dict[tuple[str, str], ElementTree.Element] = {}

        def find(model: str, oid: str) -> ElementTree.Element | None:
            key = (model, oid)
            if key not in objects:
                for o in doc(model).iter("{%s}object" % _NS_3MF):
                    objects[(model, o.get("id"))] = o
            return objects.get(key)
        mesh_cache: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
        comps: list[ImportedComponent] = []
        counts: dict[str, int] = {}

        def emit(model: str, obj: ElementTree.Element, T: np.ndarray, parent: str | None, depth: int) -> None:
            if depth > 32:
                raise ValueError("3MF component nesting is too deep (cyclic reference?)")
            name = obj.get("name") or f"object_{obj.get('id')}"
            mesh = obj.find("{%s}mesh" % _NS_3MF)
            if mesh is not None:
                key = (model, obj.get("id"))
                if key not in mesh_cache:
                    V = np.array([[float(v.get("x")), float(v.get("y")), float(v.get("z"))]
                                  for v in mesh.find("{%s}vertices" % _NS_3MF)], float).reshape(-1, 3)
                    F = np.array([[int(t.get("v1")), int(t.get("v2")), int(t.get("v3"))]
                                  for t in mesh.find("{%s}triangles" % _NS_3MF)], int).reshape(-1, 3)
                    mesh_cache[key] = (V, F)
                V, F = mesh_cache[key]
                Vw = (V @ T[:3, :3].T + T[:3, 3]) * scale
                counts[name] = counts.get(name, 0) + 1
                sid = f"{model}:{obj.get('id')}" + (f"@{counts[name]}" if counts[name] > 1 else "")
                comps.append(ImportedComponent(name, TriMesh(Vw, F, name), source_id=sid, parent=parent))
            cs = obj.find("{%s}components" % _NS_3MF)
            if cs is not None:
                for c in cs.findall("{%s}component" % _NS_3MF):
                    m2 = (c.get("{%s}path" % _NS_3MF_PROD) or model).lstrip("/")
                    child = find(m2, c.get("objectid"))
                    if child is not None:
                        emit(m2, child, T @ _3mf_matrix(c.get("transform")), (parent + "/" if parent else "") + name, depth + 1)

        build = root.find("{%s}build" % _NS_3MF)
        items = build.findall("{%s}item" % _NS_3MF) if build is not None else []
        if items:
            for it in items:
                m2 = (it.get("{%s}path" % _NS_3MF_PROD) or root_name).lstrip("/")
                obj = find(m2, it.get("objectid"))
                if obj is not None:
                    emit(m2, obj, _3mf_matrix(it.get("transform")), None, 0)
        else:  # no build section: every mesh object as stored
            for o in root.iter("{%s}object" % _NS_3MF):
                if o.find("{%s}mesh" % _NS_3MF) is not None:
                    emit(root_name, o, np.eye(4), None, 0)
    if not comps:
        raise ValueError("The 3MF file contains no meshes")
    return ImportResult(path, "3MF", comps, u, False)


# ----------------------------------------------------------------------- glTF
_GLTF_DTYPES = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_GLTF_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
# glTF is Y-up with the front facing +Z; Veltr is Z-up with the nose towards -X and y to the right
_GLTF_TO_VELTR = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def _read_gltf(path: str) -> ImportResult:
    import base64
    import json

    with open(path, "rb") as fh:
        data = fh.read()
    bin_chunk = None
    if data[:4] == b"glTF":
        version, length = struct.unpack("<II", data[4:12])
        if version != 2:
            raise ValueError(f"Only glTF 2.0 is supported (file is version {version})")
        pos, js = 12, None
        while pos + 8 <= min(length, len(data)):
            clen, ctype = struct.unpack("<II", data[pos:pos + 8])
            chunk = data[pos + 8:pos + 8 + clen]
            if ctype == 0x4E4F534A:
                js = json.loads(chunk.decode("utf-8"))
            elif ctype == 0x004E4942 and bin_chunk is None:
                bin_chunk = chunk
            pos += 8 + clen
        if js is None:
            raise ValueError("GLB file has no JSON chunk")
        doc = js
    else:
        doc = json.loads(data.decode("utf-8"))
    need = set(doc.get("extensionsRequired", []))
    unsupported = need & {"KHR_draco_mesh_compression", "EXT_meshopt_compression", "KHR_mesh_quantization"}
    if unsupported:
        raise ValueError(f"This glTF file uses {', '.join(sorted(unsupported))}, which Veltr cannot read. "
                         "Export it again without mesh compression.")
    folder = os.path.dirname(os.path.abspath(path))
    buffers = []
    for b in doc.get("buffers", []):
        uri = b.get("uri")
        if uri is None:
            if bin_chunk is None:
                raise ValueError("glTF buffer has no data")
            buffers.append(bin_chunk)
        elif uri.startswith("data:"):
            buffers.append(base64.b64decode(uri.split(",", 1)[1]))
        else:
            from urllib.parse import unquote
            fn = os.path.join(folder, os.path.basename(unquote(uri)))
            if not os.path.isfile(fn):
                raise ValueError(f"The glTF file needs '{os.path.basename(uri)}' next to it. Import a .glb (one file) instead, "
                                 "or keep the .bin file in the same folder.")
            with open(fn, "rb") as fh:
                buffers.append(fh.read())

    def accessor(i: int) -> np.ndarray:
        a = doc["accessors"][i]
        dt = np.dtype(_GLTF_DTYPES[a["componentType"]]).newbyteorder("<")
        nc = _GLTF_NCOMP[a["type"]]
        n = a["count"]
        if "bufferView" in a:
            bv = doc["bufferViews"][a["bufferView"]]
            buf = buffers[bv["buffer"]]
            off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
            stride = bv.get("byteStride") or dt.itemsize * nc
            if stride == dt.itemsize * nc:
                out = np.frombuffer(buf, dt, n * nc, off).reshape(n, nc)
            else:
                raw = np.frombuffer(buf, np.uint8, (n - 1) * stride + dt.itemsize * nc, off)
                out = np.lib.stride_tricks.as_strided(raw, (n, dt.itemsize * nc), (stride, 1)).copy().view(dt).reshape(n, nc)
            out = out.astype(np.float64 if dt.kind == "f" else np.int64)
        else:
            out = np.zeros((n, nc))
        sp = a.get("sparse")
        if sp:
            idx_a = sp["indices"]
            vals_a = sp["values"]
            ib = doc["bufferViews"][idx_a["bufferView"]]
            idx = np.frombuffer(buffers[ib["buffer"]], np.dtype(_GLTF_DTYPES[idx_a["componentType"]]).newbyteorder("<"),
                                sp["count"], ib.get("byteOffset", 0) + idx_a.get("byteOffset", 0)).astype(np.int64)
            vb = doc["bufferViews"][vals_a["bufferView"]]
            vals = np.frombuffer(buffers[vb["buffer"]], dt, sp["count"] * nc, vb.get("byteOffset", 0) + vals_a.get("byteOffset", 0))
            out = out.astype(np.float64)
            out[idx] = vals.reshape(-1, nc)
        if a.get("normalized") and dt.kind in "iu":
            out = out.astype(np.float64) / float(np.iinfo(dt).max)
        return out

    def node_matrix(nd: dict) -> np.ndarray:
        if "matrix" in nd:
            return np.array(nd["matrix"], float).reshape(4, 4).T  # column-major
        T = np.eye(4)
        x, y, z, w = nd.get("rotation", [0, 0, 0, 1])
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        T[:3, :3] = R * np.asarray(nd.get("scale", [1, 1, 1]), float)
        T[:3, 3] = nd.get("translation", [0, 0, 0])
        return T

    mats = doc.get("materials", [])
    meshes = doc.get("meshes", [])
    nodes = doc.get("nodes", [])
    comps: list[ImportedComponent] = []
    counts: dict[str, int] = {}
    warnings: list[str] = []
    skipped_modes = set()

    def visit(ni: int, T: np.ndarray, parent: str | None, depth: int) -> None:
        if depth > 64:
            raise ValueError("glTF node hierarchy is too deep (cyclic?)")
        nd = nodes[ni]
        Tn = T @ node_matrix(nd)
        name = nd.get("name") or f"node_{ni}"
        if "mesh" in nd:
            me = meshes[nd["mesh"]]
            prims = me.get("primitives", [])
            for k, pr in enumerate(prims):
                mode = pr.get("mode", 4)
                if mode not in (4, 5, 6) or "POSITION" not in pr.get("attributes", {}):
                    skipped_modes.add(mode)
                    continue
                V = accessor(pr["attributes"]["POSITION"])[:, :3]
                idx = accessor(pr["indices"]).ravel() if "indices" in pr else np.arange(len(V))
                if mode == 4:
                    F = idx[: len(idx) // 3 * 3].reshape(-1, 3)
                elif mode == 5:  # strip
                    F = np.array([[idx[i], idx[i + 1], idx[i + 2]] if i % 2 == 0 else [idx[i + 1], idx[i], idx[i + 2]]
                                  for i in range(len(idx) - 2)], np.int64).reshape(-1, 3)
                else:  # fan
                    F = np.array([[idx[0], idx[i], idx[i + 1]] for i in range(1, len(idx) - 1)], np.int64).reshape(-1, 3)
                if not len(F):
                    continue
                Vw = V @ Tn[:3, :3].T + Tn[:3, 3]
                Vw = Vw @ _GLTF_TO_VELTR.T
                if np.linalg.det(Tn[:3, :3]) < 0:  # mirrored instance: keep faces outward
                    F = F[:, ::-1]
                mat = mats[pr["material"]] if "material" in pr and pr["material"] < len(mats) else {}
                mname = mat.get("name")
                nm = name if len(prims) == 1 else f"{name} ({mname or k + 1})"
                counts[nm] = counts.get(nm, 0) + 1
                sid = f"n{ni}" + (f".p{k}" if len(prims) > 1 else "")
                col = mat.get("pbrMetallicRoughness", {}).get("baseColorFactor")
                if col:  # glTF colours are linear; Veltr stores sRGB like the other formats
                    col = [12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055 for c in col[:3]]
                used, inv = np.unique(F.ravel(), return_inverse=True)
                comps.append(ImportedComponent(nm if counts[nm] == 1 else f"{nm} {counts[nm]}", TriMesh(Vw[used], inv.reshape(-1, 3), nm),
                                               color=tuple(col[:3]) if col else None, material_hint=mname, source_id=sid, parent=parent))
        for ch in nd.get("children", []):
            visit(ch, Tn, (parent + "/" if parent else "") + name, depth + 1)

    scenes = doc.get("scenes", [])
    if scenes:
        roots = scenes[doc.get("scene", 0)].get("nodes", [])
    else:
        children = {c for nd in nodes for c in nd.get("children", [])}
        roots = [i for i in range(len(nodes)) if i not in children]
    for r in roots:
        visit(r, np.eye(4), None, 0)
    if skipped_modes:
        warnings.append("Points and lines in the file were skipped (only triangles are geometry).")
    if not comps:
        raise ValueError("The glTF file contains no triangle meshes")
    return ImportResult(path, "glTF", comps, "m", False, warnings,
                        notes=["glTF is Y-up: the model was turned to Veltr's Z-up frame (nose towards -x)."])


# --------------------------------------------------------------- STEP / IGES
# Gmsh's Python API is one global session per process: everything that calls gmsh.initialize() holds this lock.
GMSH_LOCK = threading.RLock()


def gmsh_available() -> bool:
    try:
        import gmsh  # noqa: F401
        return True
    except Exception:
        return False


def _read_cad(path: str, mesh_size: float | None = None, angular_deflection: float = 0.2) -> ImportResult:
    with GMSH_LOCK:
        return _read_cad_session(path, mesh_size, angular_deflection)


def _read_cad_session(path: str, mesh_size: float | None = None, angular_deflection: float = 0.2) -> ImportResult:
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
        gmsh.model.occ.importShapes(path, highestDimOnly=False)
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
            # orient outward from the material: a solid's inner shells are voids
            from .repair import orient_outward
            m = orient_outward(m, nested_are_cavities=True)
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
            # surfaces that are not part of a solid: one part per connected surface body (faces sharing edges)
            parent_of = {t: t for t in free}

            def root(t):
                while parent_of[t] != t:
                    parent_of[t] = parent_of[parent_of[t]]
                    t = parent_of[t]
                return t
            by_curve: dict[int, int] = {}
            for t in free:
                for d, c in gmsh.model.getBoundary([(2, t)], oriented=False, recursive=False):
                    if d != 1:
                        continue
                    c = abs(c)
                    if c in by_curve:
                        parent_of[root(t)] = root(by_curve[c])
                    else:
                        by_curve[c] = t
            shells: dict[int, list[int]] = {}
            for t in free:
                shells.setdefault(root(t), []).append(t)
            for n, (r, tags) in enumerate(sorted(shells.items(), key=lambda kv: -len(kv[1])), start=1):
                m = surf_mesh(tags)
                if m is None:
                    continue
                label = next((gmsh.model.getEntityName(2, t) for t in tags if gmsh.model.getEntityName(2, t)), "")
                leaf = label.split("/")[-1] if label else ""
                if not leaf.strip() or "STEP translator" in leaf or "IGES" in leaf:
                    leaf = f"Surface body {n}"
                m.name = leaf
                comps.append(ImportedComponent(leaf, m, source_id=f"surfaces:{label or min(tags)}",
                                               parent="/".join(label.split("/")[:-1]) or None if label else None))
            warnings.append(f"{len(free)} surface(s) are not part of a closed solid; they were imported as "
                            f"{len(shells)} open surface bod{'ies' if len(shells) != 1 else 'y'}.")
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
