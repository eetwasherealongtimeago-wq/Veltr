"""Direct reader for OpenFOAM polyMesh and volume-field files (ascii and binary).

Veltr post-processes OpenFOAM results itself instead of relying only on
function objects. That keeps results independent of fork-specific
function-object syntax, and it keeps working on builds where function objects
are broken: Ubuntu 24.04's ``openfoam`` 1912 package aborts any run that has a
``functions`` entry with ``error in IOstream "sha1"``.

Geometry follows OpenFOAM's own definitions (``primitiveMeshFaceCentresAndAreas``
and ``primitiveMeshCellCentresAndVols``), so face areas, face centres and cell
centres match what the solver used.
"""
from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass, field

import numpy as np

_HEADER = re.compile(rb"FoamFile\s*\{(.*?)\}", re.S)
_WORD = re.compile(rb'[^\s{}();"\[\]]+')
_NCOMP = {"scalar": 1, "vector": 3, "symmTensor": 6, "tensor": 9, "sphericalTensor": 1, "label": 1}
_CLASS_TYPE = {"vectorField": "vector", "scalarField": "scalar", "labelList": "label", "labelField": "label",
               "pointField": "vector"}


def _num(tok: str):
    try:
        return int(tok)
    except ValueError:
        try:
            return float(tok)
        except ValueError:
            return tok


def _match_paren(d: bytes, start: int) -> int:
    """Index of the ')' that closes a '(' located just before ``start``."""
    depth, i, n = 1, start, len(d)
    chunk = 1 << 20
    while i < n:
        seg = np.frombuffer(d, np.uint8, count=min(chunk, n - i), offset=i)
        cs = np.cumsum((seg == 40).astype(np.int64) - (seg == 41)) + depth
        hit = np.flatnonzero(cs == 0)
        if hit.size:
            return i + int(hit[0])
        depth = int(cs[-1])
        i += seg.size
    raise ValueError("unbalanced parentheses in OpenFOAM file")


class _Parser:
    def __init__(self, data: bytes, pos: int, binary: bool, label_size: int, scalar_size: int, endian: str):
        self.d = data
        self.i = pos
        self.binary = binary
        self.lab = np.dtype(f"{endian}i{label_size}")
        self.sca = np.dtype(f"{endian}f{scalar_size}")

    # -- lexical
    def ws(self):
        d, i, n = self.d, self.i, len(self.d)
        while i < n:
            c = d[i]
            if c in (32, 9, 10, 13):
                i += 1
            elif d.startswith(b"//", i):
                j = d.find(b"\n", i)
                i = n if j < 0 else j + 1
            elif d.startswith(b"/*", i):
                j = d.find(b"*/", i)
                i = n if j < 0 else j + 2
            else:
                break
        self.i = i

    def peek(self) -> bytes:
        self.ws()
        return self.d[self.i:self.i + 1]

    def token(self):
        self.ws()
        d, i = self.d, self.i
        if i >= len(d):
            return None
        c = d[i:i + 1]
        if c in b"{}();[]":
            self.i = i + 1
            return c.decode()
        if c == b'"':
            j = d.find(b'"', i + 1)
            self.i = j + 1
            return ("str", d[i + 1:j].decode())
        m = _WORD.match(d, i)
        self.i = m.end()
        return m.group().decode()

    # -- lists
    def read_binary(self, n: int, typ: str):
        k = _NCOMP[typ]
        dt = self.lab if typ == "label" else self.sca
        arr = np.frombuffer(self.d, dtype=dt, count=n * k, offset=self.i).astype(np.int64 if typ == "label" else np.float64)
        self.i += n * k * dt.itemsize
        if self.token() != ")":
            raise ValueError("binary list not terminated by ')'")
        return arr.reshape(n, k) if k > 1 else arr

    def read_ascii(self, typ: str | None = None):
        """Parse the list body after '(' (ascii)."""
        start = self.i
        end = _match_paren(self.d, start)
        body = self.d[start:end]
        self.i = end + 1
        if b"{" in body:  # list of named dictionaries (polyMesh/boundary)
            sub = _Parser(body, 0, False, self.lab.itemsize, self.sca.itemsize, self.lab.str[0])
            out = {}
            while True:
                t = sub.token()
                if t is None:
                    break
                key = t[1] if isinstance(t, tuple) else t
                if sub.token() != "{":
                    raise ValueError("malformed dictionary list")
                out[key] = sub.parse_dict()
            return out
        if b"(" not in body:
            toks = body.split()
            if not toks:
                return np.zeros(0)
            try:
                arr = np.array(toks, dtype=np.float64)
                return arr.astype(np.int64) if typ == "label" else arr
            except ValueError:
                return [_num(t.decode()) for t in toks]
        groups = re.findall(rb"(\d*)\s*\(([^()]*)\)", body)
        if all(not g[0] for g in groups):
            rows = [g[1].split() for g in groups]
            if rows and all(len(r) == len(rows[0]) for r in rows):
                return np.array(rows, dtype=np.float64)
        return [np.array(g[1].split(), dtype=np.int64) for g in groups]

    # -- dictionaries
    def parse_value(self):
        items = []
        ptype = None
        while True:
            c = self.peek()
            if c in (b";",):
                self.i += 1
                break
            if c in (b"}", b""):
                break
            if c == b"(":
                self.i += 1
                items.append(self.read_ascii(ptype))
                ptype = None
                continue
            if c == b"[":
                j = self.d.find(b"]", self.i)
                items.append(("dims", self.d[self.i + 1:j].decode()))
                self.i = j + 1
                continue
            if c == b"{":
                self.i += 1
                items.append(self.parse_dict())
                continue
            t = self.token()
            if isinstance(t, tuple):
                items.append(t[1])
                continue
            if t.startswith("List<"):
                ptype = t[5:-1]
                continue
            if t.isdigit():
                nxt = self.peek()
                if nxt == b"(":
                    n = int(t)
                    self.i += 1
                    if self.binary and ptype in _NCOMP:
                        items.append(self.read_binary(n, ptype))
                    else:
                        items.append(self.read_ascii(ptype))
                    ptype = None
                    continue
                if nxt == b"{":  # uniform list  N{value}
                    self.i += 1
                    v = self.parse_value()
                    self.token()  # '}'
                    items.append(("uniform_list", int(t), v))
                    continue
            items.append(_num(t))
        return items

    def parse_dict(self) -> dict:
        out = {}
        while True:
            t = self.token()
            if t is None or t == "}":
                return out
            if t == ";":
                continue
            key = t[1] if isinstance(t, tuple) else t
            if self.peek() == b"{":
                self.i += 1
                out[key] = self.parse_dict()
            else:
                out[key] = self.parse_value()


def read_header(path: str) -> dict:
    with open(path, "rb") as f:
        data = f.read(4096)
    m = _HEADER.search(data)
    if not m:
        return {}
    return {k.decode(): v.decode().strip().strip('"') for k, v in re.findall(rb"(\w+)\s+([^;]+);", m.group(1))}


def _open(path: str) -> tuple[dict, _Parser]:
    if not os.path.exists(path) and os.path.exists(path + ".gz"):
        import gzip
        with gzip.open(path + ".gz", "rb") as f:
            data = f.read()
    else:
        with open(path, "rb") as f:
            data = f.read()
    m = _HEADER.search(data)
    hdr = {}
    pos = 0
    if m:
        hdr = {k.decode(): v.decode().strip().strip('"') for k, v in re.findall(rb"(\w+)\s+([^;]+);", m.group(1))}
        pos = m.end()
    arch = hdr.get("arch", "LSB;label=32;scalar=64")
    lab = 8 if "label=64" in arch else 4
    sca = 4 if "scalar=32" in arch else 8
    endian = ">" if "MSB" in arch else "<"
    return hdr, _Parser(data, pos, hdr.get("format", "ascii") == "binary", lab, sca, endian)


def read_list_file(path: str):
    """points / owner / neighbour / faces files."""
    hdr, p = _open(path)
    cls = hdr.get("class", "")
    if cls == "faceCompactList":
        offs = _read_top_list(p, "label")
        flat = _read_top_list(p, "label")
        return np.asarray(offs, np.int64), np.asarray(flat, np.int64)
    if cls == "faceList":
        faces = _read_top_list(p, None)
        sizes = np.array([len(f) for f in faces], np.int64)
        offs = np.concatenate([[0], np.cumsum(sizes)])
        flat = np.concatenate(faces) if faces else np.zeros(0, np.int64)
        return offs, flat
    typ = _CLASS_TYPE.get(cls, "scalar")
    return _read_top_list(p, typ)


def _read_top_list(p: _Parser, typ: str | None):
    t = p.token()
    while t is not None and not (isinstance(t, str) and t.isdigit()):
        t = p.token()
    n = int(t)
    if p.token() != "(":
        raise ValueError("expected '(' after list size")
    if p.binary and typ in _NCOMP:
        return p.read_binary(n, typ)
    arr = p.read_ascii(typ)
    if typ == "vector":
        return np.asarray(arr, np.float64).reshape(-1, 3)
    return arr


def read_dict_file(path: str) -> tuple[dict, dict]:
    hdr, p = _open(path)
    return hdr, p.parse_dict()


def read_boundary(path: str) -> dict:
    _, p = _open(path)
    t = p.token()
    while t is not None and t != "(":
        t = p.token()
    patches = p.read_ascii(None)
    out = {}
    for name, d in patches.items():
        out[name] = {
            "type": d.get("type", ["patch"])[0],
            "nFaces": int(d["nFaces"][0]),
            "startFace": int(d["startFace"][0]),
        }
    return out


def _value_array(items, n: int, ncomp: int):
    """Turn a parsed field value ('uniform X' or 'nonuniform List<T> ...') into an (n[,k]) array."""
    if not items:
        return None
    kind = items[0]
    if kind == "uniform":
        v = items[1]
        v = np.asarray(v, np.float64).reshape(-1)
        return np.repeat(v[None, :], n, 0) if ncomp > 1 else np.full(n, float(v[0]))
    if kind == "nonuniform":
        arr = [x for x in items[1:] if isinstance(x, np.ndarray) or isinstance(x, list)]
        if not arr:
            return np.zeros((0, ncomp)) if ncomp > 1 else np.zeros(0)
        a = np.asarray(arr[-1], np.float64)
        return a.reshape(-1, ncomp) if ncomp > 1 else a.reshape(-1)
    return None


@dataclass
class FoamField:
    name: str
    internal: np.ndarray
    boundary: dict  # patch -> {"type": str, "value": array | None}


def read_field(path: str, n_cells: int, patches: dict) -> FoamField:
    hdr, d = read_dict_file(path)
    cls = hdr.get("class", "volScalarField")
    ncomp = 3 if "Vector" in cls else (6 if "SymmTensor" in cls else (9 if "Tensor" in cls else 1))
    internal = _value_array(d.get("internalField", []), n_cells, ncomp)
    bnd = {}
    bf = d.get("boundaryField", {})
    for name, info in patches.items():
        entry = bf.get(name)
        if entry is None:
            for k, v in bf.items():  # regex keys such as "procBoundary.*"
                try:
                    if re.fullmatch(k, name):
                        entry = v
                        break
                except re.error:
                    continue
        entry = entry or {}
        typ = entry.get("type", ["unknown"])[0] if entry else "unknown"
        val = _value_array(entry.get("value", []), info["nFaces"], ncomp) if "value" in entry else None
        bnd[name] = {"type": typ, "value": val}
    return FoamField(os.path.basename(path), internal, bnd)


# ---------------------------------------------------------------- geometry
def face_geometry(points: np.ndarray, offs: np.ndarray, flat: np.ndarray, chunk: int = 2_000_000):
    """Face centres and area vectors, OpenFOAM's triangle-fan decomposition."""
    nf = len(offs) - 1
    sizes = np.diff(offs)
    Cf = np.zeros((nf, 3))
    Sf = np.zeros((nf, 3))
    for s in np.unique(sizes):
        all_idx = np.flatnonzero(sizes == s)
        for c0 in range(0, len(all_idx), chunk):
            idx = all_idx[c0:c0 + chunk]
            P = points[flat[offs[idx][:, None] + np.arange(s)]]
            if s == 3:
                Cf[idx] = P.mean(1)
                Sf[idx] = 0.5 * np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
                continue
            est = P.mean(1)
            P2 = np.roll(P, -1, axis=1)
            c = P + P2 + est[:, None]
            nv = np.cross(P2 - P, est[:, None] - P)
            a = np.linalg.norm(nv, axis=2)
            sumA = a.sum(1)
            ok = sumA > 1e-300
            Cf[idx] = np.where(ok[:, None], (a[..., None] * c).sum(1) / (3.0 * np.where(ok, sumA, 1.0))[:, None], est)
            Sf[idx] = 0.5 * nv.sum(1)
    return Cf, Sf


def cell_geometry(Cf, Sf, owner, neighbour, n_cells):
    """Cell centres and volumes by pyramid decomposition (OpenFOAM algorithm)."""
    ni = len(neighbour)
    cnt = np.bincount(owner, minlength=n_cells) + np.bincount(neighbour, minlength=n_cells)
    cEst = np.zeros((n_cells, 3))
    for k in range(3):
        cEst[:, k] = (np.bincount(owner, Cf[:, k], n_cells) + np.bincount(neighbour, Cf[:ni, k], n_cells))
    cEst /= np.maximum(cnt, 1)[:, None]
    VS = 1e-300
    pv_o = np.maximum(np.einsum("ij,ij->i", Sf, Cf - cEst[owner]), VS)
    pv_n = np.maximum(np.einsum("ij,ij->i", Sf[:ni], cEst[neighbour] - Cf[:ni]), VS)
    pc_o = 0.75 * Cf + 0.25 * cEst[owner]
    pc_n = 0.75 * Cf[:ni] + 0.25 * cEst[neighbour]
    V = np.bincount(owner, pv_o, n_cells) + np.bincount(neighbour, pv_n, n_cells)
    C = np.zeros((n_cells, 3))
    for k in range(3):
        C[:, k] = np.bincount(owner, pv_o * pc_o[:, k], n_cells) + np.bincount(neighbour, pv_n * pc_n[:, k], n_cells)
    good = V > 1e-280
    C[good] /= V[good][:, None]
    C[~good] = cEst[~good]
    return C, V / 3.0


@dataclass
class PolyMesh:
    points: np.ndarray
    face_offsets: np.ndarray
    face_points: np.ndarray
    owner: np.ndarray
    neighbour: np.ndarray
    patches: dict
    n_cells: int
    _geom: dict = field(default_factory=dict, repr=False)

    @property
    def n_faces(self) -> int:
        return len(self.owner)

    def faces_geometry(self):
        if "Cf" not in self._geom:
            self._geom["Cf"], self._geom["Sf"] = face_geometry(self.points, self.face_offsets, self.face_points)
        return self._geom["Cf"], self._geom["Sf"]

    def cells_geometry(self):
        if "C" not in self._geom:
            Cf, Sf = self.faces_geometry()
            self._geom["C"], self._geom["V"] = cell_geometry(Cf, Sf, self.owner, self.neighbour, self.n_cells)
        return self._geom["C"], self._geom["V"]

    def patch_slice(self, name: str) -> slice:
        p = self.patches[name]
        return slice(p["startFace"], p["startFace"] + p["nFaces"])

    def patch_triangles(self, name: str):
        """Fan-triangulate a patch; returns (vertices, triangles, tri->patch-face index)."""
        sl = self.patch_slice(name)
        offs = self.face_offsets[sl.start:sl.stop + 1]
        sizes = np.diff(offs)
        if len(sizes) == 0:
            return np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros(0, np.int64)
        used = np.unique(self.face_points[offs[0]:offs[-1]])
        remap = np.full(len(self.points), -1, np.int64)
        remap[used] = np.arange(len(used))
        tris, owner = [], []
        for s in np.unique(sizes):
            idx = np.flatnonzero(sizes == s)
            F = remap[self.face_points[offs[idx][:, None] + np.arange(s)]]
            for k in range(1, s - 1):
                tris.append(np.stack([F[:, 0], F[:, k], F[:, k + 1]], 1))
                owner.append(idx)
        return self.points[used], np.concatenate(tris), np.concatenate(owner)


def read_mesh(mesh_dir: str) -> PolyMesh:
    points = read_list_file(os.path.join(mesh_dir, "points"))
    offs, flat = read_list_file(os.path.join(mesh_dir, "faces"))
    owner = np.asarray(read_list_file(os.path.join(mesh_dir, "owner")), np.int64)
    neighbour = np.asarray(read_list_file(os.path.join(mesh_dir, "neighbour")), np.int64)
    patches = read_boundary(os.path.join(mesh_dir, "boundary"))
    hdr = read_header(os.path.join(mesh_dir, "owner"))
    m = re.search(r"nCells:\s*(\d+)", hdr.get("note", ""))
    n_cells = int(m.group(1)) if m else int(max(owner.max(initial=-1), neighbour.max(initial=-1)) + 1)
    return PolyMesh(np.asarray(points, np.float64).reshape(-1, 3), offs, flat, owner, neighbour, patches, n_cells)


def _is_time(name: str) -> bool:
    try:
        float(name)
        return True
    except ValueError:
        return False


class FoamCase:
    """A (possibly decomposed) OpenFOAM case on disk.

    Decomposed cases are read processor by processor; no reconstruction is
    needed because forces are additive and field sampling only needs cell
    centres and values.
    """

    def __init__(self, case_dir: str):
        self.dir = case_dir
        procs = sorted(glob.glob(os.path.join(case_dir, "processor[0-9]*")), key=lambda p: int(re.sub(r"\D", "", os.path.basename(p))))
        procs = [p for p in procs if os.path.isdir(os.path.join(p, "constant", "polyMesh"))]
        self.parts = procs if procs else [case_dir]
        self.decomposed = bool(procs)
        self._mesh: dict[int, PolyMesh] = {}

    def times(self, field_name: str = "U") -> list[str]:
        d = self.parts[0]
        ts = [t for t in os.listdir(d) if _is_time(t) and os.path.exists(os.path.join(d, t, field_name))]
        return sorted(ts, key=float)

    def latest_time(self) -> str | None:
        ts = [t for t in self.times() if float(t) > 0]
        return ts[-1] if ts else None

    def mesh(self, part: int) -> PolyMesh:
        if part not in self._mesh:
            self._mesh[part] = read_mesh(os.path.join(self.parts[part], "constant", "polyMesh"))
        return self._mesh[part]

    def field(self, part: int, time: str, name: str) -> FoamField | None:
        path = os.path.join(self.parts[part], time, name)
        if not (os.path.exists(path) or os.path.exists(path + ".gz")):
            return None
        m = self.mesh(part)
        return read_field(path, m.n_cells, m.patches)

    def patch_names(self) -> list[str]:
        names = []
        for i in range(len(self.parts)):
            for n, p in self.mesh(i).patches.items():
                if p["type"] != "processor" and n not in names:
                    names.append(n)
        return names
