"""Project store.

A project is a folder (``Name.veltr/``) so that large results never pass
through a single file and a crash cannot corrupt everything:

    project.json            entities: models, environments, setups, vehicles, studies, run index
    models/<mid>/r<k>/      immutable per-revision copy of each imported CAD file + tessellation
    runs/<rid>/             one folder per simulation run (run.json, fields, logs, checkpoints)
    reports/                exported reports
    history/rev-NNNN.json   named revisions (snapshots of project.json)
    backups/                rotating autosave backups of project.json
    .lock                   single-writer lock (pid@host)

Model sources are never overwritten: re-importing a changed CAD file creates
a new revision of the same model id, matches components by their stable key
(CAD id or name) and keeps materials/roles, so simulation setups that refer to
the model keep working. Runs whose inputs changed are marked stale, not deleted.
"""
from __future__ import annotations

import copy
import datetime as _dt
import hashlib
import json
import os
import re
import shutil
import socket
import threading
import time
import uuid
import zipfile

import numpy as np

from ..geometry.mesh import TriMesh
from .paths import jsonable, write_json_atomic

FORMAT = "veltr-project"
VERSION = 1
KINDS = ("models", "environments", "setups", "vehicles", "tracks", "studies", "materials", "notes")
PROJECT_EXT = ".veltr"


def now_iso() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_name(name: str) -> str:
    s = re.sub(r"[^\w\- .]+", "_", name).strip(" .")
    return s or "project"


class ProjectLocked(RuntimeError):
    pass


_OPEN_IN_PROCESS: set[str] = set()  # real paths of projects open in this process


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        h = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(h)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


class Project:
    def __init__(self, path: str, data: dict):
        self.path = os.path.abspath(path)
        self.data = data
        self.lock = threading.RLock()
        self.dirty = False
        self.last_save = time.time()
        self._locked = False
        self.read_only = False
        self.listeners: list = []  # callables(event: dict)

    # ------------------------------------------------------------------ lifecycle
    @classmethod
    def create(cls, folder: str, name: str, description: str = "") -> "Project":
        path = folder if folder.endswith(PROJECT_EXT) else os.path.join(folder, safe_name(name) + PROJECT_EXT)
        if os.path.exists(os.path.join(path, "project.json")):
            raise FileExistsError(f"a project already exists at {path}")
        for sub in ("models", "runs", "reports", "history", "backups"):
            os.makedirs(os.path.join(path, sub), exist_ok=True)
        data = {"format": FORMAT, "version": VERSION, "id": new_id("p"), "name": name, "description": description,
                "created": now_iso(), "modified": now_iso(), "revision": 0, "history": [],
                "settings": {"units": {"length": "mm", "speed": "km/h", "temperature": "C"}},
                **{k: {} for k in KINDS}, "runs": {}}
        p = cls(path, data)
        p.acquire_lock()
        p.save()
        return p

    @classmethod
    def open(cls, path: str, force: bool = False, read_only: bool = False) -> "Project":
        """Open a project folder. read_only: no lock and no writes (reports, inspection while it is open elsewhere)."""
        if os.path.isfile(path) and os.path.basename(path) == "project.json":
            path = os.path.dirname(path)
        fn = os.path.join(path, "project.json")
        with open(fn, encoding="utf-8") as f:
            data = json.load(f)
        if data.get("format") != FORMAT:
            raise ValueError(f"{path} is not a Veltr project")
        if data.get("version", 1) > VERSION:
            raise ValueError(f"project format v{data['version']} is newer than this Veltr (v{VERSION}); update Veltr")
        for k in KINDS + ("runs",):
            data.setdefault(k, {})
        p = cls(path, data)
        if read_only:
            p.read_only = True
            return p
        p.acquire_lock(force=force)
        p._recover_interrupted_runs()
        return p

    def acquire_lock(self, force: bool = False) -> None:
        """Lock the folder: one writer at a time (a stale lock from a dead process is taken over).

        A lock held by another live process on this machine, by another machine (shared
        drive) or by another open Project in this process raises ProjectLocked; force=True
        opens anyway (the user confirms that the other copy is closed).
        """
        fn = os.path.join(self.path, ".lock")
        me = f"{os.getpid()}@{socket.gethostname()}"
        key = os.path.realpath(self.path)
        if not force:
            if key in _OPEN_IN_PROCESS:
                raise ProjectLocked("this project is already open in this Veltr window")
            owner = ""
            if os.path.exists(fn):
                try:
                    with open(fn) as f:
                        owner = f.read().strip()
                except OSError:
                    owner = ""
            if owner and owner != me and "@" in owner:
                pid, host = owner.split("@", 1)
                if host != socket.gethostname():
                    raise ProjectLocked(f"project is open on another computer ({host}); open it anyway only if it is closed there")
                if pid.isdigit() and _pid_alive(int(pid)):
                    raise ProjectLocked(f"project is open in another Veltr window (process {pid})")
        with open(fn, "w") as f:
            f.write(me)
        _OPEN_IN_PROCESS.add(key)
        self._locked = True

    def close(self) -> None:
        with self.lock:
            if self.dirty:
                self.save()
            if self._locked:
                try:
                    os.remove(os.path.join(self.path, ".lock"))
                except OSError:
                    pass
                _OPEN_IN_PROCESS.discard(os.path.realpath(self.path))
                self._locked = False

    # ------------------------------------------------------------------ persistence
    @property
    def name(self) -> str:
        return self.data["name"]

    def touch(self, event: dict | None = None) -> None:
        self.dirty = True
        self.data["modified"] = now_iso()
        if event:
            for cb in list(self.listeners):
                try:
                    cb(event)
                except Exception:
                    pass

    def save(self) -> None:
        if self.read_only:
            return
        with self.lock:
            write_json_atomic(os.path.join(self.path, "project.json"), self.data)
            self.dirty = False
            self.last_save = time.time()

    def autosave(self, interval_s: float, backups_kept: int = 10) -> bool:
        """Called periodically by the app: save + rotate a backup if dirty and the interval elapsed."""
        if not self.dirty or time.time() - self.last_save < interval_s:
            return False
        with self.lock:
            self.save()
            self.backup(backups_kept)
        return True

    def backup(self, keep: int = 10) -> str:
        d = os.path.join(self.path, "backups")
        os.makedirs(d, exist_ok=True)
        fn = os.path.join(d, f"project-{_dt.datetime.now().strftime('%Y%m%d-%H%M%S')}.json")
        with self.lock:
            write_json_atomic(fn, self.data, indent=None)
        files = sorted(f for f in os.listdir(d) if f.startswith("project-") and f.endswith(".json"))
        for old in files[:-keep] if keep > 0 else []:
            try:
                os.remove(os.path.join(d, old))
            except OSError:
                pass
        return fn

    def list_backups(self) -> list[dict]:
        d = os.path.join(self.path, "backups")
        out = []
        for f in sorted(os.listdir(d), reverse=True) if os.path.isdir(d) else []:
            if f.endswith(".json"):
                st = os.stat(os.path.join(d, f))
                out.append({"file": f, "bytes": st.st_size, "time": _dt.datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds")})
        return out

    # ------------------------------------------------------------------ revisions
    def commit(self, message: str) -> dict:
        """Named revision: snapshot of every entity (runs are referenced, not copied)."""
        with self.lock:
            self.data["revision"] = rev = int(self.data.get("revision", 0)) + 1
            entry = {"revision": rev, "time": now_iso(), "message": message,
                     "counts": {k: len(self.data.get(k, {})) for k in KINDS + ("runs",)}}
            self.data["history"].append(entry)
            snap = copy.deepcopy(self.data)
            snap.pop("history", None)
            write_json_atomic(os.path.join(self.path, "history", f"rev-{rev:04d}.json"), snap, indent=None)
            self.touch({"type": "project.revision", "revision": rev})
            self.save()
            return entry

    def revision_snapshot(self, rev: int) -> dict:
        with open(os.path.join(self.path, "history", f"rev-{int(rev):04d}.json"), encoding="utf-8") as f:
            return json.load(f)

    def restore(self, rev: int | None = None, backup_file: str | None = None) -> dict:
        """Restore entities from a revision or backup. Runs are kept (they are immutable history)."""
        if backup_file:
            with open(os.path.join(self.path, "backups", os.path.basename(backup_file)), encoding="utf-8") as f:
                snap = json.load(f)
            label = f"backup {backup_file}"
        else:
            snap = self.revision_snapshot(rev)
            label = f"revision {rev}"
        with self.lock:
            self.backup()
            runs = self.data["runs"]
            history = self.data["history"]
            for k in KINDS:
                self.data[k] = snap.get(k, {})
            self.data["runs"] = {**snap.get("runs", {}), **runs}
            self.data["history"] = history
            self.refresh_staleness()
            self.touch({"type": "project.restored", "from": label})
        return self.commit(f"Restored {label}")

    def diff_revisions(self, a: int, b: int | None = None) -> dict:
        """Entity-level differences between two revisions (b=None: current state)."""
        A = self.revision_snapshot(a)
        B = self.data if b is None else self.revision_snapshot(b)
        out = {}
        for k in KINDS:
            ea, eb = A.get(k, {}), B.get(k, {})
            changed = [i for i in set(ea) & set(eb) if json.dumps(ea[i], sort_keys=True) != json.dumps(eb[i], sort_keys=True)]
            fields = {}
            for i in changed:
                rows: list = []
                _field_diff(ea[i], eb[i], "", rows)
                fields[i] = [r for r in rows if r["path"] not in ("modified",)]
            out[k] = {"added": sorted(set(eb) - set(ea)), "removed": sorted(set(ea) - set(eb)), "changed": sorted(changed),
                      "fields": fields}
        return out

    # ------------------------------------------------------------------ generic entities
    def get(self, kind: str, eid: str) -> dict:
        try:
            return self.data[kind][eid]
        except KeyError:
            raise KeyError(f"{kind[:-1]} '{eid}' not found") from None

    def add(self, kind: str, obj: dict, prefix: str | None = None) -> dict:
        if kind not in KINDS:
            raise ValueError(f"unknown entity kind {kind}")
        with self.lock:
            obj = jsonable(obj)
            obj.setdefault("id", new_id(prefix or kind[0]))
            obj.setdefault("name", f"{kind[:-1].title()} {len(self.data[kind]) + 1}")
            obj["created"] = obj.get("created") or now_iso()
            obj["modified"] = now_iso()
            self.data[kind][obj["id"]] = obj
            self.refresh_staleness()
            self.touch({"type": "entity.added", "kind": kind, "id": obj["id"]})
            return obj

    def update(self, kind: str, eid: str, patch: dict, replace: bool = False) -> dict:
        with self.lock:
            cur = self.get(kind, eid)
            patch = jsonable(patch)
            new = dict(patch) if replace else _deep_merge(cur, patch)
            new["id"] = eid
            new["created"] = cur.get("created")
            new["modified"] = now_iso()
            self.data[kind][eid] = new
            self.refresh_staleness()
            self.touch({"type": "entity.updated", "kind": kind, "id": eid})
            return new

    def remove(self, kind: str, eid: str) -> None:
        with self.lock:
            self.get(kind, eid)
            del self.data[kind][eid]
            if kind == "models":
                for env in self.data["environments"].values():
                    env["instances"] = [i for i in env.get("instances", []) if i.get("model") != eid]
            self.refresh_staleness()
            self.touch({"type": "entity.removed", "kind": kind, "id": eid})

    def duplicate(self, kind: str, eid: str, name: str | None = None) -> dict:
        src = copy.deepcopy(self.get(kind, eid))
        src.pop("id")
        src["name"] = name or f"{src.get('name', eid)} (copy)"
        if kind == "models":
            raise ValueError("models are duplicated by adding another instance to an environment")
        return self.add(kind, src)

    # ------------------------------------------------------------------ models
    def model_dir(self, mid: str, rev: int | None = None) -> str:
        m = self.get("models", mid)
        return os.path.join(self.path, "models", mid, f"r{rev or m['revision']}")

    def import_model(self, src_path: str, name: str | None = None, unit: str | None = None, model_id: str | None = None,
                     repair: bool = True, note: str = "") -> dict:
        """Import a CAD/mesh file as a new model, or as a new revision of ``model_id``."""
        from ..geometry import io as gio
        from ..geometry import repair as grepair

        res = gio.load(src_path, unit=unit)
        if not res.components:
            raise ValueError("the file contains no geometry")
        sha = file_sha256(src_path)
        with self.lock:
            if model_id:
                model = self.get("models", model_id)
                rev = model["revision"] + 1
            else:
                model_id = new_id("m")
                model = None
                rev = 1
        d = os.path.join(self.path, "models", model_id, f"r{rev}")
        os.makedirs(d, exist_ok=True)
        ext = os.path.splitext(src_path)[1].lower()
        shutil.copy2(src_path, os.path.join(d, "source" + ext))

        comps, arrays, reports = [], {}, []
        used = set()
        for i, c in enumerate(res.components):
            mesh = c.mesh
            rep = []
            if repair and mesh.n_faces:
                mesh, rep = grepair.repair(mesh)
            key = c.source_id or c.name or f"component{i}"
            base, k = key, 2
            while key in used:
                key, k = f"{base}#{k}", k + 1
            used.add(key)
            arrays[f"v{i}"] = mesh.vertices.astype(np.float64)
            arrays[f"f{i}"] = mesh.faces.astype(np.int32)
            insp = grepair.inspect(mesh) if mesh.n_faces else {}
            comps.append({"key": key, "name": c.name or key, "index": i, "faces": int(mesh.n_faces), "vertices": int(mesh.n_vertices),
                          "parent": c.parent, "color": list(c.color) if c.color else None, "material_hint": c.material_hint,
                          "material": None, "role": _guess_role(c.name or ""), "visible": True,
                          "closed": bool(insp.get("watertight", False)), "repair": rep, "hash": mesh.content_hash()})
            reports.append({"component": key, "repair": rep, "inspection": insp})
        np.savez_compressed(os.path.join(d, "mesh.npz"), **arrays)
        write_json_atomic(os.path.join(d, "import.json"), {"summary": res.summary(), "components": reports})

        with self.lock:
            changes = None
            if model is None:
                model = {"id": model_id, "name": name or os.path.splitext(os.path.basename(src_path))[0],
                         "transform": {"translate": [0, 0, 0], "rotate_deg": [0, 0, 0], "scale": 1.0},
                         "history": [], "created": now_iso()}
                self.data["models"][model_id] = model
            else:
                comps, changes = _carry_over(model["components"], comps)
            model.update({
                "revision": rev, "components": comps, "modified": now_iso(),
                "source": {"file": os.path.relpath(os.path.join(d, "source" + ext), self.path).replace(os.sep, "/"),
                           "original_name": os.path.basename(src_path), "original_path": os.path.abspath(src_path),
                           "format": res.format, "sha256": sha, "unit": res.source_unit, "unit_guessed": res.unit_guessed,
                           "has_brep": res.has_brep, "warnings": res.warnings},
            })
            model["history"].append({"revision": rev, "time": now_iso(), "sha256": sha, "file": os.path.basename(src_path),
                                     "note": note, "changes": changes})
            self._mesh_cache.pop(model_id, None)
            self.refresh_staleness()
            self.touch({"type": "model.imported", "id": model_id, "revision": rev, "changes": changes})
            return model

    def add_model_meshes(self, name: str, components: list[tuple[str, TriMesh]], role_hints: dict | None = None,
                         materials: dict | None = None) -> dict:
        """Add a model from in-memory meshes (built-in examples, parametric generators)."""
        import tempfile

        from ..geometry.io import write_obj
        with tempfile.TemporaryDirectory() as td:
            meshes = []
            for cname, m in components:
                mm = TriMesh(m.vertices, m.faces, name=cname)
                meshes.append(mm)
            fn = os.path.join(td, safe_name(name) + ".obj")
            write_obj(fn, meshes)
            model = self.import_model(fn, name=name, unit="m", repair=False)
        with self.lock:
            for c in model["components"]:
                if role_hints and c["name"] in role_hints:
                    c["role"] = role_hints[c["name"]]
                if materials and c["name"] in materials:
                    c["material"] = materials[c["name"]]
            self.touch()
        return model

    _mesh_cache: dict = {}

    def model_meshes(self, mid: str, transformed: bool = True, rev: int | None = None, visible_only: bool = False) -> list[tuple[dict, TriMesh]]:
        """(component record, TriMesh in metres) for every component of a model revision."""
        m = self.get("models", mid)
        rev = rev or m["revision"]
        ck = (self.path, mid, rev)
        cache = Project._mesh_cache
        if ck not in cache:
            d = np.load(os.path.join(self.model_dir(mid, rev), "mesh.npz"))
            cache[ck] = {int(k[1:]): (d[f"v{k[1:]}"], d[f"f{k[1:]}"]) for k in d.files if k.startswith("v")}
            if len(cache) > 32:
                cache.pop(next(iter(cache)))
        arrs = cache[ck]
        comps = m["components"] if rev == m["revision"] else self._components_of_revision(mid, rev)
        T = transform_matrix(m.get("transform", {})) if transformed else np.eye(4)
        out = []
        for c in comps:
            if visible_only and not c.get("visible", True):
                continue
            V, F = arrs[c["index"]]
            V = V @ T[:3, :3].T + T[:3, 3]
            out.append((c, TriMesh(V, F.astype(np.int64), name=c["name"])))
        return out

    def _components_of_revision(self, mid: str, rev: int) -> list[dict]:
        with open(os.path.join(self.model_dir(mid, rev), "import.json"), encoding="utf-8") as f:
            info = json.load(f)
        return [{"key": c["component"], "name": c["component"], "index": i} for i, c in enumerate(info["components"])]

    def model_hash(self, mid: str) -> str:
        """Everything about a model that affects simulation inputs."""
        m = self.get("models", mid)
        h = hashlib.sha256()
        h.update(m["source"]["sha256"].encode())
        h.update(json.dumps(m.get("transform", {}), sort_keys=True).encode())
        h.update(json.dumps([(c["key"], c.get("material"), c.get("role"), c.get("visible", True), c.get("hash"))
                             for c in m["components"]], sort_keys=True).encode())
        return h.hexdigest()[:20]

    def instance_meshes(self, env: dict, instance_ids: list[str] | None = None, visible_only: bool = True):
        """Meshes of environment instances posed in the environment frame: [(instance, component, TriMesh)]."""
        out = []
        for inst in env.get("instances", []):
            if instance_ids and inst["id"] not in instance_ids:
                continue
            P = pose_matrix(inst.get("pose", {}))
            for c, mesh in self.model_meshes(inst["model"], visible_only=visible_only):
                V = mesh.vertices @ P[:3, :3].T + P[:3, 3]
                out.append((inst, c, TriMesh(V, mesh.faces, name=f"{inst.get('name', inst['id'])}/{c['name']}")))
        return out

    # ------------------------------------------------------------------ runs
    def run_dir(self, rid: str) -> str:
        return os.path.join(self.path, "runs", rid)

    def new_run(self, setup: dict, inputs_hash: str, estimate: dict | None = None, label: str = "") -> dict:
        with self.lock:
            rid = new_id("r")
            os.makedirs(self.run_dir(rid), exist_ok=True)
            run = {"id": rid, "setup": setup["id"], "setup_name": setup.get("name"), "type": setup["type"],
                   "status": "queued", "created": now_iso(), "inputs_hash": inputs_hash, "label": label,
                   "setup_snapshot": copy.deepcopy(setup), "estimate": estimate or {},
                   "model_revisions": {mid: self.data["models"][mid]["revision"] for mid in self.setup_models(setup)
                                       if mid in self.data["models"]},
                   "stale": False, "metrics": {}, "summary": {}}
            self.data["runs"][rid] = run
            self.touch({"type": "run.created", "id": rid})
            return run

    def update_run(self, rid: str, **fields) -> dict:
        with self.lock:
            run = self.data["runs"][rid]
            run.update(jsonable(fields))
            self.touch({"type": "run.updated", "id": rid, "status": run.get("status")})
            return run

    def finish_run(self, rid: str, status: str, result: dict | None = None, error: str | None = None) -> dict:
        """Write runs/<rid>/run.json (full) and keep a light index entry in project.json."""
        with self.lock:
            run = self.data["runs"][rid]
            full = dict(run)
            full.update(jsonable(result or {}))
            full["status"] = status
            full["finished"] = now_iso()
            if error:
                full["error"] = error
            write_json_atomic(os.path.join(self.run_dir(rid), "run.json"), full)
            light = {k: full.get(k) for k in ("id", "setup", "setup_name", "type", "status", "created", "started", "finished",
                                               "duration_s", "inputs_hash", "label", "model_revisions", "stale", "error",
                                               "estimate", "cached_from", "notes", "setup_snapshot", "study", "job", "resumable")}
            light["metrics"] = full.get("metrics", {})
            light["headline"] = full.get("headline")
            self.data["runs"][rid] = light
            self.touch({"type": "run.finished", "id": rid, "status": status})
            self.save()
            return full

    def run_record(self, rid: str) -> dict:
        fn = os.path.join(self.run_dir(rid), "run.json")
        if os.path.exists(fn):
            with open(fn, encoding="utf-8") as f:
                full = json.load(f)
            idx = self.data["runs"].get(rid, {})
            full.update({k: idx[k] for k in ("stale", "label", "notes") if k in idx})
            return full
        return self.data["runs"][rid]

    def delete_run(self, rid: str) -> None:
        with self.lock:
            self.data["runs"].pop(rid)
            shutil.rmtree(self.run_dir(rid), ignore_errors=True)
            self.touch({"type": "run.deleted", "id": rid})

    def setup_models(self, setup: dict) -> list[str]:
        mids = set()
        env = self.data["environments"].get(setup.get("environment") or "")
        if env:
            for inst in env.get("instances", []):
                if not setup.get("instances") or inst["id"] in setup["instances"]:
                    mids.add(inst["model"])
        if setup.get("model"):
            mids.add(setup["model"])
        return sorted(mids)

    def refresh_staleness(self) -> None:
        """A run is stale when the current inputs of its setup hash differently (model revision, params, ...)."""
        from .sims import inputs_hash  # local import: sims depends on project
        hashes = {}
        for rid, run in self.data["runs"].items():
            if run.get("study"):  # study variants differ from the base setup by design
                run["stale"] = False
                continue
            sid = run.get("setup")
            if sid not in self.data["setups"]:
                run["stale"] = True
                continue
            if sid not in hashes:
                try:
                    hashes[sid] = inputs_hash(self, self.data["setups"][sid])
                except Exception:
                    hashes[sid] = None
            run["stale"] = hashes[sid] is not None and hashes[sid] != run.get("inputs_hash")

    def _recover_interrupted_runs(self) -> None:
        for rid, run in self.data["runs"].items():
            if run.get("status") in ("queued", "running"):
                ck = os.path.exists(os.path.join(self.run_dir(rid), "checkpoint.npz"))
                run["status"] = "interrupted"
                run["resumable"] = ck
        self.refresh_staleness()

    # ------------------------------------------------------------------ export
    def export_archive(self, dest: str, include_results: bool = True) -> str:
        """Single-file .veltrz archive for sharing/backups (fields optional to keep it small)."""
        with self.lock:
            self.save()
        with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
            for root, _dirs, files in os.walk(self.path):
                rel = os.path.relpath(root, self.path)
                top = rel.split(os.sep)[0]
                if top in ("backups",) or (top == "runs" and not include_results):
                    continue
                for fn in files:
                    if fn == ".lock" or fn.endswith((".tmp",)) or (fn.startswith("checkpoint") and top == "runs"):
                        continue
                    full = os.path.join(root, fn)
                    z.write(full, os.path.join(os.path.basename(self.path), os.path.relpath(full, self.path)))
        return dest

    @staticmethod
    def import_archive(archive: str, dest_folder: str) -> str:
        with zipfile.ZipFile(archive) as z:
            names = z.namelist()
            top = names[0].split("/")[0]
            for n in names:  # refuse path traversal
                if n.startswith("/") or ".." in n.split("/"):
                    raise ValueError("archive contains unsafe paths")
            target = os.path.join(dest_folder, top)
            if os.path.exists(target):
                raise FileExistsError(target)
            z.extractall(dest_folder)
        return target

    # ------------------------------------------------------------------ views
    def overview(self) -> dict:
        d = self.data
        return {"id": d["id"], "name": d["name"], "path": self.path, "description": d.get("description", ""),
                "created": d["created"], "modified": d["modified"], "revision": d.get("revision", 0),
                "dirty": self.dirty, "counts": {k: len(d.get(k, {})) for k in KINDS + ("runs",)},
                "settings": d.get("settings", {})}


# ---------------------------------------------------------------------- helpers
def _field_diff(a, b, prefix: str, out: list, limit: int = 60) -> None:
    """Leaf-level differences [{path, before, after}] between two JSON values (large arrays summarised)."""
    if len(out) >= limit:
        return
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            p = f"{prefix}.{k}" if prefix else str(k)
            if k not in a:
                out.append({"path": p, "before": None, "after": _short(b[k])})
            elif k not in b:
                out.append({"path": p, "before": _short(a[k]), "after": None})
            elif a[k] != b[k]:
                _field_diff(a[k], b[k], p, out, limit)
        return
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b) and len(a) <= 50:
        for i, (x, y) in enumerate(zip(a, b)):
            if x != y:
                _field_diff(x, y, f"{prefix}.{i}", out, limit)
        return
    out.append({"path": prefix, "before": _short(a), "after": _short(b)})


def _short(v):
    if isinstance(v, list) and len(v) > 12:
        return f"[{len(v)} items]"
    if isinstance(v, dict) and len(json.dumps(v, default=str)) > 400:
        return f"{{{len(v)} fields}}"
    return v


def _deep_merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict) and not v.get("__replace__"):
            out[k] = _deep_merge(a[k], v)
        else:
            if isinstance(v, dict):
                v = {kk: vv for kk, vv in v.items() if kk != "__replace__"}
            out[k] = v
    return out


ROLE_WORDS = [("wheel", "wheel"), ("tyre", "wheel"), ("tire", "wheel"), ("rim", "wheel"), ("wing", "wing"),
              ("spoiler", "wing"), ("diffuser", "diffuser"), ("splitter", "splitter"), ("radiator", "radiator"),
              ("brake", "brake"), ("disc", "brake"), ("rotor", "brake"), ("battery", "battery"), ("mirror", "body"),
              ("floor", "underbody"), ("underbody", "underbody")]


def _guess_role(name: str) -> str:
    n = name.lower()
    for w, r in ROLE_WORDS:
        if w in n:
            return r
    return "body"


def _carry_over(old: list[dict], new: list[dict]) -> tuple[list[dict], dict]:
    """Match new components to old by key, then by name; keep user assignments."""
    by_key = {c["key"]: c for c in old}
    by_name = {}
    for c in old:
        by_name.setdefault(c["name"], c)
    matched, added = [], []
    used = set()
    for c in new:
        o = by_key.get(c["key"])
        if o is None or o["key"] in used:
            o = by_name.get(c["name"]) if by_name.get(c["name"], {}).get("key") not in used else None
        if o is not None:
            used.add(o["key"])
            for k in ("material", "role", "visible", "color_override", "mesh_size", "refinement", "notes"):
                if k in o:
                    c[k] = o[k]
            if c["key"] != o["key"]:
                c["previous_key"] = o["key"]
            matched.append({"key": c["key"], "geometry_changed": o.get("hash") != c.get("hash")})
        else:
            added.append(c["key"])
    removed = [c["key"] for c in old if c["key"] not in used]
    return new, {"matched": matched, "added": added, "removed": removed,
                 "geometry_changed": [m["key"] for m in matched if m["geometry_changed"]]}


def rotation_matrix(rx: float, ry: float, rz: float) -> np.ndarray:
    """Intrinsic Z-Y-X (yaw, pitch, roll) rotation in degrees."""
    a, b, c = np.radians([rz, ry, rx])
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    Ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(c), -np.sin(c)], [0, np.sin(c), np.cos(c)]])
    return Rz @ Ry @ Rx


def transform_matrix(t: dict) -> np.ndarray:
    """Model transform (applied to imported geometry): scale, then rotate, then translate."""
    T = np.eye(4)
    s = float(t.get("scale", 1.0))
    T[:3, :3] = rotation_matrix(*t.get("rotate_deg", [0, 0, 0])) * s
    T[:3, 3] = t.get("translate", [0, 0, 0])
    return T


def pose_matrix(p: dict) -> np.ndarray:
    """Instance pose in an environment: yaw/pitch/roll about the model origin, then position."""
    T = np.eye(4)
    T[:3, :3] = rotation_matrix(p.get("roll_deg", 0.0), p.get("pitch_deg", 0.0), p.get("yaw_deg", 0.0))
    T[:3, 3] = p.get("position", [0, 0, 0])
    return T
