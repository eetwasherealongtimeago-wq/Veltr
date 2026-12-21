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
            gone = self.get(kind, eid)
            del self.data[kind][eid]
            if kind == "vehicles":
                self._drop_unused_sounds([x.get("file", "") for x in (gone.get("sound") or {}).get("loops", [])])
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
                     repair: bool = True, note: str = "", split: str | None = None) -> dict:
        """Import a CAD/mesh file as a new model, or as a new revision of ``model_id``.

        ``split`` ("auto", "all", "none") controls how meshes are separated into bodies; a re-import
        reuses the model's previous choice. Part edits made in Veltr (split, merge, delete) are
        replayed on the new geometry, then roles, materials and names carry over by part.
        """
        from ..geometry import io as gio
        from ..geometry import repair as grepair

        prev = self.get("models", model_id) if model_id else None
        split = split or (prev or {}).get("import_options", {}).get("split") or "auto"
        res = gio.load(src_path, unit=unit, split=split)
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

        items, reports = [], {}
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
            insp = grepair.inspect(mesh) if mesh.n_faces else {}
            rec = {"key": key, "name": c.name or key, "parent": c.parent, "color": list(c.color) if c.color else None,
                   "material_hint": c.material_hint, "material": None, "role": _guess_role(c.name or ""), "visible": True,
                   "closed": bool(insp.get("watertight", False)), "repair": rep}
            if c.auto_name or AUTO_NAME.match(c.name or ""):
                rec["auto_name"] = True
            items.append((rec, mesh))
            reports[key] = {"component": key, "repair": rep, "inspection": insp}
        replay = []
        if model is not None and model.get("part_ops"):
            for op in model["part_ops"]:
                items, info = apply_part_op(items, op)
                replay.append(info)
        new_comps, comps, changes = None, None, None
        summary = res.summary()
        source = {"file": os.path.relpath(os.path.join(d, "source" + ext), self.path).replace(os.sep, "/"),
                  "original_name": os.path.basename(src_path), "original_path": os.path.abspath(src_path),
                  "format": res.format, "sha256": sha, "unit": res.source_unit, "unit_guessed": res.unit_guessed,
                  "has_brep": res.has_brep, "warnings": res.warnings, "notes": res.notes}
        with self.lock:
            new_comps = [rec for rec, _ in items]
            if model is not None:
                new_comps, changes = _carry_over(model["components"], new_comps, {r["key"]: m for r, m in items})
                if replay:
                    changes["replayed_edits"] = [x["summary"] for x in replay]
            comps = self._write_revision(d, items, new_comps, summary, reports,
                                         part_ops=(model or {}).get("part_ops", []), source=source)
            if model is None:
                model = {"id": model_id, "name": name or os.path.splitext(os.path.basename(src_path))[0],
                         "transform": {"translate": [0, 0, 0], "rotate_deg": [0, 0, 0], "scale": 1.0},
                         "history": [], "created": now_iso()}
                self.data["models"][model_id] = model
            model.update({"revision": rev, "components": comps, "modified": now_iso(), "source": source,
                          "import_options": {"split": split}})
            model["history"].append({"revision": rev, "time": now_iso(), "sha256": sha, "file": os.path.basename(src_path),
                                     "note": note, "changes": changes, "kind": "import"})
            self._mesh_cache.pop(model_id, None)
            self.refresh_staleness()
            self.touch({"type": "model.imported", "id": model_id, "revision": rev, "changes": changes})
            return model

    def _write_revision(self, d: str, items: list, comps: list[dict], summary: dict, reports: dict,
                        part_ops: list, source: dict) -> list[dict]:
        """Write mesh.npz, import.json and components.json for a revision; returns the component records."""
        from ..geometry import repair as grepair
        os.makedirs(d, exist_ok=True)
        arrays, out, rep_list = {}, [], []
        meshes = {rec["key"]: m for rec, m in items}
        for i, c in enumerate(comps):
            mesh = meshes[c["key"]]
            arrays[f"v{i}"] = mesh.vertices.astype(np.float64)
            arrays[f"f{i}"] = mesh.faces.astype(np.int32)
            c = dict(c)
            changed = c.pop("_changed", False)
            c.update({"index": i, "faces": int(mesh.n_faces), "vertices": int(mesh.n_vertices), "hash": mesh.content_hash()})
            if mesh.n_faces:
                lo, hi = mesh.bounds
                c["bbox"] = [[round(float(x), 6) for x in lo], [round(float(x), 6) for x in hi]]
            r = None if changed else reports.get(c["key"])
            if r is None:
                insp = grepair.inspect(mesh) if mesh.n_faces else {}
                c["closed"] = bool(insp.get("watertight", False))
                r = {"component": c["key"], "repair": c.get("repair", []), "inspection": insp}
            rep_list.append(r)
            out.append(c)
        np.savez_compressed(os.path.join(d, "mesh.npz"), **arrays)
        write_json_atomic(os.path.join(d, "import.json"), {"summary": summary, "components": rep_list})
        write_json_atomic(os.path.join(d, "components.json"), {"components": out, "part_ops": part_ops, "source": source})
        return out

    def _revision_items(self, mid: str) -> list:
        """(component record, untransformed mesh) of the current revision."""
        return [(dict(c), m) for c, m in self.model_meshes(mid, transformed=False)]

    def edit_parts(self, mid: str, ops: list[dict], note: str = "") -> dict:
        """Split, merge or delete parts. The result is a new revision; earlier ones stay available to revert to."""
        with self.lock:
            model = self.get("models", mid)
            items = self._revision_items(mid)
            infos = []
            for op in ops:
                items, info = apply_part_op(items, op)
                if info["missing"]:
                    raise KeyError(f"part(s) not found: {', '.join(info['missing'])}")
                infos.append(info)
            if not items:
                raise ValueError("a model needs at least one part: delete the model instead")
            rev = model["revision"] + 1
            d = os.path.join(self.path, "models", mid, f"r{rev}")
            with open(os.path.join(self.model_dir(mid), "import.json"), encoding="utf-8") as f:
                old_imp = json.load(f)
            old_reports = {r["component"]: r for r in old_imp.get("components", [])}
            keep = {rec["key"] for rec, _ in items if not rec.get("_changed")}
            reports = {k: v for k, v in old_reports.items() if k in keep}
            part_ops = model.get("part_ops", []) + ops
            comps = self._write_revision(d, items, [rec for rec, _ in items], old_imp.get("summary", {}), reports,
                                         part_ops=part_ops, source=model.get("source", {}))
            model.update({"revision": rev, "components": comps, "modified": now_iso(), "part_ops": part_ops})
            model["history"].append({"revision": rev, "time": now_iso(), "sha256": model.get("source", {}).get("sha256"),
                                     "file": model["history"][-1].get("file") if model.get("history") else None, "kind": "edit",
                                     "note": note or "; ".join(i["summary"] for i in infos), "changes": None})
            self._mesh_cache.pop(mid, None)
            self.refresh_staleness()
            self.touch({"type": "model.edited", "id": mid, "revision": rev})
            return model

    def revert_model(self, mid: str, rev: int) -> dict:
        """Make a copy of an earlier revision the current one (as a new revision)."""
        with self.lock:
            model = self.get("models", mid)
            src = os.path.join(self.path, "models", mid, f"r{int(rev)}")
            if not os.path.isfile(os.path.join(src, "mesh.npz")):
                raise KeyError(f"revision {rev} not found")
            new = model["revision"] + 1
            d = os.path.join(self.path, "models", mid, f"r{new}")
            os.makedirs(d, exist_ok=True)
            shutil.copy2(os.path.join(src, "mesh.npz"), os.path.join(d, "mesh.npz"))
            shutil.copy2(os.path.join(src, "import.json"), os.path.join(d, "import.json"))
            cj = os.path.join(src, "components.json")
            if os.path.isfile(cj):
                with open(cj, encoding="utf-8") as f:
                    snap = json.load(f)
                comps, part_ops, source = snap["components"], snap.get("part_ops", []), snap.get("source") or model.get("source")
            else:  # revisions written before components.json existed: names and keys only
                comps = self._components_of_revision(mid, int(rev))
                for c in comps:
                    c.update({"role": _guess_role(c["name"]), "visible": True, "material": None})
                part_ops, source = [], model.get("source")
            # keep the user's assignments for parts that still exist
            cur = {c["key"]: c for c in model["components"]}
            for c in comps:
                o = cur.get(c["key"])
                if o:
                    for k in CARRY_FIELDS:
                        if k in o:
                            c[k] = o[k]
            write_json_atomic(os.path.join(d, "components.json"), {"components": comps, "part_ops": part_ops, "source": source})
            model.update({"revision": new, "components": comps, "part_ops": part_ops, "source": source, "modified": now_iso()})
            model["history"].append({"revision": new, "time": now_iso(), "sha256": (source or {}).get("sha256"), "kind": "revert",
                                     "file": next((h.get("file") for h in model["history"] if h.get("revision") == int(rev)), None),
                                     "note": f"Reverted to revision {rev}", "changes": None})
            self._mesh_cache.pop(mid, None)
            self.refresh_staleness()
            self.touch({"type": "model.reverted", "id": mid, "revision": new})
            return model

    def patch_components(self, mid: str, keys: list[str], patch: dict) -> dict:
        """Set role, material, visibility, group or name on several parts at once."""
        allowed = {"role", "material", "visible", "group", "name", "wheel", "notes", "color_override"}
        bad = set(patch) - allowed
        if bad:
            raise ValueError(f"cannot change {', '.join(sorted(bad))} here")
        with self.lock:
            model = self.get("models", mid)
            known = {c["key"] for c in model["components"]}
            missing = [k for k in keys if k not in known]
            if missing:
                raise KeyError(f"part(s) not found: {', '.join(missing)}")
            if "name" in patch and len(keys) != 1:
                raise ValueError("rename one part at a time")
            ks = set(keys)
            for c in model["components"]:
                if c["key"] in ks:
                    for k, v in patch.items():
                        if v is None and k in ("group", "wheel", "notes", "color_override"):
                            c.pop(k, None)
                        else:
                            c[k] = v
                    if "name" in patch:
                        c["renamed"] = True
                        c.pop("auto_name", None)
            model["modified"] = now_iso()
            self.refresh_staleness()
            self.touch({"type": "entity.updated", "kind": "models", "id": mid})
            return model

    def find_wheels(self, mid: str, flip: bool = False) -> dict:
        """Look for road wheels among the model's bodies (parts that hold several bodies are looked into)."""
        from ..geometry.mesh import submesh
        from ..geometry.parts import body_face_groups, body_key, find_wheels
        model = self.get("models", mid)
        T = transform_matrix(model.get("transform", {}))
        units = []
        for c, m in self.model_meshes(mid, transformed=False, visible_only=True):
            if c.get("role") in ("ground",):
                continue
            groups = body_face_groups(m) if m.n_faces else []
            if len(groups) <= 1:
                units.append({"ref": [c["key"], None], "mesh": m.transformed(T), "name": c["name"]})
            else:
                for g in groups:
                    sm = submesh(m, g)
                    units.append({"ref": [c["key"], body_key(sm)], "mesh": sm.transformed(T), "name": c["name"]})
        out = find_wheels(units, flip=flip)
        out["needs_split"] = sorted({mm["ref"][0] for w in out.get("wheels", []) for mm in w["members"] if mm["ref"][1]})
        names = {c["key"]: c["name"] for c in model["components"]}
        out["needs_split_names"] = [names.get(k, k) for k in out["needs_split"]]
        return out

    def assign_wheels(self, mid: str, wheels: list[dict], orient: bool = False, rotation: list | None = None) -> dict:
        """Apply a find_wheels result: split parts where needed, then set role, wheel position and group."""
        to_split = sorted({m["ref"][0] for w in wheels for m in w["members"] if m["ref"][1]})
        if to_split:
            self.edit_parts(mid, [{"op": "split", "keys": to_split}], note="Separated bodies to assign wheels")
        with self.lock:
            model = self.get("models", mid)
            by_key = {c["key"]: c for c in model["components"]}
            assigned = 0
            per_wheel: dict[str, dict[str, list[str]]] = {}
            for w in wheels:
                pos = str(w["pos"])
                for m in w["members"]:
                    key = m["ref"][0] if not m["ref"][1] else f"{m['ref'][0]}#{m['ref'][1]}"
                    c = by_key.get(key)
                    if c is None:
                        continue  # a tiny body merged into a neighbour when the part was split
                    c["role"] = m.get("role", "wheel")
                    c["wheel"] = pos
                    c["group"] = f"Wheel {pos}"
                    if m.get("main") and not c.get("renamed") and (c.get("auto_name") or AUTO_NAME.match(c["name"] or "")):
                        c["name"] = f"Wheel {pos}"
                        c["renamed"] = True
                        c.pop("auto_name", None)
                    per_wheel.setdefault(pos, {}).setdefault("brake_caliper" if c["role"] == "brake" else "wheel", []).append(key)
                    assigned += 1
            # each wheel (and what was found inside it off-axis, usually the caliper) becomes a vehicle component
            asm = model.setdefault("assemblies", {})
            for pos, kinds in per_wheel.items():
                if pos not in ("FL", "FR", "RL", "RR"):
                    continue  # extra axles keep their group only
                for kind, keys in kinds.items():
                    aid = next((a["id"] for a in asm.values() if a["kind"] == kind and a.get("position") == pos), None)
                    if aid is None:
                        aid = self.add_assembly(mid, kind, pos)["id"]
                    self.assign_parts(mid, keys, aid)
            model["modified"] = now_iso()
            self.refresh_staleness()
            self.touch({"type": "model.wheels", "id": mid})
        if orient and rotation is not None:
            self.place_model(mid, rotation=rotation, ground=True)
        return {"model": self.get("models", mid), "assigned": assigned, "split": to_split}

    def place_model(self, mid: str, rotation: list | None = None, ground: bool = True) -> dict:
        """Turn the model by ``rotation`` (3x3, applied after the current placement) and, with ``ground``,
        move it so the lowest point is at z = 0, the nose at x = 0 and the wheels (or the body) centred on y = 0."""
        with self.lock:
            model = self.get("models", mid)
            t = dict(model.get("transform") or {})
            Rf = np.asarray(rotation if rotation is not None else np.eye(3), float)
            if not np.allclose(Rf @ Rf.T, np.eye(3), atol=1e-6) or np.linalg.det(Rf) < 0:
                raise ValueError("rotation must be a proper rotation matrix")
            R0 = rotation_matrix(*t.get("rotate_deg", [0, 0, 0]))
            t0 = np.asarray(t.get("translate", [0, 0, 0]), float)
            from ..geometry.parts import euler_zyx
            t_new = {"scale": float(t.get("scale", 1.0)), "rotate_deg": euler_zyx(Rf @ R0), "translate": (Rf @ t0).tolist()}
            if ground:
                T = transform_matrix(t_new)
                pts, wheel_pts = [], []
                for c, m in self.model_meshes(mid, transformed=False, visible_only=True):
                    V = m.vertices @ T[:3, :3].T + T[:3, 3]
                    pts.append(np.array([V.min(0), V.max(0)]))
                    if c.get("role") == "wheel":
                        wheel_pts.append(np.array([V.min(0), V.max(0)]))
                if pts:
                    b = np.concatenate(pts)
                    yb = np.concatenate(wheel_pts) if wheel_pts else b
                    shift = np.array([-b[:, 0].min(), -0.5 * (yb[:, 1].min() + yb[:, 1].max()), -b[:, 2].min()])
                    t_new["translate"] = (np.asarray(t_new["translate"]) + shift).tolist()
            t_new["translate"] = [0.0 if abs(x) < 1e-12 else round(float(x), 9) for x in t_new["translate"]]
            model["transform"] = t_new
            model["modified"] = now_iso()
            self.refresh_staleness()
            self.touch({"type": "entity.updated", "kind": "models", "id": mid})
            return model

    # ------------------------------------------------------------------ vehicle components
    def _asm_record(self, model: dict, aid: str) -> dict:
        try:
            return model.setdefault("assemblies", {})[aid]
        except KeyError:
            raise KeyError(f"component '{aid}' not found") from None

    def add_assembly(self, mid: str, kind: str, position: str | None = None, name: str | None = None,
                     settings: dict | None = None, keys: list[str] | None = None) -> dict:
        """A new vehicle component on a model, optionally with parts. Returns the component."""
        from ..vehicle.components import KIND, clean_settings, default_name, default_settings
        if kind not in KIND:
            raise ValueError(f"unknown component kind {kind!r}")
        k = KIND[kind]
        if k.positions and position not in k.positions:
            raise ValueError(f"{k.label} needs a position: one of {', '.join(k.positions)}")
        if not k.positions:
            position = None
        with self.lock:
            model = self.get("models", mid)
            asm = model.setdefault("assemblies", {})
            st = default_settings(kind, position)
            st.update(clean_settings(kind, settings or {}))
            rec = {"id": new_id("a"), "kind": kind, "position": position, "name": (name or "").strip() or default_name(kind, position),
                   "settings": st, "mass_source": "auto", "mass_kg": None, "shell_thickness_mm": 1.0, "cg_mm": None,
                   "created": now_iso()}
            asm[rec["id"]] = rec
            model["modified"] = now_iso()
            self.touch({"type": "entity.updated", "kind": "models", "id": mid})
        if keys:
            self.assign_parts(mid, keys, rec["id"])
        return self._asm_record(self.get("models", mid), rec["id"])

    def assign_parts(self, mid: str, keys: list[str], assembly: str | None) -> dict:
        """Put parts into a component (``None`` takes them out). Sets the part role the component kind implies."""
        from ..vehicle.components import CORNERS, KIND, KINDS
        kind_roles = {k.role for k in KINDS if k.role and k.role != "body"}
        with self.lock:
            model = self.get("models", mid)
            rec = self._asm_record(model, assembly) if assembly else None
            known = {c["key"]: c for c in model["components"]}
            missing = [k for k in keys if k not in known]
            if missing:
                raise KeyError(f"part(s) not found: {', '.join(missing)}")
            for key in keys:
                c = known[key]
                if rec is None:
                    c.pop("assembly", None)
                    if c.get("role") in kind_roles:
                        c["role"] = "body"
                    c.pop("wheel", None)
                    continue
                k = KIND[rec["kind"]]
                c["assembly"] = rec["id"]
                if k.role:
                    c["role"] = k.role
                elif c.get("role") in kind_roles:
                    c["role"] = "body"
                if k.category == "Wheels and brakes" and rec.get("position") in CORNERS:
                    c["wheel"] = rec["position"]  # the corner it belongs to (wheel, disc, caliper, upright)
                else:
                    c.pop("wheel", None)
            model["modified"] = now_iso()
            self.refresh_staleness()
            self.touch({"type": "entity.updated", "kind": "models", "id": mid})
            return model

    def update_assembly(self, mid: str, aid: str, patch: dict) -> dict:
        from ..vehicle.components import KIND, MASS_SOURCES, clean_settings
        allowed = {"name", "position", "settings", "mass_source", "mass_kg", "shell_thickness_mm", "cg_mm", "notes"}
        bad = set(patch) - allowed
        if bad:
            raise ValueError(f"cannot change {', '.join(sorted(bad))} on a component")
        with self.lock:
            model = self.get("models", mid)
            rec = self._asm_record(model, aid)
            k = KIND[rec["kind"]]
            if "position" in patch:
                if not k.positions or patch["position"] not in k.positions:
                    raise ValueError(f"{k.label} position must be one of {', '.join(k.positions) or 'none'}")
                rec["position"] = patch["position"]
                if rec["kind"] == "wheel":
                    for c in model["components"]:
                        if c.get("assembly") == aid:
                            c["wheel"] = rec["position"]
            if "settings" in patch:
                rec["settings"] = {**rec.get("settings", {}), **clean_settings(rec["kind"], patch["settings"] or {})}
            if "name" in patch:
                if not str(patch["name"]).strip():
                    raise ValueError("a component needs a name")
                rec["name"] = str(patch["name"]).strip()
            if "mass_source" in patch:
                if patch["mass_source"] not in MASS_SOURCES:
                    raise ValueError(f"mass source must be one of {', '.join(MASS_SOURCES)}")
                rec["mass_source"] = patch["mass_source"]
            if "mass_kg" in patch:
                v = patch["mass_kg"]
                if v is not None and (not isinstance(v, (int, float)) or not np.isfinite(v) or v < 0):
                    raise ValueError("mass must be zero or more")
                rec["mass_kg"] = None if v is None else float(v)
            if "shell_thickness_mm" in patch:
                v = float(patch["shell_thickness_mm"])
                if not 0.01 <= v <= 100:
                    raise ValueError("shell thickness must be between 0.01 and 100 mm")
                rec["shell_thickness_mm"] = v
            if "cg_mm" in patch:
                v = patch["cg_mm"]
                if v is not None and (len(v) != 3 or not all(isinstance(x, (int, float)) and np.isfinite(x) for x in v)):
                    raise ValueError("centre of mass needs x, y and z in mm")
                rec["cg_mm"] = None if v is None else [float(x) for x in v]
            if "notes" in patch:
                rec["notes"] = str(patch["notes"] or "")
            model["modified"] = now_iso()
            self.touch({"type": "entity.updated", "kind": "models", "id": mid})
            return rec

    def delete_assembly(self, mid: str, aid: str, delete_parts: bool = False) -> dict:
        """Remove a component. Its parts stay in the model (or are deleted too, in a new revision)."""
        with self.lock:
            model = self.get("models", mid)
            self._asm_record(model, aid)
            keys = [c["key"] for c in model["components"] if c.get("assembly") == aid]
        if keys:
            if delete_parts:
                self.edit_parts(mid, [{"op": "delete", "keys": keys}], note="Deleted a component's parts")
            else:
                self.assign_parts(mid, keys, None)
        with self.lock:
            model = self.get("models", mid)
            model["assemblies"].pop(aid, None)
            model["modified"] = now_iso()
            self.touch({"type": "entity.updated", "kind": "models", "id": mid})
            return model

    def _material_density(self, mat_id: str | None) -> float | None:
        if not mat_id:
            return None
        from ..materials import get as get_mat
        try:
            mat = self.data["materials"].get(mat_id) or get_mat(mat_id)
        except KeyError:
            return None
        return float(mat["density"]) if mat and mat.get("density") else None

    def assembly_state(self, mid: str, points: bool = False) -> dict:
        """Every component of a model with its parts, measured size, mass and centre of mass (model coordinates)."""
        from ..vehicle.components import KIND
        model = self.get("models", mid)
        asm = model.get("assemblies") or {}
        per: dict[str, dict] = {aid: {"parts": [], "area": 0.0, "ac": np.zeros(3), "vol": 0.0, "vc": np.zeros(3), "open": 0,
                                      "solid_m": 0.0, "solid_c": np.zeros(3), "solid_missing": 0, "shell_ma": 0.0, "shell_c": np.zeros(3),
                                      "shell_missing": 0, "pts": []} for aid in [*asm, ""]}
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for c, m in self.model_meshes(mid, visible_only=True):
            if not m.n_faces or c.get("role") == "ground":
                continue
            g = per[c.get("assembly") if c.get("assembly") in asm else ""]
            g["parts"].append(c["key"])
            fa = m.face_areas()
            A = float(fa.sum())
            ac = (fa[:, None] * m.face_centers()).sum(0) / max(A, 1e-30)
            g["area"] += A
            g["ac"] += A * ac
            rho = self._material_density(c.get("material"))
            mp = None
            if c.get("closed"):
                try:
                    mp = m.mass_properties(1.0)
                except ValueError:
                    mp = None
            if mp is not None:
                g["vol"] += mp.volume
                g["vc"] += mp.volume * np.asarray(mp.center_of_mass)
                if rho:
                    g["solid_m"] += rho * mp.volume
                    g["solid_c"] += rho * mp.volume * np.asarray(mp.center_of_mass)
                else:
                    g["solid_missing"] += 1
            else:
                g["open"] += 1
                g["solid_missing"] += 1
            if rho:
                g["shell_ma"] += rho * A
                g["shell_c"] += rho * A * ac
            else:
                g["shell_missing"] += 1
            V = m.vertices
            lo, hi = np.minimum(lo, V.min(0)), np.maximum(hi, V.max(0))
            if len(V) > 3000:
                V = V[np.linspace(0, len(V) - 1, 3000).astype(int)]
            g["pts"].append(V)
        out = []
        for aid, rec in asm.items():
            g = per[aid]
            pts = np.concatenate(g["pts"]) if g["pts"] else None
            src = rec.get("mass_source", "auto")
            n = len(g["parts"])
            mass, note, cg = None, "", None
            geo_cg = (g["vc"] / g["vol"]) if g["vol"] > 0 and not g["open"] else (g["ac"] / g["area"] if g["area"] > 0 else None)
            if src == "auto":
                src_eff = "solid" if n and g["solid_missing"] == 0 and g["solid_m"] > 0 else "entered"
            else:
                src_eff = src
            if src_eff == "solid":
                if g["solid_m"] > 0:
                    mass, cg = g["solid_m"], g["solid_c"] / g["solid_m"]
                    note = "Solid volume x material density"
                    if g["solid_missing"]:
                        note += f" ({g['solid_missing']} open part{'s' if g['solid_missing'] > 1 else ''} or without a material left out)"
                else:
                    note = "Needs closed parts with a material"
            elif src_eff == "shell":
                t = float(rec.get("shell_thickness_mm") or 1.0) / 1000
                if g["shell_ma"] > 0:
                    mass, cg = g["shell_ma"] * t, g["shell_c"] / g["shell_ma"]
                    note = f"Surface area x {t * 1000:g} mm x material density"
                    if g["shell_missing"]:
                        note += f" ({g['shell_missing']} part{'s' if g['shell_missing'] > 1 else ''} without a material left out)"
                else:
                    note = "Needs parts with a material"
            else:
                if rec.get("mass_kg") is not None:
                    mass, note = float(rec["mass_kg"]), "Entered"
                else:
                    note = "Enter a mass" if src == "entered" or not n else "Enter a mass, or assign materials to closed parts"
                cg = geo_cg
            if cg is None and geo_cg is not None:
                cg = geo_cg
            item = {"id": aid, "kind": rec["kind"], "position": rec.get("position"), "name": rec["name"],
                    "settings": rec.get("settings", {}), "mass_source": src, "mass_source_used": src_eff, "mass_kg": rec.get("mass_kg"),
                    "shell_thickness_mm": rec.get("shell_thickness_mm", 1.0), "cg_mm": rec.get("cg_mm"), "notes": rec.get("notes", ""),
                    "parts": g["parts"], "mass": mass, "mass_note": note, "cg": None if cg is None else cg.tolist(),
                    "area": g["area"], "open_parts": g["open"],
                    "size": None if pts is None else np.ptp(pts, axis=0).tolist(),
                    "category": KIND[rec["kind"]].category}
            if points:
                item["points"] = pts
            out.append(item)
        r = per[""]
        rest = {"parts": len(r["parts"]), "area": r["area"], "weight": r["area"],
                "cg": (r["ac"] / r["area"]).tolist() if r["area"] > 0 else None,
                "solid_mass": r["solid_m"] or None}
        if points:
            rest["points"] = np.concatenate(r["pts"]) if r["pts"] else None
        return {"components": out, "rest": rest, "bounds": [lo.tolist(), hi.tolist()] if np.isfinite(lo).all() else None,
                "options": self.vehicle_build_options(mid)}

    def vehicle_build_options(self, mid: str) -> dict:
        o = {"kerb_mass_kg": None, "line_pressure_bar": 100.0, "rear_pressure_pct": 100.0}
        o.update(self.get("models", mid).get("vehicle_build") or {})
        return o

    def set_vehicle_build_options(self, mid: str, patch: dict) -> dict:
        allowed = {"kerb_mass_kg": (1.0, 1e5), "line_pressure_bar": (1.0, 400.0), "rear_pressure_pct": (1.0, 200.0)}
        out = {}
        for k, v in patch.items():
            if k not in allowed:
                raise ValueError(f"unknown option {k}")
            if v is None and k == "kerb_mass_kg":
                out[k] = None
                continue
            v = float(v)
            lo, hi = allowed[k]
            if not lo <= v <= hi:
                raise ValueError(f"{k.replace('_', ' ')} must be between {lo:g} and {hi:g}")
            out[k] = v
        with self.lock:
            model = self.get("models", mid)
            model["vehicle_build"] = {**self.vehicle_build_options(mid), **out}
            self.touch({"type": "entity.updated", "kind": "models", "id": mid})
            return model["vehicle_build"]

    def vehicle_build(self, mid: str, vid: str | None = None, template: str | None = None) -> dict:
        """Preview of the vehicle values the model's components give (nothing is changed)."""
        from ..vehicle.components import build_vehicle
        st = self.assembly_state(mid, points=True)
        if not st["components"]:
            raise ValueError("this model has no components yet: select parts and assign them (wheels, engine, seats ...)")
        items = []
        for c in st["components"]:
            items.append({**c, "cg": None if c["cg"] is None else np.asarray(c["cg"]), "cg_entered_mm": c.get("cg_mm")})
        if vid:
            base = self.get("vehicles", vid)
        else:
            from ..vehicle.templates import from_template
            base = from_template(template or "coupe").to_dict()
        rep = build_vehicle(items, st["rest"], st["options"], base)
        rep["vehicle"] = vid
        return jsonable(rep)

    def apply_vehicle_build(self, mid: str, vid: str | None = None, template: str | None = None, name: str | None = None) -> dict:
        """Create a vehicle from the model's components, or update ``vid`` with them."""
        rep = self.vehicle_build(mid, vid, template)
        model = self.get("models", mid)
        patch = copy.deepcopy(rep["patch"])
        patch["source_model"] = mid
        patch["built_from_model"] = {"time": now_iso(), "model_revision": model["revision"], "fields": [f["key"] for f in rep["fields"]],
                                     "warnings": rep["warnings"], "extra": rep["extra"]}
        if vid:
            v = self.update("vehicles", vid, patch)
        else:
            from ..vehicle.templates import from_template
            base = from_template(template or "coupe").to_dict()
            base["name"] = (name or "").strip() or model["name"]
            v = self.add("vehicles", _deep_merge(base, patch), prefix="v")
        if rep["extra"].get("cylinders") or rep["extra"].get("engine_x") is not None:
            snd = dict(v.get("sound") or {})
            for key in ("cylinders", "displacement_l"):
                if rep["extra"].get(key):
                    snd.setdefault(key, rep["extra"][key])
            if rep["extra"].get("engine_x") is not None:
                snd["engine_x"] = rep["extra"]["engine_x"]
            if snd != v.get("sound"):
                v = self.update("vehicles", v["id"], {"sound": snd})
        return {"vehicle": v, "report": rep}

    # ------------------------------------------------------------------ engine sound
    def sound_file(self, fname: str) -> str:
        fn = os.path.basename(fname)
        path = os.path.join(self.path, "sounds", fn)
        if fn != fname or not os.path.isfile(path):
            raise FileNotFoundError(f"sound {fname} not found")
        return path

    def add_sound_loops(self, vid: str, files: list[tuple[str, str]]) -> dict:
        """Copy audio files [(original name, path)] into the project and add them to the vehicle's engine sound."""
        from ..vehicle.sound import AUDIO_EXT, MAX_BYTES, looks_like_audio, parse_loop_name
        self.get("vehicles", vid)
        checked = []
        for name, path in files:
            ext = os.path.splitext(name)[1].lower()
            if ext not in AUDIO_EXT:
                raise ValueError(f"{name}: not an audio file this app reads ({', '.join(AUDIO_EXT)})")
            size = os.path.getsize(path)
            if size > MAX_BYTES:
                raise ValueError(f"{name}: {size / 1e6:.0f} MB is too large for a loop (limit {MAX_BYTES / 1e6:.0f} MB)")
            with open(path, "rb") as f:
                if not looks_like_audio(f.read(16)):
                    raise ValueError(f"{name}: the file content is not audio")
            checked.append((name, path, ext, size))
        os.makedirs(os.path.join(self.path, "sounds"), exist_ok=True)
        with self.lock:
            v = self.get("vehicles", vid)
            snd = v.setdefault("sound", {})
            snd.setdefault("enabled", True)
            snd.setdefault("volume", 0.7)
            loops = snd.setdefault("loops", [])
            for name, path, ext, size in checked:
                sid = new_id("snd")
                shutil.copyfile(path, os.path.join(self.path, "sounds", sid + ext))
                info = parse_loop_name(name)
                loops.append({"id": sid, "file": sid + ext, "name": name, "bytes": size, "throttle": info["throttle"],
                              "rpm": info["rpm"], "rpm_source": "name" if info["rpm"] else None, "rpm_hint": info["rpm_hint"],
                              "idle": info["idle"], "limiter": info["limiter"], "gain": 1.0, "enabled": True, "detected": None})
            v["modified"] = now_iso()
            self.touch({"type": "entity.updated", "kind": "vehicles", "id": vid})
            return v

    def update_sound_loop(self, vid: str, sid: str, patch: dict) -> dict:
        from ..vehicle.sound import THROTTLE
        allowed = {"rpm", "rpm_source", "throttle", "gain", "enabled", "detected", "idle", "limiter"}
        bad = set(patch) - allowed
        if bad:
            raise ValueError(f"cannot change {', '.join(sorted(bad))} on a sound loop")
        with self.lock:
            v = self.get("vehicles", vid)
            loop = next((x for x in (v.get("sound") or {}).get("loops", []) if x["id"] == sid), None)
            if loop is None:
                raise KeyError(f"sound loop '{sid}' not found")
            if "rpm" in patch and patch["rpm"] is not None:
                r = float(patch["rpm"])
                if not 50 <= r <= 30000:
                    raise ValueError("engine speed must be between 50 and 30000 rpm")
                patch["rpm"] = r
            if "rpm_source" in patch and patch["rpm_source"] not in (None, "entered", "detected", "name"):
                raise ValueError("unknown engine speed source")
            if "throttle" in patch and patch["throttle"] not in THROTTLE:
                raise ValueError(f"throttle must be one of {', '.join(THROTTLE)}")
            if "gain" in patch:
                g = float(patch["gain"])
                if not 0 <= g <= 4:
                    raise ValueError("loop volume must be between 0 and 4")
                patch["gain"] = g
            if "detected" in patch and patch["detected"] is not None and not isinstance(patch["detected"], dict):
                raise ValueError("detected must be an object")
            if patch.get("rpm", 0) is None and patch.get("rpm_source", "x") is None:
                # clearing a typed value falls back to what the file name says, if anything
                from ..vehicle.sound import parse_loop_name
                named = parse_loop_name(loop.get("name", ""))
                if named.get("rpm"):
                    patch.update(rpm=named["rpm"], rpm_source="name", rpm_hint=named.get("rpm_hint"))
            loop.update(jsonable(patch))
            v["modified"] = now_iso()
            self.touch({"type": "entity.updated", "kind": "vehicles", "id": vid})
            return v

    def _drop_unused_sounds(self, files: list[str]) -> None:
        """Delete loop files no vehicle uses any more (duplicated vehicles share them)."""
        used = {x.get("file") for o in self.data["vehicles"].values() for x in (o.get("sound") or {}).get("loops", [])}
        for f in set(files) - used:
            if f:
                try:
                    os.remove(os.path.join(self.path, "sounds", os.path.basename(f)))
                except OSError:
                    pass

    def delete_sound_loop(self, vid: str, sid: str) -> dict:
        with self.lock:
            v = self.get("vehicles", vid)
            loops = (v.get("sound") or {}).get("loops", [])
            loop = next((x for x in loops if x["id"] == sid), None)
            if loop is None:
                raise KeyError(f"sound loop '{sid}' not found")
            loops.remove(loop)
            self._drop_unused_sounds([loop["file"]])
            v["modified"] = now_iso()
            self.touch({"type": "entity.updated", "kind": "vehicles", "id": vid})
            return v

    # ------------------------------------------------------------------ physical sound model
    def sound_design(self, vid: str) -> dict:
        """The vehicle's sound design (defaults from the vehicle, the user's changes on top) and what the model needs."""
        from ..vehicle import sound_design as sd
        v = self.get("vehicles", vid)
        snd = v.get("sound") or {}
        return {"design": sd.design(v), "defaults": sd.default_design(v), "changed": sorted((snd.get("design") or {}).keys()),
                "info": sd.vehicle_info(v), "mode": snd.get("mode") or ("loops" if snd.get("loops") else "physical"),
                "volume": float(snd.get("volume", 0.7)), "spec": sd.spec()}

    def update_sound_design(self, vid: str, body: dict) -> dict:
        """Change design settings (``None`` resets one to the vehicle's default), the sound mode, or reset everything."""
        from ..vehicle import sound_design as sd
        bad = set(body) - {"design", "mode", "reset", "volume"}
        if bad:
            raise ValueError(f"cannot change {', '.join(sorted(bad))} here")
        patch = sd.clean_design(body.get("design") or {})
        if "mode" in body and body["mode"] not in sd.MODES:
            raise ValueError(f"sound mode: choose one of {', '.join(sd.MODES)}")
        vol = body.get("volume")
        if vol is not None and not (isinstance(vol, (int, float)) and 0 <= vol <= 2):
            raise ValueError("volume must be between 0 and 2")
        with self.lock:
            v = self.get("vehicles", vid)
            snd = v.setdefault("sound", {})
            cur = {} if body.get("reset") else dict(snd.get("design") or {})
            for k, val in patch.items():
                if val is None:
                    cur.pop(k, None)
                else:
                    cur[k] = val
            snd["design"] = cur
            if "mode" in body:
                snd["mode"] = body["mode"]
            if vol is not None:
                snd["volume"] = float(vol)
            v["modified"] = now_iso()
            self.touch({"type": "entity.updated", "kind": "vehicles", "id": vid})
        return self.sound_design(vid)

    def dependents(self, kind: str, eid: str) -> list[dict]:
        """Entities that use ``eid`` (shown before deleting it)."""
        out = []
        if kind == "models":
            for env in self.data["environments"].values():
                if any(i.get("model") == eid for i in env.get("instances", [])):
                    out.append({"kind": "environments", "id": env["id"], "name": env.get("name")})
            out += [{"kind": "vehicles", "id": v["id"], "name": v.get("name"), "note": "built from this model; it keeps its values"}
                    for v in self.data["vehicles"].values() if v.get("source_model") == eid]
        for s in self.data["setups"].values():
            used = (kind == "models" and (s.get("model") == eid or eid in self.setup_models(s))) or \
                   (kind == "vehicles" and s.get("vehicle") == eid) or (kind == "tracks" and s.get("track") == eid) or \
                   (kind == "environments" and s.get("environment") == eid)
            if used:
                out.append({"kind": "setups", "id": s["id"], "name": s.get("name")})
        if kind == "setups":
            out += [{"kind": "studies", "id": x["id"], "name": x.get("name")} for x in self.data["studies"].values() if x.get("setup") == eid]
        return out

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
        cj = os.path.join(self.model_dir(mid, rev), "components.json")
        if os.path.isfile(cj):
            with open(cj, encoding="utf-8") as f:
                return json.load(f)["components"]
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
                             + ((c["wheel"],) if c.get("wheel") else ()) for c in m["components"]], sort_keys=True).encode())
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


CARRY_FIELDS = ("material", "role", "visible", "color_override", "mesh_size", "refinement", "notes", "group", "wheel", "assembly")
AUTO_NAME = re.compile(r"^(body|surface body|solid|object|node|mesh|part|component|shell|default|small parts)([ _.]?\d+)*$", re.I)


def _carry_over(old: list[dict], new: list[dict], meshes: dict | None = None) -> tuple[list[dict], dict]:
    """Match new parts to old ones and keep the user's assignments.

    Matching is by key, then by name (only for names the user or the CAD file gave,
    not numbered "Body 3" style names), then by position: an unmatched part whose
    bounding box overlaps an unmatched old part's by more than half.
    """
    by_key = {c["key"]: c for c in old}
    by_name: dict[str, dict] = {}
    for c in old:
        by_name.setdefault(c["name"], c)
    matched, added = [], []
    used = set()
    pending = []
    for c in new:
        o = by_key.get(c["key"])
        if o is not None and o["key"] in used:
            o = None
        if o is None and not c.get("auto_name"):
            cand = by_name.get(c["name"])
            if cand is not None and cand["key"] not in used and not cand.get("auto_name"):
                o = cand
        if o is None:
            pending.append(c)
            continue
        used.add(o["key"])
        _adopt(c, o)
        matched.append({"key": c["key"], "geometry_changed": o.get("hash") is not None and o.get("hash") != _hash_of(c, meshes)})
    for c in pending:
        bb = _bbox_of(c, meshes)
        best, best_iou = None, 0.5
        if bb is not None:
            for o in old:
                if o["key"] in used or not o.get("bbox"):
                    continue
                iou = _box_iou(bb, np.asarray(o["bbox"], float))
                if iou > best_iou:
                    best, best_iou = o, iou
        if best is not None:
            used.add(best["key"])
            _adopt(c, best)
            matched.append({"key": c["key"], "geometry_changed": True, "matched_by": "position"})
        else:
            added.append(c["key"])
    removed = [c["key"] for c in old if c["key"] not in used]
    return new, {"matched": matched, "added": added, "removed": removed,
                 "geometry_changed": [m["key"] for m in matched if m["geometry_changed"]]}


def _adopt(c: dict, o: dict) -> None:
    for k in CARRY_FIELDS:
        if k in o:
            c[k] = o[k]
    if o.get("renamed"):
        c["name"], c["renamed"] = o["name"], True
        c.pop("auto_name", None)
    if c["key"] != o["key"]:
        c["previous_key"] = o["key"]


def _hash_of(c: dict, meshes: dict | None):
    if c.get("hash"):
        return c["hash"]
    m = (meshes or {}).get(c["key"])
    return m.content_hash() if m is not None else None


def _bbox_of(c: dict, meshes: dict | None):
    if c.get("bbox"):
        return np.asarray(c["bbox"], float)
    m = (meshes or {}).get(c["key"])
    return np.asarray(m.bounds, float) if m is not None and m.n_faces else None


def _box_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Volume overlap of two boxes over their union; boxes are padded by 1% so flat parts still compare."""
    pad = 0.005 * max(float((a[1] - a[0]).max()), float((b[1] - b[0]).max()))
    a0, a1, b0, b1 = a[0] - pad, a[1] + pad, b[0] - pad, b[1] + pad
    inter = float(np.prod(np.clip(np.minimum(a1, b1) - np.maximum(a0, b0), 0, None)))
    union = float(np.prod(a1 - a0) + np.prod(b1 - b0)) - inter
    return inter / union if union > 0 else 0.0


MAX_PARTS = 400


def apply_part_op(items: list, op: dict) -> tuple[list, dict]:
    """Apply one part edit to [(record, mesh)] (untransformed). Deterministic, so it can be replayed on re-import.

    Ops: {"op": "split", "keys"}, {"op": "merge", "keys", "name"?}, {"op": "delete", "keys"}.
    """
    from ..geometry.mesh import merge_meshes, submesh
    from ..geometry.parts import body_face_groups, body_key, limit_parts
    kind = op.get("op")
    keys = list(op.get("keys") or [])
    present = {rec["key"] for rec, _ in items}
    missing = [k for k in keys if k not in present]
    ks = set(keys) & present
    if kind == "delete":
        out = [(r, m) for r, m in items if r["key"] not in ks]
        return out, {"missing": missing, "summary": f"Deleted {len(ks)} part{'s' if len(ks) != 1 else ''}"}
    if kind == "merge":
        if len(ks) < 2:
            return items, {"missing": missing, "summary": "Merge needs two or more parts"}
        sel = [(r, m) for r, m in items if r["key"] in ks]
        sel.sort(key=lambda rm: -rm[1].n_faces)
        first = sel[0][0]
        name = op.get("name") or first["name"]
        mesh = merge_meshes([m for _, m in sel], name=name)
        rec = {k: v for k, v in first.items() if k not in ("index", "hash", "faces", "vertices", "bbox", "previous_key")}
        rec.update({"key": "merge:" + hashlib.sha1("|".join(sorted(ks)).encode()).hexdigest()[:10], "name": name,
                    "closed": all(r.get("closed") for r, _ in sel), "_changed": True, "merged_from": sorted(ks)})
        if op.get("name"):
            rec["renamed"] = True
            rec.pop("auto_name", None)
        out, placed = [], False
        for r, m in items:
            if r["key"] in ks:
                if not placed:
                    out.append((rec, mesh))
                    placed = True
                continue
            out.append((r, m))
        return out, {"missing": missing, "summary": f"Merged {len(ks)} parts into {name}"}
    if kind == "split":
        out, made = [], 0
        room = max(50, MAX_PARTS - len(items))
        for r, m in items:
            if r["key"] not in ks:
                out.append((r, m))
                continue
            groups = body_face_groups(m) if m.n_faces else []
            if len(groups) <= 1:
                out.append((r, m))
                continue
            bodies = [submesh(m, g, m.name) for g in groups]
            bkeys = [body_key(b) for b in bodies]
            kept, _ = limit_parts([(k, b) for k, b in zip(bkeys, bodies)], room)
            seen: dict[str, int] = {}
            for n, (bk, b, _src) in enumerate(kept, start=1):
                if bk == "Small parts":
                    bk = "small"
                seen[bk] = seen.get(bk, 0) + 1
                key = f"{r['key']}#{bk}" + (f".{seen[bk]}" if seen[bk] > 1 else "")
                single = len(items) == 1 and not r.get("renamed")
                base = r["name"] or "Part"
                nm = f"Body {n}" if single else (f"{base}.{n}" if base[-1:].isdigit() else f"{base} {n}")
                rec = {k: v for k, v in r.items() if k not in ("index", "hash", "faces", "vertices", "bbox", "renamed", "previous_key", "merged_from")}
                rec.update({"key": key, "name": nm, "auto_name": True, "_changed": True, "split_from": r["key"]})
                if not single:
                    rec["parent"] = (r.get("parent") + "/" if r.get("parent") else "") + r["name"]
                out.append((rec, b))
                made += 1
        return out, {"missing": missing, "summary": f"Split {len(ks)} part{'s' if len(ks) != 1 else ''} into {made} bodies"}
    raise ValueError(f"unknown part operation {kind!r}")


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
