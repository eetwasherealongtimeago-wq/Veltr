"""Local HTTP/WebSocket API for the Veltr workstation UI.

Security model (single user, local machine):
* binds to 127.0.0.1 only;
* every /api request needs the per-launch session token (header ``X-Veltr-Token``,
  the ``veltr_token`` cookie set when the launcher opens the UI, or ``?token=``);
* the Host header must name localhost, which defeats DNS-rebinding attacks from web pages.
"""
from __future__ import annotations

import asyncio
import json
import os
import queue
import shutil
import tempfile

import numpy as np
from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .. import __version__
from ..analytics import compare
from . import paths, results, sims, system
from .paths import jsonable
from .project import KINDS
from .state import AppState

WEB_DIST = os.path.join(os.path.dirname(os.path.dirname(__file__)), "web", "dist")
LOCAL_HOSTS = {"127.0.0.1", "localhost", "[::1]"}


def host_only(h: str) -> str:
    """Host header without the port ('[::1]:8000' -> '[::1]', 'localhost:80' -> 'localhost')."""
    h = h.strip().lower()
    if h.startswith("["):
        return h[:h.find("]") + 1] if "]" in h else h
    return h.split(":", 1)[0]


def J(obj, status: int = 200) -> JSONResponse:
    return JSONResponse(jsonable(obj), status_code=status)


def create_app(state: AppState | None = None, require_token: bool = True) -> FastAPI:
    st = state or AppState()
    app = FastAPI(title="Veltr", version=__version__, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.veltr = st

    # ---------------------------------------------------------------- security
    @app.middleware("http")
    async def guard(request: Request, call_next):
        host = host_only(request.headers.get("host") or "")
        if host not in LOCAL_HOSTS and host != "testserver":
            return JSONResponse({"detail": "forbidden host"}, status_code=403)
        path = request.url.path
        if require_token and path.startswith("/api/") and path != "/api/health":
            tok = request.headers.get("x-veltr-token") or request.cookies.get("veltr_token") or request.query_params.get("token")
            if tok != st.token:
                return JSONResponse({"detail": "missing or invalid session token"}, status_code=401)
        resp = await call_next(request)
        if path == "/" and request.query_params.get("token") == st.token:
            resp.set_cookie("veltr_token", st.token, httponly=True, samesite="strict")
        return resp

    @app.exception_handler(LookupError)
    async def _lookup(_, e):
        return J({"detail": str(e).strip("'\"")}, 404)

    @app.exception_handler(ValueError)
    async def _value(_, e):
        return J({"detail": str(e)}, 400)

    @app.exception_handler(MemoryError)
    async def _mem(_, e):
        return J({"detail": str(e), "code": "resources"}, 409)

    @app.exception_handler(RuntimeError)
    async def _rt(_, e):
        return J({"detail": str(e)}, 409)

    @app.exception_handler(FileExistsError)
    async def _exists(_, e):
        return J({"detail": str(e)}, 409)

    @app.exception_handler(FileNotFoundError)
    async def _nf(_, e):
        return J({"detail": str(e)}, 404)

    def proj():
        return st.require_project()

    # ---------------------------------------------------------------- system
    @app.get("/api/health")
    def health():
        return {"ok": True, "version": __version__, "project": st.project.name if st.project else None}

    @app.get("/api/system")
    def system_info(refresh: bool = False):
        return J({**system.info(refresh), "cache": st.cache.usage(), "veltr": __version__})

    @app.get("/api/settings")
    def get_settings():
        return J(st.settings)

    @app.patch("/api/settings")
    def patch_settings(patch: dict = Body(...)):
        return J(st.update_settings(patch))

    @app.get("/api/claude")
    def claude_config():
        """How to connect Claude (Desktop or Code) to Veltr's MCP server, and whether Claude Desktop has it."""
        from .mcp import client_config
        return J(client_config())

    @app.post("/api/claude/desktop")
    def claude_desktop_add():
        """Add Veltr to Claude Desktop's config file (only its own entry; a copy of the old file is kept)."""
        from .mcp import add_to_claude_desktop, client_config
        return J({**add_to_claude_desktop(), "config": client_config()})

    @app.post("/api/cache/clear")
    def clear_cache():
        st.cache.clear()
        return J(st.cache.usage())

    # ---------------------------------------------------------------- app: folders, updates, uninstall
    def _folders() -> dict:
        from .updates import installation
        inst = installation()
        return {"data": paths.data_dir(), "cache": paths.cache_dir(), "logs": paths.logs_dir(),
                "projects": st.settings.get("projects_dir") or paths.default_projects_dir(),
                "app": inst.get("app_path"), "settings_file": paths.settings_path()}

    @app.get("/api/app/folders")
    def app_folders():
        return J(_folders())

    @app.post("/api/app/reveal")
    def app_reveal(body: dict = Body(...)):
        """Open one of Veltr's own folders in the file manager (only these, never an arbitrary path)."""
        import subprocess
        import sys as _sys
        target = _folders().get(body.get("folder", ""))
        if not target or not os.path.exists(target):
            raise HTTPException(404, "unknown folder")
        if _sys.platform == "win32":
            os.startfile(target)  # noqa: S606 - a folder Veltr owns
        elif _sys.platform == "darwin":
            subprocess.Popen(["open", target])
        else:
            subprocess.Popen(["xdg-open", target])
        return J({"ok": True})

    @app.post("/api/app/ready")
    def app_ready():
        """The UI has loaded: a waiting update helper may now consider this version healthy."""
        return J({"notice": st.updates.mark_ready()})

    @app.post("/api/app/quit")
    def app_quit():
        import threading as _th
        _th.Timer(0.3, st.request_quit).start()
        return J({"ok": True})

    @app.post("/api/app/uninstall")
    def app_uninstall(body: dict = Body(default={})):
        try:
            return J(st.updates.uninstall(purge=bool(body.get("purge"))))
        except RuntimeError as e:
            raise HTTPException(409, str(e))

    @app.get("/api/updates")
    def updates_status(auto: bool = False):
        if auto:
            st.updates.auto_check()
        return J(st.updates.status())

    @app.post("/api/updates/check")
    def updates_check(body: dict = Body(default={})):
        if body.get("channel") in ("stable", "beta"):
            st.update_settings({"updates": {"channel": body["channel"]}})
        return J(st.updates.check(body.get("channel")))

    @app.post("/api/updates/download")
    def updates_download():
        try:
            return J(st.updates.download())
        except RuntimeError as e:
            raise HTTPException(409, str(e))

    @app.post("/api/updates/cancel")
    def updates_cancel():
        st.updates.cancel()
        return J(st.updates.status())

    @app.post("/api/updates/install")
    def updates_install():
        try:
            return J(st.updates.install())
        except RuntimeError as e:
            raise HTTPException(409, str(e))

    @app.post("/api/updates/switch-back")
    def updates_switch_back():
        try:
            return J(st.updates.switch_back())
        except RuntimeError as e:
            raise HTTPException(409, str(e))

    @app.post("/api/updates/dismiss")
    def updates_dismiss():
        st.updates.notice = None
        return J(st.updates.status())

    @app.get("/api/sim-types")
    def sim_types():
        return J(sims.all_types())

    @app.get("/api/materials")
    def materials():
        from ..materials import all_materials, fluids
        extra = st.project.data["materials"] if st.project else {}
        return J({"solids": all_materials(extra), "fluids": fluids()})

    @app.post("/api/materials/library")
    def save_library_material(mat: dict = Body(...)):
        from ..materials import save_user_material
        save_user_material(mat)
        return J({"ok": True})

    @app.get("/api/tracks/builtin")
    def builtin_tracks():
        from ..vehicle.lapsim import TRACKS
        out = {}
        for k, f in TRACKS.items():
            t = f()
            step = max(1, len(t.x) // 800)
            out[k] = {"name": t.name, "length_m": t.length, "x": t.x[::step], "y": t.y[::step], "closed": t.closed, "width": t.width}
        return J(out)

    # ---------------------------------------------------------------- projects
    @app.get("/api/projects/recent")
    def recent():
        rec = [r for r in paths.load_settings().get("recent_projects", []) if os.path.exists(os.path.join(r["path"], "project.json"))]
        return J({"recent": rec, "projects_dir": st.settings.get("projects_dir") or paths.default_projects_dir()})

    @app.post("/api/projects")
    def create_project(body: dict = Body(...)):
        p = st.create_project(body["name"], body.get("folder"), body.get("description", ""))
        return J(project_state(p))

    @app.post("/api/projects/open")
    def open_project(body: dict = Body(...)):
        p = st.open_project(body["path"], force=bool(body.get("force")))
        return J(project_state(p))

    @app.post("/api/projects/close")
    def close_project():
        st.close_project()
        return J({"ok": True})

    @app.post("/api/projects/import")
    def import_archive(file: UploadFile = File(...), folder: str = Form("")):
        from .project import Project
        with tempfile.TemporaryDirectory() as td:
            fn = os.path.join(td, "in.veltrz")
            with open(fn, "wb") as f:
                shutil.copyfileobj(file.file, f)
            path = Project.import_archive(fn, folder or st.settings.get("projects_dir") or paths.default_projects_dir())
        return J(project_state(st.open_project(path)))

    @app.get("/api/examples")
    def examples():
        from ..examples import EXAMPLES
        return J([{"id": k, **{kk: v for kk, v in e.items() if kk != "build"}} for k, e in EXAMPLES.items()])

    @app.post("/api/examples/{eid}")
    def create_example(eid: str, body: dict = Body(default={})):
        from ..examples import create_example as mk
        folder = body.get("folder") or st.settings.get("projects_dir") or paths.default_projects_dir()
        path = mk(eid, folder)
        return J(project_state(st.open_project(path)))

    def project_state(p):
        return {"overview": p.overview(), **{k: p.data.get(k, {}) for k in KINDS}, "runs": p.data["runs"],
                "history": p.data.get("history", [])}

    @app.get("/api/project")
    def get_project(optional: bool = False):
        # optional=1: "no project open" is an answer (null), not an error, so start-up logs nothing
        if optional and st.project is None:
            return J(None)
        return J(project_state(proj()))

    @app.post("/api/project/save")
    def save_project(body: dict = Body(default={})):
        p = proj()
        if body.get("message"):
            return J(p.commit(body["message"]))
        p.save()
        return J({"saved": True})

    @app.patch("/api/project")
    def patch_project(body: dict = Body(...)):
        p = proj()
        with p.lock:
            for k in ("name", "description"):
                if k in body:
                    p.data[k] = body[k]
            if "settings" in body:
                p.data.setdefault("settings", {}).update(body["settings"])
            p.touch({"type": "project.updated"})
        return J(p.overview())

    @app.get("/api/project/stats")
    def project_stats_route():
        from .stats import project_stats
        return J(project_stats(proj()))

    @app.get("/api/project/backups")
    def backups():
        return J(proj().list_backups())

    @app.get("/api/project/diff")
    def diff(a: int, b: int | None = None):
        return J(proj().diff_revisions(a, b))

    @app.post("/api/project/restore")
    def restore(body: dict = Body(...)):
        return J(proj().restore(rev=body.get("revision"), backup_file=body.get("backup")))

    @app.get("/api/project/export")
    def export(include_results: bool = True):
        p = proj()
        td = tempfile.mkdtemp(prefix="veltr_export_")
        fn = os.path.join(td, f"{os.path.basename(p.path).removesuffix('.veltr')}.veltrz")
        p.export_archive(fn, include_results)
        return FileResponse(fn, filename=os.path.basename(fn), media_type="application/zip")

    # ---------------------------------------------------------------- entities
    def _kind(kind):
        if kind not in KINDS or kind == "models":
            raise HTTPException(404, f"unknown entity collection '{kind}'")
        return kind

    @app.post("/api/entities/{kind}")
    def add_entity(kind: str, body: dict = Body(...)):
        if kind == "setups":
            sims.get_type(body.get("type", ""))
        return J(proj().add(_kind(kind), body))

    @app.patch("/api/entities/{kind}/{eid}")
    def patch_entity(kind: str, eid: str, body: dict = Body(...)):
        k = kind if kind == "models" else _kind(kind)
        return J(proj().update(k, eid, body))

    @app.put("/api/entities/{kind}/{eid}")
    def put_entity(kind: str, eid: str, body: dict = Body(...)):
        return J(proj().update(_kind(kind), eid, body, replace=True))

    @app.delete("/api/entities/{kind}/{eid}")
    def delete_entity(kind: str, eid: str):
        k = kind if kind == "models" else _kind(kind)
        proj().remove(k, eid)
        return J({"ok": True})

    @app.get("/api/entities/{kind}/{eid}/dependents")
    def entity_dependents(kind: str, eid: str):
        k = kind if kind == "models" else _kind(kind)
        p = proj()
        p.get(k, eid)
        return J({"dependents": p.dependents(k, eid)})

    @app.post("/api/entities/{kind}/{eid}/duplicate")
    def duplicate_entity(kind: str, eid: str, body: dict = Body(default={})):
        return J(proj().duplicate(_kind(kind), eid, body.get("name")))

    # ---------------------------------------------------------------- vehicles and tracks
    @app.get("/api/vehicles/templates")
    def vehicle_templates():
        from ..vehicle.templates import template_list
        return J({"templates": template_list()})

    @app.post("/api/vehicles")
    def new_vehicle(body: dict = Body(default={})):
        from ..vehicle.templates import from_template
        v = from_template(body.get("template") or "coupe")
        d = v.to_dict()
        if body.get("name"):
            d["name"] = str(body["name"])
        return J(proj().add("vehicles", d, prefix="v"))

    @app.get("/api/vehicles/{vid}/characteristics")
    def vehicle_characteristics(vid: str):
        from ..vehicle.templates import characteristics
        from .sims.vehicle import vehicle_from
        p = proj()
        v, _, _ = vehicle_from(p, {"vehicle": vid})
        return J(characteristics(v))

    @app.get("/api/vehicles/{vid}/stats")
    def vehicle_stats(vid: str):
        from ..vehicle.templates import characteristics
        from .sims.vehicle import vehicle_from
        from .stats import vehicle_rows
        p = proj()
        v, vd, _ = vehicle_from(p, {"vehicle": vid})
        return J({"title": vd.get("name", vid), "rows": vehicle_rows(vd.get("name", vid), vd, characteristics(v))})

    @app.post("/api/vehicles/{vid}/sounds")
    async def vehicle_add_sounds(vid: str, files: list[UploadFile] = File(...)):
        """Add engine sound loops (any number). Speed and load are read from the file names where they say so."""
        td = tempfile.mkdtemp(prefix="veltr_sound_")
        try:
            got = []
            for i, f in enumerate(files):
                name = os.path.basename(f.filename or f"loop{i}.wav")
                dest = os.path.join(td, f"{i}_{name}")
                with open(dest, "wb") as out:
                    while chunk := await f.read(1 << 20):
                        out.write(chunk)
                got.append((name, dest))
            return J(proj().add_sound_loops(vid, got))
        finally:
            shutil.rmtree(td, ignore_errors=True)

    @app.patch("/api/vehicles/{vid}/sounds/{sid}")
    def vehicle_patch_sound(vid: str, sid: str, body: dict = Body(...)):
        return J(proj().update_sound_loop(vid, sid, body))

    @app.delete("/api/vehicles/{vid}/sounds/{sid}")
    def vehicle_delete_sound(vid: str, sid: str):
        return J(proj().delete_sound_loop(vid, sid))

    @app.get("/api/vehicles/{vid}/sound-design")
    def vehicle_sound_design(vid: str):
        """The physical sound model's settings for this vehicle, its defaults and the vehicle values it uses."""
        return J(proj().sound_design(vid))

    @app.patch("/api/vehicles/{vid}/sound-design")
    def vehicle_patch_sound_design(vid: str, body: dict = Body(...)):
        """{design: {key: value | null}, mode: physical | loops | off, volume, reset: true}."""
        return J(proj().update_sound_design(vid, body))

    @app.get("/api/sounds/{fname}")
    def sound_file(fname: str):
        import mimetypes
        path = proj().sound_file(fname)
        return FileResponse(path, media_type=mimetypes.guess_type(path)[0] or "application/octet-stream",
                            headers={"Cache-Control": "private, max-age=86400"})

    @app.get("/api/tracks/{tid}/geometry")
    def track_geometry(tid: str):
        from .sims.vehicle import track_from
        t = track_from(proj(), {"track": tid}, {})
        L = t.length
        s, kappa, grade, bank, xy = t.resampled(max(0.5, L / 1500))
        z = np.interp(s, *_track_s_z(t)) if t.z is not None else np.zeros_like(s)
        return J({"name": t.name, "length_m": L, "closed": t.closed, "width": t.width, "s": s, "x": xy[:, 0], "y": xy[:, 1], "z": z,
                  "grade_pct": 100 * grade, "bank_deg": np.degrees(bank), "curvature": kappa,
                  "warnings": t.meta.get("warnings", []), "closure_error_m": t.meta.get("closure_error_m"),
                  "climb_m": float(np.clip(np.diff(z), 0, None).sum()), "segments": t.meta.get("segments"),
                  "width_range": _width_range(t)})

    def _width_range(t):
        """Measured road width along a track with surveyed edges (None where the width is one number)."""
        if t.edge_left is None or t.edge_right is None:
            return None
        w = np.asarray(t.edge_left, float) + np.asarray(t.edge_right, float)  # both are distances from the centreline
        return {"min": float(w.min()), "p5": float(np.percentile(w, 5)), "median": float(np.median(w)),
                "p95": float(np.percentile(w, 95)), "max": float(w.max())}

    # ---------------------------------------------------------------- models
    def _import_job(src, name, unit, model_id, cleanup: str | None, split: str | None = None):
        p = proj()

        def job(ctx):
            ctx.progress(0.05, f"Reading {os.path.basename(src)}")
            try:
                m = p.import_model(src, name=name or None, unit=unit or None, model_id=model_id or None, split=split or None)
            finally:
                if cleanup:
                    shutil.rmtree(cleanup, ignore_errors=True)
            ctx.progress(1.0, "Imported")
            return {"model": m["id"], "revision": m["revision"]}
        j = st.jobs.submit(job, f"Import {os.path.basename(src)}", kind="import", resource="light", meta={"project": p.path})
        return J({"job": j.to_dict()})

    @app.post("/api/models/import")
    async def import_upload(file: UploadFile = File(...), name: str = Form(""), unit: str = Form(""), model_id: str = Form(""),
                            split: str = Form("")):
        td = tempfile.mkdtemp(prefix="veltr_import_")
        fn = os.path.join(td, os.path.basename(file.filename or "model.stl"))
        with open(fn, "wb") as f:
            while chunk := await file.read(1 << 20):
                f.write(chunk)
        return _import_job(fn, name, unit, model_id, td, split)

    @app.post("/api/models/import-path")
    def import_path(body: dict = Body(...)):
        if not os.path.isfile(body["path"]):
            raise HTTPException(404, "file not found")
        return _import_job(body["path"], body.get("name"), body.get("unit"), body.get("model_id"), None, body.get("split"))

    @app.post("/api/models/{mid}/parts")
    def model_parts(mid: str, body: dict = Body(...)):
        """Split, merge or delete parts (a new model revision)."""
        return J(proj().edit_parts(mid, body["ops"], note=body.get("note", "")))

    @app.post("/api/models/{mid}/components")
    def model_components(mid: str, body: dict = Body(...)):
        """Change role, material, visibility, group or name of several parts at once."""
        return J(proj().patch_components(mid, body["keys"], body["patch"]))

    @app.get("/api/models/{mid}/wheels")
    def model_wheels(mid: str, flip: bool = False):
        return J(proj().find_wheels(mid, flip=flip))

    @app.post("/api/models/{mid}/wheels")
    def model_assign_wheels(mid: str, body: dict = Body(...)):
        return J(proj().assign_wheels(mid, body["wheels"], orient=bool(body.get("orient")), rotation=body.get("rotation")))

    # ---------------------------------------------------------------- vehicle components of a model
    @app.get("/api/vehicle-components")
    def component_catalogue():
        from ..vehicle.components import catalogue
        return J(catalogue())

    @app.get("/api/models/{mid}/assemblies")
    def model_assemblies(mid: str):
        return J(proj().assembly_state(mid))

    @app.post("/api/models/{mid}/assemblies")
    def model_add_assembly(mid: str, body: dict = Body(...)):
        return J(proj().add_assembly(mid, body["kind"], body.get("position"), body.get("name"), body.get("settings"), body.get("keys")))

    @app.patch("/api/models/{mid}/assemblies/{aid}")
    def model_patch_assembly(mid: str, aid: str, body: dict = Body(...)):
        return J(proj().update_assembly(mid, aid, body))

    @app.delete("/api/models/{mid}/assemblies/{aid}")
    def model_delete_assembly(mid: str, aid: str, delete_parts: bool = False):
        return J(proj().delete_assembly(mid, aid, delete_parts=delete_parts))

    @app.post("/api/models/{mid}/assign")
    def model_assign(mid: str, body: dict = Body(...)):
        """Put parts into a component, or take them out with "assembly": null."""
        return J(proj().assign_parts(mid, body["keys"], body.get("assembly")))

    @app.patch("/api/models/{mid}/vehicle-build/options")
    def model_build_options(mid: str, body: dict = Body(...)):
        return J(proj().set_vehicle_build_options(mid, body))

    @app.get("/api/models/{mid}/vehicle-build")
    def model_build_preview(mid: str, vehicle: str | None = None, template: str | None = None):
        return J(proj().vehicle_build(mid, vehicle or None, template or None))

    @app.post("/api/models/{mid}/vehicle-build")
    def model_build_apply(mid: str, body: dict = Body(default={})):
        return J(proj().apply_vehicle_build(mid, body.get("vehicle") or None, body.get("template") or None, body.get("name")))

    @app.post("/api/models/{mid}/place")
    def model_place(mid: str, body: dict = Body(default={})):
        return J(proj().place_model(mid, rotation=body.get("rotation"), ground=bool(body.get("ground", True))))

    @app.post("/api/models/{mid}/revert")
    def model_revert(mid: str, body: dict = Body(...)):
        return J(proj().revert_model(mid, int(body["revision"])))

    @app.get("/api/models/{mid}/geometry")
    def model_geometry(mid: str, transformed: bool = True, max_faces: int = 0):
        from ..geometry.analysis import decimate
        p = proj()
        out = []
        for c, m in p.model_meshes(mid, transformed=transformed):
            if max_faces and m.n_faces > max_faces:
                m = decimate(m, max_faces)
            col = c.get("color_override") or c.get("color")
            if isinstance(col, (list, tuple)) and len(col) >= 3:  # file colours: sRGB 0..1 floats
                col = "#" + "".join(f"{int(round(max(0.0, min(1.0, float(x))) * 255)):02x}" for x in col[:3])
            out.append({"key": c["key"], "name": c["name"], "role": c.get("role"), "material": c.get("material"),
                        "wheel": c.get("wheel"), "visible": c.get("visible", True), "color": col, **m.to_payload()})
        return J({"model": mid, "revision": p.get("models", mid)["revision"], "components": out})

    @app.get("/api/models/{mid}/inspect")
    def model_inspect(mid: str):
        from ..geometry.repair import inspect
        from ..materials import get as get_mat
        p = proj()
        model = p.get("models", mid)
        with open(os.path.join(p.model_dir(mid), "import.json"), encoding="utf-8") as f:
            imp = json.load(f)
        comps = []
        tot_mass, cg_acc, lo, hi = 0.0, np.zeros(3), np.full(3, np.inf), np.full(3, -np.inf)
        for c, m in p.model_meshes(mid):
            rep = inspect(m)
            mat = None
            try:
                mat = (p.data["materials"].get(c["material"]) or get_mat(c["material"])) if c.get("material") else None
            except KeyError:
                pass
            mp = m.mass_properties(mat["density"] if mat else 1.0).to_dict() if rep.get("watertight") else None
            if mp and mat:
                tot_mass += mp["mass"]
                cg_acc += mp["mass"] * np.asarray(mp["center_of_mass"])
            lo, hi = np.minimum(lo, m.bounds[0]), np.maximum(hi, m.bounds[1])
            comps.append({"key": c["key"], "name": c["name"], "topology": rep, "mass_properties": mp,
                          "density_from": mat["name"] if mat else None, "bounds": m.bounds, "area": m.area})
        return J({"model": model, "import": imp, "components": comps, "bounds": [lo, hi], "extents": hi - lo,
                  "total_mass": tot_mass or None, "center_of_mass": (cg_acc / tot_mass) if tot_mass else None})

    @app.post("/api/models/{mid}/section")
    def model_section(mid: str, body: dict = Body(...)):
        from ..geometry.analysis import section, section_properties
        p = proj()
        out = []
        for c, m in p.model_meshes(mid):
            lines = section(m, body["origin"], body["normal"])
            if lines:
                out.append({"key": c["key"], "lines": [l.tolist() for l in lines], "properties": section_properties(lines, body["origin"], body["normal"])})
        return J({"sections": out})

    @app.post("/api/models/{mid}/clearance")
    def model_clearance(mid: str, body: dict = Body(...)):
        from ..geometry.analysis import clearance, interference
        p = proj()
        meshes = {c["key"]: m for c, m in p.model_meshes(mid)}
        a, b = meshes[body["a"]], meshes[body["b"]]
        out = {"clearance": clearance(a, b)}
        if body.get("interference"):
            out["interference"] = interference(a, b)
        return J(out)

    @app.post("/api/environments/{eid}/interference")
    def env_interference(eid: str):
        """Pairwise minimum distance between all instances of an environment (contact/collision check)."""
        from ..geometry.analysis import clearance
        from ..geometry.mesh import merge_meshes
        p = proj()
        env = p.get("environments", eid)
        per = {}
        for inst, c, m in p.instance_meshes(env):
            per.setdefault(inst["id"], []).append(m)
        ids = list(per)
        merged = {i: merge_meshes(per[i]) for i in ids}
        pairs = []
        for i in range(len(ids)):
            for k in range(i + 1, len(ids)):
                r = clearance(merged[ids[i]], merged[ids[k]], max_samples=50000)
                pairs.append({"a": ids[i], "b": ids[k], **r})
        return J({"pairs": pairs})

    # ---------------------------------------------------------------- setups / solid meshes
    @app.get("/api/setups/{sid}/estimate")
    def setup_estimate(sid: str):
        p = proj()
        s = p.get("setups", sid)
        est = sims.estimate(p, s)
        return J({"estimate": est, "warning": st.check_resources(est) if "error" not in est else None,
                  "problems": sims.problems(p, s),
                  "params": sims.resolve_params(sims.get_type(s["type"]), s) if "error" not in est else None})

    @app.get("/api/setups/{sid}/problems")
    def setup_problems(sid: str):
        """What would stop this setup's run (missing materials...), found before it is queued."""
        p = proj()
        return J({"problems": sims.problems(p, p.get("setups", sid))})

    @app.post("/api/setups/{sid}/run")
    def setup_run(sid: str, body: dict = Body(default={})):
        return J(st.submit_setup(sid, force=bool(body.get("force")), label=body.get("label", ""), priority=int(body.get("priority", 0)),
                                 use_cache=not body.get("no_cache")))

    @app.post("/api/setups/{sid}/mesh")
    def setup_mesh(sid: str):
        """Volume-mesh a structural/thermal setup (job); the result lists selectable surface patches."""
        from .sims.solid import patch_table, prepare_mesh
        p = proj()
        s = p.get("setups", sid)
        params = sims.resolve_params(sims.get_type(s["type"]), s)

        def job(ctx):
            m, info = prepare_mesh(p, s, params, progress=lambda f, msg: ctx.progress(0.9 * f, msg))
            surf = m.surface_trimesh()
            ids = surf.meta["node_ids"]
            tri_patch = m.boundary_face_region.astype(np.float32)
            fn = os.path.join(p.model_dir(s["model"]), "meshes", f"surface-{info['key']}.npz")
            np.savez_compressed(fn, v=surf.vertices.astype(np.float32), f=surf.faces.astype(np.uint32), patch=tri_patch,
                                node_ids=ids)
            q = m.quality()
            q.pop("per_element", None)
            return {"key": info["key"], "patches": patch_table(m), "summary": m.summary(), "quality": q, "surface": fn}
        j = st.jobs.submit(job, f"Mesh {s.get('name', sid)}", kind="mesh", resource="heavy", meta={"setup": sid, "project": p.path})
        return J({"job": j.to_dict()})

    @app.get("/api/setups/{sid}/mesh-surface")
    def setup_mesh_surface(sid: str, key: str):
        p = proj()
        s = p.get("setups", sid)
        fn = os.path.join(p.model_dir(s["model"]), "meshes", f"surface-{os.path.basename(key)}.npz")
        d = np.load(fn)
        return J({"positions": results.b64(d["v"]), "indices": results.b64(d["f"]), "face_patch": results.b64(d["patch"]),
                  "n_faces": int(len(d["f"]))})

    # ---------------------------------------------------------------- tube frames
    def _frame_materials_by_name(p, tubes):
        """Tubes may name a material by id or by its full name; store ids."""
        from ..materials import all_materials
        lib = all_materials(p.data["materials"])
        lib = lib if isinstance(lib, dict) else {m["id"]: m for m in lib}
        by_name = {str(m.get("name", "")).lower(): k for k, m in lib.items()}
        for t in tubes:
            m = str(t.get("material") or "").strip()
            if m and m not in lib and m.lower() in by_name:
                t["material"] = by_name[m.lower()]
        return tubes

    def _frame_report(p, s):
        from .sims.frame import _desc, frame_materials
        from ..structural.tubeframe import FrameError, check, stats
        params = sims.resolve_params(sims.get_type(s["type"]), s)
        d = _desc(s, params)
        try:
            c = check(d, need_analysis=False)
        except FrameError as e:
            return {"ok": False, "problem": str(e)}
        out = {**stats(c, frame_materials(p, c))}
        try:
            check(d)
            out["ok"], out["problem"] = not out["unknown_materials"], (
                f"unknown material: {', '.join(out['unknown_materials'])}" if out["unknown_materials"] else None)
        except FrameError as e:
            out["ok"], out["problem"] = False, str(e)
        return out

    @app.post("/api/setups/{sid}/frame")
    def setup_frame(sid: str, body: dict = Body(...)):
        """Replace parts of a setup's tube frame: joints, tubes, supports, loads, torsion_test. Lengths (joint x/y/z,
        tube od/wall) are in body["unit"] (m, cm, mm, in; default m). Returns the setup and the frame's check."""
        from ..structural.tubeframe import UNITS, check, empty
        p = proj()
        s = p.get("setups", sid)
        unit = body.get("unit") or "m"
        if unit not in UNITS:
            raise ValueError(f"unit must be one of {', '.join(UNITS)}")
        k = UNITS[unit]
        cur = {**empty(), **(s.get("frame") or {})}
        if "joints" in body:
            cur["joints"] = [{**j, **{a: float(j[a]) * k for a in "xyz" if j.get(a) is not None}} for j in body["joints"] or []]
        if "tubes" in body:
            cur["tubes"] = _frame_materials_by_name(p, [{**t, **{a: float(t[a]) * k for a in ("od", "wall") if t.get(a) is not None}}
                                                         for t in body["tubes"] or []])
        for key in ("supports", "loads", "torsion_test"):
            if key in body:
                cur[key] = body[key]
        cur = check(cur, need_analysis=False)  # 400 with the joint or tube to fix
        s = p.update("setups", sid, {"frame": {**cur, "__replace__": True}})
        return J({"setup": s, "check": _frame_report(p, s)})

    @app.get("/api/frame-template")
    def frame_template():
        """A generic five-bay space frame to start from (the tube-frame example's frame)."""
        from ..examples import space_frame
        return J(space_frame())

    @app.get("/api/setups/{sid}/frame/check")
    def setup_frame_check(sid: str):
        p = proj()
        return J(_frame_report(p, p.get("setups", sid)))

    @app.post("/api/setups/{sid}/frame/csv")
    def setup_frame_csv_import(sid: str, body: dict = Body(...)):
        """Read joints and/or tubes from CSV text (body: joints, tubes, unit for columns without one); each given list
        replaces the setup's. Fixed joints, loads and the torsion test on joints no longer in the frame are dropped
        (listed in notes); tubes that would end at missing joints refuse the import instead."""
        from ..structural.tubeframe import FrameError, TEST_JOINTS, check, empty, parse_csv
        p = proj()
        s = p.get("setups", sid)
        if not body.get("joints") and not body.get("tubes"):
            raise ValueError("give the text of a joints CSV, a tubes CSV, or both")
        cur = {**empty(), **(s.get("frame") or {})}
        notes, counts = [], {}
        for what in ("joints", "tubes"):
            if body.get(what):
                rows, n = parse_csv(str(body[what]), what, body.get("unit") or "mm")
                cur[what] = _frame_materials_by_name(p, rows) if what == "tubes" else rows
                notes += n
                counts[what] = len(rows)
        names = {j.get("name") for j in cur["joints"]}
        bad = [t.get("name") for t in cur["tubes"] if t.get("a") not in names or t.get("b") not in names]
        if bad:
            raise FrameError(f"{len(bad)} tube(s) end at joints that are not in the frame ({', '.join(map(str, bad[:5]))}"
                             f"{' ...' if len(bad) > 5 else ''}). Import the joints and tubes files together.")
        for key in ("supports", "loads"):
            kept = [x for x in cur.get(key) or [] if x.get("joint") in names]
            if len(kept) < len(cur.get(key) or []):
                notes.append(f"Removed {len(cur[key]) - len(kept)} {'fixed joint' if key == 'supports' else 'load'}(s) on joints "
                             "that are no longer in the frame.")
            cur[key] = kept
        tt = cur.get("torsion_test") or {}
        if tt and any(tt.get(x) and tt[x] not in names for x in TEST_JOINTS):
            cur["torsion_test"] = None
            notes.append("Cleared the torsion test: its joints are no longer in the frame.")
        cur = check(cur, need_analysis=False)
        s = p.update("setups", sid, {"frame": {**cur, "__replace__": True}})
        return J({"setup": s, "notes": notes, "counts": counts, "check": _frame_report(p, s)})

    @app.get("/api/setups/{sid}/frame/csv")
    def setup_frame_csv_export(sid: str, what: str = "joints", download: bool = False):
        from fastapi.responses import Response
        from ..structural.tubeframe import to_csv
        s = proj().get("setups", sid)
        text = to_csv(s.get("frame") or {}, what)
        name = "".join(c if c.isalnum() or c in "-_" else "-" for c in s.get("name", sid)).strip("-") or sid
        headers = {"Content-Disposition": f'attachment; filename="{name}-{what}.csv"'} if download else {}
        return Response(text, media_type="text/csv; charset=utf-8", headers=headers)

    # ---------------------------------------------------------------- runs
    def _run_file(rid, name):
        p = proj()
        fn = os.path.join(p.run_dir(rid), name)
        if not os.path.exists(fn):
            raise HTTPException(404, f"run {rid} has no {name}")
        return fn

    @app.get("/api/runs/{rid}")
    def run_get(rid: str):
        return J(proj().run_record(rid))

    @app.patch("/api/runs/{rid}")
    def run_patch(rid: str, body: dict = Body(...)):
        p = proj()
        return J(p.update_run(rid, **{k: v for k, v in body.items() if k in ("label", "notes", "pinned")}))

    @app.delete("/api/runs/{rid}")
    def run_delete(rid: str):
        proj().delete_run(rid)
        return J({"ok": True})

    @app.post("/api/runs/{rid}/resume")
    def run_resume(rid: str):
        p = proj()
        run = p.data["runs"][rid]
        if run.get("status") != "interrupted":
            raise HTTPException(409, "only interrupted runs can be resumed")
        setup = run.get("setup_snapshot") or p.get("setups", run["setup"])
        st_ = sims.get_type(setup["type"])
        p.update_run(rid, status="queued")

        def job(ctx):
            return sims.execute(p, setup, p.data["runs"][rid], ctx, st.settings, st.cache)
        j = st.jobs.submit(job, f"Resume {setup.get('name', rid)}", kind=setup["type"], resource=st_.resource,
                           meta={"run": rid, "project": p.path})
        return J({"job": j.to_dict()})

    @app.get("/api/runs/{rid}/surface")
    def run_surface(rid: str, fields: str | None = None):
        return J(results.surface_payload(_run_file(rid, "surface.npz"), fields.split(",") if fields else None))

    @app.get("/api/runs/{rid}/field")
    def run_field(rid: str):
        return J(results.grid_info(st.grid(rid)))

    @app.get("/api/runs/{rid}/slice")
    def run_slice(rid: str, axis: int = 1, position: float = 0.0, fields: str = "speed,cp"):
        g = st.grid(rid)
        return J(results.slice_payload(g, axis, position, [f for f in fields.split(",") if f in g.fields]))

    @app.post("/api/runs/{rid}/probe")
    def run_probe(rid: str, body: dict = Body(...)):
        g = st.grid(rid)
        pts = np.asarray(body["points"], float)
        names = body.get("fields") or list(g.fields)
        return J({"points": pts, "values": {n: g.sample(n, pts) for n in names if n in g.fields}})

    @app.get("/api/runs/{rid}/streamlines")
    def run_streamlines(rid: str, ny: int = 0, nz: int = 0):
        """The run's stored streamlines, or (with ny and nz) new ones from an ny x nz rake upstream of the bodies."""
        if ny > 0 and nz > 0:
            g = st.grid(rid)
            bb = g.body_bounds()
            if bb is not None and "ux" in g.fields:
                seeds = g.seed_rake(bb[0], bb[1], int(min(ny, 80)), int(min(nz, 60)))
                return J(results.streamlines_payload(g.streamlines(seeds)))
        return J(results.streamlines_payload(_run_file(rid, "streamlines.npz")))

    @app.post("/api/runs/{rid}/streamlines")
    def run_streamlines_custom(rid: str, body: dict = Body(...)):
        g = st.grid(rid)
        if "seeds" in body:
            seeds = np.asarray(body["seeds"], float)
        else:
            r = body["rake"]  # {"a": [x,y,z], "b": [x,y,z], "n": 20} line rake or {"lo","hi","ny","nz"} plane rake
            if "a" in r:
                seeds = np.linspace(r["a"], r["b"], int(r.get("n", 20)))
            else:
                seeds = g.seed_rake(r["lo"], r["hi"], int(r.get("ny", 14)), int(r.get("nz", 9)), r.get("upstream", 0.3))
        return J(results.streamlines_payload(g.streamlines(seeds, body.get("step_cells", 0.5), int(body.get("max_points", 2000)))))

    @app.get("/api/runs/{rid}/arrows")
    def run_arrows(rid: str, axis: int = -1, position: float = 0.0, spacing: float = 0.0, count: int = 2500):
        """Velocity arrows on the section plane (axis 0-2, grid frame) or, with axis -1, round the bodies."""
        g = st.grid(rid)
        if "ux" not in g.fields:
            raise ValueError("this run stored no velocity field")
        count = int(min(max(count, 50), 20000))
        d = g.plane_arrows(axis, position, spacing or None, count) if axis in (0, 1, 2) else g.volume_arrows(count)
        return J(results.arrows_payload(d))

    @app.get("/api/runs/{rid}/volume")
    def run_volume(rid: str, field: str = "speed", max_dim: int = 128):
        return J(results.volume_payload(st.grid(rid), field, min(max_dim, 256)))

    @app.get("/api/runs/{rid}/series")
    def run_series(rid: str):
        return FileResponse(_run_file(rid, "series.json"), media_type="application/json")

    @app.get("/api/runs/{rid}/frames")
    def run_frames(rid: str):
        d = np.load(_run_file(rid, "frames.npz"))
        T = d["T"].astype(np.float32)
        return J({"times": d["times"], "n_frames": int(T.shape[0]), "n_vertices": int(T.shape[1]), "data": results.b64(T.ravel()),
                  "range": [float(np.nanmin(T)), float(np.nanmax(T))]})

    @app.get("/api/runs/{rid}/report")
    def run_report(rid: str, compare_to: str | None = None, level: str = "beginner", download: bool = False):
        from .reporting import run_report as build
        html = build(proj(), rid, compare_to, level)
        headers = {"Content-Disposition": f'attachment; filename="veltr-report-{rid}.html"'} if download else {}
        return HTMLResponse(html, headers=headers)

    @app.get("/api/runs/{rid}/log")
    def run_log(rid: str, tail: int = 500):
        p = proj()
        jid = p.data["runs"].get(rid, {}).get("job")
        if jid and jid in st.jobs.jobs:
            return J({"log": list(st.jobs.jobs[jid].log)[-tail:]})
        return J({"log": []})

    @app.get("/api/compare")
    def compare_runs(a: str, b: str):
        p = proj()
        ra, rb = p.run_record(a), p.run_record(b)
        rows = compare.compare_metrics(ra.get("metrics", {}), rb.get("metrics", {}))
        out = {"a": {k: ra.get(k) for k in ("id", "setup_name", "type", "finished", "label")},
               "b": {k: rb.get(k) for k in ("id", "setup_name", "type", "finished", "label")},
               "rows": rows, "headline": compare.headline(rows)}
        if ra.get("type") != rb.get("type"):
            out["warning"] = "Different simulation types: compare like with like where possible."
        if (ra.get("preset") or "standard") != (rb.get("preset") or "standard"):
            out["warning"] = ("Runs used different quality presets; part of the difference may be numerical, "
                              "not a design change.")
        return J(out)

    @app.get("/api/compare/surface")
    def compare_surface(a: str, b: str, field: str = "cp"):
        """Pointwise difference when both runs share the surface mesh (same model revision)."""
        pa = results.surface_payload(_run_file(a, "surface.npz"), [field])
        pb = results.surface_payload(_run_file(b, "surface.npz"), [field])
        if [x["n_vertices"] for x in pa["parts"]] != [x["n_vertices"] for x in pb["parts"]]:
            raise HTTPException(409, "the two runs used different geometry; surface differences need the same mesh")
        import base64
        parts = []
        for xa, xb in zip(pa["parts"], pb["parts"]):
            va = np.frombuffer(base64.b64decode(xa["scalars"][field]), np.float32)
            vb = np.frombuffer(base64.b64decode(xb["scalars"][field]), np.float32)
            d = compare.compare_fields(va, vb)
            parts.append({**xb, "scalars": {f"delta_{field}": results.b64(d["delta"].astype(np.float32))},
                          "stats": {k: v for k, v in d.items() if k != "delta"}})
        return J({"parts": parts, "field": f"delta_{field}"})

    # ---------------------------------------------------------------- studies
    @app.post("/api/studies/{sid}/run")
    def study_run(sid: str):
        return J(st.submit_study(sid))

    @app.post("/api/studies/{sid}/apply/{record}")
    def study_apply(sid: str, record: int):
        return J(st.apply_study_design(sid, record))

    # ---------------------------------------------------------------- jobs
    @app.get("/api/jobs")
    def jobs_list():
        return J(st.jobs.list())

    @app.get("/api/jobs/{jid}")
    def job_get(jid: str, log: int = 200):
        j = st.jobs.jobs.get(jid)
        if not j:
            raise HTTPException(404, "job not found")
        d = j.to_dict(log)
        if j.status == "done" and isinstance(j.result, dict) and "metrics" not in j.result:
            d["result"] = j.result
        return J(d)

    @app.post("/api/jobs/{jid}/cancel")
    def job_cancel(jid: str):
        return J({"cancelled": st.jobs.cancel(jid)})

    # ---------------------------------------------------------------- driving simulator
    @app.get("/api/drive/devices")
    def drive_devices():
        from . import devices as DV
        svc = DV.service()
        return J({"available": svc.available, "error": svc.error, "sdl": svc.sdl_version, "devices": svc.devices(),
                  "controls": {"axes": list(DV.AXIS_CONTROLS), "buttons": list(DV.BUTTON_CONTROLS), "labels": DV.CONTROL_LABELS},
                  "settings": st.settings.get("drive", {})})

    @app.get("/api/drive/devices/raw")
    def drive_devices_raw():
        from . import devices as DV
        svc = DV.service()
        snap = svc.snapshot()
        bindings = st.settings.get("drive", {}).get("bindings") or {}
        return J({"raw": snap, "controls": DV.read_controls(snap, bindings), "calibration": svc.calibration_status()})

    @app.post("/api/drive/calibrate")
    def drive_calibrate(body: dict = Body(...)):
        """Bind a control: ``start`` records the devices at rest, the user moves the control (or presses the button),
        ``finish`` binds the axis or button that moved and saves it; ``cancel`` stops without saving."""
        from . import devices as DV
        svc = DV.service()
        action, control = body.get("action", "start"), body.get("control")
        if action == "start":
            if not svc.available:
                raise HTTPException(409, svc.error or "no input devices")
            svc.start_calibration(control)
            return J({"started": control})
        if action == "status":
            return J(svc.calibration_status() or {})
        if action == "cancel":
            svc.finish_calibration()
            return J({"cancelled": True})
        res = svc.finish_calibration()
        if res is None:
            raise HTTPException(422, "nothing moved: move the control through its whole travel (or press the button) and try again")
        st.update_settings({"drive": {"bindings": {control: res}}})
        return J({"binding": res, "settings": st.settings.get("drive", {})})

    @app.post("/api/drive/unbind")
    def drive_unbind(body: dict = Body(...)):
        b = dict(st.settings.get("drive", {}).get("bindings") or {})
        b.pop(body.get("control"), None)
        s2 = dict(st.settings)
        s2["drive"] = {**s2.get("drive", {}), "bindings": b}
        from . import paths as _paths
        st.settings = _paths.save_settings(s2)
        return J(st.settings.get("drive", {}))

    @app.post("/api/drive/ffb-test")
    def drive_ffb_test(body: dict = Body(...)):
        from . import devices as DV
        lvl = max(-1.0, min(1.0, float(body.get("level", 0.3))))
        DV.service().test_force(body["device"], -lvl if (st.settings.get("drive", {}).get("ffb") or {}).get("invert") else lvl,
                                float(body.get("seconds", 0.6)))
        return J({"ok": True})

    @app.get("/api/drive/laps")
    def drive_laps():
        from . import drive as DRV
        return J(DRV.list_laps(proj()))

    @app.get("/api/drive/laps/{lid}")
    def drive_lap(lid: str):
        from . import drive as DRV
        try:
            return J(DRV.load_lap(proj(), lid))
        except (OSError, ValueError):
            raise HTTPException(404, "lap not found") from None

    @app.get("/api/runs/{rid}/driver-lap")
    def run_driver_lap(rid: str, case: int = 0, skill: str = "optimal", repeat: int = 0, lap: str = "best"):
        from . import drive as DRV
        try:
            return J(DRV.run_lap(proj(), rid, case, skill, repeat, lap))
        except (OSError, ValueError, KeyError) as e:
            raise HTTPException(404, str(e)) from None

    @app.delete("/api/drive/laps/{lid}")
    def drive_lap_delete(lid: str):
        from . import drive as DRV
        try:
            DRV.delete_lap(proj(), lid)
        except ValueError:
            raise HTTPException(404, "lap not found") from None
        return J({"deleted": lid})

    @app.websocket("/api/drive/ws")
    async def drive_ws(ws: WebSocket):
        host = host_only(ws.headers.get("host") or "")
        tok = ws.query_params.get("token") or ws.cookies.get("veltr_token")
        if (require_token and tok != st.token) or (host not in LOCAL_HOSTS and host != "testserver"):
            await ws.close(code=4401)
            return
        await ws.accept()
        from . import drive as DRV
        await DRV.serve(ws, st)

    # ---------------------------------------------------------------- events
    @app.websocket("/api/events")
    async def events(ws: WebSocket):
        host = host_only(ws.headers.get("host") or "")
        tok = ws.query_params.get("token") or ws.cookies.get("veltr_token")
        if (require_token and tok != st.token) or (host not in LOCAL_HOSTS and host != "testserver"):
            await ws.close(code=4401)
            return
        await ws.accept()
        q = st.jobs.subscribe()
        try:
            await ws.send_text(json.dumps(jsonable({"type": "hello", "jobs": st.jobs.list(),
                                                    "project": st.project.overview() if st.project else None})))
            loop = asyncio.get_running_loop()
            while True:
                try:
                    ev = await loop.run_in_executor(None, _get, q, 1.0)
                except queue.Empty:
                    await ws.send_text('{"type":"ping"}')
                    continue
                batch = [ev]
                while len(batch) < 200:
                    try:
                        batch.append(q.get_nowait())
                    except queue.Empty:
                        break
                await ws.send_text(json.dumps(jsonable({"type": "batch", "events": batch})))
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            st.jobs.unsubscribe(q)

    # ---------------------------------------------------------------- UI
    if os.path.isdir(WEB_DIST) and os.path.exists(os.path.join(WEB_DIST, "index.html")):
        assets = os.path.join(WEB_DIST, "assets")
        if os.path.isdir(assets):
            app.mount("/assets", StaticFiles(directory=assets), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str = ""):
            if path == "api" or path.startswith("api/"):
                raise HTTPException(404, "unknown API route")
            fn = os.path.join(WEB_DIST, path)
            if path and os.path.isfile(fn) and os.path.realpath(fn).startswith(os.path.realpath(WEB_DIST)):
                return FileResponse(fn)
            return FileResponse(os.path.join(WEB_DIST, "index.html"), headers={"Cache-Control": "no-store"})
    else:
        @app.get("/", include_in_schema=False)
        def placeholder():
            return HTMLResponse("<!doctype html><title>Veltr</title><body style='font-family:system-ui;background:#111;color:#ddd;"
                                "padding:40px'><h1 style='font-weight:600'>Veltr API is running</h1><p>The web UI has not been built. "
                                "Run <code>npm install && npm run build</code> in <code>frontend/</code>.</p></body>")

    return app


def _track_s_z(t):
    """Arc length and height of a track's points (closed tracks repeat the first point at the end)."""
    x, y, z = t.x, t.y, t.z
    if t.closed:
        x, y, z = (np.append(a, a[0]) for a in (x, y, z))
    return np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))]), z


def _get(q: queue.Queue, timeout: float):
    return q.get(timeout=timeout)
