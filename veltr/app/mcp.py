"""Model Context Protocol (MCP) server, so Claude can use Veltr: ``veltr mcp`` (``veltr-cli mcp`` in the installed app).

Claude Desktop, Claude Code and other MCP clients start this program and talk to it over stdin and stdout
(JSON-RPC 2.0, one message per line; protocol revisions 2024-11-05 to 2025-11-25). Every tool calls Veltr's own
local API, so Claude works with the same projects, solvers and results as the app:

* when the Veltr app (or ``veltr serve``) is open, the tools use it: Claude's setups and runs show up in the window
  as they happen, and Claude works on the project that is open there;
* otherwise this program starts Veltr's engine itself, without a window, on 127.0.0.1.

The app makes itself findable through ``session.json`` in Veltr's per-user data folder (its port and session token,
readable only by this user), written while it runs and removed when it quits.

Nothing here computes a result. Every number Claude gets comes from a run of one of Veltr's solvers, together with
that solver's validation status, fidelity note and assumptions.
"""
from __future__ import annotations

import concurrent.futures
import glob
import json
import math
import os
import shutil
import sys
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request

from .. import __version__
from . import paths

PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")  # newest first
KINDS = ("models", "environments", "setups", "vehicles", "tracks", "studies", "materials", "notes")
FINISHED = ("done", "partial", "failed", "cancelled", "interrupted")

INSTRUCTIONS = """\
Veltr is an engineering simulation app on this computer: CFD (OpenFOAM, lattice-Boltzmann, vortex lattice), \
structural and thermal FEM, vehicle dynamics, lap simulation and automated driver tests (built-in tracks include \
the measured Nurburgring Nordschleife). These tools drive its real solvers.

Rules for results:
- Report only numbers a tool returned, with their units. Never estimate, extrapolate or fill in a result yourself; \
if something was not computed, say so and offer to run it.
- With each result, say which solver produced it, its validation status ('validated' or 'experimental') and its \
fidelity note, and mention assumptions that matter for the question.
- Veltr's results are engineering estimates, not a safety certification. Say so when a result bears on safety.

Typical flow: status -> list_projects / open_project or create_project -> get_project -> (import_model, create_vehicle \
or create_entity for a setup) -> estimate_run -> run_setup -> get_run (compare_runs, save_report).
Runs can take from seconds to hours. run_setup waits a little, then returns while the run continues; call wait_for_run \
to keep waiting. To learn the shape of a setup, read an existing one with get_entity or start from an example project.
When the Veltr app is open, these tools work in it and the user sees every change there. Without the app, runs stop \
when this connection closes, so suggest opening Veltr for long runs."""


# ----------------------------------------------------------------------------- the app's session file
def session_path() -> str:
    return os.path.join(paths.data_dir(), "session.json")


def publish_session(port: int, token: str, kind: str) -> None:
    """Let MCP servers started by Claude find this app (removed again by clear_session)."""
    data = {"pid": os.getpid(), "port": int(port), "token": token, "version": __version__, "kind": kind,
            "started": time.time()}
    fn = session_path()
    tmp = f"{fn}.{os.getpid()}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)  # only this user may read the token
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.replace(tmp, fn)


def clear_session() -> None:
    fn = session_path()
    try:
        with open(fn, encoding="utf-8") as f:
            if json.load(f).get("pid") != os.getpid():
                return  # another Veltr window published it
        os.remove(fn)
    except (OSError, ValueError):
        pass


def read_session() -> dict | None:
    try:
        with open(session_path(), encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) and d.get("port") and d.get("token") else None


# ----------------------------------------------------------------------------- talking to Veltr
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # 127.0.0.1 never goes through a proxy


class ToolError(Exception):
    """A failure Claude should read and act on: returned as the tool's result with isError, not as a protocol error."""


def _http(base: str, token: str, method: str, path: str, body=None, query: dict | None = None, timeout: float = 60.0,
          raw: bool = False):
    url = base + path
    if query:
        url += "?" + urllib.parse.urlencode({k: v for k, v in query.items() if v is not None})
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"X-Veltr-Token": token, "Content-Type": "application/json"})
    try:
        with _OPENER.open(req, timeout=timeout) as r:
            payload = r.read()
    except urllib.error.HTTPError as e:
        text = e.read().decode("utf-8", "replace")
        try:
            text = json.loads(text).get("detail", text)
        except (ValueError, AttributeError):
            pass
        raise ToolError(str(text)) from None
    except TimeoutError:
        raise ToolError(f"Veltr did not answer within {timeout:.0f} s ({method} {path})") from None
    if raw:
        return payload.decode("utf-8")
    return json.loads(payload) if payload else None


class Engine:
    """The Veltr the tools talk to: the open app if there is one, else an engine started here without a window."""

    def __init__(self, use_app: bool = True):
        self.use_app = use_app
        self.lock = threading.RLock()
        self.mode: str | None = None  # "app" or "background"
        self.base = self.token = None
        self._app_key = None
        self._own = None  # (uvicorn server, AppState) when the engine runs in this process
        self.notices: list[str] = []

    def _probe(self, port: int, token: str) -> bool:
        try:
            _http(f"http://127.0.0.1:{port}", token, "GET", "/api/jobs", timeout=3)
            return True
        except (ToolError, OSError):
            return False

    def _own_busy(self) -> bool:
        if not self._own:
            return False
        return any(j.status in ("queued", "running") for j in list(self._own[1].jobs.jobs.values()))

    def _stop_own(self) -> None:
        from ..__main__ import _stop
        server, st = self._own
        self._own = None
        try:
            st.close_project()
        except Exception:  # noqa: BLE001 - closing is best effort; shutdown saves and releases the rest
            pass
        _stop(server, st)

    def connect(self) -> tuple[str, str]:
        with self.lock:
            s = read_session() if self.use_app else None
            if s and s.get("pid") != os.getpid():
                key = (int(s["port"]), str(s["token"]))
                if self.mode == "app" and key == self._app_key:
                    return self.base, self.token
                if self._own_busy():
                    pass  # finish this connection's runs in its own engine first
                elif self._probe(*key):
                    if self._own:
                        self._stop_own()
                        self.notices.append("The Veltr app is open now, so these tools work in it from here on. "
                                            "Its open project may differ from before: check with get_project.")
                    self.mode, self._app_key = "app", key
                    self.base, self.token = f"http://127.0.0.1:{key[0]}", key[1]
                    return self.base, self.token
            if self.mode == "app":
                self.notices.append("The Veltr app was closed. Veltr now runs without a window for this connection, "
                                    "with no project open: open one again.")
            if self._own is None:
                from ..__main__ import start_server
                server, url, st = start_server(0)
                self._own = (server, st)
            self.mode, self._app_key = "background", None
            self.base, self.token = f"http://127.0.0.1:{self._own[0].config.port}", self._own[1].token
            return self.base, self.token

    def api(self, method: str, path: str, body=None, query: dict | None = None, timeout: float = 60.0, raw: bool = False):
        for attempt in (0, 1):
            base, token = self.connect()
            try:
                return _http(base, token, method, path, body, query, timeout, raw)
            except urllib.error.URLError as e:  # not answering at all (HTTP errors are ToolErrors)
                with self.lock:
                    if self.mode == "app" and attempt == 0:
                        self.mode = self._app_key = None
                        continue
                raise ToolError(f"Veltr is not reachable: {e.reason}") from None
            except ConnectionError as e:
                with self.lock:
                    if self.mode == "app" and attempt == 0:
                        self.mode = self._app_key = None
                        continue
                raise ToolError(f"Veltr is not reachable: {e}") from None

    def describe(self) -> str:
        if self.mode == "app":
            return "the open Veltr app (changes and runs show in its window)"
        return ("Veltr's engine, started by this connection without a window (open the Veltr app to watch; "
                "runs stop when this connection closes)")

    def take_notices(self) -> list[str]:
        with self.lock:
            out, self.notices = self.notices, []
            return out

    def shutdown(self) -> None:
        with self.lock:
            if self._own:
                self._stop_own()


# ----------------------------------------------------------------------------- output helpers
def _round(x):
    """Floats to 6 significant figures, recursively: results stay exact enough and cost fewer tokens."""
    if isinstance(x, float):
        if not math.isfinite(x):
            return str(x)
        return float(f"{x:.6g}")
    if isinstance(x, dict):
        return {k: _round(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_round(v) for v in x]
    return x


def _shorten(x, max_list: int = 40, depth: int = 0):
    """Long numeric arrays (track points, curves) become a short note, so entities stay readable."""
    if isinstance(x, dict):
        return {k: _shorten(v, max_list, depth + 1) for k, v in x.items()}
    if isinstance(x, list):
        if len(x) > max_list and all(isinstance(v, (int, float)) or v is None for v in x[:50]):
            nums = [v for v in x if isinstance(v, (int, float))]
            return f"[{len(x)} values, {min(nums):.6g} to {max(nums):.6g}]" if nums else f"[{len(x)} values]"
        if len(x) > 4 * max_list:
            return [_shorten(v, max_list, depth + 1) for v in x[:max_list]] + [f"... {len(x) - max_list} more"]
        return [_shorten(v, max_list, depth + 1) for v in x]
    return x


def _overview(ov: dict) -> dict:
    return {"name": ov.get("name"), "path": ov.get("path"), "description": ov.get("description") or None,
            "modified": ov.get("modified"), "unsaved_changes": ov.get("dirty"), "counts": ov.get("counts")}


def _run_brief(r: dict) -> dict:
    out = {k: r.get(k) for k in ("id", "setup", "setup_name", "type", "status", "label", "preset", "finished", "duration_s")}
    if r.get("stale"):
        out["stale"] = True  # inputs changed since this run
    if r.get("headline"):
        out["headline"] = r["headline"]
    return {k: v for k, v in out.items() if v not in (None, "")}


def _project_summary(ps: dict, runs_limit: int = 15) -> dict:
    out = {"project": _overview(ps["overview"])}
    out["models"] = []
    for m in ps.get("models", {}).values():
        roles: dict = {}
        for c in m.get("components", []):
            roles[c.get("role") or "none"] = roles.get(c.get("role") or "none", 0) + 1
        out["models"].append({"id": m["id"], "name": m.get("name"), "revision": m.get("revision"),
                              "parts": len(m.get("components", [])), "parts_by_role": roles})
    out["environments"] = [{"id": e["id"], "name": e.get("name"), "instances": len(e.get("instances", []))}
                           for e in ps.get("environments", {}).values()]
    out["vehicles"] = [{"id": v["id"], "name": v.get("name")} for v in ps.get("vehicles", {}).values()]
    out["tracks"] = [{"id": t["id"], "name": t.get("name"), "kind": t.get("kind", "points")} for t in ps.get("tracks", {}).values()]
    out["setups"] = [{"id": s["id"], "name": s.get("name"), "type": s.get("type"), "preset": s.get("preset"),
                      **{k: s[k] for k in ("model", "environment", "vehicle", "track") if s.get(k)}}
                     for s in ps.get("setups", {}).values()]
    out["studies"] = [{"id": s["id"], "name": s.get("name"), "setup": s.get("setup"), "status": s.get("status")}
                      for s in ps.get("studies", {}).values()]
    out["materials"] = [{"id": m["id"], "name": m.get("name")} for m in ps.get("materials", {}).values()]
    runs = sorted(ps.get("runs", {}).values(), key=lambda r: r.get("created") or r.get("started") or "", reverse=True)
    out["runs"] = [_run_brief(r) for r in runs[:runs_limit]]
    if len(runs) > runs_limit:
        out["runs_not_listed"] = len(runs) - runs_limit
    return out


def _series_of(c) -> list:
    return [x for x in (c.get("series") or []) if isinstance(x, dict)] if isinstance(c, dict) else []


def _chart_list(charts) -> list:
    out = []
    for k, c in (charts or {}).items():
        ser = _series_of(c)
        out.append({"name": k, "title": c.get("title", k) if isinstance(c, dict) else k,
                    "series": [x.get("name") for x in ser], "points": max((len(x.get("y") or []) for x in ser), default=0)})
    return out


def _decimate(x: list, y: list, max_points: int) -> tuple[list, list]:
    """At most max_points points, keeping each bucket's lowest and highest value (so peaks and dips survive)."""
    n = len(y)
    if n <= max_points:
        return x, y
    buckets = max(1, max_points // 2)
    keep = set()
    for b in range(buckets):
        i0, i1 = b * n // buckets, (b + 1) * n // buckets
        idx = [i for i in range(i0, i1) if isinstance(y[i], (int, float))]
        if idx:
            keep.add(min(idx, key=lambda i: y[i]))
            keep.add(max(idx, key=lambda i: y[i]))
    keep.update((0, n - 1))
    order = sorted(keep)
    return [x[i] for i in order] if len(x) == n else x, [y[i] for i in order]


def _chart_data(charts: dict, name: str, max_points: int = 200) -> dict:
    if name not in (charts or {}):
        raise ToolError(f"no chart '{name}'. Charts: {', '.join(charts or {}) or 'none'}")
    c = charts[name]
    if not isinstance(c, dict) or not _series_of(c):
        return {"name": name, "data": _shorten(c)}
    out = {"name": name, **{k: c[k] for k in ("title", "x_label", "y_label", "kind") if k in c}, "series": []}
    for ser in _series_of(c):
        x, y = list(ser.get("x") or []), list(ser.get("y") or [])
        nums = [(v, i) for i, v in enumerate(y) if isinstance(v, (int, float)) and math.isfinite(v)]
        row = {"name": ser.get("name"), "points": len(y)}
        if nums:
            lo, hi = min(nums), max(nums)
            row.update({"min": lo[0], "max": hi[0]})
            if len(x) == len(y):
                row.update({"min_at_x": x[lo[1]], "max_at_x": x[hi[1]]})
        dx, dy = _decimate(x, y, max_points // max(1, len(_series_of(c))))
        row.update({"x": dx, "y": dy})
        if len(dy) < len(y):
            row["note"] = f"{len(dy)} of {len(y)} points: each stretch's lowest and highest value"
        out["series"].append(row)
    return _round(out)


def _run_summary(rec: dict, chart: str | None = None, include_params: bool = False) -> dict:
    out = _run_brief(rec)
    for k in ("started", "cached_from", "error"):
        if rec.get(k):
            out[k] = rec[k]
    out["solver"] = rec.get("solver")
    out["validation_status"] = rec.get("sim_status")
    out["validation"] = rec.get("validation")
    out["fidelity_note"] = rec.get("fidelity_note")
    out["assumptions"] = rec.get("assumptions") or []
    if rec.get("checks"):
        out["checks"] = [{k: c.get(k) for k in ("name", "ok", "value", "limit")} for c in rec["checks"]]
    if rec.get("notes"):
        out["notes"] = list(rec["notes"])  # e.g. a peak on a sharp inside corner, or the solver used
    metrics = []
    for k, m in (rec.get("metrics") or {}).items():
        if not isinstance(m, dict):
            continue
        row = {"name": k, "label": m.get("label") or k, "value": m.get("value"), "unit": m.get("unit") or ""}
        if m.get("uncertainty") is not None:
            row["uncertainty"] = m["uncertainty"]
        if m.get("basis"):
            row["basis"] = m["basis"]
        if m.get("verified") is False:
            row["verified"] = False
        metrics.append(row)
    out["metrics"] = metrics
    out["insights"] = [{k: i.get(k) for k in ("severity", "title", "summary", "detail")} |
                       ({"suggestions": [s.get("action") for s in i.get("suggestions") or [] if s.get("action")]}
                        if i.get("suggestions") else {})
                       for i in rec.get("insights") or []]
    if rec.get("summary") and isinstance(rec["summary"], dict):
        out["summary"] = _shorten(rec["summary"], 12)
    charts = rec.get("charts") or {}
    if charts:
        out["charts"] = _chart_list(charts)
    if chart:
        out["chart"] = _chart_data(charts, chart)
    if include_params:
        out["params"] = rec.get("params")
        out["estimate"] = rec.get("estimate")
    out["note"] = "Simulation estimate from the solver above; not a safety certification."
    return _round({k: v for k, v in out.items() if v not in (None, "", [])})


# ----------------------------------------------------------------------------- tools
class Ctx:
    def __init__(self, engine: Engine, progress=None, cancelled: threading.Event | None = None):
        self.engine = engine
        self._progress = progress
        self.cancel = cancelled or threading.Event()

    def progress(self, frac: float, message: str | None = None) -> None:
        if self._progress:
            self._progress(frac, message)


class Tool:
    def __init__(self, name, title, description, properties, required, fn, read_only=False, destructive=False,
                 idempotent=False):
        self.name, self.title, self.description, self.fn = name, title, description, fn
        self.schema = {"type": "object", "properties": properties, "required": list(required)}
        self.annotations = {"title": title, "readOnlyHint": read_only, "destructiveHint": destructive,
                            "idempotentHint": idempotent or read_only, "openWorldHint": False}

    def spec(self) -> dict:
        return {"name": self.name, "title": self.title, "description": self.description, "inputSchema": self.schema,
                "annotations": self.annotations}

    def check(self, args: dict) -> dict:
        props = self.schema["properties"]
        unknown = sorted(set(args) - set(props))
        if unknown:
            raise ToolError(f"unknown argument(s) {', '.join(unknown)}; {self.name} takes {', '.join(props) or 'none'}")
        missing = [k for k in self.schema["required"] if args.get(k) in (None, "")]
        if missing:
            raise ToolError(f"missing argument(s): {', '.join(missing)}")
        types = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list, "object": dict}
        for k, v in args.items():
            p = props[k]
            t = types.get(p.get("type"))
            if v is not None and t and (not isinstance(v, t) or (p.get("type") in ("integer", "number") and isinstance(v, bool))):
                raise ToolError(f"{k} must be a {p['type']}")
            if v is not None and "enum" in p and v not in p["enum"]:
                raise ToolError(f"{k} must be one of {', '.join(map(str, p['enum']))}")
        return args


TOOLS: dict[str, Tool] = {}

S = {"type": "string"}
WAIT = {"type": "integer", "minimum": 0, "maximum": 600,
        "description": "Seconds to wait for the run to finish before returning (default 40). Keep it under about 50 "
                       "unless your client allows long tool calls; call wait_for_run to keep waiting."}


def tool(name, title, description, properties=None, required=(), **kw):
    def deco(fn):
        TOOLS[name] = Tool(name, title, description, properties or {}, required, fn, **kw)
        return fn
    return deco


def _desc(text: str, **extra) -> dict:
    return {"type": "string", "description": text, **extra}


@tool("status", "Veltr status",
      "What Veltr is connected to (the open app, or an engine without a window), the open project, running jobs, "
      "the computer and which solvers are installed. Call this first.", read_only=True)
def t_status(ctx: Ctx, a: dict):
    e = ctx.engine
    si = e.api("GET", "/api/system")
    ps = e.api("GET", "/api/project", query={"optional": 1})
    jobs = e.api("GET", "/api/jobs")
    mem = si.get("memory") or {}
    solvers = {k: {kk: vv for kk, vv in v.items() if kk in ("available", "version", "reason", "mode")}
               for k, v in (si.get("solvers") or {}).items() if isinstance(v, dict)}
    out = {"veltr_version": si.get("veltr"), "connected_to": e.describe(),
           "open_project": _overview(ps["overview"]) if ps else None,
           "running_jobs": [{k: j.get(k) for k in ("id", "title", "status", "progress", "message", "eta_s")}
                            for j in jobs if j.get("status") in ("queued", "running")],
           "computer": {"os": si.get("os"), "cpu": si.get("cpu"), "cores": si.get("logical_cores"),
                        "memory_gb": round((mem.get("total") or 0) / 1e9, 1), "gpus": si.get("gpus")},
           "solvers": solvers}
    if not ps:
        out["next"] = "No project is open: use list_projects, then open_project or create_project."
    return out


@tool("list_projects", "List projects",
      "Recently opened Veltr projects, the projects folder, and the example projects create_project can make.",
      read_only=True)
def t_list_projects(ctx: Ctx, a: dict):
    r = ctx.engine.api("GET", "/api/projects/recent")
    ex = ctx.engine.api("GET", "/api/examples")
    return {"recent": r.get("recent", []), "projects_folder": r.get("projects_dir"),
            "examples": [{"id": x["id"], "title": x.get("title"), "description": x.get("description")} for x in ex]}


@tool("open_project", "Open a project",
      "Open a Veltr project folder (as listed by list_projects). In the app, this replaces the project open there.",
      {"path": _desc("Project folder (or its project.json)"),
       "force": {"type": "boolean", "description": "Open even if Veltr says the project is open elsewhere. Only with "
                                                   "the user's agreement: two programs writing one project can lose work."}},
      ["path"])
def t_open_project(ctx: Ctx, a: dict):
    ps = ctx.engine.api("POST", "/api/projects/open", {"path": a["path"], "force": bool(a.get("force"))})
    return _project_summary(ps)


@tool("create_project", "Create a project",
      "Create a new, empty project, or one of the example projects (with models, setups and reference results to "
      "compare against). Either name or example is needed. It opens straight away.",
      {"name": _desc("Name of a new empty project"), "description": S,
       "example": _desc("Example id from list_projects, e.g. concept-gt, ahmed-body, drafting, beam, brake-disc"),
       "folder": _desc("Parent folder (default: Veltr's projects folder)")})
def t_create_project(ctx: Ctx, a: dict):
    if a.get("example"):
        ps = ctx.engine.api("POST", f"/api/examples/{urllib.parse.quote(a['example'])}", {"folder": a.get("folder")})
    elif a.get("name"):
        ps = ctx.engine.api("POST", "/api/projects", {"name": a["name"], "folder": a.get("folder"),
                                                       "description": a.get("description", "")})
    else:
        raise ToolError("give a name for a new project, or an example id")
    return _project_summary(ps)


@tool("get_project", "Project contents",
      "The open project: its models, environments, setups, vehicles, tracks, studies, materials and latest runs.",
      {"runs_limit": {"type": "integer", "minimum": 0, "maximum": 500, "description": "How many recent runs to list (default 15)"}},
      read_only=True)
def t_get_project(ctx: Ctx, a: dict):
    return _project_summary(ctx.engine.api("GET", "/api/project"), int(a.get("runs_limit") or 15))


@tool("save_project", "Save the project",
      "Save the open project now (Veltr also saves automatically). With a message, it records a named revision the "
      "user can go back to: do that before large changes.",
      {"message": _desc("Revision message, e.g. 'Before stiffer rear springs'")}, idempotent=True)
def t_save_project(ctx: Ctx, a: dict):
    return ctx.engine.api("POST", "/api/project/save", {"message": a.get("message") or ""})


@tool("list_simulation_types", "Simulation types",
      "The kinds of simulation Veltr runs, what each needs (model, environment, vehicle, track), its solver, "
      "validation status and quality presets. Give a type id for its full parameter list.",
      {"type": _desc("A type id, e.g. vehicle.lapsim, aero.openfoam, structural.static")}, read_only=True)
def t_sim_types(ctx: Ctx, a: dict):
    types = ctx.engine.api("GET", "/api/sim-types")
    if a.get("type"):
        hit = [t for t in types if t["id"] == a["type"]]
        if not hit:
            raise ToolError(f"unknown type '{a['type']}'. Types: {', '.join(t['id'] for t in types)}")
        t = hit[0]
        params = [{k: p.get(k) for k in ("name", "label", "unit", "kind", "default", "min", "max", "options", "help", "group", "advanced")
                   if p.get(k) not in (None, "", [])} for p in t.get("params", [])]
        return {**{k: t.get(k) for k in ("id", "name", "category", "description", "needs", "solver", "status",
                                          "validation", "available", "unavailable_reason", "presets", "preset_notes")},
                "params": params,
                "setup_shape": "Create a setup with create_entity kind=setups and data {name, type, preset, params: {...}} "
                               "plus the ids it needs: model, environment, vehicle or track (built-in tracks by name, e.g. "
                               "'nordschleife'). Structural and thermal setups also take supports and loads with surface "
                               "selections: read an example project's setup with get_entity for their exact shape. Load types: force "
                               "(value [Fx, Fy, Fz] N, total over the faces), pressure (value Pa), moment (value N·m), "
                               "remote_force (value [Fx, Fy, Fz] N acting at point [x, y, z] m, carried by the faces) and "
                               "acceleration (value m/s², the whole part). Wing setups (aero.vlm) take wings: [{name, span, chord (m), "
                               "airfoil (NACA 4-digit), incidence_deg, height (m), x_le (m), inverted}]. Tube frames "
                               "(structural.frame) take joints, tubes, fixed joints, loads and a torsion test through "
                               "set_tube_frame or import_frame_csv."}
    return [{k: t.get(k) for k in ("id", "name", "category", "needs", "solver", "status", "available", "unavailable_reason")}
            | {"presets": list((t.get("presets") or {}).keys())} for t in types]


@tool("list_library", "Built-in library",
      "Veltr's built-in vehicle templates, tracks (handling, nordschleife, oval, skidpad), materials, part roles for "
      "vehicle models, or example projects.",
      {"what": {"type": "string", "enum": ["vehicle_templates", "tracks", "materials", "part_roles", "examples"]}},
      ["what"], read_only=True)
def t_library(ctx: Ctx, a: dict):
    e, what = ctx.engine, a["what"]
    if what == "vehicle_templates":
        return e.api("GET", "/api/vehicles/templates")["templates"]
    if what == "tracks":
        return [{"id": k, "name": t.get("name"), "length_m": t.get("length_m"), "closed": t.get("closed"),
                 "width_m": t.get("width") if isinstance(t.get("width"), (int, float)) else None}
                for k, t in e.api("GET", "/api/tracks/builtin").items()]
    if what == "materials":
        m = e.api("GET", "/api/materials")
        keys = ("id", "name", "category", "density", "E", "nu", "yield", "uts", "k", "cp", "alpha")
        solids = m.get("solids", {})
        solids = solids.values() if isinstance(solids, dict) else solids
        fluids = m.get("fluids", {})
        fluids = fluids.values() if isinstance(fluids, dict) else fluids
        return {"solids": [{k: s.get(k) for k in keys if s.get(k) is not None} for s in solids],
                "fluids": [{k: f.get(k) for k in ("id", "name", "density", "viscosity", "mu", "nu") if f.get(k) is not None}
                           for f in fluids],
                "units": "SI: density kg/m3, E/yield/uts Pa, k W/(m K), cp J/(kg K), alpha 1/K"}
    if what == "part_roles":
        c = e.api("GET", "/api/vehicle-components")
        return [{k: x.get(k) for k in ("id", "label", "category", "role", "positions")} for x in c.get("kinds", [])]
    return e.api("GET", "/api/examples")


@tool("get_entity", "Read an item",
      "Read one item of the open project in full: a setup (all its parameters, supports, loads), vehicle (every "
      "parameter), track, environment, model, study, material or note.",
      {"kind": {"type": "string", "enum": list(KINDS)}, "id": S,
       "full": {"type": "boolean", "description": "Include long numeric arrays in full (default: summarised)"}},
      ["kind", "id"], read_only=True)
def t_get_entity(ctx: Ctx, a: dict):
    ps = ctx.engine.api("GET", "/api/project")
    items = ps.get(a["kind"], {})
    if a["id"] not in items:
        names = ", ".join(f"{k} ({v.get('name')})" for k, v in items.items()) or "none"
        raise ToolError(f"no {a['kind'][:-1]} '{a['id']}'. {a['kind'].title()}: {names}")
    obj = items[a["id"]]
    return obj if a.get("full") else _shorten(obj)


@tool("create_entity", "Create an item",
      "Add a setup, environment, track, study, material or note to the open project. For vehicles use create_vehicle; "
      "for models, import_model. Returns the new item with its id.",
      {"kind": {"type": "string", "enum": [k for k in KINDS if k not in ("models", "vehicles")]},
       "data": {"type": "object", "description": "The item, e.g. a setup: {name, type, preset, params, vehicle, track}"}},
      ["kind", "data"])
def t_create_entity(ctx: Ctx, a: dict):
    return _shorten(ctx.engine.api("POST", f"/api/entities/{a['kind']}", a["data"]))


@tool("update_entity", "Change an item",
      "Change part of an item: the changes are merged into it (nested objects merge, lists and values are replaced). "
      "Setups whose inputs change mark their earlier runs as stale.",
      {"kind": {"type": "string", "enum": list(KINDS)}, "id": S,
       "changes": {"type": "object", "description": "Fields to change, e.g. {\"params\": {\"speed_kmh\": 160}}"}},
      ["kind", "id", "changes"])
def t_update_entity(ctx: Ctx, a: dict):
    return _shorten(ctx.engine.api("PATCH", f"/api/entities/{a['kind']}/{urllib.parse.quote(a['id'])}", a["changes"]))


@tool("duplicate_entity", "Duplicate an item",
      "Copy a setup, vehicle, track, environment, study or material, e.g. to try a variant without losing the original.",
      {"kind": {"type": "string", "enum": [k for k in KINDS if k != "models"]}, "id": S, "name": _desc("Name of the copy")},
      ["kind", "id"])
def t_duplicate_entity(ctx: Ctx, a: dict):
    return _shorten(ctx.engine.api("POST", f"/api/entities/{a['kind']}/{urllib.parse.quote(a['id'])}/duplicate",
                                   {"name": a.get("name")}))


@tool("delete_entity", "Delete an item",
      "Delete an item from the open project. Refuses when other items use it unless even_if_used is true. "
      "Ask the user first.",
      {"kind": {"type": "string", "enum": list(KINDS)}, "id": S,
       "even_if_used": {"type": "boolean", "description": "Delete although setups or environments use it"}},
      ["kind", "id"], destructive=True)
def t_delete_entity(ctx: Ctx, a: dict):
    e, path = ctx.engine, f"/api/entities/{a['kind']}/{urllib.parse.quote(a['id'])}"
    deps = e.api("GET", f"{path}/dependents").get("dependents") or []
    if deps and not a.get("even_if_used"):
        raise ToolError(f"{a['id']} is used by {json.dumps(deps)}; set even_if_used to delete it anyway")
    e.api("DELETE", path)
    return {"deleted": a["id"], "was_used_by": deps or None}


@tool("create_vehicle", "Create a vehicle",
      "Add a vehicle from a template (hatchback, coupe, ev, suv, race, ...; see list_library vehicle_templates), "
      "then change its parameters with update_entity kind=vehicles. Returns its id and key characteristics.",
      {"template": _desc("Template id (default coupe)"), "name": S})
def t_create_vehicle(ctx: Ctx, a: dict):
    e = ctx.engine
    v = e.api("POST", "/api/vehicles", {"template": a.get("template") or "coupe", "name": a.get("name")})
    return {"id": v["id"], "name": v.get("name"),
            "characteristics": _round(e.api("GET", f"/api/vehicles/{v['id']}/characteristics"))}


@tool("vehicle_characteristics", "Vehicle characteristics",
      "A vehicle's derived characteristics from its parameters (mass, weight split, natural frequencies, understeer "
      "gradient, power, top speed by gearing, ...) and its parameter table.",
      {"vehicle": _desc("Vehicle id")}, ["vehicle"], read_only=True)
def t_vehicle_chars(ctx: Ctx, a: dict):
    e, vid = ctx.engine, urllib.parse.quote(a["vehicle"])
    rows = e.api("GET", f"/api/vehicles/{vid}/stats")
    return _round({"vehicle": rows.get("title"), "characteristics": e.api("GET", f"/api/vehicles/{vid}/characteristics"),
                   "parameters": [{"item": r[1], "value": r[2], "unit": r[3], **({"note": r[4]} if r[4] else {})}
                                  for r in rows.get("rows", [])]})


@tool("track_info", "Track facts",
      "Length, width, climb, steepest grade, banking, tightest radius and data warnings of a track: a built-in one "
      "(handling, nordschleife, oval, skidpad) or one in the project.",
      {"track": _desc("Track id or built-in name")}, ["track"], read_only=True)
def t_track_info(ctx: Ctx, a: dict):
    g = ctx.engine.api("GET", f"/api/tracks/{urllib.parse.quote(a['track'])}/geometry")
    curv = [abs(c) for c in g.get("curvature") or [] if c is not None]
    grade = [abs(x) for x in g.get("grade_pct") or [] if x is not None]
    bank = [abs(x) for x in g.get("bank_deg") or [] if x is not None]
    z = [x for x in g.get("z") or [] if x is not None]
    out = {"name": g.get("name"), "length_m": g.get("length_m"), "closed": g.get("closed"),
           "width_m": g.get("width") if not g.get("width_range") else None,
           "measured_width_m": g.get("width_range"),
           "climb_m": g.get("climb_m"), "elevation_range_m": (max(z) - min(z)) if z else None,
           "steepest_grade_pct": max(grade) if grade else None, "max_bank_deg": max(bank) if bank else None,
           "tightest_radius_m": (1 / max(curv)) if curv and max(curv) > 0 else None,
           "warnings": g.get("warnings") or [], "closure_error_m": g.get("closure_error_m")}
    return _round({k: v for k, v in out.items() if v is not None})


@tool("import_model", "Import a CAD or mesh file",
      "Import a model file from this computer (STEP, IGES, STL, OBJ, PLY, glTF/GLB, 3MF and others; Fusion exports "
      "work) into the open project. Multi-body files become separate parts.",
      {"path": _desc("Full path of the file"), "name": S,
       "unit": {"type": "string", "enum": ["auto", "m", "mm", "cm", "in", "ft", "um"],
                "description": "Length unit of a mesh file (STEP/IGES carry their own). Default auto."},
       "split": {"type": "string", "enum": ["auto", "all", "none"],
                 "description": "How meshes split into parts: auto (default), all (every connected piece) or none"},
       "wait_seconds": WAIT},
      ["path"])
def t_import_model(ctx: Ctx, a: dict):
    path = os.path.abspath(os.path.expanduser(a["path"]))
    if not os.path.isfile(path):
        raise ToolError(f"no file at {path}")
    body = {"path": path, "name": a.get("name"), "split": a.get("split")}
    if a.get("unit") and a["unit"] != "auto":
        body["unit"] = a["unit"]
    j = ctx.engine.api("POST", "/api/models/import-path", body)["job"]
    j = _wait_job(ctx, j["id"], a.get("wait_seconds", 120))
    if j["status"] != "done":
        return {"job": j["id"], "status": j["status"], "progress": j.get("progress"), "message": j.get("message"),
                "error": j.get("error")}
    mid = (j.get("result") or {}).get("model")
    ps = ctx.engine.api("GET", "/api/project")
    m = ps["models"].get(mid, {})
    return {"model": mid, "name": m.get("name"), "revision": m.get("revision"), "parts": len(m.get("components", [])),
            "next": "inspect_model shows the parts; set_parts assigns roles (wheel, body, ...) and materials."}


@tool("inspect_model", "Inspect a model",
      "A model's parts with their roles, materials, whether each is watertight, mass and bounds, plus the overall "
      "extents, mass and centre of mass (from the geometry and material densities).",
      {"model": _desc("Model id")}, ["model"], read_only=True)
def t_inspect_model(ctx: Ctx, a: dict):
    r = ctx.engine.api("GET", f"/api/models/{urllib.parse.quote(a['model'])}/inspect")
    m = r.get("model", {})
    by_key = {c["key"]: c for c in m.get("components", [])}
    parts = []
    for c in r.get("components", [])[:300]:
        mc = by_key.get(c["key"], {})
        mp = c.get("mass_properties") or {}
        topo = c.get("topology") or {}
        parts.append({"key": c["key"], "name": c.get("name"), "role": mc.get("role"), "material": mc.get("material"),
                      "visible": mc.get("visible", True), "watertight": topo.get("watertight"),
                      "mass_kg": mp.get("mass") if c.get("density_from") else None,
                      "volume_m3": mp.get("volume"), "bounds_m": c.get("bounds")})
    out = {"model": m.get("id"), "name": m.get("name"), "revision": m.get("revision"),
           "extents_m": r.get("extents"), "bounds_m": r.get("bounds"), "total_mass_kg": r.get("total_mass"),
           "center_of_mass_m": r.get("center_of_mass"), "parts": parts}
    if len(r.get("components", [])) > 300:
        out["parts_not_listed"] = len(r["components"]) - 300
    if any(p["mass_kg"] is None for p in parts):
        out["mass_note"] = "Parts without a material, or not watertight, have no mass and are left out of the total."
    return _round(out)


@tool("set_parts", "Set part roles and materials",
      "Change the role (e.g. wheel, body, brake_disc, engine; see list_library part_roles), material, name or "
      "visibility of one or more parts of a model. Makes a new model revision.",
      {"model": _desc("Model id"), "parts": {"type": "array", "items": S, "description": "Part keys from inspect_model"},
       "role": S, "material": _desc("Material id (list_library materials)"), "name": S, "visible": {"type": "boolean"}},
      ["model", "parts"])
def t_set_parts(ctx: Ctx, a: dict):
    patch = {k: a[k] for k in ("role", "material", "name", "visible") if k in a}
    if not patch:
        raise ToolError("nothing to change: give role, material, name or visible")
    r = ctx.engine.api("POST", f"/api/models/{urllib.parse.quote(a['model'])}/components", {"keys": a["parts"], "patch": patch})
    return {"model": a["model"], "changed": a["parts"], "set": patch, "revision": (r or {}).get("revision")}


# ----------------------------------------------------------------------------- tube frames
JOINT = {"type": "object", "properties": {"name": S, "x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"}},
         "required": ["name", "x", "y", "z"]}
TUBE = {"type": "object", "properties": {"name": S, "a": _desc("Joint name at one end"), "b": _desc("Joint name at the other end"),
                                         "od": _desc("Outside diameter (in unit)", type="number"), "wall": _desc("Wall thickness (in unit)", type="number"),
                                         "material": _desc("Material id or name (list_library materials); empty = the setup's default"),
                                         "group": S},
        "required": ["a", "b", "od", "wall"]}


def _frame_check_text(c: dict) -> dict:
    out = {k: c.get(k) for k in ("joints", "tubes", "tube_length_m", "mass_kg") if c.get(k) is not None}
    out["ready_to_run"] = bool(c.get("ok"))
    if c.get("problem"):
        out["to_fix"] = c["problem"]
    return out


@tool("set_tube_frame", "Set a tube frame",
      "Set the joints, tubes, fixed joints, joint loads or torsion test of a tube-frame setup (type structural.frame; "
      "create one with create_entity kind=setups data {name, type: 'structural.frame'}). Each list given replaces the "
      "setup's list; lists not given are kept. Coordinates z up, x along the car. Returns what still needs fixing.",
      {"setup": _desc("Setup id"),
       "unit": {"type": "string", "enum": ["mm", "m", "cm", "in"], "description": "Unit of x/y/z, od and wall (default mm)"},
       "joints": {"type": "array", "items": JOINT},
       "tubes": {"type": "array", "items": TUBE},
       "supports": {"type": "array", "description": "Fixed joints: [{joint, dofs: [x, y, z, rx, ry, rz] as 1/0}]; dofs default all "
                                                    "fixed (clamped); [1,1,1,0,0,0] is a pin.",
                    "items": {"type": "object"}},
       "loads": {"type": "array", "description": "Joint loads: [{joint, force: [Fx, Fy, Fz] N, moment: [Mx, My, Mz] N·m}]",
                 "items": {"type": "object"}},
       "torsion_test": {"type": "object", "description": "Chassis torsion test: {front_left, front_right, rear_left, rear_right "
                                                         "(joint names at the suspension mounts), torque_Nm}; null clears it"}},
      ["setup"])
def t_set_frame(ctx: Ctx, a: dict):
    body = {k: a[k] for k in ("joints", "tubes", "supports", "loads", "torsion_test") if k in a}
    if not body:
        raise ToolError("nothing to set: give joints, tubes, supports, loads or torsion_test")
    body["unit"] = a.get("unit") or "mm"
    r = ctx.engine.api("POST", f"/api/setups/{urllib.parse.quote(a['setup'])}/frame", body)
    return _round({"setup": a["setup"], **_frame_check_text(r["check"])})


@tool("import_frame_csv", "Import a tube frame from CSV",
      "Read joints and/or tubes from CSV files on this computer into a tube-frame setup. Joints CSV: name, x, y, z. Tubes "
      "CSV: name, joint_a, joint_b, od, wall, material (optional), group (optional). Units go in the column names "
      "(x_mm, od_in); columns without one use unit. Give both files when joint names change.",
      {"setup": _desc("Setup id"), "joints_file": _desc("Path of the joints CSV"), "tubes_file": _desc("Path of the tubes CSV"),
       "unit": {"type": "string", "enum": ["mm", "m", "cm", "in"], "description": "Unit for columns without one (default mm)"}},
      ["setup"])
def t_import_frame(ctx: Ctx, a: dict):
    body = {"unit": a.get("unit") or "mm"}
    for what in ("joints", "tubes"):
        fn = a.get(f"{what}_file")
        if fn:
            path = os.path.abspath(os.path.expanduser(fn))
            if not os.path.isfile(path):
                raise ToolError(f"no file at {path}")
            with open(path, encoding="utf-8-sig", errors="replace") as f:
                body[what] = f.read()
    if len(body) == 1:
        raise ToolError("give joints_file, tubes_file or both")
    r = ctx.engine.api("POST", f"/api/setups/{urllib.parse.quote(a['setup'])}/frame/csv", body)
    return _round({"setup": a["setup"], "read": r.get("counts"), "notes": r.get("notes"), **_frame_check_text(r["check"])})


@tool("export_frame_csv", "Export a tube frame to CSV",
      "Write a tube-frame setup's joints and tubes as two CSV files (millimetres, unit in the column names) into a "
      "folder on this computer. Refuses to overwrite files unless overwrite is true.",
      {"setup": _desc("Setup id"), "folder": _desc("Folder to write joints.csv and tubes.csv into"),
       "prefix": _desc("File name prefix (default: none)"), "overwrite": {"type": "boolean"}},
      ["setup", "folder"])
def t_export_frame(ctx: Ctx, a: dict):
    folder = os.path.abspath(os.path.expanduser(a["folder"]))
    if not os.path.isdir(folder):
        raise ToolError(f"no folder at {folder}")
    out = {}
    for what in ("joints", "tubes"):
        fn = os.path.join(folder, f"{a.get('prefix') or ''}{what}.csv")
        if os.path.exists(fn) and not a.get("overwrite"):
            raise ToolError(f"{fn} exists; pass overwrite=true to replace it")
        text = ctx.engine.api("GET", f"/api/setups/{urllib.parse.quote(a['setup'])}/frame/csv", query={"what": what}, raw=True)
        with open(fn, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        out[what] = {"file": fn, "rows": max(0, text.count("\n") - 1)}
    return out


def _frame_tubes(rec: dict, limit: int) -> dict | None:
    tubes = ((rec.get("summary") or {}).get("tubes")) if isinstance(rec.get("summary"), dict) else None
    if not tubes:
        return None
    keys = ("name", "a", "b", "od_mm", "wall_mm", "material", "safety_factor", "von_mises_MPa", "axial_force_N",
            "max_displacement_mm", "buckling_factor", "torsion_share_pct", "torsional_stiffness_Nm_per_deg")
    row = lambda t: {k: t[k] for k in keys if t.get(k) is not None}  # noqa: E731
    out = {"count": len(tubes)}
    if any("safety_factor" in t for t in tubes):
        out["lowest_safety_factor"] = [row(t) for t in sorted(tubes, key=lambda t: t.get("safety_factor", math.inf))[:limit]]
    if any(t.get("buckling_factor") is not None for t in tubes):
        out["lowest_buckling_factor"] = [row(t) for t in sorted((t for t in tubes if t.get("buckling_factor") is not None),
                                                                key=lambda t: t["buckling_factor"])[:limit]]
    if any("torsion_share_pct" in t for t in tubes):
        out["largest_torsion_share"] = [row(t) for t in sorted(tubes, key=lambda t: -t.get("torsion_share_pct", 0))[:limit]]
    out["meaning"] = ("safety_factor: yield / peak von Mises in the tube; buckling_factor: Euler load of the tube as a column "
                      "over its compression (none in tension); torsion_share_pct: the tube's share of the energy stored in the "
                      "torsion test, about the % gain in frame torsional stiffness per % stiffer tube.")
    return out


@tool("estimate_run", "Estimate a run",
      "Before running a setup: its expected time and memory on this computer, the parameters it will use, any "
      "warning (for example memory above the limit) and problems that stop the run from starting (for example a part "
      "without a material). Cheap; call it before heavy CFD or FEM runs.",
      {"setup": _desc("Setup id")}, ["setup"], read_only=True)
def t_estimate(ctx: Ctx, a: dict):
    return _round(ctx.engine.api("GET", f"/api/setups/{urllib.parse.quote(a['setup'])}/estimate"))


def _wait_job(ctx: Ctx, jid: str, wait_s: float) -> dict:
    deadline = time.time() + float(wait_s if wait_s is not None else 40)
    while True:
        j = ctx.engine.api("GET", f"/api/jobs/{jid}", query={"log": 0})
        if j["status"] not in ("queued", "running") or time.time() >= deadline or ctx.cancel.is_set():
            return j
        ctx.progress(j.get("progress") or 0.0, j.get("message"))
        ctx.cancel.wait(min(1.0, max(0.05, deadline - time.time())))


def _wait_run(ctx: Ctx, rid: str, wait_s, chart: str | None = None) -> dict:
    e = ctx.engine
    rec = e.api("GET", f"/api/runs/{urllib.parse.quote(rid)}")
    jid = rec.get("job")
    j = None
    if rec.get("status") not in FINISHED and jid:
        try:
            j = _wait_job(ctx, jid, wait_s)
        except ToolError:  # the job belongs to an earlier session of the app
            j = None
        rec = e.api("GET", f"/api/runs/{urllib.parse.quote(rid)}")
    if rec.get("status") in FINISHED:
        out = _run_summary(rec, chart)
        if j and j.get("error") and not out.get("error"):
            out["error"] = j["error"]
        return out
    out = {"run": rid, "status": rec.get("status") or (j or {}).get("status"), "job": jid}
    if j:
        out.update({"progress": j.get("progress"), "message": j.get("message"), "elapsed_s": j.get("elapsed_s"),
                    "eta_s": j.get("eta_s")})
    out["next"] = f"Still running. Call wait_for_run with run={rid} to keep waiting, or get_run later."
    return _round({k: v for k, v in out.items() if v is not None})


@tool("run_setup", "Run a simulation",
      "Run a setup with Veltr's solver and wait for the result (up to wait_seconds). A run whose inputs match an "
      "earlier one reuses its cached result unless rerun is true. Returns the results, or the run id and progress "
      "if it is still running.",
      {"setup": _desc("Setup id"),
       "preset": {"type": "string", "enum": ["preview", "standard", "high", "custom"],
                  "description": "Quality preset to set on the setup first (preview is quick but coarse)"},
       "label": _desc("A label for this run, e.g. 'stiffer rear bar'"),
       "rerun": {"type": "boolean", "description": "Run again even if a cached result with the same inputs exists"},
       "allow_high_memory": {"type": "boolean", "description": "Start even if the estimate exceeds the memory limit "
                                                                "in Settings. Only with the user's agreement."},
       "wait_seconds": WAIT},
      ["setup"])
def t_run_setup(ctx: Ctx, a: dict):
    e, sid = ctx.engine, urllib.parse.quote(a["setup"])
    if a.get("preset"):
        e.api("PATCH", f"/api/entities/setups/{sid}", {"preset": a["preset"]})
    r = e.api("POST", f"/api/setups/{sid}/run", {"force": bool(a.get("allow_high_memory")), "label": a.get("label", ""),
                                                 "no_cache": bool(a.get("rerun"))})
    out = _wait_run(ctx, r["run"]["id"], a.get("wait_seconds", 40))
    est = r.get("estimate") or {}
    if out.get("status") not in FINISHED and est.get("seconds"):
        out["estimated_total_s"] = round(est["seconds"])
    if r.get("warning"):
        out["warning"] = r["warning"]
    return out


@tool("wait_for_run", "Wait for a run",
      "Wait for a running simulation, then return its results (or its progress if still running).",
      {"run": _desc("Run id"), "wait_seconds": WAIT}, ["run"], read_only=True)
def t_wait(ctx: Ctx, a: dict):
    return _wait_run(ctx, a["run"], a.get("wait_seconds", 40))


@tool("get_run", "Run results",
      "A run's results: metrics with units and uncertainty, solver, validation status and basis, fidelity note, "
      "assumptions, findings, and the charts it has. Give chart to get one chart's data; log_lines for the solver log "
      "(useful when a run failed).",
      {"run": _desc("Run id"), "chart": _desc("Chart name from the run's chart list"),
       "include_params": {"type": "boolean", "description": "Also return the parameters the run used"},
       "log_lines": {"type": "integer", "minimum": 0, "maximum": 2000},
       "tubes": {"type": "integer", "minimum": 0, "maximum": 500,
                 "description": "Tube-frame runs: how many tubes to list per ranking (default 10)"}},
      ["run"], read_only=True)
def t_get_run(ctx: Ctx, a: dict):
    rid = urllib.parse.quote(a["run"])
    rec = ctx.engine.api("GET", f"/api/runs/{rid}")
    out = _run_summary(rec, a.get("chart"), bool(a.get("include_params")))
    tubes = _frame_tubes(rec, int(a.get("tubes", 10)))
    if tubes:
        out.get("summary", {}).pop("tubes", None)
        out["tubes"] = _round(tubes)
    if a.get("log_lines"):
        out["log"] = ctx.engine.api("GET", f"/api/runs/{rid}/log", query={"tail": int(a["log_lines"])}).get("log") or \
            "no log kept (the log lives only while the app that ran it is open)"
    return out


@tool("compare_runs", "Compare two runs",
      "Metric-by-metric differences between two runs (b against baseline a), with a warning when they used different "
      "simulation types or quality presets.",
      {"a": _desc("Baseline run id"), "b": _desc("Run id to compare")}, ["a", "b"], read_only=True)
def t_compare(ctx: Ctx, a: dict):
    return _round(ctx.engine.api("GET", "/api/compare", query={"a": a["a"], "b": a["b"]}))


@tool("cancel_run", "Cancel a run", "Stop a queued or running simulation. Ask the user first: its progress is lost.",
      {"run": _desc("Run id")}, ["run"], destructive=True)
def t_cancel(ctx: Ctx, a: dict):
    rec = ctx.engine.api("GET", f"/api/runs/{urllib.parse.quote(a['run'])}")
    if rec.get("status") in FINISHED:
        return {"run": a["run"], "status": rec.get("status"), "note": "already finished"}
    if not rec.get("job"):
        raise ToolError("this run has no job to cancel")
    return {"run": a["run"], **ctx.engine.api("POST", f"/api/jobs/{urllib.parse.quote(rec['job'])}/cancel")}


@tool("save_report", "Save an HTML report",
      "Write a run's report (results, charts, assumptions, validation; optionally compared with another run) as an "
      "HTML file the user can open or share. Default location: the project's reports folder.",
      {"run": _desc("Run id"), "compare_to": _desc("Baseline run id"),
       "level": {"type": "string", "enum": ["beginner", "advanced"]},
       "path": _desc("File to write (.html)"), "overwrite": {"type": "boolean"}},
      ["run"])
def t_report(ctx: Ctx, a: dict):
    e = ctx.engine
    html = e.api("GET", f"/api/runs/{urllib.parse.quote(a['run'])}/report", raw=True, timeout=180,
                 query={"compare_to": a.get("compare_to"), "level": a.get("level") or "beginner"})
    path = a.get("path")
    if not path:
        proj = e.api("GET", "/api/project")["overview"]["path"]
        path = os.path.join(proj, "reports", f"veltr-report-{a['run']}.html")
    path = os.path.abspath(os.path.expanduser(path))
    if not path.lower().endswith((".html", ".htm")):
        raise ToolError("the report is HTML: give a path ending in .html")
    if os.path.exists(path) and not a.get("overwrite"):
        raise ToolError(f"{path} exists; set overwrite to replace it")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return {"report": path, "bytes": len(html.encode("utf-8"))}


@tool("run_study", "Run a design study",
      "Run an optimisation or sweep study (create it first with create_entity kind=studies: setup, parameters, "
      "objectives, constraints, budget). Each design is a real solver run.",
      {"study": _desc("Study id"), "wait_seconds": WAIT}, ["study"])
def t_run_study(ctx: Ctx, a: dict):
    e = ctx.engine
    j = e.api("POST", f"/api/studies/{urllib.parse.quote(a['study'])}/run")["job"]
    j = _wait_job(ctx, j["id"], a.get("wait_seconds", 40))
    st = e.api("GET", "/api/project")["studies"].get(a["study"], {})
    res = st.get("result") or {}
    out = {"study": a["study"], "job": j["id"], "status": j["status"], "progress": j.get("progress"),
           "message": j.get("message"), "error": j.get("error"), "summary": _shorten(res.get("summary")),
           "designs_evaluated": len(res.get("records") or [])}
    if j["status"] in ("queued", "running"):
        out["next"] = "Still running. Read its results so far with get_entity kind=studies."
    return _round({k: v for k, v in out.items() if v not in (None, "")})


# ----------------------------------------------------------------------------- JSON-RPC over stdio
class Server:
    def __init__(self, inp, out, engine: Engine | None = None, workers: int = 4):
        self.inp, self.out = inp, out
        self.engine = engine or Engine()
        self.wlock = threading.Lock()
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=workers, thread_name_prefix="veltr-mcp")
        self.cancels: dict = {}
        self.pending: set = set()
        self.version = PROTOCOL_VERSIONS[0]

    def send(self, msg: dict) -> None:
        data = json.dumps(msg, ensure_ascii=False, separators=(",", ":"), default=str).encode("utf-8") + b"\n"
        with self.wlock:
            try:
                self.out.write(data)
                self.out.flush()
            except (OSError, ValueError):
                pass  # the client has gone

    def error(self, mid, code: int, message: str) -> None:
        self.send({"jsonrpc": "2.0", "id": mid, "error": {"code": code, "message": message}})

    def serve(self, drain_s: float = 10.0) -> None:
        """Answer requests until the input ends, then give calls in progress up to drain_s to finish."""
        try:
            for line in self.inp:
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except ValueError:
                    self.error(None, -32700, "parse error")
                    continue
                for m in msg if isinstance(msg, list) else [msg]:
                    self.dispatch(m)
        finally:
            if self.pending:
                concurrent.futures.wait(list(self.pending), timeout=drain_s)
            self.close()

    def close(self) -> None:
        for ev in list(self.cancels.values()):
            ev.set()
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.engine.shutdown()

    def dispatch(self, m) -> None:
        if not isinstance(m, dict) or m.get("jsonrpc") != "2.0":
            self.error(m.get("id") if isinstance(m, dict) else None, -32600, "invalid request")
            return
        method, mid = m.get("method"), m.get("id")
        if method is None:
            return  # a response to a request we never send
        params = m.get("params") or {}
        if "id" not in m:  # notification
            if method == "notifications/cancelled":
                ev = self.cancels.get(params.get("requestId"))
                if ev:
                    ev.set()
            return
        if method == "initialize":
            asked = params.get("protocolVersion")
            self.version = asked if asked in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0]
            self.send({"jsonrpc": "2.0", "id": mid, "result": {
                "protocolVersion": self.version,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "veltr", "title": "Veltr", "version": __version__},
                "instructions": INSTRUCTIONS}})
        elif method == "ping":
            self.send({"jsonrpc": "2.0", "id": mid, "result": {}})
        elif method == "tools/list":
            self.send({"jsonrpc": "2.0", "id": mid, "result": {"tools": [t.spec() for t in TOOLS.values()]}})
        elif method == "tools/call":
            name = params.get("name")
            if name not in TOOLS:
                self.error(mid, -32602, f"unknown tool: {name}")
                return
            ev = threading.Event()
            self.cancels[mid] = ev
            fut = self.pool.submit(self._call, mid, TOOLS[name], params.get("arguments") or {},
                                   (params.get("_meta") or {}).get("progressToken"), ev)
            self.pending.add(fut)
            fut.add_done_callback(self.pending.discard)
        else:
            self.error(mid, -32601, f"method not found: {method}")

    def _call(self, mid, t: Tool, args: dict, token, ev: threading.Event) -> None:
        last = [-1.0]

        def progress(frac, message=None):
            if token is None:
                return
            frac = float(min(max(frac or 0.0, 0.0), 1.0))
            if frac <= last[0]:
                return  # progress must increase with every notification
            last[0] = frac
            p = {"progressToken": token, "progress": frac, "total": 1.0}
            if message:
                p["message"] = str(message)[:200]
            self.send({"jsonrpc": "2.0", "method": "notifications/progress", "params": p})

        ctx = Ctx(self.engine, progress, ev)
        try:
            result = t.fn(ctx, t.check(dict(args)))
            text, is_error = json.dumps(result, ensure_ascii=False, default=str, separators=(",", ":")), False
        except ToolError as e:
            text, is_error = str(e), True
        except Exception as e:  # noqa: BLE001 - report it to Claude rather than drop the call
            traceback.print_exc(file=sys.stderr)
            text, is_error = f"{type(e).__name__}: {e}", True
        notes = self.engine.take_notices()
        if notes:
            text = "\n".join(f"Note: {n}" for n in notes) + "\n" + text
        self.cancels.pop(mid, None)
        if ev.is_set():
            return  # cancelled by the client: it expects no answer
        self.send({"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": text}], "isError": is_error}})


def run_stdio() -> int:
    """``veltr mcp``: serve MCP on stdin/stdout until the client closes stdin."""
    out_fd = os.dup(sys.stdout.fileno())
    try:  # solvers and libraries that print must not write into the protocol: their stdout goes to stderr
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    except (OSError, ValueError, AttributeError):
        pass
    sys.stdout = sys.stderr
    out = os.fdopen(out_fd, "wb", buffering=0)
    if sys.stdin.isatty():
        print("This is Veltr's MCP server, for Claude Desktop, Claude Code and other MCP clients; they start it "
              "themselves. Veltr's Settings, under Claude, shows how to add it. Waiting for a client on stdin...",
              file=sys.stderr)
    Server(sys.stdin.buffer, out).serve()
    return 0


# ----------------------------------------------------------------------------- connecting Claude to this server
def launch_command() -> dict:
    """How an MCP client starts this server: the installed veltr-cli, or this Python with -m veltr."""
    if getattr(sys, "frozen", False):
        exe = os.path.join(os.path.dirname(sys.executable), "veltr-cli.exe" if sys.platform == "win32" else "veltr-cli")
        return {"command": exe, "args": ["mcp"]}
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return {"command": sys.executable, "args": ["-m", "veltr", "mcp"], "env": {"PYTHONPATH": root}}


def claude_desktop_config_path() -> str:
    """Claude Desktop's config file. On Windows, the Microsoft Store / MSIX install keeps it inside its package folder."""
    if sys.platform == "win32":
        local = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~\\AppData\\Local")
        pkgs = sorted(glob.glob(os.path.join(local, "Packages", "Claude_*", "LocalCache", "Roaming", "Claude")))
        if pkgs:
            return os.path.join(pkgs[0], "claude_desktop_config.json")
        roaming = os.environ.get("APPDATA") or os.path.expanduser("~\\AppData\\Roaming")
        return os.path.join(roaming, "Claude", "claude_desktop_config.json")
    if sys.platform == "darwin":
        return os.path.expanduser("~/Library/Application Support/Claude/claude_desktop_config.json")
    return os.path.join(os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config"), "Claude",
                        "claude_desktop_config.json")


def _quote_arg(s: str) -> str:
    if sys.platform == "win32":
        return f'"{s}"' if (" " in s or not s) else s
    import shlex
    return shlex.quote(s)


def client_config() -> dict:
    """What the Settings page shows: the server entry, and whether Claude Desktop already has it."""
    cmd = launch_command()
    entry = {k: cmd[k] for k in ("command", "args", "env") if k in cmd}
    fn = claude_desktop_config_path()
    current, readable = None, True
    if os.path.exists(fn):
        try:
            with open(fn, encoding="utf-8") as f:
                current = ((json.load(f) or {}).get("mcpServers") or {}).get("veltr")
        except (OSError, ValueError, AttributeError):
            readable = False
    env = "".join(f"-e {k}={_quote_arg(v)} " for k, v in (cmd.get("env") or {}).items())
    claude_code = f"claude mcp add --scope user {env}veltr -- " + " ".join(_quote_arg(x) for x in [cmd["command"], *cmd["args"]])
    return {"entry": entry, "command_exists": os.path.exists(cmd["command"]),
            "json": json.dumps({"mcpServers": {"veltr": entry}}, indent=2),
            "claude_code": claude_code,
            "claude_desktop": {"config_path": fn, "exists": os.path.exists(fn), "readable": readable,
                               "configured": current == entry, "has_other_entry": bool(current) and current != entry}}


def add_to_claude_desktop() -> dict:
    """Add (or update) Veltr in Claude Desktop's config, keeping everything else in it and a backup of the old file."""
    fn = claude_desktop_config_path()
    cfg: dict = {}
    backup = None
    if os.path.exists(fn):
        with open(fn, encoding="utf-8") as f:
            raw = f.read()
        if raw.strip():
            try:
                cfg = json.loads(raw)
            except ValueError as e:
                raise ValueError(f"{fn} is not valid JSON ({e}). Fix it in Claude Desktop (Settings, Developer, "
                                 "Edit Config) or add Veltr by hand.") from None
            if not isinstance(cfg, dict) or not isinstance(cfg.get("mcpServers", {}), dict):
                raise ValueError(f"{fn} does not have the expected layout; add Veltr by hand.")
        backup = fn + ".before-veltr"
        shutil.copy2(fn, backup)
    entry = client_config()["entry"]
    cfg.setdefault("mcpServers", {})["veltr"] = entry
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    paths.write_json_atomic(fn, cfg, indent=2)
    return {"config_path": fn, "backup": backup, "entry": entry}
