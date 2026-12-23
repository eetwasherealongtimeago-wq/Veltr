"""Start-up check: ``veltr --self-test``.

Run by the install scripts and the in-app updater right after installing, and by CI on every
package. It exercises what a broken package would break: the scientific libraries and their
native code, a JIT-compiled kernel, a small structural solve against beam theory, gmsh's
OpenCASCADE kernel, the web UI files, the local server with its WebSocket, and the toolkit
the desktop window uses. It uses a temporary data folder, so it leaves the user's settings,
projects and caches alone.

Writes a JSON report to ``$VELTR_SELF_TEST_OUT`` if set, otherwise to stdout, and exits 0 when
every required check passed. Warnings (an optional solver missing, the window falling back to
the browser) don't fail it.
"""
from __future__ import annotations

import json
import os
import platform
import sys
import tempfile
import time
import traceback

from . import __version__
from .core.jit import njit


@njit(cache=True)
def _jit_probe(n):
    s = 0.0
    for i in range(n):
        s += (i % 7) * 0.5
    return s


class Report:
    def __init__(self):
        self.checks: list[dict] = []
        self.failures: list[str] = []
        self.warnings: list[str] = []

    def run(self, name: str, fn, required: bool = True):
        t0 = time.time()
        try:
            detail = fn()
            self.checks.append({"name": name, "ok": True, "detail": detail, "seconds": round(time.time() - t0, 2)})
        except Exception as e:  # noqa: BLE001 - every failure is reported, not raised
            msg = f"{name}: {e}"
            self.checks.append({"name": name, "ok": False, "required": required, "detail": str(e),
                                "trace": traceback.format_exc(limit=4), "seconds": round(time.time() - t0, 2)})
            (self.failures if required else self.warnings).append(msg)


def _imports():
    import fastapi
    import multipart  # noqa: F401
    import numpy
    import scipy
    import uvicorn
    import websockets
    return {"numpy": numpy.__version__, "scipy": scipy.__version__, "fastapi": fastapi.__version__,
            "uvicorn": uvicorn.__version__, "websockets": websockets.__version__}


def _numba():
    import numba
    from .core.jit import HAVE_NUMBA
    if not HAVE_NUMBA:
        raise RuntimeError("numba is not available: the CFD solver and fast kernels would run in plain Python")
    v = _jit_probe(1000)
    if abs(v - sum((i % 7) * 0.5 for i in range(1000))) > 1e-9:
        raise RuntimeError(f"JIT kernel returned {v}")
    return {"numba": numba.__version__, "cache_dir": os.environ.get("NUMBA_CACHE_DIR") or "beside the source"}


def _structural():
    import numpy as np

    from .meshing.tet import box_mesh
    from .structural.solid import SolidModel
    L, B, H, F, E = 1.0, 0.05, 0.1, 1000.0, 200e9
    m = box_mesh((L, B, H), (16, 2, 3))
    steel = {"E": E, "nu": 0.3, "density": 7850, "alpha": 12e-6, "yield": 250e6, "uts": 400e6, "k": 50, "cp": 480}
    r = SolidModel(m, [steel]).solve_static(
        [{"selection": {"kind": "plane", "point": [0, 0, 0], "normal": [1, 0, 0]}}],
        [{"type": "force", "selection": {"kind": "plane", "point": [L, 0, 0], "normal": [1, 0, 0]}, "value": [0, 0, -F]}])
    tip = -r.displacement[np.isclose(m.nodes[:, 0], L)][:, 2].mean()
    I = B * H ** 3 / 12
    theory = F * L ** 3 / (3 * E * I) + F * L / (5 / 6 * E / 2.6 * B * H)
    err = abs(tip - theory) / theory
    if err > 0.05:
        raise RuntimeError(f"cantilever tip deflection {tip:.4e} m differs from beam theory {theory:.4e} m by {err:.1%}")
    return {"tip_deflection_m": tip, "beam_theory_m": theory, "relative_error": round(err, 4)}


def _multigrid():
    """pyamg (multigrid for large structural models) imports and solves; the same cantilever as the direct solve."""
    import numpy as np
    import pyamg

    from .meshing.tet import box_mesh
    from .structural.solid import SolidModel
    m = box_mesh((1.0, 0.05, 0.1), (16, 2, 3))
    steel = {"E": 200e9, "nu": 0.3, "density": 7850, "alpha": 12e-6, "yield": 250e6, "uts": 400e6, "k": 50, "cp": 480}
    model = SolidModel(m, [steel])
    fix = [{"selection": {"kind": "plane", "point": [0, 0, 0], "normal": [1, 0, 0]}}]
    load = [{"type": "force", "selection": {"kind": "plane", "point": [1.0, 0, 0], "normal": [1, 0, 0]}, "value": [0, 0, -1000.0]}]
    amg = model.solve_static(fix, load, solver="amg")
    if not amg.summary["solver"]["method"].startswith("pyamg"):
        raise RuntimeError(f"the multigrid solve used {amg.summary['solver']['method']}")
    direct = model.solve_static(fix, load, solver="direct")
    diff = float(np.abs(amg.displacement - direct.displacement).max() / np.abs(direct.displacement).max())
    if diff > 1e-6:
        raise RuntimeError(f"multigrid and direct solutions differ by {diff:.1e}")
    return {"pyamg": pyamg.__version__, "iterations": amg.summary["solver"]["iterations"], "difference_from_direct": diff}


def _gmsh():
    import gmsh
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("selftest")
        gmsh.model.occ.addBox(0, 0, 0, 1, 0.2, 0.1)
        gmsh.model.occ.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMax", 0.08)
        gmsh.model.mesh.generate(3)
        _, tags, _ = gmsh.model.mesh.getElements(3)
        n = int(sum(len(t) for t in tags))
        if n == 0:
            raise RuntimeError("meshed no volume elements")
        return {"gmsh": gmsh.__version__, "tetrahedra": n}
    finally:
        gmsh.finalize()


def _web_ui():
    from .app.server import WEB_DIST
    index = os.path.join(WEB_DIST, "index.html")
    if not os.path.exists(index):
        raise RuntimeError(f"{index} is missing")
    html = open(index, encoding="utf-8").read()
    import re
    refs = re.findall(r'(?:src|href)="/?(assets/[^"]+)"', html)
    missing = [r for r in refs if not os.path.exists(os.path.join(WEB_DIST, r))]
    if not refs or missing:
        raise RuntimeError(f"web UI assets missing: {missing or 'none referenced'}")
    return {"assets": len(refs)}


def _server():
    import urllib.request

    from .__main__ import _stop, start_server
    server, url, st = start_server(0)
    try:
        base = url.split("/?", 1)[0]
        hdr = {"X-Veltr-Token": st.token}

        def get(path):
            with urllib.request.urlopen(urllib.request.Request(base + path, headers=hdr), timeout=20) as r:
                return r.status, r.read()

        code, body = get("/api/health")
        if code != 200 or json.loads(body).get("version") != __version__:
            raise RuntimeError(f"/api/health answered {code}")
        code, body = get("/")
        if code != 200 or b'id="root"' not in body:
            raise RuntimeError("the server did not serve the app page")
        code, body = get("/api/sim-types")
        n_types = len(json.loads(body))
        from websockets.sync.client import connect
        with connect(base.replace("http:", "ws:") + f"/api/events?token={st.token}", open_timeout=10) as ws:
            hello = json.loads(ws.recv(timeout=10))
        if hello.get("type") != "hello":
            raise RuntimeError(f"unexpected first event {hello.get('type')}")
        return {"url": base, "simulation_types": n_types, "websocket": "ok"}
    finally:
        _stop(server, st)


def _mcp():
    """Veltr's MCP server as Claude starts it: the program the Settings page names exists, and the server answers the
    handshake, lists its tools and runs one against the engine."""
    import io

    from .app import mcp
    cmd = mcp.launch_command()["command"]
    if not os.path.exists(cmd):
        raise RuntimeError(f"{cmd} is missing, so Claude could not start Veltr's MCP server")
    msgs = [{"jsonrpc": "2.0", "id": 1, "method": "initialize",
             "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "self-test", "version": "0"}}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "list_simulation_types", "arguments": {}}}]
    out = io.BytesIO()
    mcp.Server(io.BytesIO(b"".join(json.dumps(m).encode() + b"\n" for m in msgs)), out, mcp.Engine(use_app=False)).serve(drain_s=60)
    got = {m.get("id"): m for m in map(json.loads, out.getvalue().splitlines())}
    if got.get(1, {}).get("result", {}).get("protocolVersion") != "2025-06-18":
        raise RuntimeError(f"initialize answered {got.get(1)}")
    tools = got.get(2, {}).get("result", {}).get("tools") or []
    call = got.get(3, {}).get("result") or {}
    if call.get("isError") or not call.get("content"):
        raise RuntimeError(f"a tool call failed: {call or got.get(3)}")
    return {"command": cmd, "tools": len(tools), "simulation_types": len(json.loads(call["content"][0]["text"]))}


def _window():
    """The parts of the desktop window that ship inside the app: pywebview and, per platform, the bridge to
    the system's web view. A frozen app missing any of these was packaged wrongly."""
    import webview
    out = {"pywebview": getattr(webview, "__version__", "?")}
    if sys.platform == "win32":
        import clr_loader  # noqa: F401 - pythonnet's loader for .NET
        import pythonnet  # noqa: F401
        lib = os.path.join(os.path.dirname(webview.__file__), "lib")
        missing = [n for n in ("Microsoft.Web.WebView2.Core.dll", "Microsoft.Web.WebView2.WinForms.dll", "WebBrowserInterop.x64.dll")
                   if not os.path.exists(os.path.join(lib, n))]
        if missing:
            raise RuntimeError(f"pywebview's WebView2 libraries are missing: {', '.join(missing)}")
        out["webview2 bridge"] = "ok"
    elif sys.platform == "darwin":
        import webview.platforms.cocoa  # noqa: F401 - AppKit and WebKit through PyObjC, as the window loads them
        out["toolkit"] = "cocoa"
    else:
        try:
            import gi  # noqa: F401
            out["gtk"] = "ok"
        except ImportError:
            import qtpy  # noqa: F401
            out["qt"] = "ok"
    return out


def _windows_runtime():
    """What the window needs from Windows itself: .NET Framework with WinForms, and the Edge WebView2 Runtime.
    Without them Veltr still works, in the web browser."""
    v = webview2_version()
    if not v:
        raise RuntimeError("Microsoft Edge WebView2 Runtime not found: Veltr will open in your web browser. "
                           "Install it from microsoft.com/edge/webview2 for the app window.")
    import webview.platforms.winforms  # noqa: F401 - loads .NET, WinForms and the WebView2 control, as the window does
    return {"webview2": v, "toolkit": "winforms"}


def webview2_version() -> str | None:
    """Installed Edge WebView2 Runtime version (Windows), from the documented registry keys."""
    if sys.platform != "win32":
        return None
    import winreg
    guid = r"{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"
    keys = [(winreg.HKEY_LOCAL_MACHINE, rf"SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{guid}"),
            (winreg.HKEY_LOCAL_MACHINE, rf"SOFTWARE\Microsoft\EdgeUpdate\Clients\{guid}"),
            (winreg.HKEY_CURRENT_USER, rf"Software\Microsoft\EdgeUpdate\Clients\{guid}")]
    for root, path in keys:
        try:
            with winreg.OpenKey(root, path) as k:
                v, _ = winreg.QueryValueEx(k, "pv")
                if v and v != "0.0.0.0":
                    return v
        except OSError:
            continue
    return None


def _solvers():
    from .app import system
    s = system.solvers(refresh=True)
    return {k: (v.get("version") or v.get("command") or v.get("mode") or True) if v.get("available") else False
            for k, v in s.items() if isinstance(v, dict) and k in ("calculix", "openfoam", "gmsh", "numba", "pyamg")}


def main() -> int:
    t0 = time.time()
    frozen = bool(getattr(sys, "frozen", False))
    home = tempfile.mkdtemp(prefix="veltr-selftest-")
    os.environ["VELTR_HOME"] = home  # keep the user's settings, projects and caches out of it
    rep = Report()
    rep.run("imports", _imports)
    rep.run("numba", _numba, required=frozen)
    rep.run("structural solver", _structural)
    rep.run("multigrid solver (large models)", _multigrid, required=frozen)
    rep.run("gmsh (CAD import and meshing)", _gmsh, required=frozen)
    rep.run("web UI files", _web_ui)
    rep.run("local server and WebSocket", _server)
    rep.run("MCP server for Claude", _mcp)
    rep.run("desktop window toolkit", _window, required=frozen and sys.platform in ("win32", "darwin"))
    if sys.platform == "win32":
        rep.run("app window on this PC (.NET, WebView2)", _windows_runtime, required=False)
    rep.run("external solvers", _solvers, required=False)
    out = {
        "ok": not rep.failures, "version": __version__, "frozen": frozen, "platform": platform.platform(),
        "machine": platform.machine(), "python": platform.python_version(), "executable": sys.executable,
        "seconds": round(time.time() - t0, 1), "failures": rep.failures, "warnings": rep.warnings, "checks": rep.checks,
    }
    text = json.dumps(out, indent=2, default=str)
    dest = os.environ.get("VELTR_SELF_TEST_OUT")
    if dest:
        with open(dest, "w", encoding="utf-8") as f:
            f.write(text)
    elif sys.stdout is not None:
        try:
            print(text, flush=True)
        except Exception:
            pass
    import shutil
    shutil.rmtree(home, ignore_errors=True)
    return 0 if out["ok"] else 1
