"""Veltr launcher and command line.

    veltr                      open the desktop app (native window, or the browser if pywebview is missing)
    veltr serve [--port N]     run the local server only and print the session URL
    veltr run PROJECT SETUP    run a setup headless (SETUP = id or name) and print its metrics
    veltr report PROJECT RUN   write an HTML report for a run
    veltr examples             list example projects;  veltr example ID [--folder DIR] creates one
    veltr info                 hardware, solvers and settings

The server only listens on 127.0.0.1 and every API call needs the per-launch
session token, so other programs and web pages cannot drive it.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import threading
import time
import webbrowser


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_server(port: int = 0, state=None):
    """Start uvicorn in a background thread; returns (server, url_with_token, state)."""
    import uvicorn

    from .app.server import create_app
    from .app.state import AppState
    st = state or AppState()
    app = create_app(st)
    port = port or _free_port()
    cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", ws="auto", lifespan="off")
    server = uvicorn.Server(cfg)
    th = threading.Thread(target=server.run, name="veltr-server", daemon=True)
    th.start()
    t0 = time.time()
    while not server.started:
        if not th.is_alive():
            raise RuntimeError(f"the Veltr server could not start on port {port}")
        if time.time() - t0 > 30:
            raise RuntimeError("the Veltr server did not start within 30 s")
        time.sleep(0.05)
    return server, f"http://127.0.0.1:{port}/?token={st.token}", st


def _stop(server, st) -> None:
    server.should_exit = True
    try:
        st.shutdown()
    except Exception:
        pass


def cmd_app(args) -> int:
    server, url, st = start_server(args.port)
    try:
        import webview  # pywebview: Edge WebView2 on Windows
    except ImportError:
        webview = None
    if webview is None or args.browser:
        print(f"Veltr is running at {url}\nPress Ctrl+C to quit.")
        webbrowser.open(url)
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass
    else:
        webview.create_window("Veltr", url, width=1600, height=960, min_size=(1100, 700), background_color="#111214")
        webview.start(gui=None, debug=args.debug)
    _stop(server, st)
    return 0


def cmd_serve(args) -> int:
    server, url, st = start_server(args.port)
    print(f"Veltr server: {url}", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    _stop(server, st)
    return 0


def _find_setup(p, ref: str) -> dict:
    if ref in p.data["setups"]:
        return p.data["setups"][ref]
    hits = [s for s in p.data["setups"].values() if s.get("name", "").lower() == ref.lower()]
    if len(hits) == 1:
        return hits[0]
    names = ", ".join(f"{s['id']} ({s.get('name')})" for s in p.data["setups"].values())
    raise SystemExit(f"setup '{ref}' not found{' (ambiguous)' if hits else ''}. Setups: {names}")


def cmd_run(args) -> int:
    from .app.state import AppState
    st = AppState(autosave=False)
    p = st.open_project(args.project, force=args.force)
    try:
        s = _find_setup(p, args.setup)
        if args.preset:
            p.update("setups", s["id"], {"preset": args.preset})

        def show(ev):
            if ev.get("type") == "job.progress" and not args.quiet:
                eta = f", ETA {ev['eta_s']:.0f} s" if ev.get("eta_s") else ""
                print(f"\r  {100 * (ev.get('progress') or 0):5.1f}% {(ev.get('message') or '')[:60]:60s}{eta}", end="", flush=True)
        q = st.jobs.subscribe()
        done = threading.Event()

        def pump():
            while not done.is_set():
                try:
                    show(q.get(timeout=0.2))
                except Exception:
                    pass
        threading.Thread(target=pump, daemon=True).start()
        t0 = time.time()
        rec = st.run_sync(s["id"], timeout=args.timeout or None, use_cache=not args.force_rerun)
        done.set()
        print()
        print(f"{s.get('name')}: {rec['status']} in {time.time() - t0:.1f} s (run {rec['id']})"
              + (f", reused cached result of run {rec['cached_from']}" if rec.get("cached_from") else ""))
        for k, m in (rec.get("metrics") or {}).items():
            if m.get("value") is None:
                continue
            unc = f" ± {m['uncertainty']:.3g}" if m.get("uncertainty") else ""
            print(f"  {m.get('label') or k:45s} {m['value']:12.5g}{unc} {m.get('unit', '')}")
        for it in rec.get("insights") or []:
            print(f"  [{it['severity']}] {it['title']}")
        if args.report:
            from .app.reporting import run_report
            with open(args.report, "w", encoding="utf-8") as f:
                f.write(run_report(p, rec["id"], "auto"))
            print(f"Report: {args.report}")
        if args.json:
            print(json.dumps({k: m.get("value") for k, m in (rec.get("metrics") or {}).items()}))
        return 0 if rec["status"] in ("done", "partial") else 1
    finally:
        st.shutdown()


def cmd_report(args) -> int:
    from .app.project import Project
    from .app.reporting import comparison_report, run_report
    p = Project.open(args.project, read_only=True)
    try:
        html = comparison_report(p, args.run, args.level) if len(args.run) > 1 else run_report(p, args.run[0], args.compare, args.level)
        out = args.output or f"veltr-report-{args.run[0]}.html"
        with open(out, "w", encoding="utf-8") as f:
            f.write(html)
        print(out)
        return 0
    finally:
        p.close()


def cmd_examples(args) -> int:
    from .examples import EXAMPLES
    for k, e in EXAMPLES.items():
        print(f"{k:14s} {e['title']}\n{'':14s} {e['description']}")
    return 0


def cmd_example(args) -> int:
    from .app import paths
    from .examples import create_example
    folder = args.folder or paths.load_settings().get("projects_dir") or paths.default_projects_dir()
    print(create_example(args.id, folder))
    return 0


def cmd_info(args) -> int:
    from .app import paths, system
    info = system.info()
    info["solvers"] = system.solvers(refresh=True)
    info["data_dir"] = paths.data_dir()
    info["settings"] = paths.load_settings()
    print(json.dumps(info, indent=2, default=str))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="veltr", description="Veltr engineering and vehicle simulation suite")
    ap.add_argument("--port", type=int, default=0, help="server port (default: a free port)")
    ap.add_argument("--browser", action="store_true", help="use the web browser instead of a native window")
    ap.add_argument("--debug", action="store_true", help=argparse.SUPPRESS)
    sub = ap.add_subparsers(dest="cmd")
    s = sub.add_parser("serve", help="run the local server only")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--open", action="store_true", help="open the browser")
    s = sub.add_parser("run", help="run a setup headless")
    s.add_argument("project")
    s.add_argument("setup", help="setup id or name")
    s.add_argument("--preset", choices=["preview", "standard", "high", "custom"])
    s.add_argument("--report", help="write an HTML report to this file")
    s.add_argument("--json", action="store_true", help="also print the metrics as JSON")
    s.add_argument("--timeout", type=float, default=0)
    s.add_argument("--force-rerun", action="store_true", help="ignore the result cache")
    s.add_argument("--force", action="store_true", help="open even if the project looks open elsewhere")
    s.add_argument("--quiet", action="store_true")
    s = sub.add_parser("report", help="write an HTML report (one run, or several to compare)")
    s.add_argument("project")
    s.add_argument("run", nargs="+")
    s.add_argument("--compare", help="baseline run id")
    s.add_argument("--level", choices=["beginner", "advanced"], default="beginner")
    s.add_argument("-o", "--output")
    sub.add_parser("examples", help="list example projects")
    s = sub.add_parser("example", help="create an example project")
    s.add_argument("id")
    s.add_argument("--folder")
    sub.add_parser("info", help="hardware, solvers and settings")
    args = ap.parse_args(argv)
    handlers = {None: cmd_app, "serve": cmd_serve, "run": cmd_run, "report": cmd_report, "examples": cmd_examples,
                "example": cmd_example, "info": cmd_info}
    return handlers[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
