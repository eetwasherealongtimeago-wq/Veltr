"""Veltr's MCP server (veltr mcp): the protocol, real solver results through the tools, working in the open app,
a clean stdout, and adding Veltr to Claude Desktop's config."""
import io
import json
import os
import subprocess
import sys

import pytest

from veltr.app import mcp as vmcp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("VELTR_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


def exchange(msgs, engine=None, drain_s=300.0):
    """Feed messages to a server (stdin ends after the last) and return its output messages. One worker, so the
    calls run in the order given (a client may send calls in parallel; these tests want a sequence)."""
    out = io.BytesIO()
    data = b"".join((m if isinstance(m, bytes) else json.dumps(m).encode()) + b"\n" for m in msgs)
    vmcp.Server(io.BytesIO(data), out, engine or vmcp.Engine(use_app=False), workers=1).serve(drain_s=drain_s)
    return [json.loads(line) for line in out.getvalue().splitlines()]


class Session:
    """A client session with one server: send a call, get its answer (the server runs in a thread)."""

    def __init__(self):
        import threading
        r, w = os.pipe()
        self._w = os.fdopen(w, "wb", buffering=0)
        self._r = os.fdopen(r, "rb")
        self.out = _Lines()
        self.srv = vmcp.Server(self._r, self.out, vmcp.Engine(use_app=False))
        self.th = threading.Thread(target=self.srv.serve, daemon=True)
        self.th.start()
        self.n = 0
        self.send(init())
        self.out.wait_for(0)

    def send(self, m):
        self._w.write(json.dumps(m).encode() + b"\n")

    def __call__(self, tool_name, **args):
        self.n += 1
        self.send(call(self.n, tool_name, **args))
        return result([self.out.wait_for(self.n)], self.n)

    def close(self):
        self._w.close()
        self.th.join(60)


class _Lines:
    """The server's output stream, collected by message id."""

    def __init__(self):
        import threading
        self.msgs, self.cv = {}, threading.Condition()

    def write(self, data):
        with self.cv:
            for line in data.splitlines():
                m = json.loads(line)
                self.msgs.setdefault(m.get("id"), m)
            self.cv.notify_all()

    def flush(self):
        pass

    def wait_for(self, mid, timeout=600):
        with self.cv:
            assert self.cv.wait_for(lambda: mid in self.msgs, timeout), f"no answer to {mid}"
            return self.msgs[mid]


@pytest.fixture
def session(home):
    s = Session()
    yield s
    s.close()


def init(version="2025-06-18", mid=0):
    return {"jsonrpc": "2.0", "id": mid, "method": "initialize",
            "params": {"protocolVersion": version, "capabilities": {}, "clientInfo": {"name": "test", "version": "0"}}}


def call(mid, tool_name, **args):
    return {"jsonrpc": "2.0", "id": mid, "method": "tools/call", "params": {"name": tool_name, "arguments": args}}


def result(out, mid):
    """A tool call's result: (parsed JSON or text, isError)."""
    r = next(m for m in out if m.get("id") == mid)["result"]
    text = r["content"][0]["text"]
    try:
        return json.loads(text), r["isError"]
    except ValueError:
        return text, r["isError"]


def test_handshake_versions_and_errors(home):
    out = exchange([init("2024-11-05", 1), init("2025-03-26", 2), init("2025-11-25", 3), init("2099-01-01", 4),
                    {"jsonrpc": "2.0", "id": 5, "method": "server/discover", "params": {}},
                    {"jsonrpc": "2.0", "id": 6, "method": "ping"},
                    {"jsonrpc": "2.0", "method": "notifications/initialized"},
                    b"{not json",
                    {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "no_such_tool"}},
                    {"jsonrpc": "2.0", "id": 8, "method": "resources/list"}])
    by_id = {m.get("id"): m for m in out}
    assert [by_id[i]["result"]["protocolVersion"] for i in (1, 2, 3, 4)] == ["2024-11-05", "2025-03-26", "2025-11-25", "2025-11-25"]
    info = by_id[1]["result"]
    assert info["serverInfo"]["name"] == "veltr" and "tools" in info["capabilities"]
    assert "not a safety certification" in info["instructions"] and "Never estimate" in info["instructions"]
    assert by_id[5]["error"]["code"] == -32601  # newer clients probe this, then fall back to initialize
    assert by_id[6]["result"] == {}
    assert by_id[None]["error"]["code"] == -32700
    assert by_id[7]["error"]["code"] == -32602
    assert by_id[8]["error"]["code"] == -32601
    assert len(out) == 9  # ten messages in; the notification got no answer


def test_tool_list_is_well_formed(home):
    tools = exchange([init(), {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}])[1]["result"]["tools"]
    names = [t["name"] for t in tools]
    assert len(names) == len(set(names)) >= 25
    for t in tools:
        s = t["inputSchema"]
        assert s["type"] == "object" and set(s["required"]) <= set(s["properties"]), t["name"]
        assert t["description"] and t["title"]
        a = t["annotations"]
        assert isinstance(a["readOnlyHint"], bool) and a["openWorldHint"] is False
    ro = {t["name"] for t in tools if t["annotations"]["readOnlyHint"]}
    assert {"status", "get_project", "get_run", "list_simulation_types", "estimate_run"} <= ro
    assert not ro & {"run_setup", "delete_entity", "create_entity", "save_report", "import_model"}
    destructive = {t["name"] for t in tools if t["annotations"]["destructiveHint"]}
    assert destructive == {"delete_entity", "cancel_run"}


def test_results_come_from_the_solver(session):
    """A run through the tools reports exactly what the solver stored, with its validation basis."""
    proj, err = session("create_project", example="beam")
    assert not err
    static = next(s for s in proj["setups"] if s["type"] == "structural.static")
    model = proj["models"][0]["id"]
    r, err = session("run_setup", setup=static["id"], wait_seconds=300)
    assert not err and r["status"] == "done", r
    assert r["validation_status"] == "validated" and r["solver"] and r["fidelity_note"] and r["assumptions"]
    assert "not a safety certification" in r["note"]
    stored = json.load(open(os.path.join(proj["project"]["path"], "runs", r["id"], "run.json")))
    assert len(r["metrics"]) == len(stored["metrics"])
    for m in r["metrics"]:
        assert m["unit"] == (stored["metrics"][m["name"]].get("unit") or "")
        assert m["value"] == pytest.approx(stored["metrics"][m["name"]]["value"], rel=1e-5)
    r2, _ = session("run_setup", setup=static["id"], rerun=True, label="again", wait_seconds=300)
    assert r2["status"] == "done" and r2["id"] != r["id"] and not r2.get("cached_from")
    cached, _ = session("run_setup", setup=static["id"], wait_seconds=300)
    assert cached["cached_from"]  # same inputs: the stored result, not a new number
    cmp_, err = session("compare_runs", a=r["id"], b=r2["id"])
    assert not err and cmp_["rows"]
    rep, err = session("save_report", run=r["id"])
    assert not err and os.path.exists(rep["report"]) and "<html" in open(rep["report"], encoding="utf-8").read().lower()
    msg, err = session("save_report", run=r["id"])
    assert err and "exists" in msg
    msg, err = session("delete_entity", kind="models", id=model)
    assert err and "used by" in msg  # the setups use the model: refused without even_if_used
    msg, err = session("get_project", bogus=1)
    assert err and "unknown argument" in msg
    msg, err = session("run_setup")
    assert err and "missing" in msg
    setup, err = session("get_entity", kind="setups", id=static["id"])
    assert not err and setup["supports"] and setup["type"] == "structural.static"
    upd, err = session("update_entity", kind="setups", id=static["id"], changes={"params": {"element_size": 0.025}})
    assert not err and upd["params"]["element_size"] == 0.025
    p, _ = session("get_project")
    assert next(x for x in p["runs"] if x["id"] == r["id"]).get("stale")  # its inputs changed


def test_lap_chart_keeps_its_extremes(session):
    proj, _ = session("create_project", example="concept-gt")
    lap = next(s for s in proj["setups"] if s["type"] == "vehicle.lapsim")
    r, err = session("run_setup", setup=lap["id"], wait_seconds=300)
    assert not err and r["status"] == "done"
    assert {"speed", "gg"} <= {c["name"] for c in r["charts"]}
    ch, err = session("get_run", run=r["id"], chart="speed")
    s = ch["chart"]["series"][0]
    assert len(s["y"]) <= 200 < s["points"]
    slowest = next(m["value"] for m in r["metrics"] if "Slowest" in m["label"])
    assert s["min"] == pytest.approx(slowest, rel=1e-3) and min(s["y"]) == s["min"] and max(s["y"]) == s["max"]
    t, err = session("track_info", track="nordschleife")
    assert not err and 20700 < t["length_m"] < 20850
    w = t["measured_width_m"]  # the surveyed edges, not one width for the whole track
    assert 6 < w["min"] < w["p5"] < w["median"] < w["p95"] < w["max"] and 8.5 < w["median"] < 9.5
    v, err = session("create_vehicle", template="ev", name="Test EV")
    assert not err and v["characteristics"]["mass_kg"] > 1500
    run, err = session("estimate_run", setup=lap["id"])
    assert not err and "estimate" in run


def test_works_in_the_open_app(home):
    """With the app open, the tools act on the app's own state; when it closes, they fall back to their own engine."""
    from veltr.__main__ import _stop, start_server
    server, url, st = start_server(0)
    try:
        sess = vmcp.session_path()
        with open(sess, "w", encoding="utf-8") as f:  # as the app writes it, from another process
            json.dump({"pid": -1, "port": server.config.port, "token": st.token}, f)
        eng = vmcp.Engine()
        srv = vmcp.Server(io.BytesIO(), io.BytesIO(), eng)
        srv._call(1, vmcp.TOOLS["create_project"], {"name": "From Claude"}, None, __import__("threading").Event())
        assert eng.mode == "app" and st.project is not None and st.project.name == "From Claude"
        status = vmcp.TOOLS["status"].fn(vmcp.Ctx(eng), {})
        assert "open Veltr app" in status["connected_to"] and status["open_project"]["name"] == "From Claude"
    finally:
        _stop(server, st)
    os.remove(sess)
    out = io.BytesIO()
    srv = vmcp.Server(io.BytesIO(), out, eng)
    srv._call(2, vmcp.TOOLS["status"], {}, None, __import__("threading").Event())
    text = json.loads(out.getvalue())["result"]["content"][0]["text"]
    assert text.startswith("Note: The Veltr app was closed") and eng.mode == "background"
    assert json.loads(text.split("\n", 1)[1])["open_project"] is None
    eng.shutdown()


def test_session_file(home):
    vmcp.publish_session(12345, "tok", "app")
    s = vmcp.read_session()
    assert s["port"] == 12345 and s["token"] == "tok" and s["pid"] == os.getpid()
    if os.name == "posix":
        assert os.stat(vmcp.session_path()).st_mode & 0o077 == 0  # only this user can read the token
    vmcp.clear_session()
    assert vmcp.read_session() is None
    with open(vmcp.session_path(), "w") as f:
        json.dump({"pid": -1, "port": 1, "token": "x"}, f)
    vmcp.clear_session()  # another window's session is left alone
    assert vmcp.read_session()["pid"] == -1


def test_stdout_carries_only_the_protocol(home):
    """The real program over pipes: every line on stdout is a JSON-RPC message, also while a solver runs."""
    env = dict(os.environ, VELTR_HOME=str(home), PYTHONPATH=ROOT)
    p = subprocess.Popen([sys.executable, "-m", "veltr", "mcp"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, cwd=str(home.parent), env=env)
    lines = []

    def ask(m):
        p.stdin.write(json.dumps(m).encode() + b"\n")
        p.stdin.flush()
        if "id" not in m:
            return None
        while True:
            line = p.stdout.readline()
            assert line, p.stderr.read().decode()[-2000:]
            lines.append(line)
            msg = json.loads(line)
            if msg.get("id") == m["id"]:
                return msg

    try:
        ask(init())
        ask({"jsonrpc": "2.0", "method": "notifications/initialized"})
        proj, _ = result([ask(call(1, "create_project", example="beam"))], 1)
        sid = next(s["id"] for s in proj["setups"] if s["type"] == "structural.static")
        m = ask({**call(2, "run_setup", setup=sid, wait_seconds=300), "params": {
            "name": "run_setup", "arguments": {"setup": sid, "wait_seconds": 300}, "_meta": {"progressToken": "t"}}})
        r, err = result([m], 2)
        assert not err and r["status"] == "done"
    finally:
        p.stdin.close()
        p.wait(60)
    assert p.returncode == 0
    assert all(json.loads(x)["jsonrpc"] == "2.0" for x in lines)  # nothing else was printed to stdout


def test_official_sdk_client(home):
    """The MCP Python SDK's own client (as other MCP hosts use) negotiates, lists tools and calls one."""
    sdk = pytest.importorskip("mcp.client.stdio", reason="the MCP SDK is only needed for this check (extra test-mcp)")
    import asyncio

    from mcp import Client

    async def go():
        params = sdk.StdioServerParameters(command=sys.executable, args=["-m", "veltr", "mcp"],
                                           env={"VELTR_HOME": str(home), "PYTHONPATH": ROOT}, cwd=str(home.parent))
        async with Client(params) as c:
            tools = await c.list_tools()
            r = await c.call_tool("list_library", {"what": "tracks"})
            bad = await c.call_tool("get_run", {})
            return [t.name for t in tools.tools], json.loads(r.content[0].text), bad
    names, tracks, bad = asyncio.run(go())
    assert "run_setup" in names and "nordschleife" in {t["id"] for t in tracks}
    assert bad.is_error and "missing" in bad.content[0].text


def test_claude_desktop_config(tmp_path, monkeypatch):
    fn = tmp_path / "Claude" / "claude_desktop_config.json"
    monkeypatch.setattr(vmcp, "claude_desktop_config_path", lambda: str(fn))
    fn.parent.mkdir()
    old = {"globalShortcut": "Ctrl+Space", "mcpServers": {"files": {"command": "npx", "args": ["x"]}}}
    fn.write_text(json.dumps(old))
    assert vmcp.client_config()["claude_desktop"]["configured"] is False
    r = vmcp.add_to_claude_desktop()
    cfg = json.loads(fn.read_text())
    assert cfg["globalShortcut"] == "Ctrl+Space" and cfg["mcpServers"]["files"] == old["mcpServers"]["files"]
    assert cfg["mcpServers"]["veltr"]["command"] == vmcp.launch_command()["command"]
    assert cfg["mcpServers"]["veltr"]["args"][-1] == "mcp"
    assert json.loads(open(r["backup"]).read()) == old
    c = vmcp.client_config()
    assert c["claude_desktop"]["configured"] is True and "mcp" in c["claude_code"]
    fn.write_text("{broken")
    with pytest.raises(ValueError, match="not valid JSON"):
        vmcp.add_to_claude_desktop()
    assert fn.read_text() == "{broken"  # left as it was
