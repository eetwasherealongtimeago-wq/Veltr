"""In-app updater: versions, release selection, verified download, and the macOS swap helper."""
import hashlib
import http.server
import json
import os
import shutil
import subprocess
import sys
import threading

import pytest

from veltr.app import updates as U


def test_version_order():
    order = ["0.1.0", "0.1.1", "0.2.0-alpha", "0.2.0-beta.1", "0.2.0-beta.2", "0.2.0-beta.10", "0.2.0", "0.10.0", "1.0.0"]
    keys = [U.parse_version(v) for v in order]
    assert keys == sorted(keys)
    assert U.is_newer("v0.2.0", "0.1.9") and not U.is_newer("0.2.0", "0.2.0") and not U.is_newer("0.2.0-beta.1", "0.2.0")


def test_expected_sha256():
    h = "a" * 64
    text = f"{'b' * 64}  Veltr-1.0.0-mac-x64.zip\n{h} *Veltr-1.0.0-win-x64-setup.exe\nnot a line\n"
    assert U.expected_sha256(text, "Veltr-1.0.0-win-x64-setup.exe") == h
    assert U.expected_sha256(text, "Veltr-1.0.0-mac-arm64.zip") is None


class _Release(http.server.BaseHTTPRequestHandler):
    files: dict = {}
    release: dict = {}

    def do_GET(self):  # noqa: N802
        if self.path.endswith("/releases/latest"):
            body = json.dumps(self.release).encode()
        elif self.path.startswith("/dl/") and self.path[4:] in self.files:
            body = self.files[self.path[4:]]
        else:
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


@pytest.fixture
def release_server(monkeypatch, tmp_path):
    monkeypatch.setenv("VELTR_HOME", str(tmp_path / "home"))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Release)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    monkeypatch.setattr(U, "API", base)
    name = "Veltr-9.9.9-win-x64-setup.exe"
    monkeypatch.setattr(U, "asset_name", lambda v: f"Veltr-{v}-win-x64-setup.exe")
    # On a Mac the download is unpacked and signed straight away; that step has its own test below.
    monkeypatch.setattr(U, "prepare_mac_bundle", lambda zip_path, dest: os.path.join(dest, "Veltr.app"))
    payload = os.urandom(300_000)
    _Release.files = {name: payload, "SHA256SUMS.txt": f"{hashlib.sha256(payload).hexdigest()}  {name}\n".encode()}
    _Release.release = {"tag_name": "v9.9.9", "body": "- notes", "published_at": "2026-12-01T00:00:00Z", "html_url": base,
                        "assets": [{"name": n, "browser_download_url": f"{base}/dl/{n}", "size": len(b)} for n, b in _Release.files.items()]}
    yield name, payload
    srv.shutdown()


def test_check_and_verified_download(release_server):
    name, payload = release_server
    m = U.UpdateManager()
    st = m.check(background=False)
    assert st["available"] and st["latest"]["version"] == "9.9.9" and st["latest"]["asset"]["name"] == name
    m.download(background=False)
    ready = m.state["ready"]
    assert m.state["phase"] == "ready" and ready["version"] == "9.9.9", m.state["error"]
    assert open(ready["file"], "rb").read() == payload and ready["sha256"] == hashlib.sha256(payload).hexdigest()


def test_tampered_download_is_rejected(release_server):
    name, _ = release_server
    _Release.files[name] = b"tampered" + _Release.files[name][8:]
    m = U.UpdateManager()
    m.check(background=False)
    m.download(background=False)
    assert m.state["phase"] == "error" and "Checksum mismatch" in m.state["error"]
    assert not os.path.exists(os.path.join(m.dir, "9.9.9"))  # nothing kept


def test_no_release_published(monkeypatch, tmp_path):
    monkeypatch.setenv("VELTR_HOME", str(tmp_path))
    monkeypatch.setattr(U, "fetch_release", lambda channel, version=None: None)
    st = U.UpdateManager().check(background=False)
    assert not st["available"] and "No release" in st["message"]


def test_mark_ready_only_for_the_expected_version(monkeypatch, tmp_path):
    monkeypatch.setenv("VELTR_HOME", str(tmp_path))
    m = U.UpdateManager()
    json.dump({"mode": "install", "from": "0.0.1", "to": "0.0.0-not-this"}, open(m.pending_path, "w"))
    assert m.mark_ready() is None and not os.path.exists(m.marker)
    json.dump({"mode": "install", "from": "0.0.1", "to": U.__version__}, open(m.pending_path, "w"))
    n = m.mark_ready()
    assert os.path.exists(m.marker) and not os.path.exists(m.pending_path) and "0.0.1" in n["text"]


def test_restored_notice_after_failed_update(monkeypatch, tmp_path):
    monkeypatch.setenv("VELTR_HOME", str(tmp_path))
    d = tmp_path / "updates"
    d.mkdir()
    (d / "failed.txt").write_text("Veltr 9.9.9 didn't pass its start-up check, so 0.1.0 was put back.")
    m = U.UpdateManager()
    assert m.notice["kind"] == "restored" and "put back" in m.notice["text"]
    assert not (d / "failed.txt").exists()


@pytest.mark.skipif(sys.platform != "darwin", reason="uses macOS's ditto and codesign")
def test_prepare_mac_bundle(tmp_path):
    """A downloaded zip is unpacked with ditto and the app signed ad hoc, as install.sh does."""
    import plistlib
    app = tmp_path / "src" / "Veltr.app"
    (app / "Contents" / "MacOS").mkdir(parents=True)
    shutil.copy("/usr/bin/true", app / "Contents" / "MacOS" / "Veltr")
    (app / "Contents" / "Info.plist").write_bytes(plistlib.dumps({
        "CFBundleExecutable": "Veltr", "CFBundleIdentifier": "app.veltr.test", "CFBundlePackageType": "APPL",
        "CFBundleShortVersionString": "9.9.9"}))
    z = tmp_path / "Veltr-9.9.9-mac.zip"
    subprocess.run(["ditto", "-c", "-k", "--sequesterRsrc", "--keepParent", str(app), str(z)], check=True)
    out = U.prepare_mac_bundle(str(z), str(tmp_path / "incoming"))
    assert out == str(tmp_path / "incoming" / "Veltr.app")
    subprocess.run(["codesign", "--verify", "--deep", "--strict", out], check=True)
    assert U.installed_version(out) == "9.9.9"
    with pytest.raises(RuntimeError):
        (tmp_path / "bad.zip").write_bytes(os.urandom(1000))
        U.prepare_mac_bundle(str(tmp_path / "bad.zip"), str(tmp_path / "incoming2"))


# ----------------------------------------------------------------- macOS helper, with fake bundles
@pytest.mark.skipif(sys.platform == "win32" or not shutil.which("sh"), reason="needs a POSIX shell")
@pytest.mark.parametrize("healthy", [True, False])
@pytest.mark.parametrize("mode", ["install", "swap"])
def test_mac_helper_swaps_and_restores(tmp_path, healthy, mode):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    marker, failed = tmp_path / "healthy.marker", tmp_path / "failed.txt"
    # `open` starts the app: a healthy one writes the marker
    (bin_dir / "open").write_text(f"#!/bin/sh\n{'touch ' + str(marker) if healthy else 'true'}\necho opened \"$1\" >> {tmp_path}/opened\n")
    (bin_dir / "pkill").write_text("#!/bin/sh\nexit 0\n")
    for f in bin_dir.iterdir():
        f.chmod(0o755)

    def bundle(path, version):
        os.makedirs(path / "Contents", exist_ok=True)
        (path / "Contents" / "version").write_text(version)

    apps = tmp_path / "Applications"
    cur, keep, incoming = apps / "Veltr.app", tmp_path / "data" / "previous" / "Veltr.app", tmp_path / "dl" / "Veltr.app"
    bundle(cur, "1.0")
    if mode == "install":
        bundle(incoming, "2.0")
    else:
        bundle(keep, "0.9")
    script = tmp_path / "helper.sh"
    script.write_text(U.MAC_HELPER)
    dead = subprocess.Popen(["true"])
    dead.wait()
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"}
    new = "2.0" if mode == "install" else "0.9"
    r = subprocess.run(["sh", str(script), mode, str(dead.pid), str(cur), str(incoming), str(keep), str(marker), str(failed),
                        "2", "1.0", new, str(tmp_path / "data"), str(tmp_path / "cache"), "0"],
                       env=env, capture_output=True, text=True, timeout=60)
    version = (cur / "Contents" / "version").read_text()
    if healthy:
        assert r.returncode == 0, r.stdout + r.stderr
        assert version == new and (keep / "Contents" / "version").read_text() == "1.0"
        assert not failed.exists()
    else:
        assert r.returncode == 1
        assert version == "1.0", "the previous version must be put back"
        assert "put back" in failed.read_text()
        if mode == "swap":
            assert (keep / "Contents" / "version").read_text() == "0.9"
    assert not list(apps.glob("Veltr.app.*")), "no staging bundles left behind"


@pytest.mark.skipif(sys.platform == "win32" or not shutil.which("sh"), reason="needs a POSIX shell")
@pytest.mark.parametrize("purge", [False, True])
def test_mac_helper_uninstall(tmp_path, purge):
    cur, keep = tmp_path / "Applications" / "Veltr.app", tmp_path / "data" / "previous" / "Veltr.app"
    for p in (cur, keep, tmp_path / "cache"):
        os.makedirs(p)
    (tmp_path / "data" / "settings.json").write_text("{}")
    projects = tmp_path / "Veltr Projects"
    projects.mkdir()
    script = tmp_path / "helper.sh"
    script.write_text(U.MAC_HELPER)
    dead = subprocess.Popen(["true"])
    dead.wait()
    r = subprocess.run(["sh", str(script), "uninstall", str(dead.pid), str(cur), "", str(keep), str(tmp_path / "m"), str(tmp_path / "f"),
                        "2", "1.0", "1.0", str(tmp_path / "data"), str(tmp_path / "cache"), "1" if purge else "0"],
                       capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    assert not cur.exists() and not keep.exists() and projects.exists()
    assert (tmp_path / "data").exists() != purge and (tmp_path / "cache").exists() != purge


# ----------------------------------------------------------------- Windows helper, with fake programs
# On Windows the helper runs in Windows PowerShell 5.1, as in the app, with a small compiled stand-in
# for Veltr.exe and the setup program. Elsewhere it runs in PowerShell 7 (pwsh) with shell scripts.
_PS = "powershell.exe" if sys.platform == "win32" else "pwsh"
needs_ps = pytest.mark.skipif(not shutil.which(_PS), reason=f"needs {_PS}")
TEST_KEY = "HKCU:\\Software\\VeltrTests\\Uninstall\\Veltr"  # never the real uninstall key

_FAKE_CS = r"""
using System; using System.IO;
public static class FakeVeltr {
  public static int Main(string[] args) {
    string dir = AppDomain.CurrentDomain.BaseDirectory;
    string plan = Path.Combine(dir, "installer.txt");
    if (File.Exists(plan)) {  // acting as the setup program: copy the payload into the install folder
      string[] l = File.ReadAllLines(plan);
      Directory.CreateDirectory(l[1]);
      foreach (string f in Directory.GetFiles(l[0])) File.Copy(f, Path.Combine(l[1], Path.GetFileName(f)), true);
      return 0;
    }
    string envOut = Environment.GetEnvironmentVariable("ENV_OUT");  // what this copy inherited, for the tests
    if (!string.IsNullOrEmpty(envOut)) {
      string text = "";
      foreach (string k in new string[] { "_PYI_ARCHIVE_FILE", "_PYI_PARENT_PROCESS_LEVEL", "PYINSTALLER_RESET_ENVIRONMENT" })
        text += k + "=" + (Environment.GetEnvironmentVariable(k) ?? "") + "\n";
      File.WriteAllText(envOut, text);
    }
    if (File.Exists(Path.Combine(dir, "healthy"))) File.WriteAllText(Environment.GetEnvironmentVariable("MARKER"), "ok");
    return 0;
  }
}
"""


@pytest.fixture(scope="module")
def fake_exe_bin(tmp_path_factory):
    if sys.platform != "win32":
        return None
    d = tmp_path_factory.mktemp("fakebin")
    (d / "fake.cs").write_text(_FAKE_CS)
    out = d / "fake.exe"
    subprocess.run([_PS, "-NoProfile", "-Command",
                    f"Add-Type -TypeDefinition (Get-Content -Raw '{d / 'fake.cs'}') -OutputAssembly '{out}' -OutputType ConsoleApplication"],
                   check=True, timeout=120)
    return out


def _fake_exe(path, healthy: bool, binary):
    """A stand-in for Veltr.exe: when started it writes the marker if this copy is healthy."""
    os.makedirs(path.parent, exist_ok=True)
    if binary:
        shutil.copy(binary, path)
        if healthy:
            (path.parent / "healthy").write_text("1")
    else:
        env_out = ('[ -z "$ENV_OUT" ] || printf "_PYI_ARCHIVE_FILE=%s\\n_PYI_PARENT_PROCESS_LEVEL=%s\\nPYINSTALLER_RESET_ENVIRONMENT=%s\\n" '
                   '"$_PYI_ARCHIVE_FILE" "$_PYI_PARENT_PROCESS_LEVEL" "$PYINSTALLER_RESET_ENVIRONMENT" > "$ENV_OUT"\n')
        path.write_text("#!/bin/sh\n" + env_out + ('touch "$MARKER"\n' if healthy else "true\n"))
        path.chmod(0o755)


def _fake_installer(path, payload, inst, binary):
    """A stand-in for the setup program: copies the new version into the install folder, as NSIS does."""
    if binary:
        shutil.copy(binary, path)
        (path.parent / "installer.txt").write_text(f"{payload}\n{inst}\n")
    else:
        path.write_text(f'#!/bin/sh\nmkdir -p "{inst}" && cp -p "{payload}"/* "{inst}/"\n')
        path.chmod(0o755)


def _run_win_helper(tmp_path, mode, inst, prev, installer, marker, failed, new, data, purge=False, pid=0, env=None):
    script = tmp_path / "helper.ps1"
    script.write_text(U.WIN_HELPER, encoding="utf-8-sig")
    argv = [_PS, "-NoProfile", "-NonInteractive"] + (["-ExecutionPolicy", "Bypass"] if sys.platform == "win32" else [])
    argv += ["-File", str(script), "-Mode", mode, "-AppPid", str(pid), "-InstallDir", str(inst), "-Previous", str(prev),
             "-Installer", str(installer), "-Marker", str(marker), "-Failed", str(failed), "-Timeout", "5",
             "-OldVersion", "1.0", "-NewVersion", new, "-DataDir", str(data), "-Purge", "1" if purge else "0",
             "-RegKey", TEST_KEY]
    return subprocess.run(argv, env={**os.environ, "MARKER": str(marker), **(env or {})}, capture_output=True, text=True, timeout=180)


@needs_ps
@pytest.mark.parametrize("healthy", [True, False])
@pytest.mark.parametrize("mode", ["install", "swap"])
def test_windows_helper_swaps_and_restores(tmp_path, healthy, mode, fake_exe_bin):
    inst, prev = tmp_path / "Programs" / "Veltr", tmp_path / "Programs" / "Veltr.previous"
    marker, failed = tmp_path / "healthy.marker", tmp_path / "failed.txt"
    _fake_exe(inst / "Veltr.exe", True, fake_exe_bin)
    (inst / "version").write_text("1.0")
    installer = tmp_path / "setup" / "setup.exe"
    os.makedirs(installer.parent)
    if mode == "install":
        payload = tmp_path / "payload"
        _fake_exe(payload / "Veltr.exe", healthy, fake_exe_bin)
        (payload / "version").write_text("2.0")
        _fake_installer(installer, payload, inst, fake_exe_bin)
        new = "2.0"
    else:
        _fake_exe(prev / "Veltr.exe", healthy, fake_exe_bin)
        (prev / "version").write_text("0.9")
        new = "0.9"
    r = _run_win_helper(tmp_path, mode, inst, prev, installer, marker, failed, new, tmp_path / "data")
    version = (inst / "version").read_text()
    if healthy:
        assert r.returncode == 0, r.stdout + r.stderr
        assert version == new and (prev / "version").read_text() == "1.0"
        assert not failed.exists()
        if mode == "install":
            assert not installer.exists(), "the downloaded setup program is removed after a good install"
    else:
        assert r.returncode == 1, r.stdout + r.stderr
        assert version == "1.0", "the previous version must be put back"
        assert "put back" in failed.read_text()
        if mode == "swap":
            assert (prev / "version").read_text() == "0.9"
    assert not (tmp_path / "Programs" / "Veltr.swap").exists()


@needs_ps
def test_windows_helper_starts_the_new_version_as_a_program_of_its_own(tmp_path, fake_exe_bin):
    """The helper inherits the old copy's environment, PyInstaller's variables included. With the same executable
    path, the new copy would take itself for one of the old copy's worker processes; the helper drops them."""
    inst, prev = tmp_path / "Programs" / "Veltr", tmp_path / "Programs" / "Veltr.previous"
    _fake_exe(inst / "Veltr.exe", True, fake_exe_bin)
    payload = tmp_path / "payload"
    _fake_exe(payload / "Veltr.exe", True, fake_exe_bin)
    installer = tmp_path / "setup" / "setup.exe"
    os.makedirs(installer.parent)
    _fake_installer(installer, payload, inst, fake_exe_bin)
    seen = tmp_path / "env.txt"
    inherited = {"ENV_OUT": str(seen), "_PYI_ARCHIVE_FILE": str(inst / "Veltr.exe"), "_PYI_PARENT_PROCESS_LEVEL": "1"}
    r = _run_win_helper(tmp_path, "install", inst, prev, installer, tmp_path / "m", tmp_path / "f", "2.0", tmp_path / "data",
                        env=inherited)
    assert r.returncode == 0, r.stdout + r.stderr
    env = dict(line.split("=", 1) for line in seen.read_text().splitlines() if "=" in line)
    assert env["_PYI_ARCHIVE_FILE"] == "" and env["_PYI_PARENT_PROCESS_LEVEL"] == ""
    assert env["PYINSTALLER_RESET_ENVIRONMENT"] == "1"


# ----------------------------------------------------------------- Windows installer
NSI = os.path.join(os.path.dirname(__file__), "..", "packaging", "windows", "veltr.nsi")


def test_installer_copies_the_programs_last():
    """Veltr.exe without its _internal folder stops with "No module named 'veltr'". Started from its shortcut while
    an update installs, it must find either no Veltr.exe or a complete copy, so the programs are copied last."""
    files = [ln.strip() for ln in open(NSI, encoding="utf-8") if ln.strip().startswith("File ")]
    assert files == ['File /r "${SRC}\\_internal"', 'File "${SRC}\\veltr-cli.exe"', 'File "${SRC}\\Veltr.exe"']


@pytest.mark.skipif(not (shutil.which("makensis") and shutil.which("7z")), reason="needs NSIS (makensis) and 7-Zip")
def test_built_installer_copies_the_programs_last(tmp_path):
    src = tmp_path / "Veltr"
    for rel in ("_internal/python312.dll", "_internal/base_library.zip", "_internal/veltr/__init__.py",
                "_internal/veltr/__main__.py", "_internal/webview/lib/WebView2Loader.dll", "Veltr.exe", "veltr-cli.exe"):
        (src / rel).parent.mkdir(parents=True, exist_ok=True)
        (src / rel).write_text(rel)
    out = tmp_path / "Veltr-9.9.9-win-x64-setup.exe"
    r = subprocess.run(["makensis", "-V2", "-DVERSION=9.9.9", "-DVIVERSION=9.9.9.0", f"-DSRC={src}", f"-DOUTFILE={out}",
                        os.path.basename(NSI)], cwd=os.path.dirname(NSI), capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    listing = subprocess.run(["7z", "l", "-slt", str(out)], capture_output=True, text=True, timeout=60).stdout
    paths = [ln[7:].replace("\\", "/") for ln in listing.splitlines() if ln.startswith("Path = ")][1:]  # [0] is the archive
    paths = [p for p in paths if not p.startswith("$PLUGINSDIR") and p != "Uninstall Veltr.exe"]  # the uninstaller is written last
    assert paths[-2:] == ["veltr-cli.exe", "Veltr.exe"], paths
    assert {"_internal/veltr/__init__.py", "_internal/python312.dll"} <= set(paths)


@needs_ps
@pytest.mark.parametrize("purge", [False, True])
def test_windows_helper_uninstall(tmp_path, purge):
    inst, prev, data = tmp_path / "Programs" / "Veltr", tmp_path / "Programs" / "Veltr.previous", tmp_path / "data"
    for p in (inst, prev, data):
        os.makedirs(p)
    (data / "settings.json").write_text("{}")
    projects = tmp_path / "Veltr Projects"
    projects.mkdir()
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    r = _run_win_helper(tmp_path, "uninstall", inst, prev, "", tmp_path / "m", tmp_path / "f", "1.0", data, purge, dead.pid)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "uninstalled" in r.stdout
    assert not inst.exists() and not prev.exists() and projects.exists()
    assert data.exists() != purge


# ----------------------------------------------------------------- the real hand-over: detached helper, as the app starts it
@pytest.mark.skipif(sys.platform not in ("win32", "darwin"), reason="the installed app's helpers run on Windows and macOS")
@pytest.mark.parametrize("purge", [False, True])
def test_uninstall_hand_over_runs_detached(monkeypatch, tmp_path, purge):
    """UpdateManager.uninstall starts the helper detached, exactly as the installed app does, and the helper
    removes the app and the kept previous version (and with purge, the data folder) once Veltr has quit."""
    import time
    home = tmp_path / "home"
    monkeypatch.setenv("VELTR_HOME", str(home))
    if sys.platform == "win32":
        app = tmp_path / "Programs" / "Veltr"
        prev = tmp_path / "Programs" / "Veltr.previous"
        (app / "_internal").mkdir(parents=True)
        (app / "Veltr.exe").write_bytes(b"MZ")
        kind = "windows"
    else:
        app = tmp_path / "Applications" / "Veltr.app"
        prev = home / "previous" / "Veltr.app"
        (app / "Contents" / "MacOS").mkdir(parents=True)
        kind = "mac"
    (prev / "x").mkdir(parents=True)
    monkeypatch.setattr(U, "installation", lambda: {"frozen": True, "kind": kind, "app_path": str(app), "can_install": True,
                                                    "reason": None, "previous_path": str(prev)})
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    monkeypatch.setattr(U.os, "getpid", lambda: dead.pid)  # the helper waits for "Veltr" (this pid) to quit
    m = U.UpdateManager()
    res = m.uninstall(purge=purge)
    monkeypatch.undo()
    for _ in range(240):
        if not app.exists() and not prev.exists() and home.exists() != purge:
            break
        time.sleep(0.5)
    time.sleep(0.5)
    log = open(res["log"], encoding="utf-8-sig").read() if os.path.exists(res["log"]) else "(no log)"
    extra = res["log"] + ".out"
    log += ("\n--- process output\n" + open(extra, encoding="utf-8", errors="replace").read()) if os.path.exists(extra) else ""
    assert not app.exists(), log
    assert not prev.exists(), log
    assert home.exists() != purge, log
    assert "uninstalled" in log, log
