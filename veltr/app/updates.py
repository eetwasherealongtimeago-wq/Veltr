"""In-app updates: check GitHub releases, download and verify, then hand over to a helper.

The flow mirrors the install scripts (install.ps1 / install.sh):

1. ``check`` asks the GitHub releases API for the newest release on the chosen channel
   (stable = latest release, beta = newest including pre-releases) and picks the package
   for this computer: ``Veltr-<v>-win-x64-setup.exe`` or ``Veltr-<v>-mac-<arch>.zip``.
2. ``download`` streams it into the data folder, checks it against the release's
   ``SHA256SUMS.txt`` and, on macOS, unpacks it and signs it ad hoc (as install.sh does).
   Nothing changes on disk outside ``<data>/updates`` until this has passed.
3. ``install`` writes a small helper script, starts it detached and asks Veltr to quit. The
   helper waits for Veltr to exit, keeps the installed copy as the previous version, puts the
   new one in place and starts it. The new copy reports healthy once its window has loaded
   the workspace (``/api/app/ready`` writes the marker file); if it doesn't within the
   timeout, the helper puts the previous version back and Veltr shows why on its next start.
4. ``switch_back`` swaps the previous version back in the same way, and ``uninstall``
   removes the app (and, if asked, Veltr's settings, caches and logs; never projects).

Only the packaged app can replace itself. Running from source or pip, ``check`` still reports
new versions but installing is left to git or pip.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

from .. import __version__
from . import paths

REPO = os.environ.get("VELTR_UPDATE_REPO", "eetwasherealongtimeago-wq/Veltr")
API = os.environ.get("VELTR_UPDATE_API", "https://api.github.com").rstrip("/")
CHECK_INTERVAL_S = 20 * 3600
HEALTH_TIMEOUT_S = 90


# --------------------------------------------------------------------------- versions
def parse_version(v: str) -> tuple:
    """Sortable key for versions like 1.2.3 and 1.2.3-beta.2 (a release sorts after its pre-releases)."""
    v = (v or "").strip().lstrip("vV")
    core, _, pre = v.partition("-")
    core = core.split("+", 1)[0]
    nums = []
    for part in core.split(".")[:3]:
        m = re.match(r"\d+", part)
        nums.append(int(m.group()) if m else 0)
    nums += [0] * (3 - len(nums))
    if not pre:
        return (*nums, 1, ())
    ids = tuple((0, int(p), "") if p.isdigit() else (1, 0, p) for p in pre.split("."))
    return (*nums, 0, ids)


def is_newer(candidate: str, current: str) -> bool:
    return parse_version(candidate) > parse_version(current)


# --------------------------------------------------------------------------- this installation
def mac_arch() -> str:
    """arm64 on Apple Silicon, also when this process runs under Rosetta."""
    if platform.machine() == "arm64":
        return "arm64"
    try:
        r = subprocess.run(["sysctl", "-in", "hw.optional.arm64"], capture_output=True, text=True, timeout=5)
        if r.stdout.strip() == "1":
            return "arm64"
    except Exception:
        pass
    return "x64"


def asset_name(version: str) -> str | None:
    if sys.platform == "win32":
        return f"Veltr-{version}-win-x64-setup.exe"
    if sys.platform == "darwin":
        return f"Veltr-{version}-mac-{mac_arch()}.zip"
    return None


def installation() -> dict:
    """Where this copy of Veltr lives and whether it can replace itself."""
    frozen = bool(getattr(sys, "frozen", False))
    out = {"frozen": frozen, "kind": "source", "app_path": None, "can_install": False, "reason": None,
           "previous_path": None}
    if not frozen:
        out["reason"] = ("Veltr is running from its source code or a Python environment, so it can't replace itself. "
                         "Update with git pull or pip, or install the packaged app.")
        return out
    exe = os.path.abspath(sys.executable)
    if sys.platform == "win32":
        app = os.path.dirname(exe)
        out.update(kind="windows", app_path=app, previous_path=app.rstrip("\\/") + ".previous")
    elif sys.platform == "darwin":
        app = exe
        while app and not app.endswith(".app") and os.path.dirname(app) != app:
            app = os.path.dirname(app)
        if not app.endswith(".app"):
            out.update(kind="mac", reason="Veltr isn't running from an app bundle.")
            return out
        out.update(kind="mac", app_path=app, previous_path=os.path.join(paths.data_dir(), "previous", "Veltr.app"))
    else:
        out.update(kind="linux", app_path=os.path.dirname(exe),
                   reason="Automatic updates are available for Windows and macOS. On Linux, download the new version.")
        return out
    parent = os.path.dirname(out["app_path"])
    if not os.access(parent, os.W_OK):
        out["reason"] = f"Veltr can't write to {parent}, so it can't replace itself. Run the install command again instead."
        return out
    out["can_install"] = True
    return out


def installed_version(app_path: str | None) -> str | None:
    """Version of an installed copy on disk (used for the kept previous version)."""
    if not app_path or not os.path.exists(app_path):
        return None
    try:
        if app_path.endswith(".app"):
            import plistlib
            with open(os.path.join(app_path, "Contents", "Info.plist"), "rb") as f:
                return plistlib.load(f).get("CFBundleShortVersionString")
        for rel in (("_internal", "veltr", "__init__.py"), ("veltr", "__init__.py")):
            fn = os.path.join(app_path, *rel)
            if os.path.exists(fn):
                m = re.search(r'__version__\s*=\s*"([^"]+)"', open(fn, encoding="utf-8").read())
                if m:
                    return m.group(1)
    except Exception:
        pass
    return None


# --------------------------------------------------------------------------- network
def _ssl_context():
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def _request(url: str, accept: str = "application/vnd.github+json"):
    req = urllib.request.Request(url, headers={"User-Agent": f"Veltr-updater/{__version__}", "Accept": accept})
    return urllib.request.urlopen(req, timeout=20, context=_ssl_context() if url.startswith("https:") else None)


def _get_json(url: str):
    with _request(url) as r:
        return json.loads(r.read().decode("utf-8"))


def fetch_release(channel: str = "stable", version: str | None = None) -> dict | None:
    """The release to offer: a given version, the latest stable one, or the newest including pre-releases."""
    base = f"{API}/repos/{REPO}/releases"
    try:
        if version:
            return _get_json(f"{base}/tags/v{version.lstrip('v')}")
        if channel == "beta":
            rels = [r for r in _get_json(f"{base}?per_page=15") if not r.get("draft")]
            rels.sort(key=lambda r: parse_version(r.get("tag_name", "")), reverse=True)
            return rels[0] if rels else None
        return _get_json(f"{base}/latest")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        if e.code == 403:
            raise RuntimeError("GitHub is limiting requests from this network for now. Try again in an hour.") from e
        raise RuntimeError(f"GitHub answered {e.code} {e.reason}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"Couldn't reach GitHub ({e.reason}). Check the internet connection.") from e


def describe_release(rel: dict) -> dict:
    tag = rel.get("tag_name", "")
    ver = tag.lstrip("vV")
    want = asset_name(ver)
    assets = {a["name"]: a for a in rel.get("assets", [])}
    a = assets.get(want) if want else None
    sums = assets.get("SHA256SUMS.txt")
    return {
        "version": ver, "tag": tag, "name": rel.get("name") or tag, "notes": rel.get("body") or "",
        "published_at": rel.get("published_at"), "url": rel.get("html_url"), "prerelease": bool(rel.get("prerelease")),
        "asset": {"name": a["name"], "url": a["browser_download_url"], "size": a.get("size")} if a else None,
        "asset_expected": want,
        "sums_url": sums["browser_download_url"] if sums else None,
    }


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def expected_sha256(sums_text: str, name: str) -> str | None:
    for line in sums_text.splitlines():
        parts = line.strip().split()
        if len(parts) == 2 and parts[1].lstrip("*") == name and re.fullmatch(r"[0-9a-fA-F]{64}", parts[0]):
            return parts[0].lower()
    return None


# --------------------------------------------------------------------------- helper scripts
WIN_HELPER = r"""param([string]$Mode, [int]$AppPid, [string]$InstallDir, [string]$Previous, [string]$Installer,
      [string]$Marker, [string]$Failed, [int]$Timeout, [string]$OldVersion, [string]$NewVersion, [string]$DataDir, [int]$Purge,
      [string]$Log, [string]$RegKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\Veltr')
# Veltr update helper (written by Veltr, run after it quits). Modes: install, swap, uninstall.
$ErrorActionPreference = 'Continue'
$exe = Join-Path $InstallDir 'Veltr.exe'
$key = $RegKey
$inside = $InstallDir.TrimEnd('\', '/') + [IO.Path]::DirectorySeparatorChar
# Messages go to stdout and the log file. (A bare string inside a function would become part of its return value.)
function Say($m) {
  [Console]::Out.WriteLine($m)
  if ($Log) { Add-Content -LiteralPath $Log -Value $m -Encoding UTF8 -ErrorAction SilentlyContinue }
}
trap { Say "error: $_ (line $($_.InvocationInfo.ScriptLineNumber))"; continue }
Say "$(Get-Date -Format s) mode=$Mode installDir=$InstallDir previous=$Previous pid=$PID"

# A small window while Veltr is closed, so it's clear that it will open again by itself. (Started from its
# shortcut while the new version is half copied, Veltr can't run.) Where Windows Forms is missing, no window.
$script:ui = $null
function Show-Status($text) {
  try {
    if (-not $script:ui) {
      Add-Type -AssemblyName System.Windows.Forms, System.Drawing -ErrorAction Stop
      [System.Windows.Forms.Application]::EnableVisualStyles()
      $f = New-Object System.Windows.Forms.Form
      $f.Text = 'Veltr'; $f.FormBorderStyle = 'FixedDialog'; $f.ControlBox = $false; $f.ShowInTaskbar = $true
      $f.StartPosition = 'CenterScreen'; $f.TopMost = $true; $f.ClientSize = New-Object System.Drawing.Size(400, 92)
      $l = New-Object System.Windows.Forms.Label; $l.SetBounds(16, 14, 368, 40); $f.Controls.Add($l)
      $b = New-Object System.Windows.Forms.ProgressBar; $b.Style = 'Marquee'; $b.MarqueeAnimationSpeed = 30
      $b.SetBounds(16, 60, 368, 14); $f.Controls.Add($b)
      $f.Show()
      $script:ui = @{ Form = $f; Label = $l }
    }
    $script:ui.Label.Text = $text
    [System.Windows.Forms.Application]::DoEvents()
  } catch { $script:ui = $null }
}
function Hide-Status { if ($script:ui) { try { $script:ui.Form.Close(); $script:ui.Form.Dispose() } catch { }; $script:ui = $null } }
# Wait while keeping the window responsive.
function Pause-Ui([int]$ms) {
  $end = [DateTime]::UtcNow.AddMilliseconds($ms)
  do {
    if ($script:ui) { try { [System.Windows.Forms.Application]::DoEvents() } catch { } }
    Start-Sleep -Milliseconds 50
  } while ([DateTime]::UtcNow -lt $end)
}
# The new copy starts as a program of its own: without PyInstaller's variables from the old copy, which
# would otherwise make it treat itself as one of the old copy's worker processes.
Get-ChildItem Env: | Where-Object { $_.Name -like '_PYI_*' -or $_.Name -eq '_MEIPASS2' } | ForEach-Object { Remove-Item -LiteralPath "Env:\$($_.Name)" -ErrorAction SilentlyContinue }
$env:PYINSTALLER_RESET_ENVIRONMENT = '1'

# The uninstall entry is only changed if it belongs to this install folder, as the uninstaller does.
function Own-Key {
  try { $loc = (Get-ItemProperty -LiteralPath $key -ErrorAction Stop).InstallLocation } catch { return $false }
  return [bool]($loc -and ($loc.TrimEnd('\') -ieq $InstallDir.TrimEnd('\')))
}

function Wait-Quit {
  if ($AppPid) {
    $app = Get-Process -Id $AppPid -ErrorAction SilentlyContinue
    if ($app) { for ($i = 0; $i -lt 1200 -and -not $app.HasExited; $i++) { Pause-Ui 100 } }
  }
  for ($i = 0; $i -lt 60; $i++) {
    $left = Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.Path -and $_.Path.StartsWith($inside, [StringComparison]::OrdinalIgnoreCase) }
    if (-not $left) { return $true }
    Pause-Ui 500
  }
  Say 'Veltr is still running'; return $false
}
function Move-Retry($from, $to) {
  for ($i = 0; $i -lt 20; $i++) {
    try { Move-Item -LiteralPath $from -Destination $to -ErrorAction Stop; return $true } catch { Pause-Ui 500 }
  }
  Say "could not move $from to $to"; return $false
}
# Moves a folder into a place that must be free first (Move-Item would otherwise put it inside a leftover).
function Replace-Dir($from, $to) {
  if (Test-Path -LiteralPath $to) {
    $aside = "$to.failed"
    Remove-Item -LiteralPath $aside -Recurse -Force -ErrorAction SilentlyContinue
    if (-not (Move-Retry $to $aside)) { Remove-Item -LiteralPath $to -Recurse -Force -ErrorAction SilentlyContinue }
    Remove-Item -LiteralPath $aside -Recurse -Force -ErrorAction SilentlyContinue
    if (Test-Path -LiteralPath $to) { Say "could not clear $to"; return $false }
  }
  return (Move-Retry $from $to)
}
function Set-Version($v) { if ($v -and (Own-Key)) { Set-ItemProperty -LiteralPath $key -Name DisplayVersion -Value $v -ErrorAction SilentlyContinue } }
function Wait-Healthy {
  Show-Status "Starting Veltr $NewVersion..."
  Start-Process -FilePath $exe
  for ($t = 0; $t -lt $Timeout; $t++) { if (Test-Path -LiteralPath $Marker) { Hide-Status; return $true }; Pause-Ui 1000 }
  Say 'the new version did not report healthy'
  Show-Status "Veltr $NewVersion didn't start. Putting $OldVersion back..."
  Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $exe } | Stop-Process -Force -ErrorAction SilentlyContinue
  Pause-Ui 2000
  return $false
}

if ($Mode -eq 'install') { Show-Status "Updating Veltr to $NewVersion. It opens again by itself when it's ready." }
if ($Mode -eq 'swap') { Show-Status "Switching to Veltr $NewVersion. It opens again by itself when it's ready." }
if (-not (Wait-Quit)) { Hide-Status; Start-Process -FilePath $exe; exit 1 }
Remove-Item -LiteralPath $Marker, $Failed -ErrorAction SilentlyContinue

if ($Mode -eq 'uninstall') {
  $un = Join-Path $InstallDir 'Uninstall Veltr.exe'
  $ownKey = Own-Key
  if (Test-Path -LiteralPath $un) {
    $u = Start-Process -FilePath $un -ArgumentList '/S', "_?=$InstallDir" -Wait -PassThru
    Say "uninstaller exit code $($u.ExitCode)"
  }
  Remove-Item -LiteralPath $InstallDir, $Previous -Recurse -Force -ErrorAction SilentlyContinue
  if ($ownKey) { Remove-Item -LiteralPath $key -Recurse -Force -ErrorAction SilentlyContinue }
  if ($Purge -and $DataDir) { Remove-Item -LiteralPath $DataDir -Recurse -Force -ErrorAction SilentlyContinue }
  Say 'uninstalled'; exit 0
}

if ($Mode -eq 'swap') {
  $tmp = "$InstallDir.swap"
  Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
  if (-not (Move-Retry $InstallDir $tmp)) { Hide-Status; Start-Process -FilePath $exe; exit 1 }
  if (-not (Move-Retry $Previous $InstallDir)) { Move-Retry $tmp $InstallDir | Out-Null; Hide-Status; Start-Process -FilePath $exe; exit 1 }
  Move-Retry $tmp $Previous | Out-Null
  Set-Version $NewVersion
  if (Wait-Healthy) { Say 'ok'; exit 0 }
  Move-Retry $InstallDir $tmp | Out-Null; Move-Retry $Previous $InstallDir | Out-Null; Move-Retry $tmp $Previous | Out-Null
  Set-Version $OldVersion
  Set-Content -LiteralPath $Failed -Value "Veltr $NewVersion didn't start, so $OldVersion was put back."
  Hide-Status; Start-Process -FilePath $exe; exit 1
}

# install: keep the current copy as the previous version, then run the new installer silently
Remove-Item -LiteralPath $Previous -Recurse -Force -ErrorAction SilentlyContinue
$kept = Move-Retry $InstallDir $Previous
$p = Start-Process -FilePath $Installer -ArgumentList '/S' -PassThru
try { $null = $p.Handle } catch { }  # keeps the exit code readable once it has ended
while (-not $p.HasExited) { Pause-Ui 100 }
$p.WaitForExit()
Say "installer exit code $($p.ExitCode)"
if ($p.ExitCode -eq 0 -and (Test-Path -LiteralPath $exe)) {
  if (Wait-Healthy) { Remove-Item -LiteralPath $Installer -Force -ErrorAction SilentlyContinue; Say 'ok'; exit 0 }
}
if ($kept) {
  Say 'restoring the previous version'
  Replace-Dir $Previous $InstallDir | Out-Null
  Set-Version $OldVersion
  Set-Content -LiteralPath $Failed -Value "Veltr $NewVersion didn't pass its start-up check, so $OldVersion was put back."
}
Hide-Status
Start-Process -FilePath $exe
exit 1
"""

MAC_HELPER = r"""#!/bin/sh
# Veltr update helper (written by Veltr, run after it quits). Modes: install, swap, uninstall.
# args: mode pid bundle incoming keep marker failed timeout old_version new_version data_dir cache_dir purge
mode="$1"; pid="$2"; bundle="$3"; incoming="$4"; keep="$5"; marker="$6"; failed="$7"; timeout="$8"
old="$9"; shift 9; new="$1"; data="$2"; cache="$3"; purge="$4"
echo "$(date) mode=$mode bundle=$bundle incoming=$incoming keep=$keep"
i=0
while kill -0 "$pid" 2>/dev/null; do sleep 0.2; i=$((i+1)); [ "$i" -gt 600 ] && { echo "Veltr did not quit"; exit 1; }; done
rm -f "$marker" "$failed"

if [ "$mode" = uninstall ]; then
  rm -rf "$bundle" "$keep"
  if [ "$purge" = 1 ]; then rm -rf "$data" "$cache"; fi
  echo uninstalled; exit 0
fi

healthy() {
  open "$bundle"
  i=0
  while [ ! -f "$marker" ]; do
    sleep 1; i=$((i+1))
    if [ "$i" -ge "$timeout" ]; then
      echo "the new version did not report healthy"
      pkill -f "$bundle/Contents/MacOS/" 2>/dev/null; sleep 2
      return 1
    fi
  done
  return 0
}

mkdir -p "$(dirname "$keep")"
if [ "$mode" = swap ]; then
  [ -d "$keep" ] || { echo "no previous version"; open "$bundle"; exit 1; }
  rm -rf "$bundle.swap"
  mv "$bundle" "$bundle.swap" || { open "$bundle"; exit 1; }
  if ! mv "$keep" "$bundle"; then mv "$bundle.swap" "$bundle"; open "$bundle"; exit 1; fi
  mv "$bundle.swap" "$keep"
  if healthy; then echo ok; exit 0; fi
  mv "$bundle" "$bundle.swap" && mv "$keep" "$bundle" && mv "$bundle.swap" "$keep"
  echo "Veltr $new didn't start, so $old was put back." > "$failed"
  open "$bundle"; exit 1
fi

# install: the incoming bundle is already verified, unpacked and signed
rm -rf "$bundle.incoming" "$keep.tmp"
mv "$incoming" "$bundle.incoming" || { echo "cannot stage the new app"; open "$bundle"; exit 1; }
if ! mv "$bundle" "$keep.tmp"; then echo "cannot move the current app"; open "$bundle"; exit 1; fi
if ! mv "$bundle.incoming" "$bundle"; then echo "cannot place the new app; restoring"; mv "$keep.tmp" "$bundle"; open "$bundle"; exit 1; fi
rm -rf "$keep"; mv "$keep.tmp" "$keep"
if healthy; then echo ok; exit 0; fi
echo "restoring the previous version"
rm -rf "$bundle.failed"; mv "$bundle" "$bundle.failed" && mv "$keep" "$bundle" && rm -rf "$bundle.failed"
echo "Veltr $new didn't pass its start-up check, so $old was put back." > "$failed"
open "$bundle"; exit 1
"""


def _spawn_detached(argv: list[str], log_path: str, cwd: str) -> None:
    """Start the helper so it outlives Veltr. Its own messages go to log_path (the Windows helper writes the
    file itself); anything else the process prints goes to log_path + ".out" on Windows."""
    if sys.platform == "win32":
        out = open(log_path + ".out", "a", encoding="utf-8")
        kw: dict = {"stdout": out, "stderr": subprocess.STDOUT, "stdin": subprocess.DEVNULL, "cwd": cwd, "close_fds": True}
        # A hidden console of its own (CREATE_NO_WINDOW), not none: without a console PowerShell makes one
        # and its output no longer reaches the redirected handles. New process group: Ctrl+C in Veltr's
        # console doesn't reach it. Breakaway: it isn't ended with Veltr's job object, where that's allowed.
        flags = 0x08000000 | 0x00000200  # CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP
        try:
            subprocess.Popen(argv, creationflags=flags | 0x01000000, **kw)  # + CREATE_BREAKAWAY_FROM_JOB
        except OSError:
            subprocess.Popen(argv, creationflags=flags, **kw)
    else:
        log = open(log_path, "a", encoding="utf-8")
        subprocess.Popen(argv, start_new_session=True, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         cwd=cwd, close_fds=True)


# --------------------------------------------------------------------------- manager
class UpdateManager:
    """State of checking, downloading and installing updates (one per app process)."""

    def __init__(self, request_quit=None):
        self.request_quit = request_quit or (lambda: None)
        self.lock = threading.Lock()
        self.state = {"phase": "idle", "progress": None, "message": None, "error": None, "latest": None,
                      "available": False, "ready": None, "checked_at": None}
        self.dir = os.path.join(paths.data_dir(), "updates")
        os.makedirs(self.dir, exist_ok=True)
        self.marker = os.path.join(self.dir, "healthy.marker")
        self.failed = os.path.join(self.dir, "failed.txt")
        self.pending_path = os.path.join(self.dir, "pending.json")
        self.notice = self._startup_notice()
        self._cancel = threading.Event()

    # ------------------------------------------------------------ start-up
    def _startup_notice(self) -> dict | None:
        """What happened during the last update, shown once in the app."""
        if os.path.exists(self.failed):
            try:
                text = open(self.failed, encoding="utf-8").read().strip()
            except OSError:
                text = "The update didn't start, so the previous version was put back."
            for fn in (self.failed, self.pending_path):
                try:
                    os.remove(fn)
                except OSError:
                    pass
            return {"kind": "restored", "text": text}
        return None

    def mark_ready(self) -> dict | None:
        """The UI loaded: tell a waiting helper this version is healthy."""
        if not os.path.exists(self.pending_path):
            return None
        try:
            pending = json.load(open(self.pending_path, encoding="utf-8"))
        except (OSError, ValueError):
            pending = {}
        if pending.get("to") and pending["to"] != __version__:
            return None  # this isn't the copy the helper is waiting for
        with open(self.marker, "w", encoding="utf-8") as f:
            f.write(__version__)
        try:
            os.remove(self.pending_path)
        except OSError:
            pass
        verb = "Switched to" if pending.get("mode") == "swap" else "Updated to"
        self.notice = {"kind": "updated", "text": f"{verb} Veltr {__version__}."
                       + (f" Version {pending['from']} is kept: switch back in Settings, Updates." if pending.get("from") else "")}
        return self.notice

    # ------------------------------------------------------------ status
    def status(self) -> dict:
        inst = installation()
        prev = installed_version(inst.get("previous_path")) if inst.get("previous_path") else None
        s = paths.load_settings().get("updates", {})
        with self.lock:
            st = dict(self.state)
        return {**st, "current": __version__, "repo": REPO, "channel": s.get("channel", "stable"),
                "auto_check": s.get("auto_check", True), "last_check": s.get("last_check"),
                "install": inst, "previous": {"version": prev} if prev else None, "notice": self.notice,
                "platform_supported": asset_name("0") is not None}

    def _set(self, **kw):
        with self.lock:
            self.state.update(kw)

    def busy(self) -> bool:
        return self.state["phase"] in ("checking", "downloading", "verifying", "preparing", "installing")

    # ------------------------------------------------------------ check
    def check(self, channel: str | None = None, background: bool = True) -> dict:
        if self.busy():
            return self.status()
        s = paths.load_settings().get("updates", {})
        channel = channel or s.get("channel", "stable")
        self._set(phase="checking", error=None, message="Checking for updates…", progress=None)

        def work():
            try:
                rel = fetch_release(channel)
                now = time.time()
                paths.update_settings({"updates": {"last_check": now}})
                if rel is None:
                    self._set(phase="idle", latest=None, available=False, checked_at=now,
                              message="No release has been published yet.")
                    return
                d = describe_release(rel)
                avail = is_newer(d["version"], __version__)
                msg = (f"Veltr {d['version']} is available." if avail else f"Veltr {__version__} is the newest version.")
                if avail and not d["asset"] and asset_name(d["version"]):
                    msg = f"Veltr {d['version']} is out, but it has no package for this computer ({d['asset_expected']})."
                ready = self.state.get("ready")
                if ready and ready.get("version") != d["version"]:
                    ready = None
                self._set(phase="idle", latest=d, available=avail, checked_at=now, message=msg, ready=ready)
            except Exception as e:  # noqa: BLE001 - shown to the user
                self._set(phase="error", error=str(e), message=None)

        if background:
            threading.Thread(target=work, name="veltr-update-check", daemon=True).start()
        else:
            work()
        return self.status()

    def auto_check(self) -> None:
        s = paths.load_settings().get("updates", {})
        last = s.get("last_check") or 0
        if s.get("auto_check", True) and not self.busy() and time.time() - last > CHECK_INTERVAL_S and asset_name("0"):
            self.check()

    # ------------------------------------------------------------ download
    def download(self, background: bool = True) -> dict:
        latest = self.state.get("latest")
        if self.busy():
            return self.status()
        if not latest or not self.state.get("available"):
            raise RuntimeError("Check for updates first: there is no newer version to download.")
        if not latest.get("asset"):
            raise RuntimeError(f"This release has no package for this computer ({latest.get('asset_expected')}).")
        if not latest.get("sums_url"):
            raise RuntimeError("This release has no SHA256SUMS.txt, so the download can't be verified. Nothing was downloaded.")
        self._cancel.clear()
        self._set(phase="downloading", progress=0.0, error=None, message=f"Downloading Veltr {latest['version']}…")

        def work():
            try:
                self._set(ready=self._download(latest))
            except Exception as e:  # noqa: BLE001
                self._set(phase="error", error=str(e), progress=None, message=None)

        if background:
            threading.Thread(target=work, name="veltr-update-download", daemon=True).start()
        else:
            work()
        return self.status()

    def cancel(self) -> None:
        self._cancel.set()

    def _download(self, latest: dict) -> dict:
        ver, a = latest["version"], latest["asset"]
        d = os.path.join(self.dir, ver)
        if os.path.isdir(d):
            shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d, exist_ok=True)
        with _request(latest["sums_url"], accept="application/octet-stream") as r:
            expected = expected_sha256(r.read().decode("utf-8", "replace"), a["name"])
        if not expected:
            raise RuntimeError(f"SHA256SUMS.txt has no entry for {a['name']}, so it can't be verified. Nothing was installed.")
        part = os.path.join(d, a["name"] + ".part")
        h = hashlib.sha256()
        with _request(a["url"], accept="application/octet-stream") as r, open(part, "wb") as f:
            total = int(r.headers.get("Content-Length") or a.get("size") or 0)
            done = 0
            t_last = 0.0
            while True:
                if self._cancel.is_set():
                    raise RuntimeError("Download cancelled.")
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                h.update(chunk)
                done += len(chunk)
                if time.time() - t_last > 0.2:
                    t_last = time.time()
                    self._set(progress=done / total if total else None,
                              message=f"Downloading Veltr {ver}: {done / 1e6:.0f} of {total / 1e6:.0f} MB" if total else None)
        self._set(phase="verifying", progress=None, message="Checking the download…")
        actual = h.hexdigest()
        if actual != expected:
            shutil.rmtree(d, ignore_errors=True)
            raise RuntimeError(f"Checksum mismatch (expected {expected}, got {actual}). The download was deleted; nothing was installed.")
        final = os.path.join(d, a["name"])
        os.replace(part, final)
        ready = {"version": ver, "file": final, "sha256": actual}
        if sys.platform == "darwin":
            self._set(phase="preparing", message="Unpacking and signing the new version on this Mac…")
            ready["incoming"] = prepare_mac_bundle(final, os.path.join(d, "unpacked"))
        self._set(phase="ready", progress=1.0, message=f"Veltr {ver} is downloaded and verified. Install it to restart into the new version.")
        return ready

    # ------------------------------------------------------------ hand-over
    def _hand_over(self, mode: str, new_version: str, installer: str | None = None, incoming: str | None = None,
                   purge: bool = False) -> str:
        """Start the helper that finishes the job once Veltr quits; returns the helper's log file."""
        inst = installation()
        if mode != "uninstall" and not inst["can_install"]:
            raise RuntimeError(inst["reason"] or "This copy of Veltr can't replace itself.")
        if not inst.get("app_path"):
            raise RuntimeError(inst["reason"] or "This copy of Veltr isn't an installed app.")
        for fn in (self.marker, self.failed):
            try:
                os.remove(fn)
            except OSError:
                pass
        if mode != "uninstall":
            with open(self.pending_path, "w", encoding="utf-8") as f:
                json.dump({"mode": mode, "from": __version__, "to": new_version, "at": time.time()}, f)
        # The uninstall helper runs and logs in a temp folder, since it may delete the data folder
        # (and Windows can't delete a log file the helper still has open).
        work = tempfile.mkdtemp(prefix="veltr-helper-") if mode == "uninstall" else self.dir
        log = os.path.join(work if mode == "uninstall" else paths.logs_dir(),
                           "uninstall.log" if mode == "uninstall" else "update-helper.log")
        if sys.platform == "win32":
            script = os.path.join(work, "veltr-update-helper.ps1")
            with open(script, "w", encoding="utf-8-sig") as f:
                f.write(WIN_HELPER)
            argv = ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-WindowStyle", "Hidden",
                    "-File", script, "-Mode", mode, "-AppPid", str(os.getpid()), "-InstallDir", inst["app_path"],
                    "-Previous", inst["previous_path"], "-Installer", installer or "", "-Marker", self.marker,
                    "-Failed", self.failed, "-Timeout", str(HEALTH_TIMEOUT_S), "-OldVersion", __version__,
                    "-NewVersion", new_version, "-DataDir", paths.data_dir(), "-Purge", "1" if purge else "0", "-Log", log]
        elif sys.platform == "darwin":
            script = os.path.join(work, "veltr-update-helper.sh")
            with open(script, "w", encoding="utf-8") as f:
                f.write(MAC_HELPER)
            argv = ["/bin/sh", script, mode, str(os.getpid()), inst["app_path"], incoming or "", inst["previous_path"],
                    self.marker, self.failed, str(HEALTH_TIMEOUT_S), __version__, new_version, paths.data_dir(),
                    paths.cache_dir(), "1" if purge else "0"]
        else:
            raise RuntimeError("Automatic updates are available for Windows and macOS.")
        _spawn_detached(argv, log, work)
        self._set(phase="installing", message="Veltr will quit, install the new version and start again.")
        threading.Timer(0.6, self.request_quit).start()
        return log

    def install(self) -> dict:
        ready = self.state.get("ready")
        if not ready or not os.path.exists(ready["file"]):
            raise RuntimeError("Download the update first.")
        self._hand_over("install", ready["version"], installer=ready["file"], incoming=ready.get("incoming"))
        return self.status()

    def switch_back(self) -> dict:
        inst = installation()
        prev = installed_version(inst.get("previous_path"))
        if not prev:
            raise RuntimeError("No previous version is kept on this computer.")
        self._hand_over("swap", prev)
        return self.status()

    def uninstall(self, purge: bool = False) -> dict:
        inst = installation()
        if not inst["frozen"] or inst["kind"] not in ("windows", "mac"):
            raise RuntimeError("Only the installed app can uninstall itself. This copy runs from source or pip.")
        log = self._hand_over("uninstall", __version__, purge=purge)
        return {"ok": True, "log": log}


def prepare_mac_bundle(zip_path: str, dest: str) -> str:
    """Unpack a downloaded macOS zip and sign the app ad hoc on this Mac, as install.sh does."""
    shutil.rmtree(dest, ignore_errors=True)
    os.makedirs(dest, exist_ok=True)

    def run(*argv):
        r = subprocess.run(list(argv), capture_output=True, text=True, timeout=600)
        if r.returncode != 0:
            raise RuntimeError(f"{argv[0]} failed: {(r.stderr or r.stdout).strip()[:300]}")

    run("ditto", "-x", "-k", zip_path, dest)
    apps = [n for n in os.listdir(dest) if n.endswith(".app")]
    if not apps:
        raise RuntimeError("The download contains no app.")
    app = os.path.join(dest, apps[0])
    subprocess.run(["xattr", "-dr", "com.apple.quarantine", app], capture_output=True)
    run("codesign", "--force", "--deep", "--sign", "-", app)
    run("codesign", "--verify", "--deep", "--strict", app)
    return app
