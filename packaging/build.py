"""Build the installable Veltr package for this computer.

    python packaging/build.py [--skip-frontend] [--self-test]

1. Builds the web UI (frontend/ -> veltr/web/dist) with npm when Node.js is available;
   otherwise the committed build in veltr/web/dist is used.
2. Runs PyInstaller with packaging/veltr.spec.
3. Packages the result in dist/:
     Windows  Veltr-<version>-win-x64-setup.exe   (NSIS, per-user, no administrator rights)
     macOS    Veltr-<version>-mac-<arm64|x64>.zip (Veltr.app, zipped with ditto)
     Linux    Veltr-<version>-linux-x64.tar.gz    (for testing; not published)
4. With --self-test, runs the built program's start-up check before packaging.

Needs: Python 3.11-3.13 with `pip install .[all] pyinstaller`; NSIS (makensis) on Windows.
Prints the path of the package as its last line.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import plistlib
import re
import shutil
import subprocess
import sys
import tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "packaging")
DIST = os.path.join(ROOT, "dist")
WORK = os.path.join(ROOT, "build", "pyinstaller")


def version() -> str:
    ns: dict = {}
    with open(os.path.join(ROOT, "veltr", "__init__.py"), encoding="utf-8") as f:
        exec(compile(f.read(), "veltr/__init__.py", "exec"), ns)  # noqa: S102 - our own file, for __version__
    return ns["__version__"]


def run(argv: list[str], cwd: str = ROOT, env: dict | None = None) -> None:
    print("+", " ".join(argv), flush=True)
    r = subprocess.run(argv, cwd=cwd, env=env)
    if r.returncode != 0:
        sys.exit(f"build failed: {argv[0]} exited with {r.returncode}")


def build_frontend(required: bool) -> None:
    npm = shutil.which("npm") or shutil.which("npm.cmd")
    fe = os.path.join(ROOT, "frontend")
    if not npm or not os.path.exists(os.path.join(fe, "package.json")):
        if required:
            sys.exit("build failed: Node.js (npm) is needed to build the web UI")
        print("Node.js not found: using the committed web UI build in veltr/web/dist", flush=True)
        return
    run([npm, "ci", "--no-audit", "--no-fund"], cwd=fe)
    run([npm, "run", "build"], cwd=fe)


def arch() -> str:
    m = platform.machine().lower()
    return "arm64" if m in ("arm64", "aarch64") else "x64"


def find_makensis() -> str | None:
    p = shutil.which("makensis")
    if p:
        return p
    for base in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles")):
        if base and os.path.exists(os.path.join(base, "NSIS", "makensis.exe")):
            return os.path.join(base, "NSIS", "makensis.exe")
    return None


def self_test(program: str) -> None:
    out = os.path.join(WORK, "selftest.json")
    env = {**os.environ, "VELTR_SELF_TEST_OUT": out}
    r = subprocess.run([program, "--self-test"], env=env, timeout=600)
    rep = json.load(open(out, encoding="utf-8")) if os.path.exists(out) else {}
    for c in rep.get("checks", []):
        print(f"  {'ok  ' if c['ok'] else 'FAIL'} {c['name']} ({c['seconds']} s)" + ("" if c["ok"] else f": {c['detail']}"))
    for w in rep.get("warnings", []):
        print(f"  note {w}")
    if r.returncode != 0:
        sys.exit("build failed: the built program's self-test failed")


MACHO_MAGIC = (b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe", b"\xca\xfe\xba\xbe", b"\xca\xfe\xba\xbf")


def macho_minimums(otool_output: str) -> list[str]:
    """Minimum macOS versions in `otool -l` output: LC_BUILD_VERSION minos, LC_VERSION_MIN_MACOSX version."""
    found, cmd = [], None
    for line in otool_output.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] == "cmd":
            cmd = parts[1]
        elif len(parts) == 2 and ((cmd == "LC_BUILD_VERSION" and parts[0] == "minos")
                                  or (cmd == "LC_VERSION_MIN_MACOSX" and parts[0] == "version")):
            found.append(parts[1])
    return found


def _vtuple(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", v))


def check_mac_binaries(app: str) -> None:
    """Every native file in the app must be built for this architecture and for the oldest macOS
    the app declares (LSMinimumSystemVersion), or it would fail to load on those Macs."""
    with open(os.path.join(app, "Contents", "Info.plist"), "rb") as f:
        need = plistlib.load(f)["LSMinimumSystemVersion"]
    want_arch = "arm64" if arch() == "arm64" else "x86_64"
    checked, too_new, wrong_arch = 0, [], []
    for dirpath, _, files in os.walk(app):
        for n in files:
            p = os.path.join(dirpath, n)
            if os.path.islink(p):
                continue
            with open(p, "rb") as f:
                if f.read(4) not in MACHO_MAGIC:
                    continue
            checked += 1
            rel = os.path.relpath(p, app)
            archs = subprocess.run(["lipo", "-archs", p], capture_output=True, text=True).stdout.split()
            if want_arch not in archs:
                wrong_arch.append(f"{rel} ({' '.join(archs) or 'unknown'})")
            out = subprocess.run(["otool", "-arch", want_arch, "-l", p], capture_output=True, text=True).stdout
            mins = macho_minimums(out)
            if mins and max(map(_vtuple, mins)) > _vtuple(need):
                too_new.append(f"{rel} (macOS {max(mins, key=_vtuple)})")
    print(f"Checked {checked} native files for {want_arch} and macOS {need}", flush=True)
    if checked < 3:
        sys.exit(f"build failed: found only {checked} native files in {app}")
    if wrong_arch:
        sys.exit("build failed: not built for " + want_arch + ":\n  " + "\n  ".join(wrong_arch))
    if too_new:
        summary: dict[str, int] = {}
        for item in too_new:  # "Contents/Frameworks/<package>/...  (macOS x.y)"
            parts = item.split("/")
            key = f"{parts[2] if len(parts) > 3 else parts[-1].split(' ')[0]} (macOS {item.rsplit('macOS ', 1)[1]}"
            summary[key] = summary.get(key, 0) + 1
        sys.exit(f"build failed: {len(too_new)} native files need a newer macOS than {need}, the app's minimum "
                 f"(LSMinimumSystemVersion in packaging/veltr.spec). Install wheels for macOS {need} "
                 f"(MACOSX_DEPLOYMENT_TARGET={need} with uv's --python-platform), or raise the minimum.\n  "
                 + "\n  ".join(f"{k}: {n} files" for k, n in sorted(summary.items())))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--skip-frontend", action="store_true", help="use veltr/web/dist as it is")
    ap.add_argument("--require-frontend", action="store_true", help="fail if the web UI can't be built")
    ap.add_argument("--self-test", action="store_true", help="run the built program's self-test")
    args = ap.parse_args()
    v = version()
    print(f"Building Veltr {v} for {sys.platform} {arch()}", flush=True)
    if not args.skip_frontend:
        build_frontend(args.require_frontend)
    if not os.path.exists(os.path.join(ROOT, "veltr", "web", "dist", "index.html")):
        sys.exit("build failed: veltr/web/dist/index.html is missing")

    shutil.rmtree(os.path.join(WORK, "dist"), ignore_errors=True)
    run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--log-level", "WARN",
         "--distpath", os.path.join(WORK, "dist"), "--workpath", os.path.join(WORK, "work"), os.path.join(PKG, "veltr.spec")])
    os.makedirs(DIST, exist_ok=True)

    if sys.platform == "win32":
        folder = os.path.join(WORK, "dist", "Veltr")
        # veltr.nsi installs these by name (the programs last), so anything else would be left out
        expected = {"_internal", "Veltr.exe", "veltr-cli.exe"}
        found = set(os.listdir(folder))
        if found != expected:
            sys.exit(f"build failed: the PyInstaller folder holds {sorted(found)}, but veltr.nsi installs {sorted(expected)}")
        if args.self_test:
            self_test(os.path.join(folder, "veltr-cli.exe"))
        makensis = find_makensis()
        if not makensis:
            sys.exit("build failed: NSIS (makensis) not found. Install it from nsis.sourceforge.io or with `choco install nsis`.")
        out = os.path.join(DIST, f"Veltr-{v}-win-x64-setup.exe")
        nums = ".".join((v.split("-")[0].split("+")[0].split(".") + ["0", "0", "0"])[:3]) + ".0"
        run([makensis, "-V2", f"-DVERSION={v}", f"-DVIVERSION={nums}", f"-DSRC={folder}", f"-DOUTFILE={out}",
             os.path.join(PKG, "windows", "veltr.nsi")])
    elif sys.platform == "darwin":
        app = os.path.join(WORK, "dist", "Veltr.app")
        check_mac_binaries(app)
        if args.self_test:
            self_test(os.path.join(app, "Contents", "MacOS", "veltr-cli"))
        out = os.path.join(DIST, f"Veltr-{v}-mac-{arch()}.zip")
        if os.path.exists(out):
            os.remove(out)
        run(["ditto", "-c", "-k", "--sequesterRsrc", "--keepParent", app, out])
    else:
        folder = os.path.join(WORK, "dist", "Veltr")
        if args.self_test:
            self_test(os.path.join(folder, "veltr-cli"))
        out = os.path.join(DIST, f"Veltr-{v}-linux-{arch()}.tar.gz")
        with tarfile.open(out, "w:gz") as tf:
            tf.add(folder, arcname="Veltr")
    for old in glob.glob(os.path.join(DIST, "Veltr-*")):
        if os.path.basename(old).startswith("Veltr-") and v not in os.path.basename(old):
            print(f"note: older package left in dist/: {os.path.basename(old)}")
    print(f"{os.path.getsize(out) / 1e6:.0f} MB", flush=True)
    print(out)


if __name__ == "__main__":
    main()
