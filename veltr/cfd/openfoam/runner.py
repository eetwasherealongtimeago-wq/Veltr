"""Locate and drive an OpenFOAM installation (native Linux, or WSL2 on Windows).

Windows setup (one-time, free): install WSL2 Ubuntu, then inside it either
the openfoam.com (ESI) packages (recommended, e.g. ``openfoam2406-default``)
or Ubuntu's own ``sudo apt install openfoam`` (v1912, used by Veltr's tests).
Veltr translates Windows paths to /mnt/<drive>/... and runs every stage
through ``wsl bash -lc``.

Supported: ESI OpenFOAM v1912 and later. The Foundation fork (openfoam.org,
versions 8-12) uses different solvers and dictionaries and is detected and
reported instead of failing half-way.

Ubuntu's 1912 package cannot run *any* function object (the solver aborts
with ``error in IOstream "sha1"``). The runner detects this, disables
``system/veltrFunctions`` and reruns; Veltr's own post-processor
(``post.py``) computes forces, y+ and fields directly from the result files,
so nothing is lost except per-iteration force history.
"""
from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time

BASHRC_CANDIDATES = [
    "/usr/share/openfoam/etc/bashrc",
    "/usr/lib/openfoam/openfoam*/etc/bashrc",
    "/opt/openfoam*/etc/bashrc",
    "/opt/OpenFOAM-*/etc/bashrc",
    "$HOME/OpenFOAM/OpenFOAM-*/etc/bashrc",
]


class OpenFOAMEnv:
    def __init__(self, mode: str, bashrc: str | None):
        self.mode = mode  # native | wsl
        self.bashrc = bashrc

    def describe(self) -> dict:
        return {"mode": self.mode, "bashrc": self.bashrc, "version": self.version()}

    def path(self, p: str) -> str:
        if self.mode != "wsl":
            return p
        p = os.path.abspath(p)
        drive, rest = os.path.splitdrive(p)
        return f"/mnt/{drive[0].lower()}{rest.replace(os.sep, '/')}"

    def command(self, cmd: str, cwd: str) -> list[str]:
        src = f"source {self.bashrc} >/dev/null 2>&1; " if self.bashrc else ""
        # harmless for normal users; needed when the container/WSL user is root
        src = "export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 OMPI_MCA_btl_vader_single_copy_mechanism=none; " + src
        full = f"{src}cd '{self.path(cwd)}' && {cmd}"
        if self.mode == "wsl":
            return ["wsl", "bash", "-lc", full]
        return ["bash", "-c", full]

    def version(self) -> str | None:
        if hasattr(self, "_version"):
            return self._version
        try:
            r = subprocess.run(self.command("echo $WM_PROJECT_VERSION", os.getcwd()), capture_output=True, text=True, timeout=60)
            v = r.stdout.strip().splitlines()
            self._version = v[-1] if v else None
        except Exception:
            self._version = None
        return self._version

    def fork(self) -> str:
        """'esi' (openfoam.com, versions like v2312 or 1912) or 'foundation' (openfoam.org, 8..12)."""
        v = (self.version() or "").lstrip("v")
        try:
            return "foundation" if int(v.split(".")[0]) < 100 else "esi"
        except ValueError:
            return "foundation" if v.startswith("dev") else "esi"


_SAFE_PATH = re.compile(r"[A-Za-z0-9_.,+=@/:~-]+")


def case_workdir(case_dir: str, env: OpenFOAMEnv, name: str) -> str:
    """Where OpenFOAM can run a case meant for ``case_dir``: ``case_dir`` itself, unless its path (as OpenFOAM sees it)
    has characters OpenFOAM rejects in file names, such as spaces ('My projects/Concept GT.veltr'); then a folder
    without them (VELTR_FOAM_WORKDIR, the temporary folder, or on Windows ProgramData), which the caller moves back."""
    if _SAFE_PATH.fullmatch(env.path(os.path.abspath(case_dir))):
        return case_dir
    bases = [os.environ.get("VELTR_FOAM_WORKDIR"), tempfile.gettempdir()]
    bases += [os.path.join(os.environ.get("ProgramData") or "C:\\ProgramData", "Veltr")] if os.name == "nt" else ["/tmp", "/var/tmp"]
    for b in bases:
        if not b:
            continue
        d = os.path.join(b, "veltr-foam", name)
        if _SAFE_PATH.fullmatch(env.path(os.path.abspath(d))):
            try:
                if os.path.exists(d):
                    shutil.rmtree(d)
                os.makedirs(d)
                return d
            except OSError:
                continue
    raise RuntimeError(f"OpenFOAM cannot use folders whose path has spaces or quotes ({case_dir}), and no folder without "
                       "them could be made: set VELTR_FOAM_WORKDIR to one.")


def find_openfoam() -> OpenFOAMEnv | None:
    env = os.environ.get("VELTR_OPENFOAM_BASHRC")
    if os.name != "nt":
        if env and os.path.exists(env):
            return OpenFOAMEnv("native", env)
        if shutil.which("simpleFoam") and os.environ.get("WM_PROJECT_DIR"):
            return OpenFOAMEnv("native", None)
        for pat in BASHRC_CANDIDATES:
            for p in sorted(glob.glob(os.path.expandvars(pat)), reverse=True):
                if os.path.exists(p):
                    return OpenFOAMEnv("native", p)
        return None
    if not shutil.which("wsl"):
        return None
    try:
        probe = " ".join(f"ls -d {p} 2>/dev/null;" for p in BASHRC_CANDIDATES)
        r = subprocess.run(["wsl", "bash", "-lc", probe], capture_output=True, text=True, timeout=60)
        lines = [l.strip() for l in r.stdout.splitlines() if l.strip()]
        if env:
            return OpenFOAMEnv("wsl", env)
        if lines:
            return OpenFOAMEnv("wsl", lines[0])
    except Exception:
        return None
    return None


def _time_dirs(case_dir: str) -> list[float]:
    base = os.path.join(case_dir, "processor0") if os.path.isdir(os.path.join(case_dir, "processor0")) else case_dir
    out = []
    try:
        for n in os.listdir(base):
            try:
                t = float(n)
            except ValueError:
                continue
            if t > 0 and os.path.exists(os.path.join(base, n, "U")):
                out.append(t)
    except FileNotFoundError:
        pass
    return sorted(out)


def _fmt_time(t: float) -> str:
    return str(int(t)) if float(t).is_integer() else repr(t)


class _WriteWatcher(threading.Thread):
    """Polls for new result times and hands completed ones to a callback."""

    def __init__(self, case_dir: str, callback, interval: float = 2.0):
        super().__init__(daemon=True)
        self.case_dir, self.callback, self.interval = case_dir, callback, interval
        self.done = set(_time_dirs(case_dir))  # results from earlier runs were already processed
        self.stop_evt = threading.Event()
        self.errors: list[str] = []
        self.lock = threading.Lock()

    def _process(self, times):
        for t in times:
            with self.lock:
                if t in self.done:
                    continue
                self.done.add(t)
            try:
                self.callback(_fmt_time(t))
            except Exception as exc:  # post-processing must never kill the solver run
                self.errors.append(f"post-processing of time {_fmt_time(t)} failed: {exc}")

    def run(self):
        while not self.stop_evt.wait(self.interval):
            ts = _time_dirs(self.case_dir)
            self._process([t for t in ts[:-1] if t not in self.done])  # the newest may still be writing

    def finish(self, success: bool):
        self.stop_evt.set()
        self.join(timeout=60)
        if success:
            self._process([t for t in _time_dirs(self.case_dir) if t not in self.done])


_RES = re.compile(r"Solving for (\w+), Initial residual = ([0-9.eE+-]+)")
_TIME = re.compile(r"^Time = ([0-9.eE+-]+)")
_CD = re.compile(r"Cd\s*[:=]\s*([-0-9.eE+]+)")
_CL = re.compile(r"Cl\s*[:=]\s*([-0-9.eE+]+)")


def run_case(case_dir: str, env: OpenFOAMEnv, nprocs: int = 4, iterations: int | None = None, progress=None,
             cancel=None, log_cb=None, stages: list[str] | None = None, reconstruct: bool = False,
             on_write=None) -> dict:
    """Run the meshing + solving pipeline. Returns stage timings and monitors.

    Results stay decomposed unless ``reconstruct``; ``post.py`` reads processor
    directories directly (ParaView opens decomposed cases too).

    ``on_write(time)`` is called for each solver result time once it is
    complete on disk (when the next write appears, and for the last write when
    the solver ends). The job layer uses it to keep the full force history
    while purgeWrite bounds disk use.
    """
    if env.fork() == "foundation":
        raise RuntimeError(f"OpenFOAM {env.version()} is the Foundation (openfoam.org) fork, which Veltr does not drive yet. "
                           "Install the ESI release (openfoam.com, e.g. openfoam2406-default) or Ubuntu's 'openfoam' package.")
    par = nprocs > 1
    mpirun = f"mpirun --oversubscribe -np {nprocs} " if par else ""
    pflag = " -parallel" if par else ""
    all_stages = [
        ("blockMesh", "blockMesh", 0.02),
        ("features", "surfaceFeatureExtract", 0.03),
        ("decompose", "decomposePar -force" if par else "true", 0.04),
        ("snappy", f"{mpirun}snappyHexMesh -overwrite{pflag}", 0.25),
        ("checkMesh", f"{mpirun}checkMesh -latestTime{pflag}", 0.27),
        ("fields", ('for d in processor*; do rm -rf "$d/0"; cp -r 0.orig "$d/0"; done' if par else "rm -rf 0 && cp -r 0.orig 0"), 0.28),
        ("topoSet", f"{mpirun}topoSet{pflag}" if os.path.exists(os.path.join(case_dir, "system", "topoSetDict")) else "true", 0.29),
        # flux initialisation only: '-writep' gives an Euler pressure field that stalls SIMPLE's first iterations
        ("potentialFoam", f"{mpirun}potentialFoam -writephi{pflag}", 0.30),
        ("simpleFoam", f"{mpirun}simpleFoam{pflag}", 0.98 if reconstruct else 1.0),
    ]
    startup = _startup_iterations(case_dir, iterations)
    if startup:
        # first-order convection for the first iterations (system/fvSchemes.startup), then the case's own schemes
        all_stages.insert(-1, ("simpleFoamStartup", f"{mpirun}simpleFoam{pflag}",
                               0.30 + (all_stages[-1][2] - 0.30) * startup / iterations))
    if reconstruct and par:
        all_stages.append(("reconstruct", "reconstructParMesh -constant && reconstructPar -latestTime", 1.0))
    if stages:
        all_stages = [s for s in all_stages if s[0] in stages or (s[0] == "simpleFoamStartup" and "simpleFoam" in stages)]
    monitors = {"iteration": [], "residuals": {}, "Cd": [], "Cl": []}
    timings = {}
    prev = 0.0
    notes = []
    queue = list(all_stages)
    while queue:
        name, cmd, frac = queue.pop(0)
        if cancel and cancel():
            return {"status": "cancelled", "timings": timings, "monitors": monitors, "notes": notes}
        t0 = time.time()
        log_path = os.path.join(case_dir, f"log.{name}")
        solver = name in ("simpleFoam", "simpleFoamStartup")
        restore = _enter_startup(case_dir, startup) if name == "simpleFoamStartup" else None
        try:
            p = subprocess.Popen(env.command(cmd, case_dir), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            returncode = _follow(p, name, solver, log_path, case_dir, on_write, cancel, log_cb, progress, iterations, prev,
                                 frac, monitors, notes)
        finally:
            if restore:
                restore()
        timings[name] = time.time() - t0
        if returncode != 0:
            text = _read(log_path)
            fo = os.path.join(case_dir, "system", "veltrFunctions")
            if solver and 'IOstream "sha1"' in text and os.path.exists(fo):
                # this build cannot digest function-object dictionaries: disable them and rerun
                os.replace(fo, fo + ".disabled")
                os.replace(log_path, log_path + ".functionObjects")
                notes.append("This OpenFOAM build cannot run function objects; Veltr disabled them and computed "
                             "forces from the result fields (no per-iteration force history).")
                queue.insert(0, (name, cmd, frac))
                continue
            raise RuntimeError(f"OpenFOAM stage '{name}' failed (exit {returncode}). See {log_path}\n{text[-4000:]}")
        prev = frac
        if progress:
            progress(frac, f"{name} done in {timings[name]:.0f}s")
    return {"status": "completed", "timings": timings, "monitors": monitors, "notes": notes,
            "function_objects": os.path.exists(os.path.join(case_dir, "system", "veltrFunctions"))}


def _startup_iterations(case_dir, iterations) -> int:
    """First-order start length the case asks for (veltr_case.json), or 0: when the case has no
    system/fvSchemes.startup, the iteration count is unknown, or the solver resumes from a result already written."""
    meta_path = os.path.join(case_dir, "veltr_case.json")
    if not iterations or not os.path.exists(os.path.join(case_dir, "system", "fvSchemes.startup")) or not os.path.exists(meta_path):
        return 0
    import json
    try:
        with open(meta_path) as fh:
            n = int(json.load(fh).get("startup_iterations") or 0)
    except (ValueError, OSError):
        return 0
    first = sorted(glob.glob(os.path.join(case_dir, "processor0"))) or [case_dir]
    if any(_is_result_time(t) for t in os.listdir(first[0])):
        return 0
    return n if 0 < n < iterations else 0


def _read(path) -> str:
    with open(path) as fh:
        return fh.read()


def _is_result_time(name: str) -> bool:
    try:
        return float(name) > 0
    except ValueError:
        return False


_END_TIME = re.compile(r"^(endTime\s+)\S+;", re.MULTILINE)
_WRITE_INTERVAL = re.compile(r"^(writeInterval\s+)\S+;", re.MULTILINE)


def _enter_startup(case_dir, n):
    """Put the first-order schemes and an end time of n iterations (written at n) in place; returns the undo."""
    schemes, control = os.path.join(case_dir, "system", "fvSchemes"), os.path.join(case_dir, "system", "controlDict")
    saved = {path: _read(path) for path in (schemes, control)}
    text = _WRITE_INTERVAL.sub(rf"\g<1>{n};", _END_TIME.sub(rf"\g<1>{n};", saved[control]))
    with open(control, "w") as fh:
        fh.write(text)
    shutil.copyfile(os.path.join(case_dir, "system", "fvSchemes.startup"), schemes)

    def restore():
        for path, content in saved.items():
            with open(path, "w") as fh:
                fh.write(content)
    return restore


def _follow(p, name, solver, log_path, case_dir, on_write, cancel, log_cb, progress, iterations, prev, frac, monitors, notes):
    """Stream one stage's output to its log, the callbacks and the monitors; returns its exit code."""
    watcher = None
    if on_write and solver:
        watcher = _WriteWatcher(case_dir, on_write)
        watcher.start()
    if cancel:
        def watch():
            while p.poll() is None:
                if cancel():
                    p.terminate()
                    return
                time.sleep(0.5)
        threading.Thread(target=watch, daemon=True).start()
    label = "simpleFoam (first-order start)" if name == "simpleFoamStartup" else "simpleFoam"
    with open(log_path, "w") as log:
        for line in p.stdout:
            log.write(line)
            if log_cb:
                log_cb(name, line.rstrip())
            if solver:
                m = _TIME.match(line)
                if m:
                    it = float(m.group(1))
                    monitors["iteration"].append(it)
                    if progress and iterations:
                        progress(prev + (frac - prev) * min(it / iterations, 1.0), f"{label} iteration {int(it)}/{iterations}",
                                 {"Cd": monitors["Cd"][-1:], "Cl": monitors["Cl"][-1:]})
                m = _RES.search(line)
                if m:
                    monitors["residuals"].setdefault(m.group(1), []).append(float(m.group(2)))
                m = _CD.search(line)
                if m and "Cd" in line and "Cd(f)" not in line:
                    monitors["Cd"].append(float(m.group(1)))
                m = _CL.search(line)
                if m and "Cl(f)" not in line and "Cl(r)" not in line:
                    monitors["Cl"].append(float(m.group(1)))
    p.wait()
    if watcher:
        watcher.finish(p.returncode == 0)
        notes.extend(watcher.errors)
    return p.returncode
