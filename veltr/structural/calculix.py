"""CalculiX (ccx) bridge: write .inp decks from Veltr models, run, and parse results.

CalculiX is used as the high-fidelity / cross-check path. On Windows Veltr
looks for ``ccx.exe`` (e.g. from the CalculiX Launcher or bConverged builds)
on PATH or in VELTR_CCX, and falls back to WSL (``wsl ccx``) if available.

Determinism: decks request ``SOLVER=SPOOLES`` explicitly and ``run_ccx`` runs the
equation solver on one thread. Without ``SOLVER=`` ccx picks the first solver it
was built with (SGI, PaStiX, PARDISO, SPOOLES, TAUCS, else the iterative solver,
which stops once the largest residual entry is below 0.5% of the mean non-zero
load entry), so the same deck could give different answers on different
installations. With more than one
thread, ccx's SPOOLES path (``factor_MT``/``FrontMtx_MT_solve``) gives slightly
different answers from run to run. Under CPU contention it sometimes returns a
wrong one without any error (ccx 2.21; see ``run_ccx``).
"""
from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading

import numpy as np

from ..meshing.tet import SolidMesh

GMSH_TO_CCX_TET10 = np.array([0, 1, 2, 3, 4, 5, 6, 7, 9, 8])
# TET10_FACES order (0,2,1),(0,1,3),(1,2,3),(0,3,2) -> ccx face numbers
LOCAL_FACE_TO_CCX = np.array([1, 2, 3, 4])


def find_ccx() -> list[str] | None:
    env = os.environ.get("VELTR_CCX")
    if env and os.path.exists(env):
        return [env]
    for name in ("ccx", "ccx.exe", "ccx_static", "ccx_2.21", "ccx_2.22"):
        p = shutil.which(name)
        if p:
            return [p]
    if os.name == "nt" and shutil.which("wsl"):
        try:
            r = subprocess.run(["wsl", "which", "ccx"], capture_output=True, text=True, timeout=20)
            if r.returncode == 0 and r.stdout.strip():
                return ["wsl", "ccx"]
        except Exception:
            pass
    return None


def write_inp(path: str, mesh: SolidMesh, materials: list[dict], step: str = "static", supports_dofs=None,
              nodal_forces: np.ndarray | None = None, n_modes: int = 10, thermal: dict | None = None,
              title: str = "Veltr export", solver: str | None = "SPOOLES") -> None:
    """Write an Abaqus/CalculiX input deck.

    supports_dofs: (dof_indices, values) in Veltr numbering (3*node + d).
    nodal_forces: full load vector (3N), written as *CLOAD on non-zero entries.
    step: static | frequency | buckle | heat
    solver: written as SOLVER= on the step card. The default, SPOOLES (a direct
        solver), gives the same answer on every ccx build, and a build without it
        stops with an error. None leaves the choice to ccx's build-dependent default.
    """
    order2 = mesh.order == 2
    etype = "C3D10" if order2 else "C3D4"
    lines = [f"*HEADING\n{title}\n", "*NODE, NSET=NALL\n"]
    nodes = mesh.nodes
    lines.append("".join(f"{i + 1}, {x:.10e}, {y:.10e}, {z:.10e}\n" for i, (x, y, z) in enumerate(nodes)))
    E = mesh.elements[:, GMSH_TO_CCX_TET10] if order2 else mesh.elements
    for r in range(int(mesh.element_region.max()) + 1):
        ids = np.flatnonzero(mesh.element_region == r)
        lines.append(f"*ELEMENT, TYPE={etype}, ELSET=R{r}\n")
        rows = []
        for e in ids:
            nn = E[e] + 1
            # ccx limits line length; split after 8 entries
            vals = [str(e + 1)] + [str(v) for v in nn]
            if len(vals) > 8:
                rows.append(", ".join(vals[:8]) + ",\n" + ", ".join(vals[8:]) + "\n")
            else:
                rows.append(", ".join(vals) + "\n")
        lines.append("".join(rows))
    for r, m in enumerate(materials[: int(mesh.element_region.max()) + 1]):
        lines.append(f"*MATERIAL, NAME=M{r}\n")
        if m.get("kind") == "orthotropic":
            lines.append("*ELASTIC, TYPE=ENGINEERING CONSTANTS\n")
            lines.append(f"{m['E1']:.6e}, {m['E2']:.6e}, {m['E3']:.6e}, {m['nu12']}, {m['nu13']}, {m['nu23']}, {m['G12']:.6e}, {m['G13']:.6e}\n{m['G23']:.6e}, 293.15\n")
        else:
            lines.append(f"*ELASTIC\n{m['E']:.6e}, {m['nu']}\n")
        lines.append(f"*DENSITY\n{m['density']}\n*EXPANSION, ZERO=293.15\n{m.get('alpha', 0.0):.6e}\n")
        lines.append(f"*CONDUCTIVITY\n{m.get('k', 1.0)}\n*SPECIFIC HEAT\n{m.get('cp', 1.0)}\n")
        lines.append(f"*SOLID SECTION, ELSET=R{r}, MATERIAL=M{r}\n")
    if step in ("static", "frequency", "buckle") and supports_dofs is not None:
        cd, cv = supports_dofs
        lines.append("*BOUNDARY\n")
        lines.append("".join(f"{d // 3 + 1}, {d % 3 + 1}, {d % 3 + 1}, {v:.10e}\n" for d, v in zip(cd, cv)))
    lines.append("*STEP\n")
    sv = f", SOLVER={solver}" if solver else ""
    if step == "static":
        lines.append(f"*STATIC{sv}\n")
    elif step == "frequency":
        lines.append(f"*FREQUENCY{sv}\n{n_modes}\n")
    elif step == "buckle":
        lines.append(f"*BUCKLE{sv}\n{n_modes}\n")
    elif step == "heat":
        lines.append(f"*HEAT TRANSFER, STEADY STATE{sv}\n1.0, 1.0\n")
        th = thermal or {}
        if th.get("fixed"):
            lines.append("*BOUNDARY\n")
            for n, T in th["fixed"]:
                lines.append(f"{n + 1}, 11, 11, {T}\n")
        if th.get("film"):
            lines.append("*FILM\n")
            for e, lf, tinf, h in th["film"]:
                lines.append(f"{e + 1}, F{LOCAL_FACE_TO_CCX[lf]}, {tinf}, {h}\n")
        if th.get("dflux"):
            lines.append("*DFLUX\n")
            for e, lf, q in th["dflux"]:
                lines.append(f"{e + 1}, S{LOCAL_FACE_TO_CCX[lf]}, {q}\n")
    if step in ("static", "buckle") and nodal_forces is not None:
        nz = np.flatnonzero(np.abs(nodal_forces) > 0)
        if len(nz):
            lines.append("*CLOAD\n")
            lines.append("".join(f"{d // 3 + 1}, {d % 3 + 1}, {nodal_forces[d]:.10e}\n" for d in nz))
    if step == "heat":
        lines.append("*NODE FILE\nNT\n")
    else:
        lines.append("*NODE FILE\nU\n*EL FILE\nS\n")
    lines.append("*END STEP\n")
    with open(path, "w") as fh:
        fh.writelines(lines)


def run_ccx(job_dir: str, job: str = "job", threads: int | None = None, timeout: float | None = None, log_cb=None,
            solver_threads: int = 1) -> dict:
    """Run ``ccx -i job`` in ``job_dir`` and wait for it to exit.

    threads: OpenMP threads for ccx's matrix assembly and stress recovery
        (default: all cores). For a fixed thread count these give the same result
        on every run.
    solver_threads: CCX_NPROC_EQUATION_SOLVER. Leave it at 1. With more threads,
        ccx 2.21's multithreaded SPOOLES gives a slightly different result on every
        run, and under CPU contention it sometimes returns a wrong solution with no
        error. In the cantilever cross-check on 4 busy cores this hit about 1 run in
        150, with parts of the displacement field off by up to 99%. Serial SPOOLES was
        bit-identical over 600 loaded runs. PARDISO and PaStiX also read this
        variable, so raise it only for a deck that selects one of them.
    timeout: seconds; ccx is killed and RuntimeError raised if it runs longer.

    Results from an earlier run in ``job_dir`` are deleted first. RuntimeError is
    raised unless ccx exits with code 0, prints no ``*ERROR`` and reports
    "Job finished". Only then are the returned result files complete.
    """
    cmd = find_ccx()
    if not cmd:
        raise RuntimeError("CalculiX (ccx) not found. Install it or set VELTR_CCX to the ccx executable.")
    for ext in (".frd", ".dat"):
        stale = os.path.join(job_dir, job + ext)
        if os.path.exists(stale):
            os.remove(stale)
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(threads or os.cpu_count() or 1)
    env["CCX_NPROC_EQUATION_SOLVER"] = str(solver_threads)
    if cmd[0] == "wsl":
        # Windows environment variables reach the Linux side only if WSLENV lists them.
        env["WSLENV"] = ":".join(v for v in (env.get("WSLENV"), "OMP_NUM_THREADS", "CCX_NPROC_EQUATION_SOLVER") if v)
    posix = os.name == "posix"
    # Own process group on POSIX, so a kill also reaches ccx when VELTR_CCX is a wrapper script.
    p = subprocess.Popen(cmd + ["-i", job], cwd=job_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, errors="replace", env=env, **({"start_new_session": True} if posix else {}))
    timed_out = threading.Event()

    def _kill_all():
        if posix:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:
            p.kill()

    def _kill():
        if p.returncode is None:  # not reaped yet, so p.pid still names this process group
            timed_out.set()
            _kill_all()

    # The timer also covers the time spent reading output, not only the final wait.
    timer = threading.Timer(timeout, _kill) if timeout else None
    out = []
    try:
        if timer:
            timer.start()
        for line in p.stdout:
            out.append(line)
            if log_cb:
                log_cb(line.rstrip())
        p.wait()
    finally:
        if timer:
            timer.cancel()
        if p.poll() is None:  # log_cb raised or KeyboardInterrupt: do not leave ccx running
            _kill_all()
            p.wait()
        p.stdout.close()
    log = "".join(out)
    if timed_out.is_set():
        raise RuntimeError(f"CalculiX timed out after {timeout} s and was killed:\n{log[-3000:]}")
    if p.returncode != 0 or "*ERROR" in log or "Job finished" not in log:
        raise RuntimeError(f"CalculiX failed (exit code {p.returncode}):\n{log[-3000:]}")
    return {"log": log, "frd": os.path.join(job_dir, f"{job}.frd"), "dat": os.path.join(job_dir, f"{job}.dat")}


def parse_frd(path: str) -> list[dict]:
    """Parse ASCII .frd result blocks: [{"name": "DISP", "step": k, "values": {node: [...]}}].

    Raises ValueError for an incomplete file: a result block not closed by a
    `` -3`` record, a malformed record, or a last record other than `` 9999``.
    ccx appends `` 9999`` as its last write to the file, after all steps.
    """
    blocks = []
    cur = None
    last = ""
    with open(path, "r", errors="replace") as fh:
        for lineno, line in enumerate(fh, 1):
            if line.strip():
                last = line.rstrip()
            if line.startswith(" -4"):
                name = line[5:13].strip()
                cur = {"name": name, "values": {}, "step": len(blocks)}
                blocks.append(cur)
            elif line.startswith(" -1") and cur is not None:
                try:
                    node = int(line[3:13])
                    vals = [float(line[13 + 12 * k:25 + 12 * k]) for k in range((len(line.rstrip()) - 13) // 12)]
                except ValueError as e:
                    raise ValueError(f"{path}:{lineno}: malformed result record {line.rstrip()!r}") from e
                cur["values"].setdefault(node, []).extend(vals)
            elif line.startswith(" -3"):
                cur = None
    if cur is not None or last != " 9999":
        raise ValueError(f"{path}: incomplete CalculiX result file "
                         f"({'unterminated ' + cur['name'] + ' block' if cur else 'no 9999 end record'})")
    return blocks


def parse_dat_eigen(path: str) -> dict:
    txt = open(path, errors="replace").read()
    out = {}
    m = re.search(r"E I G E N V A L U E   O U T P U T(.*?)(?:P A R T I C|\Z)", txt, re.S)
    if m:
        rows = re.findall(r"^\s*(\d+)\s+([-+0-9.Ee]+)\s+([-+0-9.Ee]+)\s+([-+0-9.Ee]+)", m.group(1), re.M)
        out["frequencies"] = [float(r[3]) for r in rows]
    m = re.search(r"B U C K L I N G   F A C T O R   O U T P U T(.*)", txt, re.S)
    if m:
        rows = re.findall(r"^\s*(\d+)\s+([-+0-9.Ee]+)\s*$", m.group(1), re.M)
        out["buckling_factors"] = [float(r[1]) for r in rows]
    return out


def solve_with_ccx(model, supports, loads, step="static", n_modes=6, workdir=None, log_cb=None,
                   solver: str | None = "SPOOLES") -> dict:
    """Run the same SolidModel case through CalculiX and return comparable results."""
    wd = workdir or tempfile.mkdtemp(prefix="veltr_ccx_")
    f = model.load_vector(loads) if loads else None
    cd, cv = model.constrained_dofs(supports) if supports else (np.array([], int), np.array([]))
    write_inp(os.path.join(wd, "job.inp"), model.mesh, model.mats, step=step, supports_dofs=(cd, cv),
              nodal_forces=f, n_modes=n_modes, solver=solver)
    run = run_ccx(wd, "job", log_cb=log_cb)
    res = {"workdir": wd}
    if step == "static":
        blocks = parse_frd(run["frd"])
        disp = next(b for b in blocks if b["name"].startswith("DISP"))
        missing = np.setdiff1d(np.unique(model.mesh.elements) + 1, np.fromiter(disp["values"], int))
        if len(missing):
            raise RuntimeError(f"CalculiX result {run['frd']} has no displacement for {len(missing)} nodes")
        U = np.zeros((model.mesh.n_nodes, 3))
        for n, v in disp["values"].items():
            U[n - 1] = v[:3]
        S = np.zeros((model.mesh.n_nodes, 6))
        sb = [b for b in blocks if b["name"].startswith("STRESS")]
        if sb:
            for n, v in sb[0]["values"].items():
                # ccx order: SXX SYY SZZ SXY SYZ SZX
                S[n - 1] = v[:6]
        from .solid import von_mises
        res.update({"displacement": U, "stress": S, "von_mises": von_mises(S),
                    "max_displacement": float(np.linalg.norm(U, axis=1).max()), "max_von_mises": float(von_mises(S).max())})
    else:
        res.update(parse_dat_eigen(run["dat"]))
    return res
