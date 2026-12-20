"""CalculiX (ccx) bridge: write .inp decks from Veltr models, run, and parse results.

CalculiX is used as the high-fidelity / cross-check path. On Windows Veltr
looks for ``ccx.exe`` (e.g. from the CalculiX Launcher or bConverged builds)
on PATH or in VELTR_CCX, and falls back to WSL (``wsl ccx``) if available.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile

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
              title: str = "Veltr export") -> None:
    """Write an Abaqus/CalculiX input deck.

    supports_dofs: (dof_indices, values) in Veltr numbering (3*node + d).
    nodal_forces: full load vector (3N), written as *CLOAD on non-zero entries.
    step: static | frequency | buckle | heat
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
    if step == "static":
        lines.append("*STATIC\n")
    elif step == "frequency":
        lines.append(f"*FREQUENCY\n{n_modes}\n")
    elif step == "buckle":
        lines.append(f"*BUCKLE\n{n_modes}\n")
    elif step == "heat":
        lines.append("*HEAT TRANSFER, STEADY STATE\n1.0, 1.0\n")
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


def run_ccx(job_dir: str, job: str = "job", threads: int | None = None, timeout: float | None = None, log_cb=None) -> dict:
    cmd = find_ccx()
    if not cmd:
        raise RuntimeError("CalculiX (ccx) not found. Install it or set VELTR_CCX to the ccx executable.")
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(threads or os.cpu_count() or 1)
    env["CCX_NPROC_EQUATION_SOLVER"] = env["OMP_NUM_THREADS"]
    if cmd[0] == "wsl":
        p = subprocess.Popen(cmd + ["-i", job], cwd=job_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    else:
        p = subprocess.Popen(cmd + ["-i", job], cwd=job_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    out = []
    for line in p.stdout:
        out.append(line)
        if log_cb:
            log_cb(line.rstrip())
    p.wait(timeout=timeout)
    log = "".join(out)
    if p.returncode != 0 or "*ERROR" in log:
        raise RuntimeError(f"CalculiX failed:\n{log[-3000:]}")
    return {"log": log, "frd": os.path.join(job_dir, f"{job}.frd"), "dat": os.path.join(job_dir, f"{job}.dat")}


def parse_frd(path: str) -> list[dict]:
    """Parse ASCII .frd result blocks: [{"name": "DISP", "step": k, "values": {node: [...]}}]."""
    blocks = []
    cur = None
    with open(path, "r", errors="replace") as fh:
        for line in fh:
            if line.startswith(" -4"):
                name = line[5:13].strip()
                cur = {"name": name, "values": {}, "step": len(blocks)}
                blocks.append(cur)
            elif line.startswith(" -1") and cur is not None:
                node = int(line[3:13])
                vals = [float(line[13 + 12 * k:25 + 12 * k]) for k in range((len(line.rstrip()) - 13) // 12)]
                cur["values"].setdefault(node, []).extend(vals)
            elif line.startswith(" -3"):
                cur = None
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


def solve_with_ccx(model, supports, loads, step="static", n_modes=6, workdir=None, log_cb=None) -> dict:
    """Run the same SolidModel case through CalculiX and return comparable results."""
    wd = workdir or tempfile.mkdtemp(prefix="veltr_ccx_")
    f = model.load_vector(loads) if loads else None
    cd, cv = model.constrained_dofs(supports) if supports else (np.array([], int), np.array([]))
    write_inp(os.path.join(wd, "job.inp"), model.mesh, model.mats, step=step, supports_dofs=(cd, cv),
              nodal_forces=f, n_modes=n_modes)
    run = run_ccx(wd, "job", log_cb=log_cb)
    res = {"workdir": wd}
    if step == "static":
        blocks = parse_frd(run["frd"])
        disp = next(b for b in blocks if b["name"].startswith("DISP"))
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
