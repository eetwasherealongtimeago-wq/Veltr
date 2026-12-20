"""Structural benchmarks against closed-form solutions (and CalculiX if present)."""
import os
import time

import numpy as np
import pytest

from veltr import materials as M
from veltr.meshing.tet import box_mesh
from veltr.structural import fatigue as F
from veltr.structural.calculix import find_ccx, parse_frd, run_ccx, solve_with_ccx, write_inp
from veltr.structural.frame import Frame
from veltr.structural.solid import SolidModel

STEEL = {"E": 200e9, "nu": 0.3, "density": 7850, "alpha": 12e-6, "yield": 250e6, "uts": 400e6, "k": 50, "cp": 480}
L, B, H = 1.0, 0.05, 0.1
FIX = [{"selection": {"kind": "plane", "point": [0, 0, 0], "normal": [1, 0, 0]}}]
TIP = {"kind": "plane", "point": [L, 0, 0], "normal": [1, 0, 0]}


@pytest.fixture(scope="module")
def beam():
    m = box_mesh((L, B, H), (40, 4, 6))
    return m, SolidModel(m, [STEEL])


def test_cantilever_tip_deflection(beam):
    m, model = beam
    r = model.solve_static(FIX, [{"type": "force", "selection": TIP, "value": [0, 0, -1000.0]}])
    I = B * H ** 3 / 12
    G = 200e9 / 2.6
    timo = 1000 * L ** 3 / (3 * 200e9 * I) + 1000 * L / (5 / 6 * G * B * H)
    tip = -r.displacement[np.isclose(m.nodes[:, 0], L)][:, 2].mean()
    assert tip == pytest.approx(timo, rel=0.01)
    sel = np.isclose(m.nodes[:, 0], 0.5) & np.isclose(m.nodes[:, 2], H)
    assert r.stress[sel, 0].mean() == pytest.approx(1000 * 0.5 * (H / 2) / I, rel=0.01)
    assert r.summary["reaction_force"][2] == pytest.approx(1000.0, rel=1e-6)


def test_cantilever_modes(beam):
    _, model = beam
    mo = model.solve_modal(FIX, 2)
    A = B * H
    f_weak = 1.8751 ** 2 / (2 * np.pi * L ** 2) * np.sqrt(200e9 * (H * B ** 3 / 12) / (7850 * A))
    f_strong = 1.8751 ** 2 / (2 * np.pi * L ** 2) * np.sqrt(200e9 * (B * H ** 3 / 12) / (7850 * A))
    assert mo.frequencies[0] == pytest.approx(f_weak, rel=0.01)
    assert mo.frequencies[1] == pytest.approx(f_strong, rel=0.01)


def test_euler_buckling(beam):
    _, model = beam
    bk = model.solve_buckling(FIX, [{"type": "force", "selection": TIP, "value": [-1.0, 0, 0]}], 1)
    assert bk.load_factors[0] == pytest.approx(np.pi ** 2 * 200e9 * (H * B ** 3 / 12) / (4 * L ** 2), rel=0.01)


def test_free_thermal_expansion_is_stress_free():
    m = box_mesh((0.1, 0.1, 0.1), (3, 3, 3))
    model = SolidModel(m, [STEEL])
    # statically determinate supports: 3-2-1
    sup = [{"selection": {"kind": "nodes", "ids": [0]}, "dofs": [1, 1, 1]}]
    c = m.nodes
    i1 = int(np.argmin(np.linalg.norm(c - [0.1, 0, 0], axis=1)))
    i2 = int(np.argmin(np.linalg.norm(c - [0, 0.1, 0], axis=1)))
    sup += [{"selection": {"kind": "nodes", "ids": [i1]}, "dofs": [0, 1, 1]},
            {"selection": {"kind": "nodes", "ids": [i2]}, "dofs": [0, 0, 1]}]
    T = np.full(m.n_nodes, 393.15)
    r = model.solve_static(sup, [], temperature=T)
    assert r.von_mises.max() < 1e3  # Pa, numerically zero
    assert r.displacement[:, 0].max() == pytest.approx(12e-6 * 100 * 0.1, rel=1e-6)


@pytest.mark.external
@pytest.mark.skipif(find_ccx() is None, reason="CalculiX not installed")
def test_cross_check_calculix():
    """Same C3D10 mesh, supports and loads solved by Veltr (SuperLU) and CalculiX.

    The two answers differ only by ccx's output rounding. The bridge makes ccx use
    serial SPOOLES, a direct solver with no convergence tolerance to account for.
    But ccx writes .frd results as E12.5 (6 significant digits), so each component
    is off by up to 5e-6 of its own size (up to 5e-6 of max|U| in absolute terms).
    Measured: the largest field difference, 1.26e-6 of max|U|, equals the rounding
    bound of the printed values (1.25e-6). The tolerances follow from that:
    - displacement, rel=1e-5: twice the 5e-6 worst case. The max-|U| node's bound is
      1.25e-6 (observed 2.3e-7). The whole field is checked too: a broken solve
      can corrupt a region while leaving the maximum untouched.
    - max von Mises, rel=1e-4 (unchanged): combines six rounded stress
      components. Bound at the max node is 4.3e-6 (observed 2.7e-6).
    Do not loosen these to absorb failures under CPU load. Those came from ccx's
    multithreaded SPOOLES returning wrong solutions (see run_ccx): max |U| off by
    at least 2.6e-4, or max von Mises 13-67x too high. No tolerance should accept
    those.
    """
    m = box_mesh((L, B, H), (20, 2, 4))
    model = SolidModel(m, [STEEL])
    loads = [{"type": "force", "selection": TIP, "value": [0, 0, -1000.0]}]
    r = model.solve_static(FIX, loads)
    c = solve_with_ccx(model, FIX, loads)
    assert c["max_displacement"] == pytest.approx(r.summary["max_displacement"], rel=1e-5)
    assert np.abs(c["displacement"] - r.displacement).max() <= 1e-5 * r.summary["max_displacement"]
    assert c["max_von_mises"] == pytest.approx(r.summary["max_von_mises"], rel=1e-4)


def test_ccx_deck_requests_direct_solver(tmp_path):
    write_inp(str(tmp_path / "job.inp"), box_mesh((L, B, H), (2, 1, 1)), [STEEL], step="static")
    assert "*STATIC, SOLVER=SPOOLES\n" in (tmp_path / "job.inp").read_text()


# Stand-in for ccx (called as `ccx -i job`): it reports its solver thread count,
# then succeeds, fails, exits 0 without finishing, or hangs, depending on FAKE_CCX_MODE.
FAKE_CCX = """#!/bin/sh
echo "CCX_NPROC_EQUATION_SOLVER=$CCX_NPROC_EQUATION_SOLVER"
case "$FAKE_CCX_MODE" in
  ok) printf ' 9999\\n' > "$2.frd"; echo ' Job finished' ;;
  error) echo ' *ERROR reading *STATIC'; exit 201 ;;
  silent) exit 0 ;;
  hang) sleep 60 ;;
esac
"""


@pytest.mark.skipif(os.name != "posix", reason="uses a shell script as a stand-in for ccx")
@pytest.mark.parametrize("mode, error", [("ok", None), ("error", "exit code 201"), ("silent", "exit code 0"),
                                         ("hang", "timed out")])
def test_run_ccx_waits_and_checks_completion(tmp_path, monkeypatch, mode, error):
    fake = tmp_path / "ccx"
    fake.write_text(FAKE_CCX)
    fake.chmod(0o755)
    monkeypatch.setenv("VELTR_CCX", str(fake))
    monkeypatch.setenv("FAKE_CCX_MODE", mode)
    (tmp_path / "job.frd").write_text(" -4  DISP        4    1\n")  # stale output of an earlier run
    t0 = time.monotonic()
    if error is None:
        run = run_ccx(str(tmp_path), timeout=30)
        assert "CCX_NPROC_EQUATION_SOLVER=1" in run["log"]
        assert parse_frd(run["frd"]) == []  # this run's file, not the stale one
    else:
        with pytest.raises(RuntimeError, match=error):
            run_ccx(str(tmp_path), timeout=1)
        assert not (tmp_path / "job.frd").exists()
    assert time.monotonic() - t0 < 20  # the hanging stand-in (and its sleep child) was killed


FRD = """    1C
    2C                             2                                     1
 -1         1 0.00000E+00 0.00000E+00 0.00000E+00
 -1         2 1.00000E+00 0.00000E+00 0.00000E+00
 -3
    1PSTEP                         1           1           1
  100CL  101 1.000000000           2                     0    1           1
 -4  DISP        4    1
 -5  D1          1    2    1    0
 -5  D2          1    2    2    0
 -5  D3          1    2    3    0
 -5  ALL         1    2    0    0    1ALL
 -1         1 0.00000E+00 0.00000E+00 0.00000E+00
 -1         2 1.25000E-05 0.00000E+00-4.01006E-04
 -3
 9999
"""


def test_parse_frd_rejects_incomplete_file(tmp_path):
    p = tmp_path / "job.frd"
    p.write_text(FRD)
    disp = parse_frd(str(p))[0]
    assert disp["name"] == "DISP" and disp["values"][2] == [1.25e-5, 0.0, -4.01006e-4]
    lines = FRD.splitlines(keepends=True)
    for cut in (len(lines) - 1, len(lines) - 2, len(lines) - 3):  # no 9999; no " -3"; mid-block
        p.write_text("".join(lines[:cut]))
        with pytest.raises(ValueError, match="incomplete"):
            parse_frd(str(p))
    p.write_text(FRD[:FRD.index("-4.01006E-04") + 5])  # cut inside a value
    with pytest.raises(ValueError):
        parse_frd(str(p))


def _tube_frame(n=20, length=2.0):
    st = M.get("steel_4130_n")
    nodes = np.stack([np.linspace(0, length, n + 1), np.zeros(n + 1), np.zeros(n + 1)], 1)
    mem = [{"i": k, "j": k + 1, "section": "t", "material": "s"} for k in range(n)]
    return Frame(nodes, mem, {"t": {"type": "round_tube", "od": 0.0254, "t": 0.0016}}, {"s": st}), st


def test_frame_cantilever_and_buckling():
    fr, st = _tube_frame()
    p = fr._props["t"]
    E = st["E"]
    G = E / (2 * (1 + st["nu"]))
    r = fr.solve_static([{"node": 0}], [{"type": "nodal", "node": 20, "force": [0, 0, -100.0]}])
    an = 100 * 8 / (3 * E * p["Iy"]) + 100 * 2 / (p["kz"] * G * p["A"])
    assert -r["displacement"][20, 2] == pytest.approx(an, rel=1e-6)
    sup = [{"node": 0, "dofs": [1, 1, 1, 1, 0, 0]}, {"node": 20, "dofs": [0, 1, 1, 0, 0, 0]}]
    bk = fr.solve_buckling(sup, [{"type": "nodal", "node": 20, "force": [-1.0, 0, 0]}], 1)
    assert bk["load_factors"][0] == pytest.approx(np.pi ** 2 * E * p["Iy"] / 4.0, rel=0.005)
    md = fr.solve_modal([{"node": 0}], 1)
    f1 = 1.8751 ** 2 / (2 * np.pi * 4.0) * np.sqrt(E * p["Iy"] / (st["density"] * p["A"]))
    assert md["frequencies"][0] == pytest.approx(f1, rel=0.005)


def test_laminate_quasi_isotropic():
    m = M.get("cfrp_t300_5208")
    lam = M.Laminate([M.Ply(m, a, 0.125e-3) for a in [0, 45, -45, 90, 90, -45, 45, 0]])
    ec = lam.engineering_constants()
    assert ec["Ex"] == pytest.approx(ec["Ey"], rel=1e-9)
    assert ec["Gxy"] == pytest.approx(ec["Ex"] / (2 * (1 + ec["nuxy"])), rel=1e-9)
    assert ec["Ex"] / 1e9 == pytest.approx(69.7, rel=0.005)  # Tsai & Hahn
    assert lam.symmetric


def test_rainflow_astm_example():
    from collections import defaultdict
    d = defaultdict(float)
    for r, _, n in F.rainflow([-2, 1, -3, 5, -1, 3, -4, 4, -2]):
        d[r] += n
    assert dict(d) == {3.0: 0.5, 4.0: 1.5, 6.0: 0.5, 8.0: 1.0, 9.0: 0.5}


def test_miner_constant_amplitude():
    sn = F.SNCurve(400e6, 200e6, 1e6, True)
    cyc = [(2.0, 0.0, 1.0)] * 1000  # amplitude 1 x scale
    res = F.miner_life(cyc, sn, np.array([300e6]), 400e6, "none")
    assert res["repeats_to_failure"][0] * 1000 == pytest.approx(sn.cycles(300e6), rel=1e-9)
