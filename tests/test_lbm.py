"""Lattice-Boltzmann solver and the shared FieldGrid container."""
import numpy as np
import pytest

from veltr.cfd.fields import FieldGrid
from veltr.cfd.lbm import FlowObject, LBMSettings, LBMSimulation, estimate
from veltr.geometry import primitives as P


def _sphere_sim(cells=10, **kw):
    D = 1.0
    sph = P.icosphere(D / 2, 3, center=(0.0, 0.0, 0.0))
    s = LBMSettings(air_speed=1.0, nu=D / 100.0, cells_per_length=cells, ref_length=D, upstream=2, downstream=4,
                    lateral=1.5, top=1.5, ground="none", lateral_bc="slip", u_lattice=0.05, smagorinsky=0.0,
                    ref_area=np.pi * D ** 2 / 4, **kw)
    return LBMSimulation([FlowObject("sphere", sph)], s)


def test_solid_mask_is_centred_on_body():
    """Regression: voxels must be sampled at lattice nodes, not shifted half a cell."""
    sim = _sphere_sim(cells=12)
    idx = np.argwhere(sim.solid)
    centre_lattice = sim.to_lattice(np.zeros((1, 3)))[0]
    assert np.allclose(idx.mean(0), centre_lattice, atol=0.15)
    # and the voxel volume matches the sphere volume to within the discretisation error
    vol = sim.solid.sum() * sim.dx ** 3
    assert vol == pytest.approx(np.pi / 6, rel=0.08)


def test_estimate_reports_resources():
    sim = _sphere_sim(cells=8)
    e = estimate(sim.objects, sim.s)
    for k in ("cells", "memory_bytes", "steps", "estimated_seconds"):
        assert k in e and e[k] > 0


def test_uniform_flow_stays_uniform():
    """Empty-domain free stream: no spurious forces or velocity drift (slip walls)."""
    sim = _sphere_sim(cells=8)
    sim.solid[:] = False
    sim.obj[:] = 0
    from veltr.cfd import lbm_kernels as K
    K.init_equilibrium(sim.f, sim.solid, *sim.u_in)
    sim.run_steps(60)
    ux = np.asarray(sim.ux)
    assert np.nanmax(np.abs(ux / sim.u_lb - 1.0)) < 0.02


@pytest.mark.slow
def test_sphere_re100_drag():
    """Sphere at Re=100 against the Schiller-Naumann correlation (Cd = 1.09).

    D = 16 cells, 3% blockage with slip walls: staircase walls plus blockage
    put the LBM result 10-15% high (Cd 1.24 when this test was written; see
    docs/VALIDATION.md for the grid study). The band catches regressions in
    the collision operator, boundary conditions or force evaluation.
    """
    D = 1.0
    sph = P.icosphere(D / 2, 4, center=(0.0, 0.0, 0.0))
    s = LBMSettings(air_speed=1.0, nu=D / 100.0, cells_per_length=16, ref_length=D, upstream=3, downstream=6,
                    lateral=2, top=2, ground="none", lateral_bc="slip", u_lattice=0.05, smagorinsky=0.0,
                    warmup_lengths=8, average_lengths=4, ref_area=np.pi * D ** 2 / 4)
    res = LBMSimulation([FlowObject("sphere", sph)], s).run()
    cd = res.groups["sphere"]["Cd"]
    ref = 24 / 100 * (1 + 0.15 * 100 ** 0.687)
    assert ref * 1.00 < cd < ref * 1.18
    assert res.meta["convergence"]["converged"]


@pytest.mark.slow
def test_sphere_re100_drag_interpolated_walls():
    """Interpolated bounce-back halves the staircase error at 10 cells/diameter (measured +25% -> +14%)."""
    D = 1.0
    sph = P.icosphere(D / 2, 4, center=(0.0, 0.0, 0.0))
    s = LBMSettings(air_speed=1.0, nu=D / 100.0, cells_per_length=10, ref_length=D, upstream=3, downstream=6,
                    lateral=2, top=2, ground="none", lateral_bc="slip", u_lattice=0.05, smagorinsky=0.0,
                    warmup_lengths=8, average_lengths=4, ref_area=np.pi * D ** 2 / 4, wall_interpolation=True)
    sim = LBMSimulation([FlowObject("sphere", sph)], s)
    res = sim.run()
    cd = res.groups["sphere"]["Cd"]
    ref = 24 / 100 * (1 + 0.15 * 100 ** 0.687)
    assert sim.link_info["missed_links"] == 0
    assert ref * 1.0 < cd < ref * 1.19


def test_link_fractions_match_plane_position():
    """A box face at a known position gives q = distance / link length on every crossing link."""
    from veltr.cfd.lbm_links import link_fractions
    box = P.box((2.0, 2.0, 2.0))
    lo = np.array([3.3, 3.3, 3.3])  # box occupies [3.3, 5.3]^3 in lattice units
    V = box.vertices - box.vertices.min(axis=0) + lo
    nx = 9
    g = np.arange(nx)
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    solid = (X >= 3.3) & (X <= 5.3) & (Y >= 3.3) & (Y <= 5.3) & (Z >= 3.3) & (Z <= 5.3)
    bidx, qtab, info = link_fractions(solid, [(V, box.faces)])
    assert info["missed_links"] == 0
    # node (3, 4, 4): direction 2, c = (-1, 0, 0), is pulled from the solid node (4, 4, 4); the x = 3.3 face is 0.3 away
    row = bidx[3, 4, 4]
    assert row >= 0
    assert qtab[row, 2] == pytest.approx(0.3, abs=1e-6)
    # node (6, 4, 4): direction 1, c = (1, 0, 0), pulled from (5, 4, 4); the x = 5.3 face is 0.7 away
    assert qtab[bidx[6, 4, 4], 1] == pytest.approx(0.7, abs=1e-6)
    # diagonal direction 8, c = (-1, -1, 0), pulled from (4, 5, 4): crosses x = 3.3 at 0.3 of the link
    assert qtab[row, 8] == pytest.approx(0.3, abs=1e-6)
    # directions whose source is fluid carry no fraction
    assert qtab[row, 1] == 0.0
    # with a floor, small fractions are raised
    _, q2, info2 = link_fractions(solid, [(V, box.faces)], q_min=0.75)
    assert q2[bidx[3, 4, 4], 2] == pytest.approx(0.75)
    assert info2["links_below_q_min"] > 0


def test_werner_wengle_friction_velocity_inverts_the_law():
    from veltr.cfd.lbm_kernels import friction_velocity, WW_A, WW_B
    nu, y = 2e-6, 0.5
    for utau in (1e-3, 3e-3, 1e-2):
        yp = y * utau / nu
        ut = utau * (WW_A * yp ** WW_B if yp > 11.81 else yp)
        assert friction_velocity(ut, y, nu) == pytest.approx(utau, rel=1e-9)
    # viscous sublayer
    utau = 1e-5
    ut = utau * (y * utau / nu)
    assert friction_velocity(ut, y, nu) == pytest.approx(utau, rel=1e-9)


def test_wall_model_runs_and_reports_totals():
    """Two bodies with the wall model and interpolated walls: stable, and the named total equals the group sum."""
    D = 1.0
    a = P.icosphere(D / 2, 3, center=(0.0, 0.0, 1.0))
    b = P.icosphere(D / 2, 3, center=(2.5, 0.0, 1.0))
    s = LBMSettings(air_speed=20.0, cells_per_length=8, ref_length=D, upstream=1, downstream=2, lateral=1, top=1,
                    ground="moving", warmup_lengths=1.0, average_lengths=1.0, ref_area=np.pi * D ** 2 / 4,
                    wall_model="werner-wengle", wall_interpolation=True, totals={"subject": ["a", "b"]})
    sim = LBMSimulation([FlowObject("a", a), FlowObject("b", b)], s)
    res = sim.run()
    t = res.totals["subject"]
    assert t["Cd"] == pytest.approx(res.groups["a"]["Cd"] + res.groups["b"]["Cd"], rel=1e-9)
    assert t["members"] == ["a", "b"]
    assert np.isfinite(t["Cd"])
    assert any("wall function" in x for x in res.assumptions)
    assert res.meta["underbody_gap_cells"]["median_cells"] > 0


def test_a_wheel_on_a_moving_road_with_the_wall_model_stays_stable():
    """A rotating wheel touching a moving road at road-car speed (33 m/s, 0.68 m) with the wall model. In the wedge
    where the tyre meets the road a node has walls on opposite sides and no wall direction; the wall function slipped
    it along whatever direction was left, and this case blew up at step 350 (the Concept GT example's LBM setup
    within 50 steps). Such nodes now get plain bounce-back."""
    R, V = 0.34, 33.3
    wheel = P.cylinder(R, 0.25, segments=64, axis="y", center=(0.0, 0.0, R))
    s = LBMSettings(air_speed=V, cells_per_length=16, ref_length=2 * R, upstream=1, downstream=2, lateral=1, top=1,
                    ground="moving", wall_model="werner-wengle", wall_interpolation=True, ref_area=2 * R * 0.25)
    sim = LBMSimulation([FlowObject("wheel", wheel, kind="rotating", center=(0.0, 0.0, R), axis=(0, 1, 0),
                                    omega=-V / R)], s)
    assert sim.tau0 - 0.5 < 1e-4  # road-car Reynolds number: the molecular viscosity is almost nothing on this grid
    for _ in range(12):
        sim.run_steps(50)
        sim.check_stability()
    r = sim.rho[~sim.solid]
    assert 0.8 < r.min() and r.max() < 1.2


def test_underbody_gap_flagged_when_unresolved():
    from veltr.cfd.lbm import MIN_GAP_CELLS
    body = P.box((1.0, 0.4, 0.28), center=(0.5, 0.0, 0.16))
    s = LBMSettings(air_speed=20.0, cells_per_length=10, upstream=0.5, downstream=1, lateral=0.5, top=0.5,
                    ground="moving", max_steps=4)
    sim = LBMSimulation([FlowObject("b", body)], s)
    assert sim.underbody_gap["p10_cells"] < MIN_GAP_CELLS
    res = sim.run()
    assert any("underbody" in a for a in res.assumptions)


def test_body_touching_ground_has_no_reference_pressure_force():
    """A block resting on the ground has no fluid under its contact area; forces must be gauge forces, so the
    absolute lattice pressure (rho/3, about 100 dynamic pressures) acting on its top must not appear as down-force."""
    block = P.box((1.0, 0.6, 0.5), center=(0.5, 0.0, 0.25))  # touches z = 0
    s = LBMSettings(air_speed=10.0, cells_per_length=10, upstream=0.5, downstream=1, lateral=0.5, top=0.6,
                    ground="moving", max_steps=40)
    sim = LBMSimulation([FlowObject("block", block)], s)
    contact = int(sim.solid[:, :, 0].sum())
    assert contact > 0
    sim.run_steps(40)
    fz = np.mean(sim.history["block.Fz"][-10:])
    p0_force = contact / 3.0  # absolute reference pressure on the unbalanced contact area, lattice units
    assert abs(fz) < 0.02 * p0_force


def _grid(fn, shape=(20, 12, 10), dx=0.1):
    origin = np.array([-1.0, -0.6, 0.0])
    X, Y, Z = np.meshgrid(*(origin[i] + np.arange(shape[i]) * dx for i in range(3)), indexing="ij")
    fields = fn(X, Y, Z)
    return FieldGrid(origin=origin, dx=dx, shape=shape, fields=fields, solid=np.zeros(shape, bool), L=1.0, speed=10.0)


def test_fieldgrid_trilinear_sample_exact_for_linear_field():
    g = _grid(lambda X, Y, Z: {"cp": 2 * X - Y + 0.5 * Z})
    pts = np.array([[0.13, 0.07, 0.31], [-0.55, 0.2, 0.05]])
    assert np.allclose(g.sample("cp", pts), 2 * pts[:, 0] - pts[:, 1] + 0.5 * pts[:, 2])


def test_fieldgrid_streamlines_follow_uniform_flow():
    g = _grid(lambda X, Y, Z: {"ux": np.ones_like(X), "uy": np.zeros_like(X), "uz": np.zeros_like(X)})
    lines = g.streamlines(np.array([[-0.9, 0.0, 0.4]]), step_cells=0.5, max_points=500)
    assert len(lines) == 1
    pts = lines[0]["points"]
    assert np.allclose(pts[:, 1], 0.0, atol=1e-5) and np.allclose(pts[:, 2], 0.4, atol=1e-5)
    assert pts[-1, 0] > 0.7  # travelled downstream to the end of the grid


def test_fieldgrid_vorticity_solid_body_rotation():
    # u = (-y, x, 0) * w  -> |curl| = 2w ; normalised by L/U with L=1, U=1 (fields are already u/U)
    g = _grid(lambda X, Y, Z: {"ux": -Y, "uy": X, "uz": np.zeros_like(X)})
    g.ensure_vorticity()
    assert np.allclose(g.fields["vorticity"][2:-2, 2:-2, 2:-2], 2.0, atol=1e-5)


def test_plane_arrows_rotate_into_the_body_frame_and_skip_solids():
    # linear velocity field in the grid frame; the body is yawed 30 degrees relative to the grid
    g = _grid(lambda X, Y, Z: {"ux": 1 + 0.2 * Z, "uy": 0.1 * X, "uz": -0.05 * Y})
    c, s = np.cos(np.radians(30)), np.sin(np.radians(30))
    T = np.eye(4)
    T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    T[:3, 3] = [0.1, -0.05, 0.0]
    g.T = T
    g.solid[8:12, 4:8, :5] = True
    for f in ("ux", "uy", "uz"):
        g.fields[f] = np.where(g.solid, np.nan, g.fields[f])
    d = g.plane_arrows(1, 0.0, spacing=0.15)
    assert len(d["points"]) > 20 and d["points"].shape == d["vectors"].shape
    q = g.to_grid(d["points"]) * g.dx + g.origin  # back in the grid frame: on the plane y = 0
    assert np.allclose(q[:, 1], 0.0, atol=1e-5)
    vg = np.stack([1 + 0.2 * q[:, 2], 0.1 * q[:, 0], -0.05 * q[:, 1]], 1)
    assert np.allclose(d["vectors"], vg @ T[:3, :3], atol=1e-5)  # v_body = R^T v_grid
    assert np.allclose(d["speed"], np.linalg.norm(vg, axis=1), atol=1e-5)
    idx = np.floor(g.to_grid(d["points"])).astype(int)
    blocked = np.zeros(len(idx), bool)
    for di in (0, 1):
        for dk in (0, 1):
            blocked |= g.solid[idx[:, 0] + di, idx[:, 1], idx[:, 2] + dk]
    assert not blocked.any()  # nothing sampled from inside the body


def test_volume_arrows_show_only_the_disturbed_air():
    shape = (40, 20, 16)

    def fn(X, Y, Z):
        # free stream (1, 0, 0) with a wake behind x = 0.6 m, |y| < 0.3, z < 0.6
        wake = (X > 0.6) & (np.abs(Y) < 0.3) & (Z < 0.6)
        return {"ux": np.where(wake, 0.4, 1.0), "uy": np.zeros_like(X), "uz": np.where(wake, 0.1, 0.0)}
    g = _grid(fn, shape=shape)
    g.solid[14:16, 4:16, :6] = True
    d = g.volume_arrows(count=3000)
    assert np.allclose(g.freestream(), [1, 0, 0])
    assert len(d["points"]) > 10
    dev = np.linalg.norm(d["vectors"] - [1, 0, 0], axis=1)
    assert (dev >= 0.04).all()  # free-stream air is left out
    assert (d["points"][:, 0] > 0.5).all()  # every arrow kept is in (or at the edge of) the wake


def test_live_data_while_running():
    """A run reports live coefficients with their convergence and a flow picture placed in the body frame."""
    D, yaw = 1.0, 20.0
    sph = P.icosphere(D / 2, 3, center=(0.0, 0.0, 0.0))
    s = LBMSettings(air_speed=1.0, nu=D / 100.0, cells_per_length=8, ref_length=D, upstream=1.5, downstream=3,
                    lateral=1.0, top=1.0, ground="none", lateral_bc="slip", u_lattice=0.05, ref_area=np.pi * D ** 2 / 4,
                    warmup_lengths=0.6, average_lengths=0.6, yaw_deg=yaw)
    sim = LBMSimulation([FlowObject("sphere", sph)], s)
    lives = []
    sim.run(progress=lambda f, m, live=None: live and lives.append(live))
    flows = [x["flow"] for x in lives if "flow" in x]
    assert flows and lives[-1]["coeffs"]["step"] == sim.step_count
    c = lives[-1]["coeffs"]
    assert len(c["t"]) == len(c["Cd"]) <= 300 and np.all(np.diff(c["t"]) > 0)
    assert c["conv"]["Cd"]["state"] in ("converged", "oscillating", "drifting", "insufficient")
    assert np.isfinite(c["conv"]["Cd"]["mean"])
    f = sim.live_flow()  # a picture of the final state, to compare with the lattice
    assert set(f) == set(flows[-1])
    n0, n1 = f["shape"]
    assert f["speed"].size == n0 * n1
    # the speed plane is the lattice x-z plane through the middle of the body
    c0 = np.asarray(f["corner"]) @ sim.T[:3, :3].T + sim.T[:3, 3]
    assert abs(c0[1] - sim.pivot[1]) <= 0.5 * sim.dx
    # arrows all round the body (not just on the plane), on lattice nodes, outside the sphere, close to it or in its wake
    pts, vec = f["points"].astype(float), f["vectors"].astype(float)
    g = (pts @ sim.T[:3, :3].T + sim.T[:3, 3] - sim.origin) / sim.dx
    assert len(pts) > 20 and np.allclose(g, np.round(g), atol=1e-3)
    assert np.ptp(g[:, 1]) > 3 and np.ptp(g[:, 2]) > 3  # spread in 3D
    assert (np.linalg.norm(pts, axis=1) > D / 2).all()
    near = np.linalg.norm(pts, axis=1) <= D / 2 + 0.3 * D + 2 * sim.dx
    behind = (pts @ sim.R.T)[:, 0] > 0  # downstream of the centre, along the wind
    assert (near | behind).all()
    # each arrow is the lattice velocity at its node, rotated into the body frame, and differs from the free stream
    I = np.round(g).astype(int)
    vl = np.stack([a[I[:, 0], I[:, 1], I[:, 2]] for a in (sim.ux, sim.uy, sim.uz)], 1) / sim.u_lb
    assert np.allclose(vec, vl @ sim.R, atol=1e-5)
    assert (np.linalg.norm(vl - [1, 0, 0], axis=1) >= 0.04 - 1e-6).all()


def test_body_bounds_in_the_body_frame():
    g = _grid(lambda X, Y, Z: {"ux": np.ones_like(X), "uy": np.zeros_like(X), "uz": np.zeros_like(X)})
    assert g.body_bounds() is None
    g.solid[5:9, 3:7, 0:4] = True
    T = np.eye(4)
    T[:3, 3] = [0.2, 0.0, 0.0]  # body frame shifted 0.2 m upstream of the grid frame
    g.T = T
    lo, hi = g.body_bounds()
    assert np.allclose(lo, g.origin + np.array([5, 3, 0]) * g.dx - [0.2, 0, 0])
    assert np.allclose(hi, g.origin + np.array([8, 6, 3]) * g.dx - [0.2, 0, 0])


def test_a_run_stopped_before_averaging_says_its_values_are_not_results():
    """A time limit (or a cancel) that ends a run in its start-up transient: nothing was averaged, so the forces get
    no uncertainty, the convergence check has nothing to judge, and the note and an insight say the values are not
    results. (The drafting example stopped by a 6 min limit at step 250 of 3,500 start-up steps reported Cd as
    "converged", from 4 samples, with an uncertainty, and a note about averages.)"""
    from veltr.analytics.insights import aero_rules
    from veltr.analytics.metrics import aero_lbm
    from veltr.app.sims.aero import _convergence_from_history, _stopped_note
    body = P.box((1.0, 0.4, 0.3), center=(0.5, 0.0, 0.25))
    s = LBMSettings(air_speed=20.0, cells_per_length=10, upstream=0.5, downstream=1, lateral=0.5, top=0.5,
                    ground="moving")
    res = LBMSimulation([FlowObject("b", body)], s).run(time_budget_s=1e-9)
    m = res.meta
    assert m["status"] == "time_budget_reached" and 0 < m["steps"] <= m["warmup_steps"] < m["total_steps"]
    assert res.groups["b"]["averaged"] is False and res.groups["b"]["uncertainty_Cd"] is None
    met = aero_lbm(res)
    assert met["Cd"].uncertainty is None and "before averaging began" in met["Cd"].basis
    conv = _convergence_from_history(res.history, "b", m["warmup_steps"] / m["steps"])
    assert conv["state"] == conv["Cd"]["state"] == "insufficient" and conv["reason"] == "start-up"
    note = _stopped_note(m)
    assert "at its time limit" in note and "before averaging began" in note and "not results" in note
    assert "min on this computer" in note
    ins = aero_rules({}, {"convergence": conv, "transient": True})
    assert ins[0].id == "aero.not_averaged" and ins[0].severity == "critical"
    # stopped while averaging: the averages stand, over fewer steps
    late = {**m, "steps": m["warmup_steps"] + 100, "total_steps": m["warmup_steps"] + 900}
    assert "averages cover 100 of the 900 averaging steps" in _stopped_note(late)
    done = LBMSimulation([FlowObject("b", body)], LBMSettings(**{**s.__dict__, "max_steps": 60})).run()
    assert done.groups["b"]["averaged"] is True and done.groups["b"]["uncertainty_Cd"] is not None


def test_lbm_estimates_use_this_computers_measured_speed(tmp_path, monkeypatch):
    """The estimate assumed 25 million cell updates per second on any computer; 4 cores did 11.6-15.4 over whole
    runs, so the drafting example's two-car run (about 3.6 h here) was estimated at 1.7 h. It now assumes 3.5 per
    core until a run of at least 200 steps and 30 s has been timed with the same number of threads, then uses that."""
    from veltr.app.sims import aero
    from veltr.cfd.lbm import HAVE_NUMBA
    monkeypatch.setenv("VELTR_HOME", str(tmp_path))
    rate, basis = aero.lbm_rate(4)
    if HAVE_NUMBA:
        assert rate == pytest.approx(4 * aero.LBM_MLUPS_PER_CORE) and "per core" in basis
    assert aero.record_lbm_rate(4, 2_000_000, 150, 100.0) is None  # too short to time
    assert aero.record_lbm_rate(4, 2_000_000, 1_000, 100.0) == pytest.approx(20.0)
    rate, basis = aero.lbm_rate(4)
    assert rate == pytest.approx(20.0) and "measured" in basis
    assert aero.lbm_rate(8)[0] != pytest.approx(20.0)  # another thread count has not been timed
    (tmp_path / "measured_speed.json").write_text("not json")
    assert aero.measured_lbm_rate(4) is None  # a damaged file is ignored, and replaced by the next timed run
    assert aero.record_lbm_rate(4, 1_000_000, 1_000, 100.0) == pytest.approx(10.0) and aero.measured_lbm_rate(4) == 10.0
