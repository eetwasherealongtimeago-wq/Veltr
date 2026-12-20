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
