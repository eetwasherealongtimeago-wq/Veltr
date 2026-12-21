import numpy as np
import pytest

from veltr.geometry import analysis as A, io, primitives as P, repair as R
from veltr.geometry.mesh import TriMesh


def test_primitives_watertight():
    for m in [P.box((1, 2, 3)), P.icosphere(1, 3), P.cylinder(0.5, 2), P.wheel(), P.wing(), P.ahmed_body()] + P.concept_car():
        r = m.topology_report()
        assert r["consistently_oriented"], m.name
        assert r["boundary_edges"] == 0, m.name
        assert m.signed_volume > 0, m.name


def test_mass_properties_box_exact():
    mp = P.box((1, 2, 3)).mass_properties(1000)
    assert mp.mass == pytest.approx(6000)
    assert np.diag(mp.inertia) == pytest.approx(1000 * 6 / 12 * np.array([13, 10, 5]))


def test_mass_properties_sphere():
    mp = P.icosphere(1, 5).mass_properties(1.0)
    assert mp.volume == pytest.approx(4 / 3 * np.pi, rel=2e-3)
    assert mp.principal_moments == pytest.approx(0.4 * mp.mass, rel=2e-3)


def test_shell_mass_properties_cylinder():
    # thin tube: I_axis = m r^2 (side wall only dominates for long tubes)
    m = P.cylinder(0.5, 20.0, segments=256)
    mp = m.shell_mass_properties(0.001, 1000.0)
    assert mp.mass == pytest.approx(m.area * 1.0)


def test_section_and_projected_area():
    s = P.icosphere(0.5, 4)
    lines = A.section(s, (0, 0, 0.1), (0, 0, 1))
    props = A.section_properties(lines, (0, 0, 0.1), (0, 0, 1))
    assert props["area"] == pytest.approx(np.pi * (0.25 - 0.01), rel=5e-3)
    pa = A.projected_area([s], (1, 0, 0), 600)
    assert pa["area"] == pytest.approx(np.pi * 0.25, rel=5e-3)


def test_section_with_hole_even_odd():
    outer = P.cylinder(1.0, 1.0, segments=128)
    inner = P.cylinder(0.5, 1.0, segments=128)
    inner.faces = inner.faces[:, ::-1]
    from veltr.geometry.mesh import merge_meshes
    tube = merge_meshes([outer, inner])
    props = A.section_properties(A.section(tube, (0, 0, 0), (0, 0, 1)), (0, 0, 0), (0, 0, 1))
    assert props["area"] == pytest.approx(np.pi * 0.75, rel=5e-3)


def test_voxelize_volume():
    s = P.icosphere(0.5, 4)
    vox = A.voxelize(s, (-0.6, -0.6, -0.6), 0.01, (120, 120, 120))
    assert vox.sum() * 1e-6 == pytest.approx(s.volume, rel=5e-3)


def test_interference_and_clearance():
    b1 = P.box((1, 1, 1))
    assert A.interference(b1, P.box((1, 1, 1), center=(0.9, 0, 0)))["volume"] == pytest.approx(0.1, rel=0.05)
    assert A.clearance(b1, P.box((1, 1, 1), center=(1.3, 0, 0)))["distance"] == pytest.approx(0.3, abs=1e-9)


def test_repair_closes_and_orients():
    m = P.icosphere(1, 3)
    f = m.faces.copy()
    f[::7] = f[::7, ::-1]
    bm = TriMesh(m.vertices, f[5:])
    fixed, log = R.repair(bm)
    r = fixed.topology_report()
    assert r["watertight"] and r["consistently_oriented"] and r["signed_volume"] > 0


def test_io_roundtrip(tmp_path):
    s = P.icosphere(0.5, 3)
    p = tmp_path / "s.stl"
    io.write_stl(str(p), s, scale=1000)
    r = io.load(str(p))
    assert r.source_unit == "mm" and r.unit_guessed
    assert r.components[0].mesh.volume == pytest.approx(s.volume, rel=1e-6)
    car = P.concept_car()
    io.write_obj(str(tmp_path / "c.obj"), car, scale=1000)
    r = io.load(str(tmp_path / "c.obj"))
    assert [c.name for c in r.components] == [m.name for m in car]


@pytest.mark.skipif(not io.gmsh_available(), reason="gmsh not installed")
def test_step_import_units_and_parts(tmp_path):
    import gmsh
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setString("Geometry.OCCTargetUnit", "MM")  # OpenCASCADE keeps this per process: write millimetres
    gmsh.model.add("a")
    gmsh.model.occ.addBox(0, 0, 0, 100, 50, 20)
    gmsh.model.occ.addCylinder(150, 25, 0, 0, 0, 40, 10)
    gmsh.model.occ.synchronize()
    p = str(tmp_path / "asm.step")
    gmsh.write(p)
    gmsh.finalize()
    r = io.load(p)
    assert len(r.components) == 2 and r.has_brep
    vols = sorted(c.mesh.volume for c in r.components)
    assert vols[1] == pytest.approx(1e-4, rel=1e-3)  # 100x50x20 mm box in m^3
    assert vols[0] == pytest.approx(np.pi * 0.01 ** 2 * 0.04, rel=1e-2)


@pytest.mark.skipif(not io.gmsh_available(), reason="gmsh not installed")
def test_volume_mesh_from_step(tmp_path):
    """Solid FEA meshes STEP files straight from the exact geometry, in metres."""
    import gmsh

    from veltr.meshing.tet import gmsh_mesh
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
    gmsh.model.add("b")
    gmsh.model.occ.addBox(0, 0, 0, 100, 50, 20)
    gmsh.model.occ.synchronize()
    p = str(tmp_path / "box.step")
    gmsh.write(p)
    gmsh.finalize()
    sm = gmsh_mesh([("box", p)], size=0.01, order=1)
    assert sm.element_volumes().sum() == pytest.approx(1e-4, rel=1e-6)
