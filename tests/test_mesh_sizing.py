"""Volume meshes of imported (tessellated) parts are sized like meshes of the CAD they came from.

Gmsh's curvature sizing reads curvature from the triangulation of a tessellated surface and refined a flat
L-bracket 123 times over (218,809 elements for 1,779 from CAD) and a plate with a hole 70 times over; Veltr sizes
tessellated parts from their own curvature instead, and thin walls from their thickness (veltr.meshing.sizing)."""
import numpy as np
import pytest
from test_sharp_corner import STEEL, _l_bracket

from veltr.geometry import io
from veltr.geometry import primitives as P
from veltr.meshing.sizing import curvature_radius, vertex_sizes, wall_samples
from veltr.meshing.tet import gmsh_mesh
from veltr.structural.solid import SolidModel


def _occ(path, build):
    import gmsh
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
        build(gmsh.model.occ)
        gmsh.model.occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()


def _plate_with_hole(path):
    """120 x 40 x 5 mm plate with a 10 mm hole in the middle."""
    _occ(path, lambda o: o.cut([(3, o.addBox(0, 0, 0, 120, 40, 5))], [(3, o.addCylinder(60, 20, -1, 0, 0, 7, 5))]))


def _edges(m, where=None):
    F = m.boundary_faces[:, :3]
    if where is not None:
        F = F[where(m.nodes[F].mean(1))]
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    return np.linalg.norm(m.nodes[e[:, 0]] - m.nodes[e[:, 1]], axis=1)


def test_curvature_is_read_from_the_triangles():
    s = P.icosphere(0.05, subdivisions=4)
    r = curvature_radius(s.vertices, s.faces)
    assert np.median(r) == pytest.approx(0.05, rel=0.05)
    box = P.box((0.2, 0.1, 0.05))
    assert np.isinf(curvature_radius(box.vertices, box.faces)).all()  # flat faces, sharp edges: no curvature
    h = vertex_sizes(s.vertices, s.faces, size=0.05, size_min=0.001)
    assert np.median(h) == pytest.approx(2 * np.pi * 0.05 / 12, rel=0.05)  # 12 elements around a circle, as for CAD


def test_an_imported_flat_part_meshes_like_its_cad(tmp_path):
    _l_bracket(tmp_path / "l.step")
    cad = gmsh_mesh([("l", str(tmp_path / "l.step"))], size=0.004, order=1)
    tri = io.load(str(tmp_path / "l.step"), unit="mm").components[0].mesh
    new = gmsh_mesh([("l", tri)], size=0.004, size_min=0.0008, order=1)
    assert new.n_elements == pytest.approx(cad.n_elements, rel=0.1)
    assert np.median(_edges(new)) == pytest.approx(0.004, rel=0.1)


@pytest.mark.slow
def test_gmsh_curvature_sizing_does_not_over_refine_veltr_patches(tmp_path):
    """Gmsh's curvature sizing (kept as sizing="gmsh" for comparison) gave this bracket 168,066 elements, 94 times its
    CAD mesh, when Gmsh classified the triangles into surfaces itself; on Veltr's faces and pieces
    (veltr.meshing.patches) it reads the same curvature without the over-refinement."""
    _l_bracket(tmp_path / "l.step")
    tri = io.load(str(tmp_path / "l.step"), unit="mm").components[0].mesh
    old = gmsh_mesh([("l", tri)], size=0.004, size_min=0.0008, order=1, sizing="gmsh")
    new = gmsh_mesh([("l", tri)], size=0.004, size_min=0.0008, order=1)
    assert old.n_elements == pytest.approx(new.n_elements, rel=0.1)


def test_an_imported_hole_is_refined_and_the_peak_stress_is_right(tmp_path):
    """Plate with a hole in tension: the hole gets 12 elements around (2.6 mm), the flat faces the element size, and
    the peak stress is within 5 % of Peterson's Kt (2.43 on the net section) on a mesh of about 3,000 elements."""
    _plate_with_hole(tmp_path / "plate.step")
    tri = io.load(str(tmp_path / "plate.step"), unit="mm").components[0].mesh
    size = tri.diagonal / 30
    m = gmsh_mesh([("plate", tri)], size=size, size_min=0.2 * size, order=2)
    assert m.n_elements < 6000
    on_hole = lambda c: np.abs(np.hypot(c[:, 0] - 0.06, c[:, 1] - 0.02) - 0.005) < 3e-4
    away = lambda c: (np.hypot(c[:, 0] - 0.06, c[:, 1] - 0.02) > 0.02) & (c[:, 2] > 0.005 - 1e-6)
    # around the hole: the hole's edges that run round it, not through the plate (its wall is meshed in two halves,
    # whose seams add edges through the thickness)
    F = m.boundary_faces[:, :3]
    F = F[on_hole(m.nodes[F].mean(1))]
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    d = m.nodes[e[:, 0]] - m.nodes[e[:, 1]]
    around = np.abs(d[:, 2]) < 0.3 * np.linalg.norm(d, axis=1)
    assert np.median(np.linalg.norm(d[around], axis=1)) == pytest.approx(2 * np.pi * 0.005 / 12, rel=0.25)
    assert np.median(_edges(m, away)) == pytest.approx(size, rel=0.2)
    r = SolidModel(m, [STEEL]).solve_static(
        [{"selection": {"kind": "plane", "point": [0, 0, 0], "normal": [1, 0, 0]}}],
        [{"type": "force", "selection": {"kind": "plane", "point": [0.12, 0, 0], "normal": [1, 0, 0]}, "value": [10e3, 0, 0]}])
    d = 10 / 40
    kt = 3.0 - 3.14 * d + 3.667 * d ** 2 - 1.527 * d ** 3
    peak = r.von_mises[np.hypot(m.nodes[:, 0] - 0.06, m.nodes[:, 1] - 0.02) < 0.0052].max()
    assert peak == pytest.approx(kt * 10e3 / (0.030 * 0.005), rel=0.05)


def test_thin_walls_get_elements_no_larger_than_the_wall():
    plate = P.box((0.2, 0.1, 0.004))
    size = 0.012
    S, _, h = wall_samples(plate.vertices, plate.faces, size, 0.2 * size)
    big = np.abs(S[:, 2]) > 0.0019  # samples on the two large faces
    assert np.median(h[big]) == pytest.approx(0.004, rel=0.05)
    top = lambda c: c[:, 2] > 0.002 - 1e-9
    m = gmsh_mesh([("plate", plate)], size=size, size_min=0.2 * size, order=1)
    assert np.median(_edges(m, top)) == pytest.approx(0.004, rel=0.25)
    off = gmsh_mesh([("plate", plate)], size=size, size_min=0.2 * size, order=1, wall_layers=0)
    assert np.median(_edges(off, top)) == pytest.approx(size, rel=0.25)
    cyl = P.cylinder(0.03, 0.2, segments=96)  # a solid part: nothing is a thin wall
    assert (wall_samples(cyl.vertices, cyl.faces, 0.007, 0.0014)[2] == 0.007).all()


def test_the_default_thin_wall_rule_is_accurate_at_a_fraction_of_the_cost():
    """A 200 x 100 x 1 mm cantilever sheet, 100 N at its end, at the automatic element size (7.5 mm, 7.5 wall
    thicknesses). Reference, elements no larger than the wall (wall_layers 1): 384,918 unknowns, 401 s on 4 cores,
    tip 153.303 mm, largest von Mises away from the ends 1091.5 MPa (0.5: 153.252 mm, 1092.9 MPa). The app's default
    gets within 0.25 % on 54k unknowns in about 8 s; with the rule off the peak stress is 1.9 % low."""
    from veltr.app.sims import get_type
    default = next(p.default for p in get_type("structural.static").params if p.name == "wall_layers")
    assert default == 0.25
    L, b, t = 0.2, 0.1, 0.001
    sheet = P.box((L, b, t), center=(L / 2, 0, 0))
    h = sheet.diagonal / 30
    fix = [{"selection": {"kind": "plane", "point": [0, 0, 0], "normal": [1, 0, 0]}}]
    load = [{"type": "force", "selection": {"kind": "plane", "point": [L, 0, 0], "normal": [1, 0, 0]}, "value": [0, 0, -100.0]}]
    out = {}
    for layers in (default, 0.0):
        m = gmsh_mesh([("sheet", sheet)], size=h, size_min=0.2 * h, order=2, wall_layers=layers)
        model = SolidModel(m, [STEEL])
        r = model.solve_static(fix, load)
        away = (m.nodes[:, 0] > 0.1 * L) & (m.nodes[:, 0] < 0.9 * L)
        out[layers] = (model.ndof, -r.displacement[np.abs(m.nodes[:, 0] - L) < 1e-6, 2].mean(), r.von_mises[away].max())
    n, tip, peak = out[default]
    assert n < 0.2 * 384_918
    assert tip == pytest.approx(153.303e-3, rel=0.004) and peak == pytest.approx(1091.5e6, rel=0.005)
    assert out[0.0][2] < 0.99 * 1091.5e6  # the rule is worth having: off, the peak stress is low


@pytest.mark.slow
def test_a_thin_walled_tube_joint_is_meshed_finely_enough(tmp_path):
    """25.4 x 1.6 mm tube T-joint, ends fixed, 500 N sideways on the branch. Uniform meshes of 4, 3 and 2 mm gave tip
    deflections of 0.7751, 0.7912 and 0.7963 mm (445k unknowns at 2 mm), converging to about 0.798 mm. At the automatic
    size (11.4 mm) the joint is within 2.5 % with elements no larger than the wall (350k unknowns), with the default
    rule (elements up to 4 wall thicknesses) and without the rule (63k). (Before Veltr split tessellated surfaces into
    remeshable pieces, the mesh without the wall rule was 9 % too stiff.)"""
    from test_solver_speed import _tube_tee
    _tube_tee(tmp_path / "tee.stl")
    tee = io.load(str(tmp_path / "tee.stl"), unit="m").components[0].mesh
    h = tee.diagonal / 30
    fix = [{"selection": {"kind": "plane", "point": [x, 0, 0], "normal": [1, 0, 0]}} for x in (-0.15, 0.15)]
    load = [{"type": "force", "selection": {"kind": "plane", "point": [0, 0, 0.15], "normal": [0, 0, 1]}, "value": [500.0, 0, 0]}]
    tips = []
    for layers in (1.0, 0.0, 0.25):
        m = gmsh_mesh([("tee", tee)], size=h, size_min=0.2 * h, order=2, wall_layers=layers)
        r = SolidModel(m, [STEEL]).solve_static(fix, load)
        tips.append(r.displacement[np.abs(m.nodes[:, 2] - 0.15) < 1e-6, 0].mean())
    assert tips[0] == pytest.approx(0.798e-3, rel=0.025)
    assert tips[1] == pytest.approx(0.798e-3, rel=0.025)
    assert tips[2] == pytest.approx(0.798e-3, rel=0.025)
