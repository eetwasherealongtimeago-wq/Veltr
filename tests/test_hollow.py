"""Hollow parts keep their inner cavities: a sealed tube weighs what its walls weigh, from STEP and from STL.

Before, an STL's cavity surface became a separate solid part (the outer surface alone then meshed as a solid
rod) and the import re-wound every closed shell outward, so a sealed 40 x 2 mm tube weighed 8.9 times its weight
from STL and STEP alike."""
import numpy as np
import pytest

from veltr.geometry import io, primitives as P
from veltr.geometry.mesh import TriMesh, merge_meshes
from veltr.geometry.parts import body_face_groups
from veltr.geometry.repair import cavity_shells, orient_outward, winding_number
from veltr.materials import get

OD, WALL, LENGTH, CAP = 40.0, 2.0, 300.0, 2.0  # mm
V_HAND = (np.pi * (OD / 2) ** 2 * LENGTH - np.pi * (OD / 2 - WALL) ** 2 * (LENGTH - 2 * CAP)) * 1e-9  # m^3
RHO = get("steel_1020")["density"]
M_HAND = V_HAND * RHO  # 0.5958 kg; a solid bar would be 2.97 kg, the old import gave 5.3 kg


def _sealed_tube(folder):
    """The tube as STEP and STL (millimetres), from Gmsh's OpenCASCADE kernel: outer cylinder minus a closed bore."""
    import gmsh
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setString("Geometry.OCCTargetUnit", "MM")  # OpenCASCADE keeps this per process: write millimetres
        o = gmsh.model.occ
        outer = o.addCylinder(0, 0, 0, LENGTH, 0, 0, OD / 2)
        bore = o.addCylinder(CAP, 0, 0, LENGTH - 2 * CAP, 0, 0, OD / 2 - WALL)
        o.cut([(3, outer)], [(3, bore)])
        o.synchronize()
        gmsh.write(str(folder / "tube.step"))
        gmsh.option.setNumber("Mesh.MeshSizeMax", 3.0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 48)
        gmsh.model.mesh.generate(2)
        gmsh.write(str(folder / "tube.stl"))
    finally:
        gmsh.finalize()
    return folder / "tube.step", folder / "tube.stl"


@pytest.fixture(scope="module")
def tube_files(tmp_path_factory):
    return _sealed_tube(tmp_path_factory.mktemp("tube"))


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setenv("VELTR_HOME", str(tmp_path / "home"))
    from veltr.app.state import AppState
    st = AppState(autosave=False)
    yield st.create_project("hollow", folder=str(tmp_path / "p"))
    st.shutdown()


@pytest.mark.parametrize("fmt", ["step", "stl"])
def test_sealed_tube_weighs_its_walls(project, tube_files, fmt):
    path = tube_files[0] if fmt == "step" else tube_files[1]
    m = project.import_model(str(path), unit="mm")
    parts = list(project.model_meshes(m["id"]))
    assert len(parts) == 1, [c["name"] for c, _ in parts]  # one part, not a tube plus a core
    c, mesh = parts[0]
    assert c["closed"]
    mass = mesh.mass_properties(RHO).mass
    # STEP is exact up to its tessellation; the STL's flat facets cut the curved walls a little (0.4 %)
    assert mass == pytest.approx(M_HAND, rel=0.002 if fmt == "step" else 0.01)
    assert mesh.mass_properties(RHO).center_of_mass[0] == pytest.approx(0.15, abs=1e-4)


def test_the_import_says_it_kept_the_cavity(tube_files):
    res = io.load(str(tube_files[1]), unit="mm")
    assert len(res.components) == 1
    assert any("cavity" in n for n in res.notes)


def test_the_volume_mesh_is_hollow(project, tube_files):
    """The tet mesh for structural runs fills the walls only: its volume is the walls' volume."""
    from veltr.meshing.tet import gmsh_mesh
    m = project.import_model(str(tube_files[1]), unit="mm")
    (_, mesh), = project.model_meshes(m["id"])
    sm = gmsh_mesh([("tube", mesh)], size=0.01, order=1, size_min=0.002)
    X = sm.nodes[sm.elements[:, :4]]
    vol = np.abs(np.einsum("ij,ij->i", X[:, 1] - X[:, 0], np.cross(X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]))).sum() / 6
    assert vol == pytest.approx(V_HAND, rel=0.01)


# ------------------------------------------------------------------ mesh-only cases (no Gmsh)
def _inverted(m: TriMesh) -> TriMesh:
    return TriMesh(m.vertices, m.faces[:, ::-1], m.name)


def _write_stl(path, meshes):
    io.write_stl(str(path), merge_meshes(meshes))
    return str(path)


def test_hollow_box_from_stl_is_one_body_with_the_right_volume(tmp_path):
    outer, cavity = P.box((0.1, 0.1, 0.1)), _inverted(P.box((0.08, 0.08, 0.08)))
    res = io.load(_write_stl(tmp_path / "hollow.stl", [outer, cavity]), unit="m")
    assert len(res.components) == 1
    # STL stores single-precision coordinates: exact to about 1e-7
    assert res.components[0].mesh.mass_properties().volume == pytest.approx(0.1 ** 3 - 0.08 ** 3, rel=1e-6)


def test_a_part_inside_a_closed_body_stays_a_part(tmp_path):
    """Wound like the body around it (a seat inside a closed car body): a separate solid, not a cavity."""
    body, seat = P.box((1.0, 1.0, 1.0)), P.box((0.2, 0.2, 0.2), center=(0.1, 0, 0))
    res = io.load(_write_stl(tmp_path / "car.stl", [body, seat]), unit="m")
    vols = sorted(c.mesh.mass_properties().volume for c in res.components)
    assert vols == pytest.approx([0.2 ** 3, 1.0], rel=1e-6)


def test_a_solid_inside_a_cavity_is_its_own_part(tmp_path):
    """An island: a ball in a hollow sphere is a part of its own; the hollow sphere keeps its cavity."""
    shell, cavity, ball = P.box((0.3, 0.3, 0.3)), _inverted(P.box((0.2, 0.2, 0.2))), P.box((0.05, 0.05, 0.05))
    res = io.load(_write_stl(tmp_path / "rattle.stl", [shell, cavity, ball]), unit="m")
    vols = sorted(c.mesh.mass_properties().volume for c in res.components)
    assert vols == pytest.approx([0.05 ** 3, 0.3 ** 3 - 0.2 ** 3], rel=1e-6)


def test_repair_keeps_a_cavity_inward_and_cad_solids_treat_inner_shells_as_voids():
    outer, cavity = P.box((0.1, 0.1, 0.1)), P.box((0.08, 0.08, 0.08))
    m = merge_meshes([outer, _inverted(cavity)])
    assert orient_outward(m).signed_volume == pytest.approx(0.1 ** 3 - 0.08 ** 3)
    # both wound outward (as a CAD tessellation may come): a mesh keeps two solids, a CAD solid has a void
    both = merge_meshes([outer, cavity])
    assert orient_outward(both).signed_volume == pytest.approx(0.1 ** 3 + 0.08 ** 3)
    assert orient_outward(both, nested_are_cavities=True).signed_volume == pytest.approx(0.1 ** 3 - 0.08 ** 3)


def test_winding_number_and_open_shells():
    box = P.box((1.0, 1.0, 1.0))
    t = box.vertices[box.faces]
    assert winding_number(t, np.zeros(3)) == pytest.approx(1.0)
    assert winding_number(t, np.array([2.0, 0, 0])) == pytest.approx(0.0, abs=1e-9)
    # an open box (one face missing) cannot hold a cavity
    open_outer = TriMesh(box.vertices, box.faces[2:], "open")
    inner = _inverted(P.box((0.5, 0.5, 0.5)))
    m = merge_meshes([open_outer, inner])
    assert len(body_face_groups(m)) == 2
    groups = [np.arange(open_outer.n_faces), np.arange(open_outer.n_faces, m.n_faces)]
    assert cavity_shells(m.vertices, m.faces, groups) == {}
