"""Tessellated parts are split into faces and remeshable pieces before Gmsh sees them (veltr.meshing.patches)."""

import json
import subprocess
import sys

import numpy as np
import pytest

from veltr.geometry import primitives as P
from veltr.meshing.patches import _euler, mesh_patches
from veltr.meshing.tet import gmsh_mesh

STEEL = {"E": 200e9, "nu": 0.3, "density": 7850, "alpha": 12e-6, "yield": 250e6, "uts": 400e6, "k": 50, "cp": 480}


def _bar():
    """A 40 x 250 mm round bar as CAD exporters tessellate it: 96 strips running its full length, fan end caps."""
    return P.cylinder(0.02, 0.25, segments=96, axis="x", center=(0.125, 0, 0))


def _tube():
    """A 25.4 x 1.6 x 300 mm tube, tessellated the same way."""
    return P.revolve([(0.0111, 0), (0.0127, 0), (0.0127, 0.3), (0.0111, 0.3)], segments=72, axis="x")


def _surface_edges(m):
    B = m.boundary_faces[:, :3]
    E = np.concatenate([B[:, [0, 1]], B[:, [1, 2]], B[:, [2, 0]]])
    return np.linalg.norm(m.nodes[E[:, 0]] - m.nodes[E[:, 1]], axis=1)


def test_faces_are_split_into_disks_that_turn_little():
    for mesh, faces in ((_bar(), 3), (_tube(), 4), (P.icosphere(0.05, 4), 1), (P.box((1, 1, 1)), 6)):
        piece, face = mesh_patches(mesh.vertices, mesh.faces)
        assert len(np.unique(face)) == faces
        F = mesh.faces
        n = np.cross(mesh.vertices[F[:, 1]] - mesh.vertices[F[:, 0]], mesh.vertices[F[:, 2]] - mesh.vertices[F[:, 0]])
        for k in range(len(face)):
            s = piece == k
            assert _euler(F[s]) == 1 or np.ptp(n[s] / np.linalg.norm(n[s], axis=1)[:, None], axis=0).max() < 1e-9  # a disk, or flat
            m = n[s].sum(0)
            cos = (n[s] / np.linalg.norm(n[s], axis=1)[:, None]) @ (m / np.linalg.norm(m))
            assert cos.min() >= np.cos(np.radians(100.0)) - 1e-9


_HANG = """
import json, sys
sys.path.insert(0, {root!r}); sys.path.insert(0, {tests!r})
import numpy as np
from test_mesh_patches import _bar, _tube, _surface_edges
from veltr.meshing.tet import gmsh_mesh
out = []
for make, size in ((_bar, 0.007), (_tube, 0.004)):
    m = gmsh_mesh([("p", make())], size=size, size_min=0.2 * size, order=1)
    out.append(float(_surface_edges(m).max() / size))
print(json.dumps(out))
"""


def test_cad_tessellated_cylinders_mesh_and_do_not_hang():
    """Gmsh kept the bar's side and the tube as single patches with holes; their remeshed surfaces were wrong (edges
    28 times the element size on the bar at 9 mm) and the volume mesher looped for ever on these two."""
    import os
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    code = _HANG.format(root=root, tests=os.path.join(root, "tests"))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=180, check=False)
    assert r.returncode == 0, r.stderr[-2000:]
    longest = json.loads(r.stdout.strip().splitlines()[-1])
    assert max(longest) < 2.0  # surface edges at the element size, not the length of the part


def test_a_cad_tessellated_round_bar_bends_as_beam_theory_says():
    """40 x 250 mm steel cantilever, 3 kN at the tip: Timoshenko beam 0.6305 mm (0.6217 bending + 0.0088 shear)."""
    from veltr.structural.solid import SolidModel

    m = gmsh_mesh([("bar", _bar())], size=0.007, size_min=0.0014, order=2)
    assert _surface_edges(m).max() < 2.0 * 0.007
    model = SolidModel(m, [STEEL])
    fix = [{"selection": {"kind": "plane", "point": [0, 0, 0], "normal": [1, 0, 0]}}]
    load = [{"type": "force", "selection": {"kind": "plane", "point": [0.25, 0, 0], "normal": [1, 0, 0]},
             "value": [0, 0, -3000.0]}]
    r = model.solve_static(fix, load)
    tip = np.abs(m.nodes[:, 0] - 0.25) < 1e-6
    w = -r.displacement.reshape(-1, 3)[tip, 2].mean()
    E, nu, R, L, F = 200e9, 0.3, 0.02, 0.25, 3000.0
    I, A, G = np.pi * R**4 / 4, np.pi * R**2, E / (2 * (1 + nu))
    kappa = 6 * (1 + nu) / (7 + 6 * nu)
    exact = F * L**3 / (3 * E * I) + F * L / (kappa * G * A)
    assert w == pytest.approx(exact, rel=0.03)


def test_each_part_of_a_multi_part_model_gets_its_own_volume():
    """Gmsh's classifySurfaces reclassified every triangle in the model, so a second tessellated part merged the
    first into one volume bounded by both shells, and Gmsh made no elements: every study with more than one part
    failed to mesh."""
    parts = [("block", P.box((0.1, 0.05, 0.05))), ("bar", P.cylinder(0.02, 0.1, segments=48, axis="z", center=(0.2, 0, 0))),
             ("ball", P.icosphere(0.03, 3, center=(0.4, 0, 0)))]
    m = gmsh_mesh(parts, size=0.01, order=1)
    assert m.region_names == ["block", "bar", "ball"]
    vols = m.element_volumes()
    for i, (_, src) in enumerate(parts):
        s = m.element_region == i
        assert vols[s].sum() == pytest.approx(src.volume, rel=0.04)
        lo, hi = src.bounds
        c = m.nodes[m.elements[s]].mean(axis=1)
        assert ((c > lo - 1e-9) & (c < hi + 1e-9)).all()
    # faces, not remeshing pieces, are the patches a user picks: 6 + 3 + 1, and one fallback per part
    assert len(m.patch_names) == 13
    assert len(np.unique(m.boundary_face_region)) == 10
