"""OpenFOAM case generation, file reader and post-processing.

The reader and force integration are checked on a synthetic structured hex
case written in both ascii and binary formats, against exact answers.
The end-to-end pipeline test needs an OpenFOAM install (marker 'external').
"""
import json
import os

import numpy as np
import pytest

from veltr.cfd.openfoam import foamio, post
from veltr.cfd.openfoam.case import ExternalAeroCase, FoamPart
from veltr.geometry import primitives as P

HDR = """FoamFile
{{
    version     2.0;
    format      {fmt};
    class       {cls};
    arch        "LSB;label=32;scalar=64";
    note        "nPoints:{np_} nCells:{nc} nFaces:{nf} nInternalFaces:{ni}";
    object      {obj};
}}
"""


def _hex_mesh(nx, ny, nz, h):
    def pid(i, j, k):
        return i + (nx + 1) * (j + (ny + 1) * k)

    def cid(i, j, k):
        return i + nx * (j + ny * k)

    pts = np.array([[i * h[0], j * h[1], k * h[2]] for k in range(nz + 1) for j in range(ny + 1) for i in range(nx + 1)])
    internal, bnd = [], {n: [] for n in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")}
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                c = cid(i, j, k)
                fx = [pid(i + 1, j, k), pid(i + 1, j + 1, k), pid(i + 1, j + 1, k + 1), pid(i + 1, j, k + 1)]
                fy = [pid(i, j + 1, k), pid(i, j + 1, k + 1), pid(i + 1, j + 1, k + 1), pid(i + 1, j + 1, k)]
                fz = [pid(i, j, k + 1), pid(i + 1, j, k + 1), pid(i + 1, j + 1, k + 1), pid(i, j + 1, k + 1)]
                (internal.append((fx, c, cid(i + 1, j, k))) if i < nx - 1 else bnd["xmax"].append((fx, c)))
                (internal.append((fy, c, cid(i, j + 1, k))) if j < ny - 1 else bnd["ymax"].append((fy, c)))
                (internal.append((fz, c, cid(i, j, k + 1))) if k < nz - 1 else bnd["zmax"].append((fz, c)))
                if i == 0:
                    bnd["xmin"].append(([pid(0, j, k), pid(0, j, k + 1), pid(0, j + 1, k + 1), pid(0, j + 1, k)], c))
                if j == 0:
                    bnd["ymin"].append(([pid(i, 0, k), pid(i + 1, 0, k), pid(i + 1, 0, k + 1), pid(i, 0, k + 1)], c))
                if k == 0:
                    bnd["zmin"].append(([pid(i, j, 0), pid(i, j + 1, 0), pid(i + 1, j + 1, 0), pid(i + 1, j, 0)], c))
    internal.sort(key=lambda t: (t[1], t[2]))
    faces = [f for f, _, _ in internal]
    owner = [o for _, o, _ in internal]
    nei = [n for _, _, n in internal]
    patches = {}
    for name, lst in bnd.items():
        patches[name] = (len(faces), len(lst))
        faces += [f for f, _ in lst]
        owner += [o for _, o in lst]
    return pts, faces, np.array(owner), np.array(nei), patches, nx * ny * nz


def _write_list(path, cls, obj, arr, typ, binary, counts):
    fmt = "binary" if binary else "ascii"
    with open(path, "wb") as fh:
        fh.write(HDR.format(fmt=fmt, cls=cls, obj=obj, **counts).encode())
        if cls == "faceCompactList":
            sizes = [len(f) for f in arr]
            offs = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int32)
            flat = np.concatenate(arr).astype(np.int32)
            for a in (offs, flat):
                if binary:
                    fh.write(f"\n{len(a)}(".encode() + a.tobytes() + b")\n")
                else:
                    fh.write(f"\n{len(a)}\n(\n".encode() + "\n".join(map(str, a)).encode() + b"\n)\n")
            return
        a = np.asarray(arr)
        if binary:
            dt = np.int32 if typ == "label" else np.float64
            fh.write(f"\n{len(a)}(".encode() + a.astype(dt).tobytes() + b")\n")
        else:
            rows = ["(%.17g %.17g %.17g)" % tuple(r) for r in a] if a.ndim == 2 else ["%.17g" % v for v in a]
            fh.write(f"\n{len(a)}\n(\n".encode() + "\n".join(rows).encode() + b"\n)\n")


def _write_case(root, binary, c=3.0, p0=2.0, nu=1.5e-5, nut_w=0.0):
    nx, ny, nz = 4, 3, 5
    h = (0.25, 0.3, 0.1)
    pts, faces, owner, nei, patches, nc = _hex_mesh(nx, ny, nz, h)
    pm = os.path.join(root, "constant", "polyMesh")
    os.makedirs(pm)
    counts = {"np_": len(pts), "nc": nc, "nf": len(faces), "ni": len(nei)}
    _write_list(os.path.join(pm, "points"), "vectorField", "points", pts, "vector", binary, counts)
    _write_list(os.path.join(pm, "faces"), "faceCompactList", "faces", faces, "label", binary, counts)
    _write_list(os.path.join(pm, "owner"), "labelList", "owner", owner, "label", binary, counts)
    _write_list(os.path.join(pm, "neighbour"), "labelList", "neighbour", nei, "label", binary, counts)
    with open(os.path.join(pm, "boundary"), "w") as fh:
        fh.write(HDR.format(fmt="binary" if binary else "ascii", cls="polyBoundaryMesh", obj="boundary", **counts))
        fh.write(f"\n{len(patches)}\n(\n")
        for name, (start, n) in patches.items():
            typ = "wall" if name == "zmin" else "patch"
            fh.write(f"    {name}\n    {{\n        type {typ};\n        inGroups 1({typ});\n        nFaces {n};\n        startFace {start};\n    }}\n")
        fh.write(")\n")
    # fields: linear shear u = c z, uniform pressure p0
    zc = (np.arange(nz) + 0.5) * h[2]
    cz = np.repeat(zc, nx * ny)
    U = np.stack([c * cz, np.zeros(nc), np.zeros(nc)], 1)
    td = os.path.join(root, "10")
    os.makedirs(td)

    def nonuni(a, typ):
        if binary:
            return f"nonuniform List<{typ}> {len(a)}(".encode() + np.ascontiguousarray(a, np.float64).tobytes() + b")"
        rows = ["(%.17g %.17g %.17g)" % tuple(r) for r in a] if np.ndim(a) == 2 else ["%.17g" % v for v in a]
        return f"nonuniform List<{typ}> {len(a)}\n(\n".encode() + "\n".join(rows).encode() + b"\n)"

    nzmin = patches["zmin"][1]
    for name, cls, internal, bf in (
        ("U", "volVectorField", nonuni(U, "vector"),
         b'zmin { type noSlip; }\n    "(xmin|xmax|ymin|ymax|zmax)" { type zeroGradient; }'),
        ("p", "volScalarField", nonuni(np.full(nc, p0), "scalar"), b'".*" { type zeroGradient; }'),
        ("nut", "volScalarField", b"uniform 0",
         b"zmin { type nutUSpaldingWallFunction; value " + nonuni(np.full(nzmin, nut_w), "scalar") + b"; }\n"
         b'    "(xmin|xmax|ymin|ymax|zmax)" { type calculated; value uniform 0; }'),
    ):
        with open(os.path.join(td, name), "wb") as fh:
            fh.write(HDR.format(fmt="binary" if binary else "ascii", cls=cls, obj=name, **counts).encode())
            fh.write(b"dimensions [0 1 -1 0 0 0 0];\ninternalField " + internal + b";\nboundaryField\n{\n    " + bf + b"\n}\n")
    ext = np.array([nx * h[0], ny * h[1], nz * h[2]])
    meta = {"rho": 1.2, "nu": nu, "speed": 10.0, "ref_area": 1.0, "ref_length": 1.0, "body_length": 1.0,
            "cofr": [0.0, 0.0, 0.0], "drag_dir": [1.0, 0.0, 0.0], "lift_dir": [0.0, 0.0, 1.0], "pitch_axis": [0.0, 1.0, 0.0],
            "parts": ["zmin"], "report_parts": ["zmin"], "part_bounds": {"zmin": [[0, 0, 0], ext.tolist()]},
            "domain_min": [0, 0, 0], "domain_max": ext.tolist(), "wheelbase": None}
    with open(os.path.join(root, "veltr_case.json"), "w") as fh:
        json.dump(meta, fh)
    return ext, nc


@pytest.mark.parametrize("binary", [False, True])
def test_reader_geometry(tmp_path, binary):
    ext, nc = _write_case(str(tmp_path), binary)
    case = foamio.FoamCase(str(tmp_path))
    assert case.times() == ["10"]
    m = case.mesh(0)
    assert m.n_cells == nc
    C, V = m.cells_geometry()
    assert V.sum() == pytest.approx(np.prod(ext), rel=1e-12)
    assert np.allclose(V, V[0])
    Cf, Sf = m.faces_geometry()
    # boundary normals point out of the domain
    for name, axis, sign in (("xmin", 0, -1), ("zmax", 2, 1)):
        sl = m.patch_slice(name)
        assert np.all(np.sign(Sf[sl, axis]) == sign)
    # internal faces point from owner to neighbour
    ni = len(m.neighbour)
    assert np.all(np.einsum("ij,ij->i", Sf[:ni], C[m.neighbour] - C[m.owner[:ni]]) > 0)
    U = case.field(0, "10", "U")
    assert U.internal.shape == (nc, 3)
    assert U.boundary["zmin"]["type"] == "noSlip" and U.boundary["zmin"]["value"] is None
    assert U.boundary["xmax"]["type"] == "zeroGradient"  # matched through a regex key


@pytest.mark.parametrize("binary", [False, True])
@pytest.mark.parametrize("nut_w", [0.0, 4.5e-5])
def test_wall_forces_exact_couette(tmp_path, binary, nut_w):
    c, p0, nu, rho = 3.0, 2.0, 1.5e-5, 1.2
    ext, _ = _write_case(str(tmp_path), binary, c=c, p0=p0, nu=nu, nut_w=nut_w)
    r = post.wall_forces(str(tmp_path))
    A = ext[0] * ext[1]
    # linear profile: wall shear is exactly rho*(nu+nut_w)*c for any cell size
    assert r["force"][0] == pytest.approx(rho * (nu + nut_w) * c * A, rel=1e-10)
    assert r["force"][2] == pytest.approx(-rho * p0 * A, rel=1e-12)  # fluid pushes the floor down
    assert r["force"][1] == pytest.approx(0.0, abs=1e-12)
    q = 0.5 * rho * 10.0 ** 2
    assert r["Cd"] == pytest.approx(r["force"][0] / q)
    # y+ = d u_tau / nu at the first cell centre
    u_tau = np.sqrt((nu + nut_w) * c)
    assert r["y_plus"]["min"] == pytest.approx(0.05 * u_tau / nu, rel=1e-10)
    surf = post.surface_data(str(tmp_path))["zmin"]
    assert surf["triangles"].shape[0] == 2 * 4 * 3
    assert np.allclose(surf["cp"], rho * p0 / q)


def test_resample_linear_field(tmp_path):
    _write_case(str(tmp_path), True)
    g = post.resample(str(tmp_path), max_points=4000, bounds=([0.2, 0.2, 0.1], [0.8, 0.7, 0.4]), k=1)
    # ux/U = c z / 10 with c=3; nearest-cell sampling reproduces the cell values
    z = g.coords(2)
    col = g.fields["ux"][2, 2, :]
    cell_z = (np.floor(z / 0.1) + 0.5) * 0.1
    ok = np.abs(z / 0.1 - np.round(z / 0.1)) > 0.05  # skip ties exactly on cell faces
    assert np.allclose(col[ok], 3.0 * cell_z[ok] / 10.0, atol=1e-6)


def test_case_writer_layout(tmp_path):
    body = P.ahmed_body(25.0)
    case = ExternalAeroCase([FoamPart("ahmed", body)], speed=40.0, ground="moving", iterations=50, write_interval=10,
                            nprocs=2, wheelbase=None)
    meta = case.write(str(tmp_path))
    ctrl = open(tmp_path / "system" / "controlDict").read()
    assert '#includeIfPresent "veltrFunctions"' in ctrl and "purgeWrite      4;" in ctrl
    fo = open(tmp_path / "system" / "veltrFunctions").read()
    assert "FoamFile" not in fo and "forceCoeffs" in fo
    for k in ("rho", "nu", "speed", "drag_dir", "cofr", "part_bounds", "report_parts"):
        assert k in meta
    assert os.path.exists(tmp_path / "0.orig" / "U")
    case.function_objects = False
    case.write(str(tmp_path))
    assert not os.path.exists(tmp_path / "system" / "veltrFunctions")


@pytest.mark.external
@pytest.mark.slow
def test_pipeline_end_to_end(tmp_path):
    from veltr.cfd.openfoam.runner import find_openfoam, run_case

    env = find_openfoam()
    if env is None:
        pytest.skip("OpenFOAM not installed")
    body = P.box((0.4, 0.2, 0.2), center=(0.2, 0.0, 0.15))
    case = ExternalAeroCase([FoamPart("box", body, level=(2, 3))], speed=10.0, ground="fixed", upstream=1.5,
                            downstream=3.0, lateral=1.0, top=1.0, base_cells_per_length=6, box_levels=(1, 2),
                            feature_level=3, iterations=30, write_interval=10, nprocs=2)
    case.write(str(tmp_path))
    r = run_case(str(tmp_path), env, nprocs=2, iterations=30)
    assert r["status"] == "completed"
    f = post.wall_forces(str(tmp_path))
    assert f["drag_N"] > 0 and np.isfinite(f["Cd"])


def test_the_run_log_keeps_each_stage_start_and_its_problems():
    """The runner calls back with (stage, line); the run's log takes one line (the old call passed two and every
    OpenFOAM run failed at the first line of output)."""
    from veltr.app.sims.aero import foam_log
    lines = []
    cb = foam_log(lambda line: lines.append(line))
    for stage, line in [("blockMesh", "Create time"), ("blockMesh", "Writing polyMesh"), ("simpleFoam", "Time = 1"),
                        ("simpleFoam", "--> FOAM Warning : bounding k, min: -1e-3"), ("simpleFoam", "Time = 2")]:
        cb(stage, line)
    assert lines == ["blockMesh: started", "simpleFoam: started", "simpleFoam: --> FOAM Warning : bounding k, min: -1e-3"]


@pytest.mark.parametrize("upstream", [1.0, 1.5, 2.0, 2.5, 3.0])
@pytest.mark.parametrize("cells", [8, 10, 12, 16, 20])
def test_the_mesh_location_point_is_inside_a_cell(upstream, cells):
    """snappyHexMesh in parallel stops when locationInMesh lies on a cell face; half a body length upstream did
    whenever (upstream - 0.5) x cells per length was whole (the Concept GT example, 18 cells: "Point (-2.25 -0.9165
    2.915) is not inside the mesh or on a face or edge"). The point is now inside a base cell, and stays off the
    faces of the cells refined from it."""
    import re
    body = P.ahmed_body(25.0)
    case = ExternalAeroCase([FoamPart("ahmed", body)], speed=40.0, ground="moving", upstream=upstream,
                            base_cells_per_length=cells, nprocs=4, wheelbase=None)
    loc = case.location_in_mesh()
    dlo, dhi, _, L, h = case.domain()
    lo, hi = case.bounds()
    assert np.all(loc > dlo) and np.all(loc < dhi) and loc[0] < lo[0] and loc[2] > hi[2]  # fluid, upstream, above
    for level in range(6):  # base cells and five levels of refinement
        f = (loc - dlo) / h * 2 ** level
        assert np.all(np.abs(f - np.round(f)) > 0.01)
    text = case._snappy(lo, hi, L, h)
    written = [float(v) for v in re.search(r"locationInMesh \(([^)]*)\)", text).group(1).split()]
    assert np.allclose(written, loc, atol=1e-5)


class _RecordingFoam:
    """Stands in for OpenFOAM: every stage succeeds, and each solver run records the convection scheme and end time
    it was started with, writes its last iteration as a result time and prints its iterations."""

    def fork(self):
        return "esi"

    def command(self, cmd, cwd):
        if "simpleFoam" not in cmd:
            return ["true"]
        script = ("grep -h '^ *div(phi,U)' system/fvSchemes >> runs.txt; grep -h '^endTime' system/controlDict >> runs.txt; "
                  "end=$(awk '/^endTime/{print $2}' system/controlDict | tr -d ';'); mkdir -p processor0/$end; "
                  "echo \"Time = $end\"")
        return ["bash", "-c", f"cd '{cwd}' && {script}"]


def test_rans_runs_start_with_first_order_convection(tmp_path):
    """From the potential-flow start, second-order convection diverged in the wedges where tyres meet the moving
    ground (Concept GT: 377,000 m/s by iteration 10, Cd 2.2 at the end of the run); started first order for 150
    iterations it converges (Cd 0.29). The case's own second-order schemes and end time are back in place for the
    rest of the run and afterwards; a run resuming from a written result, or set to first order, has no start."""
    from veltr.cfd.openfoam.runner import run_case
    body = P.ahmed_body(25.0)
    case = ExternalAeroCase([FoamPart("ahmed", body)], speed=40.0, ground="moving", iterations=1000, nprocs=2,
                            wheelbase=None)
    assert case.startup() == 150 and ExternalAeroCase([FoamPart("a", body)], iterations=400).startup() == 80
    case.write(str(tmp_path))
    schemes, control = ((tmp_path / "system" / f).read_text() for f in ("fvSchemes", "controlDict"))
    assert "linearUpwind" in schemes and "bounded Gauss upwind" in (tmp_path / "system" / "fvSchemes.startup").read_text()
    os.makedirs(tmp_path / "processor0" / "0")
    out = run_case(str(tmp_path), _RecordingFoam(), nprocs=2, iterations=1000)
    runs = (tmp_path / "runs.txt").read_text().split("\n")
    assert "upwind;" in runs[0] and "linearUpwind" not in runs[0] and runs[1].split()[1] == "150;"
    assert "linearUpwind" in runs[2] and runs[3].split()[1] == "1000;"
    assert list(out["timings"])[-2:] == ["simpleFoamStartup", "simpleFoam"]
    assert (tmp_path / "system" / "fvSchemes").read_text() == schemes
    assert (tmp_path / "system" / "controlDict").read_text() == control
    # resuming from the result just written: no first-order start
    os.remove(tmp_path / "runs.txt")
    run_case(str(tmp_path), _RecordingFoam(), nprocs=2, iterations=1000, stages=["simpleFoam"])
    assert "linearUpwind" in (tmp_path / "runs.txt").read_text()
    # a first-order case has none either, and loses the startup schemes of an earlier write
    case.first_order = True
    case.write(str(tmp_path))
    assert not os.path.exists(tmp_path / "system" / "fvSchemes.startup")


def test_the_rans_estimate_counts_the_mesh(tmp_path, monkeypatch):
    """The estimate read a key the cell count is not stored under, so every RANS run was estimated at 0 cells, no
    memory and 60 s. Measured, 4 processes, 1000 iterations: the Ahmed body example 390,641 cells in 420 s, the
    Concept GT 469,834 in 462 s."""
    monkeypatch.setenv("VELTR_HOME", str(tmp_path / "home"))
    from veltr.app import sims
    from veltr.app.state import AppState
    from veltr.examples import create_example
    st = AppState(autosave=False)
    try:
        for ex, cells, seconds in (("ahmed-body", 390_641, 420), ("concept-gt", 469_834, 462)):
            p = st.open_project(create_example(ex, str(tmp_path)))
            s = next(x for x in p.data["setups"].values() if x["type"] == "aero.openfoam")
            est = sims.estimate(p, s)
            assert 0.8 * cells < est["cells"] < 1.25 * cells and 0.8 * seconds < est["seconds"] < 1.25 * seconds
            assert est["memory_bytes"] > 0.3e9
    finally:
        st.shutdown()


@pytest.mark.external
@pytest.mark.slow
def test_a_rans_setup_runs_through_the_app(tmp_path, monkeypatch):
    """The Ahmed body example's RANS setup at the preview preset (about a minute), from the job queue to its results:
    Cd within 15 % of the measured 0.285 (0.263 on this coarse mesh)."""
    from veltr.cfd.openfoam.runner import find_openfoam
    if find_openfoam() is None:
        pytest.skip("OpenFOAM not installed")
    monkeypatch.setenv("VELTR_HOME", str(tmp_path / "home"))
    from veltr.app.state import AppState
    from veltr.examples import create_example
    st = AppState(autosave=False)
    try:
        p = st.open_project(create_example("ahmed-body", str(tmp_path)))
        s = next(x for x in p.data["setups"].values() if x["type"] == "aero.openfoam")
        p.update("setups", s["id"], {"preset": "preview"})
        rec = st.run_sync(s["id"], timeout=3600, use_cache=False)
        assert rec["status"] == "done"
        assert rec["metrics"]["Cd"]["value"] == pytest.approx(0.285, rel=0.15)
        # the project's path has spaces, which OpenFOAM rejects: the case ran elsewhere and was moved into the run
        assert " " in p.run_dir(rec["id"])
        assert rec["summary"]["case_dir"] == os.path.join(p.run_dir(rec["id"]), "case")
        assert os.path.exists(os.path.join(rec["summary"]["case_dir"], "log.simpleFoam"))
    finally:
        st.shutdown()
