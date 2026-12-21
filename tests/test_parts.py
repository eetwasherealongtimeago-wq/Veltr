"""Part tools: separating bodies on import, finding wheels, part edits, orientation and the
formats that carry assemblies (3MF instances, glTF nodes, STEP surface bodies)."""
import json
import struct
import zipfile

import numpy as np
import pytest

from veltr.geometry import io
from veltr.geometry import primitives as P
from veltr.geometry.mesh import TriMesh, merge_meshes
from veltr.geometry.parts import body_face_groups, euler_zyx, find_wheels

R_W, X_F, X_R, Y_T = 0.33, 0.80, 3.50, 0.80


def car_parts(bolts: bool = True) -> list[TriMesh]:
    """Synthetic car in the vehicle frame (nose at x = 0, y to the right, z up, ground z = 0)."""
    parts = [P.box((4.4, 1.8, 1.1), center=(2.2, 0.0, 0.75), name="body")]
    for x in (X_F, X_R):
        for y in (-Y_T, Y_T):
            parts.append(P.wheel(R_W, 0.24, center=(x, y, R_W), name="tyre"))
            parts.append(P.cylinder(0.18, 0.2, axis="y", center=(x, y, R_W), name="rim"))
            inboard = -np.sign(y) * 0.06
            parts.append(P.cylinder(0.16, 0.025, axis="y", center=(x, y + inboard, R_W), name="disc"))
            parts.append(P.box((0.08, 0.05, 0.1), center=(x - 0.12, y + inboard, R_W + 0.08), name="caliper"))
            if bolts:
                for a in np.linspace(0, 2 * np.pi, 5, endpoint=False):
                    parts.append(P.cylinder(0.01, 0.03, segments=8, axis="y",
                                            center=(x + 0.06 * np.cos(a), y + np.sign(y) * 0.1, R_W + 0.06 * np.sin(a)), name="bolt"))
    parts.append(P.cylinder(0.19, 0.03, axis="x", center=(1.9, -0.4, 0.95), name="steering wheel"))
    parts.append(P.wheel(0.3, 0.2, center=(4.0, 0.0, 0.5), name="spare").transformed(_rot_about((4.0, 0.0, 0.5))))
    return parts


def _rot_about(c):
    T = np.eye(4)
    R = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)  # spare lies flat: its axle points up
    T[:3, :3] = R
    T[:3, 3] = np.asarray(c) - R @ np.asarray(c)
    return T


@pytest.fixture()
def project(tmp_path, monkeypatch):
    monkeypatch.setenv("VELTR_HOME", str(tmp_path / "home"))
    from veltr.app.state import AppState
    st = AppState(autosave=False)
    p = st.create_project("Parts", str(tmp_path / "projects"))
    yield p, tmp_path
    st.shutdown()


# ------------------------------------------------------------------ bodies
def test_body_groups_survive_vertex_seams():
    """Duplicate vertices at texture seams must not break a body apart."""
    m = P.box((1, 1, 1))
    tri = m.vertices[m.faces].reshape(-1, 3)  # every face with its own vertices (a fully split mesh)
    split = TriMesh(tri, np.arange(len(tri)).reshape(-1, 3))
    assert len(body_face_groups(split)) == 1
    two = merge_meshes([P.box((1, 1, 1)), P.box((1, 1, 1), center=(3, 0, 0))])
    assert len(body_face_groups(two)) == 2


def test_single_stl_car_is_split_into_bodies(project):
    p, tmp = project
    whole = merge_meshes(car_parts(), name="car")
    fn = str(tmp / "car.stl")
    io.write_stl(fn, whole, scale=1000.0)  # exported in millimetres, binary, one solid
    m = p.import_model(fn)
    n_bodies = len(car_parts())
    assert len(m["components"]) == n_bodies
    assert m["source"]["unit"] == "mm"
    assert any("Separated" in n for n in m["source"]["notes"])
    assert all(c["closed"] for c in m["components"])
    # split=none keeps the file as one part
    m2 = p.import_model(fn, split="none")
    assert len(m2["components"]) == 1


def test_find_wheels_in_vehicle_frame(project):
    p, tmp = project
    fn = str(tmp / "car.stl")
    io.write_stl(fn, merge_meshes(car_parts()), scale=1000.0)
    m = p.import_model(fn)
    r = p.find_wheels(m["id"])
    assert r["found"] and r["frame"]["oriented"]
    pos = {w["pos"]: w for w in r["wheels"]}
    assert set(pos) == {"FL", "FR", "RL", "RR"}
    assert pos["FL"]["center"] == pytest.approx([X_F, -Y_T, R_W], abs=2e-3)
    assert pos["RR"]["center"] == pytest.approx([X_R, Y_T, R_W], abs=2e-3)
    assert pos["FL"]["radius"] == pytest.approx(R_W, rel=0.01)
    fl = pos["FL"]["members"]
    roles = sorted(x["role"] for x in fl)
    # tyre, rim, disc and five bolts turn; the caliper is off the axle so it is a brake part (static)
    assert roles.count("brake") == 1 and roles.count("wheel") == 8
    meas = r["measure"]
    assert meas["wheelbase"] == pytest.approx(X_R - X_F, abs=2e-3)
    assert meas["track_front"] == pytest.approx(2 * Y_T, abs=2e-3)
    assert meas["radius_rear"] == pytest.approx(R_W, rel=0.01)
    # the steering wheel (axis x) and the flat spare (axis z) are not road wheels
    keys_in_wheels = {tuple(x["ref"]) for w in r["wheels"] for x in w["members"]}
    assert len(keys_in_wheels) == 4 * 9

    out = p.assign_wheels(m["id"], r["wheels"])
    comps = out["model"]["components"]
    named = {c["name"] for c in comps}
    assert {"Wheel FL", "Wheel FR", "Wheel RL", "Wheel RR"} <= named
    assert sum(1 for c in comps if c.get("wheel") == "RL") == 9
    assert sum(1 for c in comps if c.get("role") == "wheel") == 4 * 8


def test_y_up_model_is_oriented_and_placed(project):
    p, tmp = project
    whole = merge_meshes(car_parts(bolts=False))
    Rx = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)  # z-up -> y-up
    whole = TriMesh(whole.vertices @ Rx.T + np.array([5.0, 2.0, -1.0]), whole.faces)
    fn = str(tmp / "yup.stl")
    io.write_stl(fn, whole, scale=1000.0)
    m = p.import_model(fn)
    r = p.find_wheels(m["id"])
    assert r["found"] and not r["frame"]["oriented"]
    assert r["frame"]["up_axis"] == "+y" and r["frame"]["axle_axis"] == "z"
    assert {w["pos"] for w in r["wheels"]} == {"FL", "FR", "RL", "RR"}
    p.assign_wheels(m["id"], r["wheels"], orient=True, rotation=r["frame"]["rotation"])
    r2 = p.find_wheels(m["id"])
    assert r2["frame"]["oriented"]
    pos = {w["pos"]: w["center"] for w in r2["wheels"]}
    assert pos["FL"] == pytest.approx([X_F, -Y_T, R_W], abs=3e-3)
    lo = np.min([mm.bounds[0] for _, mm in p.model_meshes(m["id"])], axis=0)
    assert lo[0] == pytest.approx(0, abs=1e-6) and lo[2] == pytest.approx(0, abs=1e-6)
    # flipping front and rear swaps the names
    r3 = p.find_wheels(m["id"], flip=True)
    assert {w["pos"]: w["center"] for w in r3["wheels"]}["FL"] == pytest.approx([X_R, Y_T, R_W], abs=3e-3)


def test_euler_round_trip():
    from veltr.app.project import rotation_matrix
    rng = np.random.default_rng(1)
    for _ in range(20):
        a = rng.uniform(-170, 170, 3)
        a[1] = rng.uniform(-85, 85)
        R = rotation_matrix(*a)
        assert rotation_matrix(*euler_zyx(R)) == pytest.approx(R, abs=1e-9)
    R = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float)  # gimbal lock (pitch 90)
    assert rotation_matrix(*euler_zyx(R)) == pytest.approx(R, abs=1e-9)


def test_wheels_inside_a_grouped_part_are_split_on_assign(project):
    p, tmp = project
    parts = car_parts(bolts=False)
    body = [m for m in parts if m.name in ("body", "steering wheel", "spare")]
    wheels = [m for m in parts if m.name not in ("body", "steering wheel", "spare")]
    fn = str(tmp / "grouped.obj")
    io.write_obj(fn, [merge_meshes(body, "Shell"), merge_meshes(wheels, "Running gear")])
    m = p.import_model(fn, unit="m")
    assert [c["name"] for c in m["components"]] == ["Shell", "Running gear"]  # structured files keep their parts
    r = p.find_wheels(m["id"])
    assert len(r["wheels"]) == 4 and r["needs_split"] == ["Running gear"]
    out = p.assign_wheels(m["id"], r["wheels"])
    assert out["split"] == ["Running gear"]
    comps = out["model"]["components"]
    assert len(comps) == 1 + 4 * 4
    assert {c.get("wheel") for c in comps} == {None, "FL", "FR", "RL", "RR"}
    assert out["model"]["revision"] == 2 and out["model"]["history"][-1]["kind"] == "edit"


# ------------------------------------------------------------------ edits
def test_part_edits_revert_and_reimport_replay(project):
    p, tmp = project
    fn = str(tmp / "car.stl")
    io.write_stl(fn, merge_meshes(car_parts(bolts=False)), scale=1000.0)
    m = p.import_model(fn)
    mid = m["id"]
    comps = m["components"]
    body = max(comps, key=lambda c: c["bbox"][1][0] - c["bbox"][0][0])
    p.patch_components(mid, [body["key"]], {"name": "Shell", "material": "cfrp_qi"})
    small = [c["key"] for c in comps if c["key"] != body["key"]][:3]
    m = p.edit_parts(mid, [{"op": "merge", "keys": small[:2], "name": "Pair"}, {"op": "delete", "keys": [small[2]]}])
    names = [c["name"] for c in m["components"]]
    assert "Pair" in names and len(m["components"]) == len(comps) - 2
    shell = next(c for c in m["components"] if c["name"] == "Shell")
    assert shell["material"] == "cfrp_qi"
    assert m["revision"] == 2
    # a changed export: the body is 50 mm longer. Edits replay, the renamed body keeps its name and material
    parts = car_parts(bolts=False)
    parts[0] = P.box((4.45, 1.8, 1.1), center=(2.225, 0.0, 0.75), name="body")
    io.write_stl(fn, merge_meshes(parts), scale=1000.0)
    m = p.import_model(fn, model_id=mid)
    assert m["revision"] == 3
    names = [c["name"] for c in m["components"]]
    assert "Pair" in names and len(m["components"]) == len(comps) - 2
    shell = next(c for c in m["components"] if c["name"] == "Shell")
    assert shell["material"] == "cfrp_qi"
    assert m["history"][-1]["changes"]["replayed_edits"]
    # revert to the first import
    m = p.revert_model(mid, 1)
    assert m["revision"] == 4 and len(m["components"]) == len(comps)
    assert m["part_ops"] == []
    assert len(p.model_meshes(mid)) == len(comps)
    with pytest.raises(ValueError):
        p.edit_parts(mid, [{"op": "delete", "keys": [c["key"] for c in m["components"]]}])


def test_dependents_listed_before_delete(project):
    p, tmp = project
    m = p.add_model_meshes("Box", [("box", P.box())])
    env = p.add("environments", {"name": "Tunnel", "instances": [{"id": "i1", "model": m["id"]}]})
    s = p.add("setups", {"name": "Aero", "type": "aero.lbm", "environment": env["id"]})
    v = p.add("vehicles", {"name": "Car"})
    s2 = p.add("setups", {"name": "Lap", "type": "vehicle.lapsim", "vehicle": v["id"]})
    assert {d["id"] for d in p.dependents("models", m["id"])} == {env["id"], s["id"]}
    assert [d["id"] for d in p.dependents("vehicles", v["id"])] == [s2["id"]]


# ------------------------------------------------------------------ formats
def _3mf(path, wheel: TriMesh, body: TriMesh):
    def mesh_xml(m):
        vs = "".join(f'<vertex x="{v[0]:.6f}" y="{v[1]:.6f}" z="{v[2]:.6f}"/>' for v in m.vertices * 1000)
        ts = "".join(f'<triangle v1="{f[0]}" v2="{f[1]}" v3="{f[2]}"/>' for f in m.faces)
        return f"<mesh><vertices>{vs}</vertices><triangles>{ts}</triangles></mesh>"
    comps = "".join(f'<component objectid="1" transform="1 0 0 0 1 0 0 0 1 {x * 1000} {y * 1000} {R_W * 1000}"/>'
                    for x in (X_F, X_R) for y in (-Y_T, Y_T))
    model = ('<?xml version="1.0" encoding="UTF-8"?><model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
             f'<resources><object id="1" name="Wheel" type="model">{mesh_xml(wheel)}</object>'
             f'<object id="2" name="Body" type="model">{mesh_xml(body)}</object>'
             f'<object id="3" name="Car" type="model"><components><component objectid="2"/>{comps}</components></object></resources>'
             '<build><item objectid="3" transform="1 0 0 0 1 0 0 0 1 0 0 0"/></build></model>')
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("3D/3dmodel.model", model)
        z.writestr("_rels/.rels", '<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   '<Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')


def test_3mf_instances_and_transforms(tmp_path):
    fn = str(tmp_path / "car.3mf")
    _3mf(fn, P.wheel(R_W, 0.24), P.box((4.4, 1.8, 1.1), center=(2.2, 0, 0.75)))
    r = io.load(fn)
    assert [c.name for c in r.components] == ["Body", "Wheel", "Wheel", "Wheel", "Wheel"]
    assert len({c.source_id for c in r.components}) == 5
    centers = sorted(tuple(np.round(0.5 * (c.mesh.bounds[0] + c.mesh.bounds[1]), 4)) for c in r.components[1:])
    assert centers == sorted((x, y, R_W) for x in (X_F, X_R) for y in (-Y_T, Y_T))
    assert all(c.parent == "Car" for c in r.components)


def _glb(path, wheel: TriMesh, body: TriMesh):
    """GLB in glTF's frame: Y up, front +Z, left +X. One wheel mesh used by four nodes."""
    to_g = np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], float)  # inverse of Veltr's glTF->vehicle rotation
    blobs, views, accs, meshes = [], [], [], []

    def add(arr, target, ctype, typ):
        b = arr.tobytes()
        off = sum(len(x) for x in blobs)
        blobs.append(b + b"\0" * (-len(b) % 4))
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(b), "target": target})
        a = {"bufferView": len(views) - 1, "componentType": ctype, "count": len(arr), "type": typ}
        if typ == "VEC3":
            a.update(min=arr.min(0).tolist(), max=arr.max(0).tolist())
        accs.append(a)
        return len(accs) - 1
    for m in (wheel, body):
        V = (m.vertices @ to_g.T).astype(np.float32)
        pa = add(V, 34962, 5126, "VEC3")
        ia = add(m.faces.astype(np.uint32).ravel(), 34963, 5125, "SCALAR")
        meshes.append({"primitives": [{"attributes": {"POSITION": pa}, "indices": ia, "material": 0}]})
    nodes = [{"name": "Car", "children": [1, 2, 3, 4, 5], "translation": [0, 0, 0]}, {"name": "Body", "mesh": 1}]
    for nm, x, y in (("FL", X_F, -Y_T), ("FR", X_F, Y_T), ("RL", X_R, -Y_T), ("RR", X_R, Y_T)):
        nodes.append({"name": f"Wheel_{nm}", "mesh": 0, "translation": (to_g @ np.array([x, y, R_W])).tolist()})
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": nodes, "meshes": meshes,
           "materials": [{"name": "Paint", "pbrMetallicRoughness": {"baseColorFactor": [0.8, 0.1, 0.1, 1]}}],
           "accessors": accs, "bufferViews": views, "buffers": [{"byteLength": sum(len(x) for x in blobs)}]}
    js = json.dumps(doc).encode()
    js += b" " * (-len(js) % 4)
    binc = b"".join(blobs)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(js) + 8 + len(binc)))
        f.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        f.write(struct.pack("<II", len(binc), 0x004E4942) + binc)


def test_glb_nodes_instances_and_axes(tmp_path):
    fn = str(tmp_path / "car.glb")
    _glb(fn, P.wheel(R_W, 0.24), P.box((4.4, 1.8, 1.1), center=(2.2, 0, 0.75)))
    r = io.load(fn)
    assert [c.name for c in r.components] == ["Body", "Wheel_FL", "Wheel_FR", "Wheel_RL", "Wheel_RR"]
    assert r.source_unit == "m" and not r.unit_guessed
    srgb = [1.055 * c ** (1 / 2.4) - 0.055 for c in (0.8, 0.1, 0.1)]
    assert r.components[0].material_hint == "Paint" and r.components[0].color == pytest.approx(srgb)
    fl = r.components[1].mesh
    assert 0.5 * (fl.bounds[0] + fl.bounds[1]) == pytest.approx([X_F, -Y_T, R_W], abs=1e-5)
    assert fl.volume == pytest.approx(P.wheel(R_W, 0.24).volume, rel=1e-5)  # outward faces kept
    w = find_wheels([{"ref": [c.name, None], "mesh": c.mesh, "name": c.name} for c in r.components])
    assert w["frame"]["oriented"]
    assert {x["pos"]: x["members"][0]["ref"][0] for x in w["wheels"]} == {"FL": "Wheel_FL", "FR": "Wheel_FR", "RL": "Wheel_RL", "RR": "Wheel_RR"}


def test_obj_objects_and_groups(tmp_path):
    fn = tmp_path / "g.obj"
    fn.write_text("o Car\nv 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\ng default\nf 1 2 3\ng Door\nf 1 2 4\n"
                  "o Wheel\nv 5 0 0\nv 6 0 0\nv 5 1 0\nusemtl Rubber\nf 5 6 7\n")
    r = io.load(str(fn), unit="m")
    names = [(c.name, c.parent, c.material_hint) for c in r.components]
    assert names == [("Car", None, None), ("Door", "Car", None), ("Wheel", None, "Rubber")]


@pytest.mark.skipif(not io.gmsh_available(), reason="gmsh not installed")
def test_step_free_surfaces_become_separate_bodies(tmp_path):
    import gmsh
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("s")
    gmsh.model.occ.addBox(0, 0, 0, 10, 10, 10)
    gmsh.model.occ.addRectangle(50, 0, 0, 20, 10)
    gmsh.model.occ.addRectangle(100, 0, 0, 20, 10)
    gmsh.model.occ.synchronize()
    fn = str(tmp_path / "s.step")
    gmsh.write(fn)
    gmsh.finalize()
    r = io.load(fn)
    assert len(r.components) == 3
    # OpenCASCADE keeps its STEP unit setting for the whole process, so compare with the box in the same file
    box = r.components[0].mesh.area  # 6 faces of 10 x 10
    areas = sorted(c.mesh.area / box for c in r.components[1:])
    assert areas == pytest.approx([200 / 600, 200 / 600], rel=1e-6)
    assert all(c.name.startswith("Surface body") for c in r.components[1:])


def test_limit_parts_absorbs_small_bodies():
    from veltr.geometry.parts import limit_parts
    big = [(f"b{i}", P.box((1, 1, 1), center=(3 * i, 0, 0))) for i in range(3)]
    small = [(f"s{i}", P.box((0.05, 0.05, 0.05), center=(3 * (i % 3), 0.2, 0))) for i in range(6)]
    far = [("lost", P.box((0.05, 0.05, 0.05), center=(50, 0, 0)))]
    out, merged = limit_parts(big + small + far, 4)
    assert [n for n, _, _ in out] == ["b0", "b1", "b2", "Small parts"]
    assert merged == 6
    assert out[0][1].n_faces == 12 * 3  # its own faces plus two absorbed bolts


def test_wheel_parts_spin_about_one_hub():
    from veltr.app.sims.aero import _wheel_hubs
    inst = {"id": "i"}
    tyre = P.wheel(R_W, 0.24, center=(1, -0.8, R_W))
    rim = P.cylinder(0.18, 0.2, axis="y", center=(1, -0.8, R_W))
    other = P.wheel(R_W, 0.24, center=(1, 0.8, R_W))
    items = [(inst, {"key": "t", "role": "wheel"}, tyre), (inst, {"key": "r", "role": "wheel"}, rim),
             (inst, {"key": "o", "role": "wheel"}, other)]
    hubs = _wheel_hubs(items)
    assert hubs[("i", "r")][1] == pytest.approx(R_W, rel=1e-3)
    assert hubs[("i", "r")][0] == pytest.approx(hubs[("i", "t")][0])
    assert hubs[("i", "o")][0][1] == pytest.approx(0.8)
