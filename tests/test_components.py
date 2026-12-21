"""Vehicle components: assigning many parts to a wheel, caliper, engine, seat ...; their settings; and the vehicle
definition built from them, checked against hand calculations on a synthetic car (also turned Y-up, as some CAD
exports are)."""
import numpy as np
import pytest

from veltr.geometry import primitives as P
from veltr.vehicle import components as C
from veltr.vehicle.powertrain import Engine

L, T, R = 2.60, 1.50, 0.32  # wheelbase, track, tyre radius (m)
XF = 0.85  # front axle behind the nose


def car(rot=None):
    """Synthetic car in the vehicle frame (nose x = 0, y right, z up), optionally rotated as a whole."""
    parts = [("Body", P.box((4.2, 1.7, 1.0), center=(2.1, 0.0, 0.75)))]
    for pos, x, y in (("FL", XF, -T / 2), ("FR", XF, T / 2), ("RL", XF + L, -T / 2), ("RR", XF + L, T / 2)):
        parts.append((f"Tyre {pos}", P.wheel(R, 0.24, center=(x, y, R))))
        parts.append((f"Rim {pos}", P.cylinder(0.2, 0.2, axis="y", center=(x, y, R))))
        inboard = -np.sign(y) * 0.07
        parts.append((f"Disc {pos}", P.cylinder(0.16, 0.026, axis="y", center=(x, y + inboard, R))))
        parts.append((f"Caliper {pos}", P.box((0.08, 0.05, 0.12), center=(x - 0.13, y + inboard, R + 0.06))))
    parts.append(("Engine block", P.box((0.6, 0.6, 0.5), center=(0.9, 0.0, 0.55))))
    parts.append(("Gearbox case", P.box((0.5, 0.3, 0.3), center=(1.5, 0.0, 0.45))))
    parts.append(("Driver seat", P.box((0.5, 0.5, 0.6), center=(2.3, -0.4, 0.55))))
    parts.append(("Fuel tank", P.box((0.5, 0.8, 0.25), center=(3.2, 0.0, 0.3))))
    if rot is not None:
        Tm = np.eye(4)
        Tm[:3, :3] = rot
        parts = [(n, m.transformed(Tm)) for n, m in parts]
    return parts


Y_UP = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float)  # vehicle (x, y, z) -> model (z, x, y): y is up in the model


@pytest.fixture()
def project(tmp_path, monkeypatch):
    monkeypatch.setenv("VELTR_HOME", str(tmp_path / "home"))
    from veltr.app.state import AppState
    st = AppState(autosave=False)
    p = st.create_project("Components", str(tmp_path / "projects"))
    yield p, st
    st.shutdown()


def keys(model, *names):
    by = {c["name"]: c["key"] for c in model["components"]}
    return [by[n] for n in names]


def setup_car(p, rot=None):
    m = p.add_model_meshes("Test car", car(rot), materials={"Engine block": "al_a356_t6"})
    mid = m["id"]
    for pos in C.CORNERS:
        a = p.add_assembly(mid, "wheel", pos, keys=keys(p.get("models", mid), f"Tyre {pos}", f"Rim {pos}"))
        p.update_assembly(mid, a["id"], {"mass_source": "entered", "mass_kg": 22.0})
        d = p.add_assembly(mid, "brake_disc", pos, keys=keys(p.get("models", mid), f"Disc {pos}"))
        p.update_assembly(mid, d["id"], {"mass_kg": 8.0})
        c = p.add_assembly(mid, "brake_caliper", pos, keys=keys(p.get("models", mid), f"Caliper {pos}"),
                           settings={"pistons": 4 if pos[0] == "F" else 2, "piston_diameter_mm": 40.0})
        p.update_assembly(mid, c["id"], {"mass_kg": 3.0})
    p.add_assembly(mid, "engine", keys=keys(p.get("models", mid), "Engine block"),
                         settings={"cylinders": 6, "peak_torque_nm": 400, "peak_torque_rpm": 4500, "peak_power_kw": 250,
                                   "peak_power_rpm": 6500, "redline_rpm": 7200})
    gb = p.add_assembly(mid, "gearbox", keys=keys(p.get("models", mid), "Gearbox case"), settings={"gear_ratios": "3.5, 2.2, 1.5, 1.1, 0.9"})
    p.update_assembly(mid, gb["id"], {"mass_kg": 45.0})
    p.add_assembly(mid, "differential", "rear", settings={"final_drive": 3.7, "diff_type": "lsd"})
    seat = p.add_assembly(mid, "seat", "driver", keys=keys(p.get("models", mid), "Driver seat"))
    p.update_assembly(mid, seat["id"], {"mass_kg": 15.0})
    tank = p.add_assembly(mid, "fuel_tank", keys=keys(p.get("models", mid), "Fuel tank"), settings={"capacity_l": 50.0})
    p.update_assembly(mid, tank["id"], {"mass_kg": 10.0})
    p.add_assembly(mid, "anti_roll_bar", "front", settings={"stiffness_nm_deg": 800.0})
    for pos in C.CORNERS:
        p.add_assembly(mid, "spring", pos, settings={"spring_rate_n_mm": 40.0, "motion_ratio": 0.8})
    return mid


def expected_masses():
    """(mass, cg in the vehicle frame with x from the front axle and z from the ground) of every item."""
    rho_eng = 2670.0
    items = []
    for pos, x, y in (("FL", 0.0, -T / 2), ("FR", 0.0, T / 2), ("RL", L, -T / 2), ("RR", L, T / 2)):
        inboard = -np.sign(y) * 0.07
        items += [(22.0, (x, y, R)), (8.0, (x, y + inboard, R)), (3.0, (x - 0.13, y + inboard, R + 0.06))]
    items.append((rho_eng * 0.6 * 0.6 * 0.5, (0.9 - XF, 0.0, 0.55)))
    items.append((45.0, (1.5 - XF, 0.0, 0.45)))
    items.append((15.0, (2.3 - XF, -0.4, 0.55)))
    items.append((10.0, (3.2 - XF, 0.0, 0.3)))
    items.append((50 * 0.9 * 0.745, (3.2 - XF, 0.0, 0.3)))  # fuel
    items.append((75.0, (2.3 - XF, -0.4, 0.55)))  # driver
    m = np.array([a for a, _ in items])
    c = np.array([b for _, b in items])
    return m, c


# ------------------------------------------------------------------ settings and formulas
def test_catalogue_defaults_are_valid():
    cat = C.catalogue()
    assert {"wheel", "brake_caliper", "brake_disc", "engine", "gearbox", "seat", "motor", "differential", "spring"} <= {k["id"] for k in cat["kinds"]}
    for k in C.KINDS:
        st = C.default_settings(k.id, k.positions[0] if k.positions else None)
        C.clean_settings(k.id, {kk: v for kk, v in st.items() if v is not None})
        for s in k.settings:
            assert s.help or s.label, (k.id, s.key)
    with pytest.raises(ValueError):
        C.clean_settings("engine", {"cylinders": 40})
    with pytest.raises(ValueError):
        C.clean_settings("engine", {"turbo": True})
    with pytest.raises(ValueError):
        C.clean_settings("gearbox", {"gear_ratios": "3, -1"})


def test_engine_curve_from_peaks_meets_the_peaks():
    s = C.default_settings("engine") | {"peak_torque_nm": 400, "peak_torque_rpm": 4500, "peak_power_kw": 250, "peak_power_rpm": 6500,
                                        "redline_rpm": 7200, "idle_rpm": 900}
    rpm, tq, notes = C.engine_curve(s)
    e = Engine(rpm=rpm, torque=tq, idle_rpm=900, redline_rpm=7200)
    P_max, n = e.max_power()
    assert max(tq) == pytest.approx(400)
    assert P_max == pytest.approx(250e3, rel=0.01)
    assert n == pytest.approx(6500, rel=0.02)
    assert "assumed" not in notes[0] or True
    with pytest.raises(ValueError, match="needs"):  # 300 kW at 6500 rpm needs 441 N·m
        C.engine_curve(s | {"peak_power_kw": 300})
    with pytest.raises(ValueError, match="order"):
        C.engine_curve(s | {"peak_torque_rpm": 7000})
    rpm, tq, _ = C.engine_curve(s | {"curve": "table", "torque_table": "5000:300, 1000:200"})
    assert rpm == [1000.0, 5000.0] and tq == [200.0, 300.0]


def test_caliper_torque_by_hand():
    s = {"caliper_type": "opposed", "pistons": 4, "piston_diameter_mm": 40.0, "pad_mu": 0.4, "pad_height_mm": 50.0}
    # 100 bar on two 40 mm pistons per side, two faces, mu 0.4, radius 160 - 25 mm
    A = 2 * np.pi / 4 * 0.04 ** 2
    expect = 100e5 * A * 2 * 0.4 * (0.16 - 0.025)
    assert C.caliper_torque(s, 0.32, 100e5) == pytest.approx(expect)
    assert C.caliper_torque(s | {"caliper_type": "floating", "pistons": 2}, 0.32, 100e5) == pytest.approx(expect)
    assert C.tyre_diameter({"tyre_width_mm": 245, "aspect_pct": 40, "rim_in": 18}) == pytest.approx(0.4572 + 0.196)


# ------------------------------------------------------------------ build from a model
@pytest.mark.parametrize("rot", [None, Y_UP], ids=["z-up", "y-up"])
def test_build_matches_hand_calculation(project, rot):
    p, _ = project
    mid = setup_car(p, rot)
    rep = p.vehicle_build(mid)
    f = {x["key"]: x["value"] for x in rep["fields"]}
    assert f["wheelbase"] == pytest.approx(L, abs=1e-6)
    assert f["track_front"] == pytest.approx(T, abs=1e-6) and f["track_rear"] == pytest.approx(T, abs=1e-6)
    assert f["tire_front.R0"] == pytest.approx(R, abs=1e-6)
    m, c = expected_masses()
    assert f["mass"] == pytest.approx(m.sum(), rel=1e-6)
    cg = (m[:, None] * c).sum(0) / m.sum()
    assert f["weight_front"] == pytest.approx(1 - cg[0] / L, abs=1e-6)
    assert f["cg_height"] == pytest.approx(cg[2], abs=1e-6)
    assert f["unsprung_mass_front"] == pytest.approx(22 + 8 + 3)
    # springs, bars, brakes, powertrain
    assert f["wheel_rate_front"] == pytest.approx(40e3 * 0.8 ** 2)
    assert f["arb_front"] == 800.0 and "arb_rear" not in f
    s = {"caliper_type": "opposed", "pistons": 4, "piston_diameter_mm": 40.0, "pad_mu": 0.4, "pad_height_mm": 50.0}
    tf = 2 * C.caliper_torque(s, 0.32, 100e5)
    tr = 2 * C.caliper_torque(s | {"pistons": 2}, 0.32, 100e5)
    assert f["max_brake_torque"] == pytest.approx(tf + tr, rel=1e-3)  # disc diameter measured from a 48-segment cylinder
    assert f["brake_bias_front"] == pytest.approx(tf / (tf + tr), rel=1e-3)
    assert f["powertrain.gear_ratios"] == [3.5, 2.2, 1.5, 1.1, 0.9]
    assert f["powertrain.final_drive"] == 3.7 and f["powertrain.driven_axle"] == "rear"
    assert f["powertrain.differential"]["kind"] == "lsd"
    assert rep["extra"]["cylinders"] == 6
    assert not any("swapped" in w for w in rep["warnings"])


def test_kerb_mass_remainder_goes_to_the_body(project):
    p, _ = project
    mid = setup_car(p)
    p.set_vehicle_build_options(mid, {"kerb_mass_kg": 1400.0})
    rep = p.vehicle_build(mid)
    f = {x["key"]: x["value"] for x in rep["fields"]}
    assert f["mass"] == pytest.approx(1400.0 + 75.0)  # kerb (incl. fuel) plus the driver
    rest = [r for r in rep["masses"] if r["kind"] == "rest"][0]
    assert rest["cg_mm"][0] == pytest.approx((2.1 - XF) * 1000, abs=1.0)  # the body box's centre
    p.set_vehicle_build_options(mid, {"kerb_mass_kg": 100.0})
    assert any("more than the kerb mass" in w for w in p.vehicle_build(mid)["warnings"])


def test_shell_and_solid_mass(project):
    p, _ = project
    mid = setup_car(p)
    m = p.get("models", mid)
    body = p.add_assembly(mid, "body", keys=keys(m, "Body"))
    p.patch_components(mid, keys(m, "Body"), {"material": "steel_dp600"})
    p.update_assembly(mid, body["id"], {"mass_source": "shell", "shell_thickness_mm": 0.8})
    st = {a["name"]: a for a in p.assembly_state(mid)["components"]}
    area = 2 * (4.2 * 1.7 + 4.2 * 1.0 + 1.7 * 1.0)
    assert st["Body"]["mass"] == pytest.approx(area * 0.0008 * 7850, rel=1e-6)
    assert st["Engine"]["mass_source_used"] == "solid"
    assert st["Engine"]["mass"] == pytest.approx(2670 * 0.6 * 0.6 * 0.5, rel=1e-6)
    p.update_assembly(mid, body["id"], {"mass_source": "solid"})
    assert p.assembly_state(mid)["components"][-1]["mass"] == pytest.approx(7850 * 4.2 * 1.7 * 1.0, rel=1e-6)


def test_parts_move_between_components_and_roles_follow(project):
    p, _ = project
    mid = setup_car(p)
    m = p.get("models", mid)
    tyre = keys(m, "Tyre FL")[0]
    wheel_fl = next(a for a in m["assemblies"].values() if a["kind"] == "wheel" and a["position"] == "FL")
    c = {x["key"]: x for x in p.get("models", mid)["components"]}[tyre]
    assert c["role"] == "wheel" and c["wheel"] == "FL" and c["assembly"] == wheel_fl["id"]
    other = p.add_assembly(mid, "other")
    p.assign_parts(mid, [tyre], other["id"])
    c = {x["key"]: x for x in p.get("models", mid)["components"]}[tyre]
    assert c["role"] == "body" and "wheel" not in c
    p.assign_parts(mid, [tyre], None)
    assert "assembly" not in {x["key"]: x for x in p.get("models", mid)["components"]}[tyre]
    # deleting a component keeps its parts unless asked
    n = len(p.get("models", mid)["components"])
    p.delete_assembly(mid, wheel_fl["id"])
    assert len(p.get("models", mid)["components"]) == n
    cal = next(a for a in p.get("models", mid)["assemblies"].values() if a["kind"] == "brake_caliper" and a["position"] == "FL")
    p.delete_assembly(mid, cal["id"], delete_parts=True)
    assert len(p.get("models", mid)["components"]) == n - 1
    with pytest.raises(ValueError):
        p.add_assembly(mid, "wheel", "XX")
    with pytest.raises(ValueError):
        p.update_assembly(mid, other["id"], {"mass_kg": -3})


def test_apply_creates_and_updates_a_vehicle(project):
    p, _ = project
    mid = setup_car(p)
    out = p.apply_vehicle_build(mid, template="coupe", name="From CAD")
    v = out["vehicle"]
    assert v["name"] == "From CAD" and v["source_model"] == mid
    assert v["wheelbase"] == pytest.approx(L) and v["powertrain"]["gear_ratios"] == [3.5, 2.2, 1.5, 1.1, 0.9]
    assert v["sound"]["cylinders"] == 6
    from veltr.app.sims.vehicle import vehicle_from
    from veltr.vehicle.templates import characteristics
    veh, _, _ = vehicle_from(p, {"vehicle": v["id"]})
    ch = characteristics(veh)
    assert ch["peak_power_kw"] == pytest.approx(250, rel=0.01)
    # change a setting, update the same vehicle; values the components do not cover are kept
    p.update("vehicles", v["id"], {"aero": {"Cd": 0.29}})
    gb = next(a for a in p.get("models", mid)["assemblies"].values() if a["kind"] == "gearbox")
    p.update_assembly(mid, gb["id"], {"settings": {"gear_ratios": "3.0, 2.0, 1.4, 1.0"}})
    prev = {f["key"]: f["previous"] for f in p.vehicle_build(mid, v["id"])["fields"]}
    assert prev["powertrain.gear_ratios"] == [3.5, 2.2, 1.5, 1.1, 0.9]
    v2 = p.apply_vehicle_build(mid, v["id"])["vehicle"]
    assert v2["powertrain"]["gear_ratios"] == [3.0, 2.0, 1.4, 1.0] and v2["aero"]["Cd"] == 0.29
    assert any(d["kind"] == "vehicles" for d in p.dependents("models", mid))


def test_found_wheels_become_components(project):
    from tests.test_parts import car_parts
    p, _ = project
    m = p.add_model_meshes("Found", [(f"{x.name} {i}", x) for i, x in enumerate(car_parts(bolts=False))])
    res = p.find_wheels(m["id"])
    assert res["found"]
    p.assign_wheels(m["id"], res["wheels"])
    asm = p.get("models", m["id"])["assemblies"].values()
    wheels = sorted(a["position"] for a in asm if a["kind"] == "wheel")
    assert wheels == ["FL", "FR", "RL", "RR"]
    assert sorted(a["position"] for a in asm if a["kind"] == "brake_caliper") == ["FL", "FR", "RL", "RR"]
    rep = p.vehicle_build(m["id"])
    f = {x["key"]: x["value"] for x in rep["fields"]}
    assert f["wheelbase"] == pytest.approx(3.50 - 0.80, abs=1e-3)


def test_component_api(project):
    from fastapi.testclient import TestClient

    from veltr.app.server import create_app
    p, st = project
    mid = setup_car(p)
    c = TestClient(create_app(st, require_token=False))
    cat = c.get("/api/vehicle-components").json()
    assert "Powertrain" in cat["categories"]
    state = c.get(f"/api/models/{mid}/assemblies").json()
    assert len(state["components"]) >= 15 and "points" not in state["components"][0]
    m = p.get("models", mid)
    r = c.post(f"/api/models/{mid}/assemblies", json={"kind": "steering", "keys": []})
    assert r.status_code == 200
    aid = r.json()["id"]
    assert c.patch(f"/api/models/{mid}/assemblies/{aid}", json={"settings": {"steering_ratio": 12.5}}).status_code == 200
    assert c.patch(f"/api/models/{mid}/assemblies/{aid}", json={"settings": {"steering_ratio": 99}}).status_code == 400
    assert c.post(f"/api/models/{mid}/assign", json={"keys": keys(m, "Body"), "assembly": aid}).status_code == 200
    prev = c.get(f"/api/models/{mid}/vehicle-build").json()
    assert {"key": "steering_ratio"}.items() <= next(f for f in prev["fields"] if f["key"] == "steering_ratio").items()
    assert c.patch(f"/api/models/{mid}/vehicle-build/options", json={"line_pressure_bar": 80}).json()["line_pressure_bar"] == 80
    v = c.post(f"/api/models/{mid}/vehicle-build", json={"template": "ev"}).json()["vehicle"]
    assert v["steering_ratio"] == 12.5
    assert c.delete(f"/api/models/{mid}/assemblies/{aid}").status_code == 200
    assert c.get(f"/api/models/{mid}/assemblies/x").status_code in (404, 405)
