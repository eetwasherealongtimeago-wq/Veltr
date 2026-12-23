"""Example projects.

Each example builds a complete project (models, environment, vehicles, setups,
notes) from Veltr's own parametric geometry, so it needs no downloads. Nothing
is pre-computed: the setups are ready to run, and every result comes from
running them. Geometry is original (the concept car is a generic GT shape; the
Ahmed body is the published reference shape used for validation).
"""
from __future__ import annotations

import os

from ..app.project import Project

PROJECT_EXT = ".veltr"


def _note(p: Project, title: str, text: str) -> None:
    p.add("notes", {"name": title, "text": text})


# --------------------------------------------------------------------------- concept GT
def _concept_gt(p: Project) -> None:
    from ..geometry import primitives as P
    from ..vehicle.model import Vehicle

    car = P.concept_car()
    m = p.add_model_meshes("Concept GT", [(c.name, c) for c in car], materials={"body": "cfrp_qi"})
    env = p.add("environments", {
        "name": "Open road, 20 °C", "air": {"temperature_c": 20.0, "pressure_pa": 101325.0, "humidity": 0.5},
        "wind": {"speed": 0.0, "from_deg": 0.0}, "ground": {"type": "moving", "surface": "asphalt_dry"},
        "instances": [{"id": "car", "name": "Concept GT", "model": m["id"], "pose": {"position": [0, 0, 0], "roll_deg": 0.0, "pitch_deg": 0.0, "yaw_deg": 0.0}}]})
    vd = Vehicle().to_dict()
    vd.update({"name": "Concept GT", "mass": 1380.0, "wheelbase": 2.70, "track_front": 1.66, "track_rear": 1.66,
               # ventilated iron discs; exposure = share of vehicle speed reaching the disc (front ducted)
               "brake_disc_front": {"mass": 12.0, "diameter": 0.38, "vented": True, "exposure": 0.5, "wheel_radius": 0.34},
               "brake_disc_rear": {"mass": 8.5, "diameter": 0.35, "vented": True, "exposure": 0.35, "wheel_radius": 0.34}})
    veh = p.add("vehicles", vd, prefix="v")
    p.add("setups", {"name": "Aero, 120 km/h (LBM)", "type": "aero.lbm", "environment": env["id"], "vehicle": veh["id"],
                     "subject": "car", "preset": "standard", "params": {"speed_kmh": 120.0, "component_forces": True}})
    p.add("setups", {"name": "Aero, 120 km/h (RANS)", "type": "aero.openfoam", "environment": env["id"], "vehicle": veh["id"],
                     "subject": "car", "preset": "standard", "params": {"speed_kmh": 120.0}})
    p.add("setups", {"name": "Rear wing", "type": "aero.vlm", "preset": "standard",
                     "params": {"speed_kmh": 200.0, "ground_effect": True},
                     "wings": [{"name": "rear wing", "span": 1.6, "chord": 0.30, "airfoil": "6412", "incidence_deg": 8.0,
                                "height": 1.16, "x_le": 3.99, "inverted": True}]})
    p.add("setups", {"name": "Handling circuit lap", "type": "vehicle.lapsim", "vehicle": veh["id"], "environment": env["id"],
                     "track": "handling"})
    p.add("setups", {"name": "Straight-line performance", "type": "vehicle.performance", "vehicle": veh["id"], "environment": env["id"]})
    p.add("setups", {"name": "Front suspension kinematics", "type": "vehicle.kinematics", "vehicle": veh["id"],
                     "params": {"axle": "front", "travel_mm": 80.0, "steer_mm": 40.0}})
    p.add("setups", {"name": "Brake temperatures, 5 laps", "type": "vehicle.brakes", "vehicle": veh["id"], "environment": env["id"],
                     "track": "handling", "params": {"laps": 5}})
    _note(p, "About this example",
          "A generic GT-style concept car (original parametric geometry). Start with the lap and kinematics setups (seconds), "
          "then the rear wing (VLM, under a second). For drag and downforce numbers use the RANS setup (needs OpenFOAM). The "
          "LBM setup is experimental: it shows the flow, wake and pressure field, but its forces on ground vehicles are not "
          "validated yet. Aero results can feed the lap simulation through its 'Aero coefficients from run' "
          "parameter. The vehicle parameters are representative values, not measurements of a real car.")


# --------------------------------------------------------------------------- Ahmed body
def _ahmed(p: Project) -> None:
    from ..geometry import primitives as P

    body = P.ahmed_body(25.0)
    m = p.add_model_meshes("Ahmed body, 25° slant", [("ahmed_body", body)], role_hints={"ahmed_body": "body"})
    env = p.add("environments", {
        "name": "Wind tunnel, 40 m/s", "air": {"temperature_c": 20.0, "pressure_pa": 101325.0},
        "ground": {"type": "moving"},
        "instances": [{"id": "ahmed", "name": "Ahmed body", "model": m["id"], "pose": {"position": [0, 0, 0]}}]})
    p.add("setups", {"name": "Ahmed 25°, LBM", "type": "aero.lbm", "environment": env["id"], "subject": "ahmed", "preset": "standard",
                     "params": {"speed_kmh": 144.0, "rotating_wheels": False, "ref_area_m2": 0.112}})
    p.add("setups", {"name": "Ahmed 25°, RANS k-ω SST", "type": "aero.openfoam", "environment": env["id"], "subject": "ahmed",
                     "preset": "standard", "params": {"speed_kmh": 144.0, "rotating_wheels": False, "ref_area_m2": 0.112}})
    _note(p, "Validation reference",
          "Ahmed, Ramm and Faltin (1984), SAE 840300: the 25° slant body has a measured drag coefficient of about 0.285 at "
          "Re = 4.3 million (length-based, 40 m/s), with frontal area 0.112 m². Lienhart and Becker (2003) give detailed wake "
          "data. The model here omits the four support stilts, which the experiment's quoted Cd also excludes. Compare each "
          "setup's Cd with 0.285; RANS models typically land within about 5-15% for this slant, which sits at the edge of "
          "flow reattachment and is known to be hard to predict. Measured with this version on 4 cores: the RANS setup "
          "gives Cd 0.262 at the Preview preset (-8%, about a minute) and 0.245 at Standard (-14%, about 7 minutes).")


# --------------------------------------------------------------------------- drafting
def _drafting(p: Project) -> None:
    from ..geometry import primitives as P

    car = P.concept_car()
    m = p.add_model_meshes("Concept GT", [(c.name, c) for c in car])
    gap = 0.75 * 4.5
    env = p.add("environments", {
        "name": "Two cars in line, 0.75 car-length gap", "air": {"temperature_c": 20.0}, "ground": {"type": "moving"},
        "instances": [{"id": "lead", "name": "Leading car", "model": m["id"], "pose": {"position": [0, 0, 0]}},
                      {"id": "follow", "name": "Following car", "model": m["id"], "pose": {"position": [4.5 + gap, 0, 0]}}]})
    solo = p.add("environments", {
        "name": "Single car", "air": {"temperature_c": 20.0}, "ground": {"type": "moving"},
        "instances": [{"id": "follow", "name": "Car alone", "model": m["id"], "pose": {"position": [0, 0, 0]}}]})
    common = {"type": "aero.lbm", "preset": "standard", "params": {"speed_kmh": 160.0, "downstream": 2.0}}
    follow = p.add("setups", {"name": "Following car (in the wake)", "environment": env["id"], "subject": "follow", **common})
    p.add("setups", {"name": "Leading car (being followed)", "environment": env["id"], "subject": "lead", **common})
    p.add("setups", {"name": "Car alone (reference)", "environment": solo["id"], "subject": "follow", **common})
    p.add("studies", {"name": "Following gap sweep", "setup": follow["id"], "method": "sweep",
                      "parameters": [{"name": "follow_x", "low": 6.0, "high": 14.0, "unit": "m", "baseline": 4.5 + gap,
                                      "target": "environment.instances.follow.pose.position.0"}],
                      "method_options": {"parameter": "follow_x", "values": [6.75, 7.9, 9.0, 11.25, 13.5]},
                      "objectives": [{"name": "drag_N", "direction": "min", "unit": "N"},
                                     {"name": "downforce_N", "direction": "max", "unit": "N"}],
                      "budget": {"max_evaluations": 5}})
    _note(p, "About this example",
          "Drafting and dirty air: compare the following car's wake exposure, drag and downforce with the car-alone reference. "
          "These setups use the experimental LBM solver, so read the forces as trends, not absolute values. Both cars use "
          "the same model, so updating it updates both. The sweep study moves the following car to see how the loss of "
          "downforce and the drag reduction change with the gap.")


# --------------------------------------------------------------------------- structural beam
def _beam(p: Project) -> None:
    from ..geometry import primitives as P

    L, b, h = 1.0, 0.05, 0.10
    beam = P.cantilever_box(L, b, h)
    m = p.add_model_meshes("Box beam 1000 x 50 x 100 mm", [("beam", beam)], materials={"beam": "steel_s355"})
    root = {"kind": "plane", "point": [0, 0, 0], "normal": [1, 0, 0], "tol": 1e-4, "label": "Root face (x = 0)"}
    tip = {"kind": "plane", "point": [L, 0, 0], "normal": [1, 0, 0], "tol": 1e-4, "label": "Tip face (x = 1 m)"}
    mesh = {"element_size": 0.02}
    p.add("setups", {"name": "Tip load 1 kN", "type": "structural.static", "model": m["id"], "preset": "standard", "params": mesh,
                     "supports": [{"name": "Fixed root", "selection": root}],
                     "loads": [{"name": "Tip load", "type": "force", "selection": tip, "value": [0, 0, -1000.0]}]})
    p.add("setups", {"name": "Natural frequencies", "type": "structural.modal", "model": m["id"], "preset": "standard",
                     "params": {**mesh, "n_modes": 6}, "supports": [{"name": "Fixed root", "selection": root}]})
    p.add("setups", {"name": "Column buckling (axial load)", "type": "structural.buckling", "model": m["id"], "preset": "standard",
                     "params": {**mesh, "n_modes": 3}, "supports": [{"name": "Fixed root", "selection": root}],
                     "loads": [{"name": "Axial compression", "type": "force", "selection": tip, "value": [-1000.0, 0, 0]}]})
    E, I = 210e9, b * h ** 3 / 12
    _note(p, "Hand-calculation check",
          f"Cantilever, steel S355 (E = 210 GPa), 1 kN at the tip: Euler-Bernoulli deflection PL³/3EI = "
          f"{1000 * L ** 3 / (3 * E * I) * 1e3:.3f} mm (shear adds about 1% here), root bending stress = PLc/I = "
          f"{1000 * L * h / 2 / I / 1e6:.1f} MPa. First bending mode about the weak axis: "
          f"{1.875 ** 2 / (2 * 3.14159) * (E * (h * b ** 3 / 12) / (7850 * b * h * L ** 4)) ** 0.5:.1f} Hz. "
          "Use these to check the FEM results; the mesh converges toward them as the element size drops.")


# --------------------------------------------------------------------------- brake disc thermal
def _disc(p: Project) -> None:
    from ..geometry import primitives as P

    r_out, r_in, t = 0.19, 0.115, 0.034  # 380 x 34 mm ventilated-size disc (modelled solid), hat to a 60 mm bore
    wall, hat_depth = 0.006, 0.045
    profile = [(0.03, -t / 2 - hat_depth), (r_in, -t / 2 - hat_depth), (r_in, -t / 2), (r_out, -t / 2), (r_out, t / 2),
               (r_in - wall, t / 2), (r_in - wall, -t / 2 - hat_depth + wall), (0.03, -t / 2 - hat_depth + wall)]
    disc = P.revolve(profile, segments=96, axis="y", name="disc")
    m = p.add_model_meshes("Brake disc 380 x 34 mm", [("disc", disc)], materials={"disc": "iron_grey_c30"})
    outboard = {"kind": "plane", "point": [0, t / 2, 0], "normal": [0, 1, 0], "tol": 1e-4, "label": "Outboard friction face"}
    inboard = {"kind": "box", "min": [-1, -t / 2 - 1e-4, -1], "max": [1, -t / 2 + 1e-4, 1], "label": "Inboard friction face"}
    all_faces = {"kind": "all", "label": "All exposed faces"}
    # one front disc's share of a 200-0 km/h stop at constant deceleration (~1.6 g, 3.5 s): power falls linearly with speed,
    # so the peak is twice the mean
    energy = 0.5 * 1380 * (200 / 3.6) ** 2 * 0.62 / 2 * 0.9  # 90% of the heat goes into the disc, the rest to the pads
    power = 2 * energy / 3.5
    p.add("setups", {"name": "Hard stop from 200 km/h, then cool", "type": "thermal.conduction", "model": m["id"],
                     "preset": "standard", "params": {"mode": "transient", "end_time_s": 120.0, "initial_temperature_c": 60.0,
                                                      "element_size": 0.006, "element_order": 1},
                     "thermal_bcs": [
                         {"name": "Braking heat, outboard", "type": "flux", "selection": outboard, "power": float(power / 2),
                          "curve": [[0.0, 1.0], [3.5, 0.0], [1e6, 0.0]]},
                         {"name": "Braking heat, inboard", "type": "flux", "selection": inboard, "power": float(power / 2),
                          "curve": [[0.0, 1.0], [3.5, 0.0], [1e6, 0.0]]},
                         {"name": "Air cooling", "type": "convection", "selection": all_faces, "h": 60.0, "t_inf": 25.0},
                         {"name": "Radiation", "type": "radiation", "selection": all_faces, "emissivity": 0.55, "t_amb": 25.0}],
                     "probes": {"Friction face": [0, t / 2, 0.15], "Ring mid-plane": [0, 0, 0.15], "Hat": [0, -t / 2 - hat_depth, 0.07]}})
    _note(p, "About this example",
          f"One front disc (380 x 34 mm, grey iron) absorbing its share of a 200-0 km/h stop ({energy / 1000:.0f} kJ over 3.5 s, peak {power / 1000:.0f} kW "
          "falling linearly with speed; brake bias and mass of the Concept GT), then cooling by convection (h = 60 W/m²K, a typical moving-car value) and radiation. "
          "The disc is modelled solid (no vanes), so it cools more slowly than a ventilated disc. For lap-by-lap disc temperatures use the "
          "'Brake temperatures' setup of the Concept GT example; this one resolves the temperature through the disc.")


# --------------------------------------------------------------------------- tube frame
def space_frame() -> dict:
    """A generic box space frame, 2.4 m long, 0.7 m wide and 0.4 m tall in five bays: lower and upper rails, cross
    tubes, uprights and diagonals in every side, floor and roof bay. x along the car from the front (x = 0), y to the
    right, z up; metres. Main tubes 25.4 x 1.65 mm, bracing 25.4 x 1.24 mm, 4130 steel."""
    xs = [0.0, 0.6, 1.2, 1.8, 2.4]
    joints = []
    for i, x in enumerate(xs):
        for side, y in (("L", -0.35), ("R", 0.35)):
            for lvl, z in (("low", 0.10), ("up", 0.50)):
                joints.append({"name": f"{side}{lvl}{i}", "x": x, "y": y, "z": z})
    main = {"od": 0.0254, "wall": 0.00165, "material": "steel_4130_n"}
    brace = {"od": 0.0254, "wall": 0.00124, "material": "steel_4130_n"}
    tubes = []

    def tube(a, b, sec, group):
        tubes.append({"name": f"{a}-{b}", "a": a, "b": b, **sec, "group": group})
    for i in range(len(xs)):
        for lvl in ("low", "up"):
            tube(f"L{lvl}{i}", f"R{lvl}{i}", main, "Cross tubes")
        for side in "LR":
            tube(f"{side}low{i}", f"{side}up{i}", main, "Uprights")
    for i in range(len(xs) - 1):
        for side in "LR":
            for lvl in ("low", "up"):
                tube(f"{side}{lvl}{i}", f"{side}{lvl}{i + 1}", main, "Rails")
            tube(f"{side}low{i}", f"{side}up{i + 1}", brace, "Side diagonals")
        for lvl in ("low", "up"):
            tube(f"L{lvl}{i}", f"R{lvl}{i + 1}", brace, "Floor diagonals" if lvl == "low" else "Roof diagonals")
    g3 = 3 * 9.81
    return {"joints": joints, "tubes": tubes,
            "supports": [{"joint": j, "dofs": [1, 1, 1, 0, 0, 0]} for j in ("Llow0", "Rlow0", "Llow4", "Rlow4")],
            "loads": [{"joint": j, "force": [0.0, 0.0, -80 * g3 / 2], "moment": [0, 0, 0]} for j in ("Llow2", "Rlow2")]
            + [{"joint": j, "force": [0.0, 0.0, -150 * g3 / 4], "moment": [0, 0, 0]} for j in ("Llow3", "Rlow3", "Llow4", "Rlow4")],
            "torsion_test": {"front_left": "Llow0", "front_right": "Rlow0", "rear_left": "Llow4", "rear_right": "Rlow4",
                             "torque_Nm": 1000.0}}


def _tube_frame(p: Project) -> None:
    p.add("setups", {"name": "Space frame: 3 g vertical and torsion test", "type": "structural.frame", "preset": "standard",
                     "frame": space_frame()})
    _note(p, "About this frame",
          "A generic five-bay box space frame (2.4 x 0.7 x 0.4 m) in 4130 tube, held by pins at the four lower corners. "
          "The load case is a 80 kg driver and a 150 kg engine at 3 g vertical. The torsion test twists the front corners "
          "with 1000 N·m while the rear corners hold. Results list every tube; colour the 3D view by safety factor, "
          "buckling factor or share of the twist to find the tubes that matter. Export the joints and tubes as CSV to "
          "start your own frame from it.")


EXAMPLES: dict[str, dict] = {
    "concept-gt": {"title": "Concept GT: aero, lap and suspension", "category": "vehicle",
                   "description": "A generic GT car with setups for LBM and RANS aero, a rear-wing VLM, a lap simulation, "
                                  "straight-line performance, suspension kinematics and brake temperatures.",
                   "build": _concept_gt},
    "ahmed-body": {"title": "Ahmed body validation", "category": "validation",
                   "description": "The standard automotive CFD reference body (25° slant) with LBM and RANS setups and the "
                                  "experimental drag coefficient to compare against.",
                   "build": _ahmed},
    "drafting": {"title": "Drafting and dirty air", "category": "aero",
                 "description": "Two cars in line: drag reduction and downforce loss when following, with a gap sweep.",
                 "build": _drafting},
    "beam": {"title": "Cantilever beam: stress, modes, buckling", "category": "structural",
             "description": "A steel box beam with static, modal and buckling setups and hand calculations to check against.",
             "build": _beam},
    "tube-frame": {"title": "Tube-frame chassis: stress, buckling, torsion", "category": "structural",
                   "description": "A five-bay space frame in 4130 tube with a 3 g load case and the chassis torsion test, "
                                  "results per tube.",
                   "build": _tube_frame},
    "brake-disc": {"title": "Brake disc: hard stop and cool-down", "category": "thermal",
                   "description": "Transient conduction, convection and radiation in a cast-iron disc after a 200-0 km/h stop.",
                   "build": _disc},
}


def create_example(eid: str, folder: str, name: str | None = None) -> str:
    """Create the example project in folder; returns its path. Picks a free name if one exists."""
    if eid not in EXAMPLES:
        raise LookupError(f"unknown example {eid}")
    ex = EXAMPLES[eid]
    os.makedirs(folder, exist_ok=True)
    base = name or ex["title"].split(":")[0]
    nm, k = base, 1
    while True:
        try:
            p = Project.create(folder, nm, ex["description"])
            break
        except FileExistsError:
            k += 1
            nm = f"{base} {k}"
    try:
        ex["build"](p)
        p.data["example"] = eid
        p.commit(f"Created from example '{ex['title']}'")
        p.save()
        return p.path
    finally:
        p.close()
