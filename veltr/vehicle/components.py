"""Vehicle components: what the parts of an imported car are, their settings, and the vehicle built from them.

A component groups any number of a model's parts (a wheel can be tyre, rim, spokes and bolts) under a kind
(wheel, brake caliper, engine, gearbox, seat ...) and, where it matters, a position (FL, FR, RL, RR; front or
rear axle; seat). Each kind lists only settings that change something in the vehicle definition, and says
what. A component may also have no geometry (an engine that is not modelled), with its mass and position
entered.

``build_vehicle`` turns components into vehicle values:

* the vehicle frame from the wheel centres (x rearward, y to the right, z up, ground under the tyres), so
  the model does not have to be placed first;
* mass and centre of gravity from component masses (solid volume or shell area times the material density,
  or entered), plus, when the kerb mass is known, the unassigned remainder at the body; occupants and fuel;
* wheelbase, tracks and tyre radii from the wheels; unsprung mass per corner;
* wheel rates from springs and motion ratios; anti-roll bars; brake torque and balance from calipers and
  discs; the powertrain from the engine or motors, gearbox and differentials; steering ratio.

Every derived value is reported with where it came from. Values the components do not cover are left as
they are in the vehicle (or its template).
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

import numpy as np

RPM_TO_RADS = 2 * np.pi / 60

CORNERS = ("FL", "FR", "RL", "RR")
AXLES = ("front", "rear")
SEATS = ("driver", "front_passenger", "rear_left", "rear_centre", "rear_right", "other")
POSITION_LABELS = {"FL": "front left", "FR": "front right", "RL": "rear left", "RR": "rear right", "front": "front", "rear": "rear",
                   "driver": "driver", "front_passenger": "front passenger", "rear_left": "rear left", "rear_centre": "rear centre",
                   "rear_right": "rear right", "other": "other"}
SHORT_POS = {"FL": "FL", "FR": "FR", "RL": "RL", "RR": "RR", "front": "front", "rear": "rear", "driver": "driver",
             "front_passenger": "passenger", "rear_left": "rear left", "rear_centre": "rear centre", "rear_right": "rear right",
             "other": "other"}

OCCUPANT_KG = 75.0  # EU mass in running order counts a 75 kg driver (68 kg plus 7 kg luggage), Regulation (EU) 1230/2012
FUEL_DENSITY = {"petrol": 0.745, "diesel": 0.835, "e85": 0.785}  # kg/L at 15 C, mid-range of EN 228 / EN 590 / EN 15293


@dataclass
class Setting:
    key: str
    label: str
    default: object = None
    unit: str = ""
    kind: str = "float"  # float | int | bool | choice | text
    min: float | None = None
    max: float | None = None
    choices: tuple = ()
    choice_labels: tuple = ()
    help: str = ""
    optional: bool = False  # empty means "not set" (the vehicle keeps its value)
    show_if: dict | None = None  # {other setting: [values]}: only relevant then


@dataclass
class Kind:
    id: str
    label: str
    short: str
    category: str
    positions: tuple = ()
    role: str | None = None  # part role used by the aero and render code
    unsprung: float = 0.0  # share of the mass that moves with the wheel
    structure: bool = False  # bodywork: holds the unassigned remainder of the mass
    settings: list = field(default_factory=list)
    description: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        d["position_labels"] = [POSITION_LABELS[p] for p in self.positions]
        return d


def _S(*a, **k) -> Setting:
    return Setting(*a, **k)


ENGINE_SETTINGS = [
    _S("cylinders", "Cylinders", 4, kind="int", min=1, max=16, help="Sets the firing frequency for engine sound."),
    _S("displacement_l", "Displacement", 2.0, "L", min=0.05, max=10, help="Sets the size of the exhaust pulses in the engine sound model."),
    _S("curve", "Torque curve from", "peaks", kind="choice", choices=("peaks", "table"),
       choice_labels=("Peak torque and peak power", "A torque table"),
       help="From peaks: torque is linear between idle, peak torque, peak power and the rev limit (an assumed shape). "
            "A table from a dyno run is more accurate."),
    _S("peak_torque_nm", "Peak torque", 380.0, "N·m", min=1),
    _S("peak_torque_rpm", "Peak torque at", 4500.0, "rpm", min=100),
    _S("peak_power_kw", "Peak power", 250.0, "kW", min=1),
    _S("peak_power_rpm", "Peak power at", 6500.0, "rpm", min=100),
    _S("torque_table", "Torque table (rpm:N·m)", "1000:220, 2000:300, 3000:350, 4000:380, 5000:390, 6000:375, 7000:340",
       kind="text", help="Full-load torque at the crank."),
    _S("idle_rpm", "Idle speed", 900.0, "rpm", min=100),
    _S("redline_rpm", "Rev limit", 7000.0, "rpm", min=500),
    _S("engine_braking_nm", "Engine braking (closed throttle)", 25.0, "N·m", min=0),
    _S("inertia_kgm2", "Crank and flywheel inertia", 0.20, "kg·m²", min=0.001, max=5),
]
MOTOR_SETTINGS = [
    _S("peak_torque_nm", "Peak torque", 400.0, "N·m", min=1),
    _S("peak_power_kw", "Peak power", 250.0, "kW", min=1),
    _S("max_rpm", "Maximum speed", 16000.0, "rpm", min=100),
    _S("regen_power_kw", "Regenerative braking power", 120.0, "kW", min=0),
    _S("efficiency_pct", "Motor and inverter efficiency", 92.0, "%", min=10, max=100),
]

KINDS: list[Kind] = [
    # wheels and brakes
    Kind("wheel", "Wheel and tyre", "Wheel", "Wheels and brakes", CORNERS, role="wheel", unsprung=1.0, settings=[
        _S("size_from", "Tyre size from", "geometry", kind="choice", choices=("geometry", "tyre_size"),
           choice_labels=("The model (outer diameter)", "The tyre size below"), help="Sets the tyre radius, wheelbase and ride height."),
        _S("tyre_width_mm", "Tyre width", 245.0, "mm", min=80, max=500),
        _S("aspect_pct", "Aspect ratio", 40.0, "%", min=15, max=100),
        _S("rim_in", "Rim diameter", 18.0, "in", min=10, max=26),
        _S("tyre_model", "Tyre model", "keep", kind="choice", choices=("keep", "passenger", "slick"),
           choice_labels=("Keep the vehicle's tyre data", "Road tyre (representative)", "Racing slick (illustrative)"),
           help="Grip and stiffness coefficients. Representative sets, not data for a real tyre."),
    ], description="Tyre, rim, spokes and wheel bolts. Sets tyre size, wheelbase and tracks."),
    Kind("brake_disc", "Brake disc", "Brake disc", "Wheels and brakes", CORNERS, role="brake", unsprung=1.0, settings=[
        _S("diameter_mm", "Outer diameter", None, "mm", min=100, max=600, optional=True,
           help="Empty: measured from the model. Sets the braking radius with the caliper."),
    ], description="Disc or rotor."),
    Kind("brake_caliper", "Brake caliper", "Brake caliper", "Wheels and brakes", CORNERS, role="brake", unsprung=1.0, settings=[
        _S("caliper_type", "Caliper type", "opposed", kind="choice", choices=("opposed", "floating"),
           choice_labels=("Fixed, opposed pistons", "Floating (pistons on one side)")),
        _S("pistons", "Pistons in total", 4, kind="int", min=1, max=12),
        _S("piston_diameter_mm", "Piston diameter", 38.0, "mm", min=10, max=80),
        _S("pad_mu", "Pad friction coefficient", 0.40, "", min=0.1, max=0.8, help="Typical road pads 0.35-0.45, race pads up to 0.6."),
        _S("pad_height_mm", "Pad radial height", 50.0, "mm", min=10, max=120,
           help="Braking radius = disc radius minus half the pad height."),
    ], description="Sets brake torque and front/rear balance with the disc and the line pressure."),
    Kind("upright", "Hub and upright", "Upright", "Wheels and brakes", CORNERS, unsprung=1.0, description="Knuckle, hub and bearing."),
    # suspension
    Kind("spring", "Spring and damper", "Spring", "Suspension", CORNERS, unsprung=0.5, settings=[
        _S("spring_rate_n_mm", "Spring rate", 35.0, "N/mm", min=1, max=2000),
        _S("motion_ratio", "Motion ratio (spring / wheel travel)", 0.9, "", min=0.2, max=1.5,
           help="Wheel rate = spring rate x motion ratio squared."),
        _S("damping_ratio", "Damping ratio", None, "", min=0.05, max=2, optional=True,
           help="Fraction of critical damping. Empty: keep the vehicle's value."),
    ], description="Coil-over or separate spring and damper. Sets the wheel rate."),
    Kind("link", "Suspension arm or link", "Arm", "Suspension", CORNERS, unsprung=0.5, description="Wishbones, links, tie rods."),
    Kind("anti_roll_bar", "Anti-roll bar", "Anti-roll bar", "Suspension", AXLES, settings=[
        _S("stiffness_nm_deg", "Roll stiffness at the wheels", 600.0, "N·m/°", min=0, max=20000),
    ], description="Adds roll stiffness at its axle."),
    Kind("driveshaft", "Driveshaft", "Driveshaft", "Suspension", CORNERS, unsprung=0.5, description="Half shaft to a wheel."),
    # powertrain
    Kind("engine", "Engine", "Engine", "Powertrain", settings=ENGINE_SETTINGS, description="Combustion engine: torque curve and rev range."),
    Kind("motor", "Electric motor", "Motor", "Powertrain", AXLES, settings=MOTOR_SETTINGS,
         description="Driving the front or rear axle. Two motors make the car all-wheel drive."),
    Kind("gearbox", "Gearbox", "Gearbox", "Powertrain", settings=[
        _S("gearbox_type", "Type", "manual", kind="choice", choices=("manual", "automatic", "dual_clutch", "single_speed"),
           choice_labels=("Manual", "Automatic", "Dual clutch", "Single speed")),
        _S("gear_ratios", "Gear ratios", "3.10, 2.10, 1.60, 1.28, 1.05, 0.87", kind="text", help="First gear first, separated by commas."),
        _S("shift_time_s", "Shift time (no drive)", 0.15, "s", min=0, max=2),
        _S("efficiency_pct", "Driveline efficiency", 92.0, "%", min=50, max=100, help="Gearbox and final drive together."),
    ], description="Gear ratios and shift time."),
    Kind("differential", "Differential and final drive", "Differential", "Powertrain", AXLES, settings=[
        _S("final_drive", "Final drive ratio", 3.9, ":1", min=0.5, max=20),
        _S("diff_type", "Type", "open", kind="choice", choices=("open", "lsd", "locked"), choice_labels=("Open", "Limited slip", "Locked")),
        _S("lsd_preload_nm", "Limited-slip preload", 50.0, "N·m", min=0),
    ], description="Which axle is driven, and the final drive. Front and rear make it all-wheel drive."),
    Kind("fuel_tank", "Fuel tank", "Fuel tank", "Powertrain", settings=[
        _S("capacity_l", "Capacity", 55.0, "L", min=1, max=500),
        _S("fill_pct", "Fill level", 90.0, "%", min=0, max=100, help="EU mass in running order assumes 90% full."),
        _S("fuel", "Fuel", "petrol", kind="choice", choices=("petrol", "diesel", "e85"), choice_labels=("Petrol", "Diesel", "E85")),
    ], description="Adds the fuel mass at the tank."),
    Kind("battery", "Battery pack", "Battery", "Powertrain", settings=[
        _S("capacity_kwh", "Usable capacity", 75.0, "kWh", min=1, max=500, help="Shown in the statistics."),
    ], description="Traction battery."),
    Kind("exhaust", "Exhaust", "Exhaust", "Powertrain"),
    Kind("radiator", "Radiator or heat exchanger", "Radiator", "Powertrain", role="radiator",
         description="Becomes a porous zone in aero runs."),
    # body
    Kind("body", "Body panels", "Body", "Body", role="body", structure=True),
    Kind("chassis", "Chassis or frame", "Chassis", "Body", structure=True),
    Kind("door", "Door or closure", "Door", "Body", role="body", structure=True),
    Kind("glass", "Glass", "Glass", "Body", role="glass", structure=True),
    Kind("light", "Light", "Light", "Body", role="body", structure=True),
    Kind("wing", "Wing or spoiler", "Wing", "Body", role="wing", structure=True),
    Kind("splitter", "Splitter", "Splitter", "Body", role="splitter", structure=True),
    Kind("diffuser", "Diffuser", "Diffuser", "Body", role="diffuser", structure=True),
    Kind("underbody", "Floor and underbody", "Floor", "Body", role="underbody", structure=True),
    # interior
    Kind("seat", "Seat", "Seat", "Interior", SEATS, settings=[
        _S("occupied", "Occupied", True, kind="bool"),
        _S("occupant_kg", "Occupant mass", OCCUPANT_KG, "kg", min=0, max=200, help="75 kg is the EU driver mass for type approval."),
    ], description="An occupied seat adds the occupant's mass there."),
    Kind("steering", "Steering wheel and column", "Steering", "Interior", settings=[
        _S("steering_ratio", "Steering ratio", 14.0, ":1", min=1, max=40, optional=True),
        _S("max_steer_deg", "Maximum road-wheel angle", 32.0, "°", min=1, max=80, optional=True),
    ], description="Sets the steering ratio."),
    Kind("interior", "Interior trim", "Interior", "Interior"),
    Kind("ballast", "Ballast", "Ballast", "Other"),
    Kind("other", "Other", "Other", "Other", description="Counts for mass and centre of gravity only."),
]
KIND = {k.id: k for k in KINDS}


def _show_if(kind: str, keys: tuple, cond: dict) -> None:
    for st in KIND[kind].settings:
        if st.key in keys:
            st.show_if = cond


_show_if("engine", ("peak_torque_nm", "peak_torque_rpm", "peak_power_kw", "peak_power_rpm"), {"curve": ["peaks"]})
_show_if("engine", ("torque_table",), {"curve": ["table"]})
_show_if("wheel", ("tyre_width_mm", "aspect_pct", "rim_in"), {"size_from": ["tyre_size"]})
_show_if("differential", ("lsd_preload_nm",), {"diff_type": ["lsd"]})
_show_if("seat", ("occupant_kg",), {"occupied": [True]})
MASS_SOURCES = ("auto", "solid", "shell", "entered")


def catalogue() -> dict:
    cats: list[str] = []
    for k in KINDS:
        if k.category not in cats:
            cats.append(k.category)
    return {"categories": cats, "kinds": [k.to_dict() for k in KINDS], "mass_sources": list(MASS_SOURCES),
            "occupant_kg": OCCUPANT_KG}


def default_settings(kind: str, position: str | None = None) -> dict:
    k = KIND[kind]
    out = {s.key: s.default for s in k.settings}
    if kind == "seat":
        out["occupied"] = position == "driver"
    return out


def default_name(kind: str, position: str | None) -> str:
    k = KIND[kind]
    return f"{k.short} {SHORT_POS.get(position, position)}" if position else k.short


def clean_settings(kind: str, patch: dict) -> dict:
    """Validate and coerce a settings patch for ``kind``. Unknown keys are refused."""
    k = KIND[kind]
    spec = {s.key: s for s in k.settings}
    bad = set(patch) - set(spec)
    if bad:
        raise ValueError(f"{k.label} has no setting {', '.join(sorted(bad))}")
    out = {}
    for key, v in patch.items():
        s = spec[key]
        if v is None or v == "":
            if not s.optional:
                raise ValueError(f"{s.label} needs a value")
            out[key] = None
            continue
        if s.kind in ("float", "int"):
            try:
                x = float(v)
            except (TypeError, ValueError):
                raise ValueError(f"{s.label} must be a number") from None
            if not np.isfinite(x):
                raise ValueError(f"{s.label} must be a number")
            if s.min is not None and x < s.min or s.max is not None and x > s.max:
                raise ValueError(f"{s.label} must be between {s.min:g} and {s.max:g} {s.unit}".rstrip())
            out[key] = int(round(x)) if s.kind == "int" else x
        elif s.kind == "bool":
            out[key] = bool(v)
        elif s.kind == "choice":
            if v not in s.choices:
                raise ValueError(f"{s.label}: choose one of {', '.join(s.choices)}")
            out[key] = v
        else:
            out[key] = str(v)
            if key == "gear_ratios":
                parse_ratios(out[key])
            if key == "torque_table":
                parse_table(out[key])
    return out


def parse_ratios(text: str) -> list[float]:
    vals = [float(x) for x in re.split(r"[,;\s]+", text.strip()) if x]
    if not vals or any(not np.isfinite(x) or x <= 0 for x in vals):
        raise ValueError("gear ratios must be positive numbers, first gear first")
    return vals


def parse_table(text: str) -> tuple[list[float], list[float]]:
    pts = []
    for item in re.split(r"[,;]+", text.strip()):
        if not item.strip():
            continue
        a = item.split(":")
        if len(a) != 2:
            raise ValueError(f"torque table entry {item.strip()!r} should be rpm:torque")
        pts.append((float(a[0]), float(a[1])))
    pts.sort()
    if len(pts) < 2 or len({p[0] for p in pts}) != len(pts):
        raise ValueError("the torque table needs at least two points at different engine speeds")
    if any(t < 0 for _, t in pts):
        raise ValueError("torque values cannot be negative")
    return [p[0] for p in pts], [p[1] for p in pts]


def engine_curve(s: dict) -> tuple[list[float], list[float], list[str]]:
    """Full-load torque curve (rpm, N·m) from engine settings, and notes about it."""
    notes = []
    idle, red = float(s["idle_rpm"]), float(s["redline_rpm"])
    if red <= idle:
        raise ValueError("the rev limit must be above idle speed")
    if s.get("curve") == "table":
        rpm, tq = parse_table(s["torque_table"])
        return rpm, tq, ["Torque from your table."]
    tq_pk, n_tq = float(s["peak_torque_nm"]), float(s["peak_torque_rpm"])
    p_pk, n_p = float(s["peak_power_kw"]) * 1e3, float(s["peak_power_rpm"])
    if not idle < n_tq <= n_p <= red:
        raise ValueError("engine speeds must be in order: idle < peak torque <= peak power <= rev limit")
    t_p = p_pk / (n_p * RPM_TO_RADS)
    if t_p > tq_pk * 1.0001:
        raise ValueError(f"{p_pk / 1e3:.0f} kW at {n_p:.0f} rpm needs {t_p:.0f} N·m, more than the peak torque of {tq_pk:.0f} N·m: "
                         "check the peak values")
    rpm = [idle, 0.5 * (idle + n_tq), n_tq]
    tq = [0.6 * tq_pk, 0.9 * tq_pk, tq_pk]
    if n_p > n_tq:
        rpm.append(n_p)
        tq.append(t_p)
    if red > rpm[-1]:
        rpm.append(red)
        tq.append(0.92 * t_p * n_p / red)  # power 8% below peak at the limiter
    notes.append("Torque curve shaped from the peak values (linear between idle, peak torque, peak power and the rev limit; "
                 "60% of peak torque at idle). Enter a dyno table for accuracy.")
    return rpm, tq, notes


def tyre_diameter(s: dict) -> float:
    """Outer diameter (m) from a metric tyre size: rim + 2 x width x aspect."""
    return float(s["rim_in"]) * 0.0254 + 2 * float(s["tyre_width_mm"]) / 1000 * float(s["aspect_pct"]) / 100


def caliper_torque(s: dict, disc_d: float, pressure_pa: float) -> float:
    """Brake torque (N·m) of one caliper: line pressure x clamping piston area x 2 faces x pad friction x radius."""
    a_piston = np.pi / 4 * (float(s["piston_diameter_mm"]) / 1000) ** 2
    n = int(s["pistons"])
    clamp_area = (n / 2 if s.get("caliper_type", "opposed") == "opposed" else n) * a_piston
    r_eff = disc_d / 2 - float(s["pad_height_mm"]) / 2000
    if r_eff <= 0:
        raise ValueError("the pad is taller than the disc radius")
    return float(pressure_pa * clamp_area * 2 * float(s["pad_mu"]) * r_eff)


# ------------------------------------------------------------------ frame
@dataclass
class Frame:
    origin: np.ndarray  # front axle centre, on the ground
    ex: np.ndarray  # rearward
    ey: np.ndarray  # to the driver's right
    ez: np.ndarray  # up

    def to(self, p) -> np.ndarray:
        d = np.asarray(p, float) - self.origin
        return np.stack([d @ self.ex, d @ self.ey, d @ self.ez], axis=-1)

    def back(self, q) -> np.ndarray:
        q = np.asarray(q, float)
        return self.origin + q[..., :1] * self.ex + q[..., 1:2] * self.ey + q[..., 2:3] * self.ez


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else None


def frame_from_wheels(wheels: dict) -> tuple[Frame | None, dict, list[str]]:
    """Vehicle frame from wheel centres {pos: (centre, points)}. Needs a front and a rear wheel."""
    warn: list[str] = []
    front = [wheels[p][0] for p in ("FL", "FR") if p in wheels]
    rear = [wheels[p][0] for p in ("RL", "RR") if p in wheels]
    if not front or not rear:
        return None, {}, ["Assign at least one front and one rear wheel to measure the wheelbase and the weight distribution."]
    fm, rm = np.mean(front, 0), np.mean(rear, 0)
    ex = _unit(rm - fm)
    if ex is None:
        return None, {}, ["The front and rear wheels are in the same place: check the wheel positions."]
    lat = [wheels[r][0] - wheels[l][0] for l, r in (("FL", "FR"), ("RL", "RR")) if l in wheels and r in wheels]
    ey = None
    if lat:
        v = np.mean(lat, 0)
        ey = _unit(v - (v @ ex) * ex)
    if ey is None:
        warn.append("No left and right wheel on the same axle: the model's z axis is taken as up.")
        ey = _unit(np.cross([0.0, 0.0, 1.0], ex))
        if ey is None:
            return None, {}, ["Cannot tell up from the wheels: assign a left and a right wheel."]
    ez = np.cross(ex, ey)
    if ez[2] < -0.5:
        warn.append("Left and right wheels look swapped (or the model is upside down): taking up as +z. Check the wheel positions.")
        ey = -ey
        ez = np.cross(ex, ey)
    radii = {}
    for p, (c, pts) in wheels.items():
        if pts is None or not len(pts):
            continue
        d = np.asarray(pts) - c
        radii[p] = 0.5 * max(np.ptp(d @ ex), np.ptp(d @ ez))
    ground = np.mean([wheels[p][0] @ ez - radii[p] for p in radii]) if radii else min(c @ ez for c, _ in wheels.values())
    origin = fm + (ground - fm @ ez) * ez
    fr = Frame(origin, ex, ey, ez)
    info = {"wheelbase": float((rm - fm) @ ex), "radii": radii}
    for axle, (l, r) in (("front", ("FL", "FR")), ("rear", ("RL", "RR"))):
        if l in wheels and r in wheels:
            info[f"track_{axle}"] = float(abs((wheels[r][0] - wheels[l][0]) @ ey))
    return fr, info, warn


# ------------------------------------------------------------------ build
def _box_inertia(m, ext):
    a, b, c = ext
    return m / 12 * np.array([b * b + c * c, a * a + c * c, a * a + b * b])


def build_vehicle(items: list[dict], rest: dict, opts: dict, base: dict) -> dict:
    """Vehicle values from components.

    items: [{id, kind, position, name, settings, mass, mass_note, cg (model coords) | None,
             cg_entered_mm (vehicle frame) | None, points (model coords) | None, parts}]
    rest:  {cg, points, mass} of parts in no component (for placing the remainder of a known kerb mass)
    opts:  {kerb_mass_kg, line_pressure_bar, rear_pressure_pct}
    base:  the current vehicle dict (for previous values and what is kept)
    """
    warn: list[str] = []
    fields: list[dict] = []
    patch: dict = {}

    def put(path: str, value, label: str, unit: str, source: str, k: float = 1.0):
        cur = base
        for p in path.split("."):
            cur = cur.get(p) if isinstance(cur, dict) else None
        fields.append({"key": path, "label": label, "value": value, "unit": unit, "scale": k, "source": source, "previous": cur})
        d = patch
        ps = path.split(".")
        for p in ps[:-1]:
            d = d.setdefault(p, {})
        d[ps[-1]] = value

    by_kind: dict[str, list[dict]] = {}
    for it in items:
        by_kind.setdefault(it["kind"], []).append(it)

    def at(kind, pos):
        return [i for i in by_kind.get(kind, []) if i.get("position") == pos]

    # ---- frame and wheels
    wheels = {}
    for it in by_kind.get("wheel", []):
        if it.get("position") in CORNERS and it.get("cg") is not None:
            pts = it.get("points")
            c = 0.5 * (pts.min(0) + pts.max(0)) if pts is not None and len(pts) else np.asarray(it["cg"])
            if it["position"] in wheels:
                warn.append(f"More than one wheel component at {it['position']}: using {wheels[it['position']][2]}.")
                continue
            wheels[it["position"]] = (c, pts, it["name"])
    fr, winfo, w = frame_from_wheels({p: (c, pts) for p, (c, pts, _) in wheels.items()})
    warn += w
    if fr is not None:
        put("wheelbase", winfo["wheelbase"], "Wheelbase", "mm", f"Wheel centres ({len(wheels)} wheels)", 1000)
        tf, trr = winfo.get("track_front"), winfo.get("track_rear")
        if tf is None and trr is not None:
            tf = trr
            warn.append("Front track taken equal to the rear track (only one front wheel assigned).")
        if trr is None and tf is not None:
            trr = tf
            warn.append("Rear track taken equal to the front track (only one rear wheel assigned).")
        if tf is not None:
            put("track_front", tf, "Front track", "mm", "Wheel centres", 1000)
            put("track_rear", trr, "Rear track", "mm", "Wheel centres", 1000)
    # tyre size and model per axle
    for axle, ps in (("front", ("FL", "FR")), ("rear", ("RL", "RR"))):
        its = [i for p in ps for i in at("wheel", p)]
        if not its:
            continue
        s = its[0]["settings"]
        key = f"tire_{axle}"
        if s.get("tyre_model") in ("passenger", "slick"):
            from .tire import TIRES
            t = TIRES[s["tyre_model"]]().to_dict()
            for k in ("R0", "width"):
                t.pop(k, None)
            for k, v in t.items():
                patch.setdefault(key, {})[k] = v
            fields.append({"key": f"{key}.model", "label": f"{axle.capitalize()} tyre data", "value": t.get("name"), "unit": "",
                           "source": its[0]["name"], "previous": (base.get(key) or {}).get("name")})
        if s.get("size_from") == "tyre_size":
            put(f"{key}.R0", tyre_diameter(s) / 2, f"{axle.capitalize()} tyre radius", "mm", f"Tyre size {s['tyre_width_mm']:.0f}/{s['aspect_pct']:.0f} R{s['rim_in']:g}", 1000)
        else:
            r = [winfo.get("radii", {}).get(p) for p in ps]
            r = [x for x in r if x]
            if r:
                put(f"{key}.R0", float(np.mean(r)), f"{axle.capitalize()} tyre radius", "mm", "Measured from the model", 1000)
        if s.get("size_from") == "tyre_size":
            put(f"{key}.width", float(s["tyre_width_mm"]) / 1000, f"{axle.capitalize()} tyre width", "mm", its[0]["name"], 1000)

    # ---- mass and centre of gravity
    def frame_cg(it):
        if it.get("cg_entered_mm") is not None:
            return np.asarray(it["cg_entered_mm"], float) / 1000
        if it.get("cg") is not None and fr is not None:
            return fr.to(it["cg"])
        if it.get("cg") is not None:
            return np.asarray(it["cg"], float)
        return None

    def frame_ext(it):
        pts = it.get("points")
        if pts is None or not len(pts):
            return np.zeros(3)
        q = fr.to(pts) if fr is not None else np.asarray(pts)
        return np.ptp(q, axis=0)

    masses = []  # rows: name, kind, position, mass, cg (frame), ext, source
    missing = []
    for it in items:
        m = it.get("mass")
        if m is None:
            if it["kind"] not in ("seat",):
                missing.append(it["name"])
            continue
        cg = frame_cg(it)
        if cg is None:
            warn.append(f"{it['name']} has a mass but no geometry or entered position: it is not counted.")
            continue
        masses.append({"name": it["name"], "kind": it["kind"], "position": it.get("position"), "mass": float(m), "cg": cg,
                       "ext": frame_ext(it), "source": it.get("mass_note") or "", "unsprung": KIND[it["kind"]].unsprung})
    if missing:
        warn.append(f"No mass for {len(missing)} component{'s' if len(missing) != 1 else ''} ({', '.join(missing[:6])}"
                    f"{', ...' if len(missing) > 6 else ''}): not counted. Enter a mass, or a material for solid or shell mass.")
    # fuel
    for it in by_kind.get("fuel_tank", []):
        s = it["settings"]
        mf = float(s["capacity_l"]) * float(s["fill_pct"]) / 100 * FUEL_DENSITY[s["fuel"]]
        cg = frame_cg(it)
        if mf > 0 and cg is not None:
            masses.append({"name": f"Fuel ({s['fill_pct']:.0f}% of {s['capacity_l']:.0f} L {s['fuel']})", "kind": "fuel", "position": None,
                           "mass": mf, "cg": cg, "ext": frame_ext(it) * 0.8, "source": f"{FUEL_DENSITY[s['fuel']]} kg/L", "unsprung": 0.0})
    # remainder of a known kerb mass
    kerb = opts.get("kerb_mass_kg")
    rest_mass = 0.0
    if kerb:
        known = sum(r["mass"] for r in masses)
        rest_mass = float(kerb) - known
        if rest_mass < -1e-6:
            warn.append(f"The components weigh {known:.0f} kg, more than the kerb mass of {float(kerb):.0f} kg: check the masses.")
            rest_mass = 0.0
        elif rest_mass > 0:
            src = [i for i in items if KIND[i["kind"]].structure and i.get("cg") is not None]
            if rest.get("cg") is not None:
                cgs = [(np.asarray(rest["cg"]), max(rest.get("weight", 1.0), 1e-9))]
            else:
                cgs = []
            cgs += [(np.asarray(i["cg"]), max(i.get("area", 1.0), 1e-9)) for i in src]
            pts = [rest.get("points")] + [i.get("points") for i in src]
            pts = [p for p in pts if p is not None and len(p)]
            if cgs:
                wsum = sum(wt for _, wt in cgs)
                c_model = sum(c * wt for c, wt in cgs) / wsum
                cg = fr.to(c_model) if fr is not None else c_model
                ext = np.ptp(fr.to(np.concatenate(pts)) if fr is not None else np.concatenate(pts), axis=0) if pts else np.zeros(3)
                where = "body parts and unassigned parts"
            else:
                cg, ext, where = None, np.zeros(3), ""
            if cg is None:
                warn.append("No body or unassigned parts to place the rest of the kerb mass: it is put at the components' centre of mass.")
            masses.append({"name": "Rest of the vehicle", "kind": "rest", "position": None, "mass": rest_mass, "cg": cg,
                           "ext": ext * 0.6, "source": "Kerb mass minus components" + (f", at the centre of the {where}" if where else ""),
                           "unsprung": 0.0})
    # occupants
    for it in by_kind.get("seat", []):
        s = it["settings"]
        if s.get("occupied") and float(s.get("occupant_kg") or 0) > 0:
            cg = frame_cg(it)
            if cg is None:
                warn.append(f"{it['name']} has no geometry or entered position: its occupant is not counted.")
                continue
            masses.append({"name": f"Occupant, {it['name']}", "kind": "occupant", "position": it.get("position"),
                           "mass": float(s["occupant_kg"]), "cg": cg, "ext": np.array([0.4, 0.4, 0.6]),
                           "source": "Seat setting, at the seat's centre", "unsprung": 0.0})
    placed = [r for r in masses if r["cg"] is not None]
    total = sum(r["mass"] for r in masses)
    cg_tot = None
    if placed:
        mp = sum(r["mass"] for r in placed)
        cg_tot = sum(r["mass"] * r["cg"] for r in placed) / mp
        for r in masses:
            if r["cg"] is None:
                r["cg"] = cg_tot
    if total > 0:
        put("mass", total, "Mass with occupants", "kg", f"{len(masses)} mass items" + (" incl. the kerb-mass remainder" if rest_mass > 0 else ""))
        if fr is not None and cg_tot is not None:
            L = winfo["wheelbase"]
            put("weight_front", float(1 - cg_tot[0] / L), "Weight on front axle", "%", "Centre of mass between the axles", 100)
            put("cg_height", float(cg_tot[2]), "Centre of gravity height", "mm", "Above the ground under the tyres", 1000)
            if abs(cg_tot[1]) > 0.01:
                warn.append(f"The centre of mass is {abs(cg_tot[1]) * 1000:.0f} mm to the {'right' if cg_tot[1] > 0 else 'left'}: "
                            "the vehicle model assumes left-right symmetry.")
            I = np.zeros(3)
            for r in placed:
                d = r["cg"] - cg_tot
                I += _box_inertia(r["mass"], r["ext"]) + r["mass"] * np.array([d[1] ** 2 + d[2] ** 2, d[0] ** 2 + d[2] ** 2, d[0] ** 2 + d[1] ** 2])
            put("inertia", [float(x) for x in I], "Inertia Ixx, Iyy, Izz (estimate)", "kg·m²", "Each item as a uniform block at its centre")
        # unsprung mass per corner
        corner = {p: sum(r["mass"] * r["unsprung"] for r in masses if r.get("position") == p and r["unsprung"] > 0) for p in CORNERS}
        for axle, ps in (("front", ("FL", "FR")), ("rear", ("RL", "RR"))):
            vals = [corner[p] for p in ps if corner[p] > 0]
            if vals:
                put(f"unsprung_mass_{axle}", float(np.mean(vals)), f"{axle.capitalize()} unsprung mass per corner", "kg",
                    "Wheel, brake, upright; half of arms, springs, shafts")
    # ---- springs and anti-roll bars
    for axle, ps in (("front", ("FL", "FR")), ("rear", ("RL", "RR"))):
        sp = [i for p in ps for i in at("spring", p)]
        if sp:
            rates = [float(i["settings"]["spring_rate_n_mm"]) * 1000 * float(i["settings"]["motion_ratio"]) ** 2 for i in sp]
            put(f"wheel_rate_{axle}", float(np.mean(rates)), f"{axle.capitalize()} wheel rate", "N/mm",
                f"Spring rate x motion ratio² ({len(sp)} spring{'s' if len(sp) > 1 else ''})", 0.001)
        bars = at("anti_roll_bar", axle)
        if bars:
            put(f"arb_{axle}", float(sum(float(b["settings"]["stiffness_nm_deg"]) for b in bars)), f"{axle.capitalize()} anti-roll bar",
                "N·m/°", bars[0]["name"])
    zetas = [float(i["settings"]["damping_ratio"]) for i in by_kind.get("spring", []) if i["settings"].get("damping_ratio") is not None]
    if zetas:
        put("damping_ratio", float(np.mean(zetas)), "Damping ratio", "", "Spring and damper settings")
    # ---- brakes
    p_line = float(opts.get("line_pressure_bar") or 100.0) * 1e5
    rear_k = float(opts.get("rear_pressure_pct") or 100.0) / 100
    torque = {}
    for p in CORNERS:
        cal = at("brake_caliper", p)
        if not cal:
            continue
        disc = at("brake_disc", p)
        d = None
        if disc:
            ds = disc[0]["settings"].get("diameter_mm")
            if ds:
                d = float(ds) / 1000
            elif disc[0].get("points") is not None and fr is not None:
                q = fr.to(disc[0]["points"])
                d = float(max(np.ptp(q[:, 0]), np.ptp(q[:, 2])))
        if d is None:
            warn.append(f"Caliper at {p} has no brake disc with a diameter: assign the disc at {p} or enter its diameter.")
            continue
        torque[p] = caliper_torque(cal[0]["settings"], d, p_line * (rear_k if p[0] == "R" else 1.0))
    if torque:
        for axle, ps in (("F", ("FL", "FR")), ("R", ("RL", "RR"))):
            have = [p for p in ps if p in torque]
            if len(have) == 1:
                other = [p for p in ps if p not in have][0]
                torque[other] = torque[have[0]]
                warn.append(f"Brake at {other} taken equal to {have[0]}.")
        tf = sum(torque.get(p, 0.0) for p in ("FL", "FR"))
        trr = sum(torque.get(p, 0.0) for p in ("RL", "RR"))
        if tf > 0 and trr > 0:
            put("max_brake_torque", tf + trr, "Maximum brake torque (total)", "N·m",
                f"Calipers at {p_line / 1e5:.0f} bar" + (f", rear at {rear_k * 100:.0f}%" if rear_k != 1 else ""))
            put("brake_bias_front", tf / (tf + trr), "Front brake bias", "%", "Front share of caliper torque", 100)
        else:
            warn.append("Brake calipers on one axle only: brake torque and balance are left unchanged.")
    # ---- powertrain
    eng, mot = by_kind.get("engine", []), by_kind.get("motor", [])
    if eng and mot:
        warn.append("Both an engine and electric motors: hybrid drive is not modelled; the engine is used.")
    if len(eng) > 1:
        warn.append(f"{len(eng)} engines: using {eng[0]['name']}.")
    if eng:
        s = eng[0]["settings"]
        rpm, tq, notes = engine_curve(s)
        unit = {"kind": "ice", "rpm": rpm, "torque": tq, "idle_rpm": float(s["idle_rpm"]), "redline_rpm": float(s["redline_rpm"]),
                "friction_torque": float(s["engine_braking_nm"]), "inertia": float(s["inertia_kgm2"])}
        from .powertrain import Engine
        e = Engine(**{k: v for k, v in unit.items() if k in Engine.__dataclass_fields__})
        P, n = e.max_power()
        put("powertrain.unit", unit, "Engine torque curve", "", f"{eng[0]['name']}: {max(tq):.0f} N·m, {P / 1e3:.0f} kW at {n:.0f} rpm. "
            + " ".join(notes))
    elif mot:
        tq = sum(float(m["settings"]["peak_torque_nm"]) for m in mot)
        pw = sum(float(m["settings"]["peak_power_kw"]) for m in mot) * 1e3
        unit = {"kind": "ev", "peak_torque": tq, "peak_power": pw, "max_rpm": min(float(m["settings"]["max_rpm"]) for m in mot),
                "regen_power": sum(float(m["settings"]["regen_power_kw"]) for m in mot) * 1e3,
                "efficiency": float(np.mean([float(m["settings"]["efficiency_pct"]) for m in mot])) / 100}
        put("powertrain.unit", unit, "Electric drive", "", f"{len(mot)} motor{'s' if len(mot) > 1 else ''}: {tq:.0f} N·m, {pw / 1e3:.0f} kW")
        if len(mot) > 1:
            warn.append("Motors are combined into one drive unit with one reduction ratio; the torque split follows their peak torque.")
    gb = by_kind.get("gearbox", [])
    if gb:
        s = gb[0]["settings"]
        ratios = [1.0] if s.get("gearbox_type") == "single_speed" and not s.get("gear_ratios") else parse_ratios(s["gear_ratios"])
        put("powertrain.gear_ratios", ratios, "Gear ratios", "", gb[0]["name"])
        put("powertrain.shift_time", float(s["shift_time_s"]), "Gear-shift time", "s", gb[0]["name"])
        put("powertrain.efficiency", float(s["efficiency_pct"]) / 100, "Driveline efficiency", "%", gb[0]["name"], 100)
    diffs = {p: at("differential", p) for p in AXLES}
    driven = [p for p in AXLES if diffs[p]] or [m.get("position") for m in mot if m.get("position") in AXLES]
    driven = sorted(set(driven), key=AXLES.index)
    if driven:
        axle = "awd" if len(driven) == 2 else driven[0]
        put("powertrain.driven_axle", axle, "Driven wheels", "", "Differentials" if any(diffs.values()) else "Motor positions")
        if axle == "awd" and mot:
            fm = sum(float(m["settings"]["peak_torque_nm"]) for m in mot if m.get("position") == "front")
            tm = sum(float(m["settings"]["peak_torque_nm"]) for m in mot)
            if tm > 0 and fm > 0:
                put("powertrain.awd_front_fraction", fm / tm, "Torque to the front axle", "%", "Front motor share of peak torque", 100)
    dl = [d for p in AXLES for d in diffs[p]]
    if dl:
        fds = [float(d["settings"]["final_drive"]) for d in dl]
        if max(fds) - min(fds) > 1e-6:
            warn.append(f"Front and rear final drives differ ({', '.join(f'{x:g}' for x in fds)}): one ratio is modelled, using the rear one.")
        main = (diffs["rear"] or diffs["front"])[0]
        put("powertrain.final_drive", float(main["settings"]["final_drive"]), "Final drive ratio", ":1", main["name"])
        put("powertrain.differential", {"kind": main["settings"]["diff_type"], "preload": float(main["settings"]["lsd_preload_nm"])},
            "Differential", "", main["name"])
    st = by_kind.get("steering", [])
    if st:
        s = st[0]["settings"]
        if s.get("steering_ratio") is not None:
            put("steering_ratio", float(s["steering_ratio"]), "Steering ratio", ":1", st[0]["name"])
        if s.get("max_steer_deg") is not None:
            put("max_steer_deg", float(s["max_steer_deg"]), "Maximum road-wheel angle", "°", st[0]["name"])
    # ---- statistics that do not feed the physics
    extra = {}
    if eng:
        extra["cylinders"] = int(eng[0]["settings"]["cylinders"])
        extra["displacement_l"] = float(eng[0]["settings"]["displacement_l"])
    drive = eng or by_kind.get("motor", [])
    if drive and fr is not None:
        c = frame_cg(drive[0])
        if c is not None:
            extra["engine_x"] = round(float(c[0]), 3)  # engine (or motor) behind the front axle, for the sound model
    bat = by_kind.get("battery", [])
    if bat:
        extra["battery_kwh"] = float(sum(float(b["settings"]["capacity_kwh"]) for b in bat))
    mass_rows = [{"name": r["name"], "kind": r["kind"], "position": r.get("position"), "mass": r["mass"],
                  "cg_mm": [float(x) * 1000 for x in r["cg"]] if r["cg"] is not None else None, "source": r["source"]} for r in masses]
    return {"patch": patch, "fields": fields, "masses": mass_rows, "warnings": warn, "extra": extra,
            "frame": None if fr is None else {"origin": fr.origin.tolist(), "ex": fr.ex.tolist(), "ey": fr.ey.tolist(), "ez": fr.ez.tolist()},
            "totals": {"mass": total, "cg_mm": None if cg_tot is None else [float(x) * 1000 for x in cg_tot],
                       "components": len(items), "with_mass": len([i for i in items if i.get("mass") is not None])}}
