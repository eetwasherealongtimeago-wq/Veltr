"""Rule-based engineering insights grounded in simulation data.

Each rule inspects actual result numbers and, when a condition holds, emits an
Insight with the evidence it used, a plain-language summary (beginner), a
technical explanation (advanced), and suggestions. A suggestion is always a
hypothesis: it states the expected direction of the effect, its trade-offs
and the test that would verify it. Veltr never reports a suggested change as
an improvement until a simulation of the changed design confirms it.

Rules skip silently when the data they need is missing, rather than guess.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

SEVERITY_RANK = {"critical": 3, "warning": 2, "advisory": 1, "info": 0}


@dataclass
class Suggestion:
    action: str
    reasoning: str
    expected_effect: str
    tradeoffs: list = field(default_factory=list)
    verify_with: str = ""
    confidence: str = "hypothesis (not yet simulated)"


@dataclass
class Insight:
    id: str
    category: str
    severity: str
    title: str
    summary: str
    detail: str
    evidence: list = field(default_factory=list)
    suggestions: list = field(default_factory=list)
    impact: float = 0.5  # 0..1 ranking within a severity
    location: dict | None = None  # e.g. {"point": [x, y, z]} or {"x_range": [a, b]} for viewport highlighting

    def to_dict(self):
        d = asdict(self)
        return d


def _ev(name, value, unit="", source=""):
    return {"metric": name, "value": None if value is None else float(value), "unit": unit, "source": source}


def _val(metrics, name):
    m = metrics.get(name)
    if m is None:
        return None
    return m["value"] if isinstance(m, dict) else m.value


# --------------------------------------------------------------------------- aerodynamics
def aero_rules(metrics: dict, ctx: dict) -> list[Insight]:
    out = []
    conv = ctx.get("convergence") or {}
    state = conv.get("state")
    transient = bool(ctx.get("transient"))
    if conv.get("reason") == "start-up":
        out.append(Insight(
            "aero.not_averaged", "numerics", "critical", "Stopped before the flow had developed",
            "The run ended during its start-up transient, before averaging began, so its forces and flow pictures "
            "are not results.",
            "The start-up transient washes out the initial flow field; averaging starts after it. The values shown "
            "are from the flow while it was still developing.",
            [], [Suggestion("Run it again with a longer time limit", "Lets the run reach and finish its averaging window.",
                            "Time-averaged forces with their uncertainty", ["Longer run time"],
                            "The run finishes with status done and a convergence state for Cd")],
            impact=1.0))
    elif transient and state == "drifting":
        cd = conv.get("Cd", {})
        out.append(Insight(
            "aero.convergence", "numerics", "warning", "Averages had not settled by the end of the run",
            "The time-averaged forces were still trending, so the start-up may not have fully washed out.",
            f"Cd half-window drift {100 * cd.get('drift', 0):.1f}% exceeds the statistical noise of the window.",
            [_ev("Cd drift", cd.get("drift")), _ev("Cd window sd", cd.get("std"))],
            [Suggestion("Increase the start-up and averaging flow passes", "Lets the wake develop fully before averaging.",
                        "Stable mean forces", ["Longer run time"], "Repeat with 1.5x the passes; the mean should move less than its uncertainty")],
            impact=0.9))
    elif state in ("drifting", "oscillating") and not transient:
        sev = "warning" if state == "drifting" else "advisory"
        cd = conv.get("Cd", {})
        out.append(Insight(
            "aero.convergence", "numerics", sev,
            "Forces have not settled" if state == "drifting" else "Forces oscillate between iterations",
            ("The drag and lift values were still changing at the end of the run, so treat them as provisional."
             if state == "drifting" else
             "The flow keeps moving around (for example a separation that comes and goes), so the result is an average with a spread."),
            (f"Averaging window state '{state}': Cd window mean {cd.get('mean', float('nan')):.4f}, sd {cd.get('std', float('nan')):.4f}, "
             f"half-window drift {100 * cd.get('drift', 0):.1f}%. Steady RANS cannot settle when the physics is unsteady; the window "
             "mean is the best steady estimate but carries the shown spread."),
            [_ev("Cd window sd", cd.get("std")), _ev("Cd drift", cd.get("drift"))],
            [Suggestion("Run more iterations" if state == "drifting" else "Run a transient (LBM Standard or pimpleFoam) simulation",
                        "A drifting history means the solution is still evolving; an oscillating one means the flow is unsteady.",
                        "Tighter, trustworthy force values", ["Longer run time"],
                        "Compare window means of two consecutive windows")],
            impact=0.9))
    yplus_log = _val(metrics, "y_plus_log_fraction")
    yplus_mean = _val(metrics, "y_plus_mean")
    if yplus_log is not None and yplus_log < 0.5:
        out.append(Insight(
            "aero.yplus", "numerics", "advisory", "Near-wall mesh is outside the wall-function range on much of the body",
            "The cells touching the surface are not the size the turbulence model expects, which makes skin friction and separation less reliable.",
            (f"Only {100 * yplus_log:.0f}% of the wall area has 30 <= y+ <= 300 (area-mean y+ {yplus_mean:.0f}). Spalding wall functions "
             "tolerate the buffer layer, but drag from separation-sensitive regions carries extra modelling error."),
            [_ev("y+ in log layer (area share)", yplus_log), _ev("area-mean y+", yplus_mean)],
            [Suggestion("Adjust the surface refinement level (or add prism layers)",
                        "y+ scales with the first cell height; one refinement level halves it.",
                        "More reliable skin friction and separation prediction",
                        ["More cells and run time"], "Repeat the run and check that Cd changes by less than its uncertainty")],
            impact=0.5))
    block = _val(metrics, "blockage_ratio")
    if block is not None and block > 0.05:
        out.append(Insight(
            "aero.blockage", "numerics", "warning", "Domain is small relative to the model",
            "The virtual wind tunnel is narrow enough to squeeze the flow, which inflates drag.",
            f"Blockage ratio {100 * block:.1f}% (> 5%). Solid blockage accelerates the flow around the body; drag is typically over-predicted by roughly 2x the blockage ratio.",
            [_ev("blockage ratio", block)],
            [Suggestion("Increase lateral and top domain margins", "Reduces solid-blockage acceleration",
                        "Lower, more realistic drag", ["More cells"], "Re-run with margins increased by 50% and compare Cd")],
            impact=0.7))
    # aero balance vs weight distribution
    bal = _val(metrics, "aero_balance_front")
    df = _val(metrics, "downforce_N")
    wf = ctx.get("weight_front")
    if bal is not None and df is not None and df > 0 and wf is not None and abs(bal - wf) > 0.05:
        front_heavy = bal > wf
        out.append(Insight(
            "aero.balance", "aero", "advisory",
            "Aerodynamic balance is further forward than the weight distribution" if front_heavy else
            "Aerodynamic balance is further rearward than the weight distribution",
            ("At high speed the front gains grip faster than the rear, so the car tends to turn in sharply and can feel loose (oversteer)."
             if front_heavy else
             "At high speed the rear gains grip faster than the front, so the car tends to push wide (understeer) in fast corners."),
            (f"Front downforce share {100 * bal:.1f}% vs static front weight {100 * wf:.1f}%. With similar tyres front/rear, the axle with "
             "the larger share of added load gains relative grip, shifting the balance with speed."),
            [_ev("aero balance front", bal), _ev("static weight front", wf), _ev("downforce", df, "N")],
            [Suggestion("Move balance " + ("rearward: more rear wing angle or less front splitter/dive-plane load" if front_heavy else
                                           "forward: more front splitter/dive-plane load, less rear wing angle, or more rake"),
                        "Shifts the centre of pressure toward the CG so handling stays consistent across speed.",
                        "Balance closer to the weight distribution", ["Rear wing angle also changes drag"],
                        "Sweep the wing angle (or ride-height rake) and re-run; check balance and Cd")],
            impact=0.6))
    cl = _val(metrics, "Cl")
    if cl is not None and cl > 0.05 and ctx.get("is_vehicle", True):
        out.append(Insight(
            "aero.lift", "aero", "warning", "The body produces lift",
            "Air pushes the car up at speed, reducing tyre grip and stability.",
            f"Cl = {cl:+.3f} (positive = lift). At 200 km/h that removes {(cl * 0.5 * 1.204 * (200 / 3.6) ** 2 * ctx.get('ref_area', 2.0)):.0f} N of load from the tyres.",
            [_ev("Cl", cl)],
            [Suggestion("Add or enlarge underbody/diffuser features, a front splitter or a rear spoiler",
                        "These lower underbody pressure or add downward load at the rear.",
                        "Lower lift (possibly downforce)", ["Usually adds drag"], "Run the modified geometry at the same conditions")],
            impact=0.7))
    # drag breakdown by region (net, so thrust-producing slices are counted honestly)
    bins = ctx.get("drag_bins")
    if bins and len(bins.get("drag", [])) >= 5:
        d = np.asarray(bins["drag"], float)
        x = np.asarray(bins["x"], float)
        total = d.sum()
        if total > 0:
            L = max(x.max() - x.min(), 1e-9)
            f = (x - x.min()) / L
            regions = {"front": f < 0.25, "middle": (f >= 0.25) & (f <= 0.75), "rear": f > 0.75}
            net = {k: float(d[m].sum()) for k, m in regions.items()}
            top = max(net, key=net.get)
            push, pull = float(d[d > 0].sum()), float(-d[d < 0].sum())
            basis = (f"window-averaged over {bins['samples']} writes" if bins.get("samples") else "single snapshot")
            detail = (f"Net drag by region (axial slices of surface pressure and shear, {basis}): " +
                      ", ".join(f"{k} {v:.3g} N ({v / total:.0%})" for k, v in net.items()) + ".")
            if pull > 0.05 * total:
                detail += (f" Slices pushing rearward add up to {push:.3g} N and slices pushing forward to {pull:.3g} N "
                           "(suction on curved or rearward-facing surfaces), so the net is much smaller than the sum of the peaks.")
            m = regions[top]
            out.append(Insight(
                "aero.drag_regions", "aero", "info", "Where the drag comes from",
                f"The {top} of the body produces about {net[top] / total:.0%} of the net drag.",
                detail,
                [_ev(f"net drag, {k} (N)", v) for k, v in net.items()] + [_ev("total drag (N)", total)],
                [Suggestion(f"Focus shape changes on the {top}",
                            {"rear": "Base and wake drag dominates: a boat-tail taper, a smaller base area or a sharper separation edge "
                                     "are the usual levers.",
                             "front": "Forebody drag dominates: larger leading-edge radii keep the flow attached around the nose.",
                             "middle": "Mid-body drag usually comes from protrusions, gaps or wheels: smooth or shield them."}[top],
                            "Drag reduction of uncertain size", ["Packaging and styling constraints"],
                            "Parametric sweep of the local feature with an aero study")],
                impact=0.4, location={"x_range": [float(x[m].min()), float(x[m].max())]}))
    parts = ctx.get("part_cd") or {}
    if len(parts) > 1:
        tot = sum(parts.values())
        if tot > 0:
            top = max(parts, key=lambda k: parts[k])
            wheels = sum(v for k, v in parts.items() if "wheel" in k.lower())
            if wheels / tot > 0.2:
                out.append(Insight(
                    "aero.wheels", "aero", "advisory", "Wheels contribute a large share of drag",
                    f"The wheels cause about {100 * wheels / tot:.0f}% of the drag.",
                    "Rotating, exposed wheels shed unsteady wakes; their share is typically 20-30% on passenger cars.",
                    [_ev("wheel drag share", wheels / tot)],
                    [Suggestion("Try wheel deflectors/air curtains or flatter rim faces", "Reduces the wheel wake and jetting into the wheelhouse.",
                                "Lower wheel drag", ["Brake cooling flow may drop"], "Aero run with the change; check brake ROM temperatures")],
                    impact=0.5))
            out.append(Insight("aero.parts", "aero", "info", f"Largest drag contributor: {top}",
                               f"'{top}' produces {100 * parts[top] / tot:.0f}% of the drag.",
                               "Per-component force integration over each surface patch.",
                               [_ev(f"{k} Cd", v) for k, v in sorted(parts.items(), key=lambda t: -t[1])], [], impact=0.3))
    return out


# --------------------------------------------------------------------------- structural
EXCITATION_BANDS = [
    {"name": "Wheel hop (unsprung mass)", "low": 10.0, "high": 16.0},
    {"name": "Engine 2nd order, 4-cyl (idle to 7000 rpm)", "low": 30.0, "high": 233.0},
    {"name": "Body ride modes", "low": 0.8, "high": 2.5},
]


def structural_rules(metrics: dict, ctx: dict) -> list[Insight]:
    out = []
    sf = _val(metrics, "min_safety_factor")
    target = ctx.get("target_safety_factor", 1.5)
    loc = ctx.get("max_stress_location")
    if sf is not None:
        if sf < 1.0:
            out.append(Insight(
                "struct.failure", "structural", "critical", "Predicted to yield/fracture under this load case",
                "The stress somewhere exceeds what the material can take: the part would bend permanently or break.",
                f"Minimum safety factor {sf:.2f} (< 1) at the highlighted location. Linear-elastic analysis; above yield the real stress redistributes, but the design limit is exceeded.",
                [_ev("min safety factor", sf), _ev("peak von Mises", _val(metrics, "max_von_mises_MPa"), "MPa")],
                [Suggestion("Add material where stress peaks (thicker section, larger fillet radius, rib)",
                            "Stress falls roughly with section modulus; fillets reduce concentration.",
                            "Higher safety factor", ["Mass increase"], "Re-run the same load case"),
                 Suggestion("Use a stronger material", "Raises the allowable stress at the same geometry.", "Higher safety factor",
                            ["Cost, density, manufacturability"], "Swap the material in the study and re-run")],
                impact=1.0, location={"point": loc} if loc else None))
        elif sf < target:
            out.append(Insight(
                "struct.margin", "structural", "warning", f"Safety factor below the target of {target:g}",
                "The part survives this load, but with less margin than you asked for.",
                f"Minimum safety factor {sf:.2f} vs target {target:g}.",
                [_ev("min safety factor", sf)],
                [Suggestion("Reinforce the peak-stress region", "Targets the location that sets the margin.",
                            "Safety factor toward target", ["Mass"], "Re-run; check the peak does not just move elsewhere")],
                impact=0.8, location={"point": loc} if loc else None))
        elif sf > 4.0 and ctx.get("weight_sensitive", True):
            out.append(Insight(
                "struct.overdesign", "structural", "advisory", "Large strength margin: mass could likely be reduced",
                "Even the most stressed point is far from its limit, so material could probably be removed.",
                f"Minimum safety factor {sf:.1f}. Before removing material, also check stiffness, buckling, fatigue and other load cases.",
                [_ev("min safety factor", sf), _ev("mass", _val(metrics, "mass_kg"), "kg")],
                [Suggestion("Run a thickness/section sweep with safety factor >= target as a constraint",
                            "An optimisation study finds the lightest design that still meets every requirement.",
                            "Mass reduction of unknown size", ["Lower stiffness"], "Optimisation study (NSGA-II: mass vs stiffness)")],
                impact=0.4))
    vm = ctx.get("von_mises")
    corner = ctx.get("sharp_corner")
    if corner:
        near = corner.get("stress_at_distance")
        ev = [_ev("peak at the corner", corner["peak"] / 1e6, "MPa"), _ev("angle between the faces", corner["opening_deg"], "deg")]
        if near is not None:
            ev.append(_ev(f"{corner['read_distance'] * 1e3:.2g} mm from the corner", near / 1e6, "MPa"))
        out.append(Insight(
            "struct.concentration", "structural", "advisory", "Peak stress on a sharp inside corner",
            "The highest stress sits on a sharp inside corner, where it may be a mesh effect: it keeps rising as the mesh is refined.",
            ("Linear elasticity gives no finite stress at a sharp inside corner (about r^-0.46 for 90°), so the peak and "
             "the safety factor taken from it depend on the element size there."
             + (f" A short distance away the stress is {near / 1e6:.4g} MPa against {corner['peak'] / 1e6:.4g} MPa at the corner."
                if near is not None else "")),
            ev,
            [Suggestion("Model the real fillet radius (or weld shape) at the corner, then refine the mesh there",
                        "A fillet gives a finite peak that converges with refinement; a sharp corner never does.",
                        "Trustworthy peak stress", ["More elements"], "Mesh-refinement study at the corner")],
            impact=0.6, location={"point": corner["point"]}))
        vm = None  # the corner case replaces the generic localised-peak advice
    if vm is not None and len(vm) > 100:
        vm = np.asarray(vm)
        p99 = np.percentile(vm, 99)
        if p99 > 0 and vm.max() / p99 > 2.0:
            out.append(Insight(
                "struct.concentration", "structural", "advisory", "Very localised stress peak",
                "The highest stress sits in a tiny spot, typical of a sharp corner or a point load: it may be partly a modelling artefact.",
                (f"Peak von Mises is {vm.max() / p99:.1f}x the 99th percentile. Sharp re-entrant corners and point loads give "
                 "stresses that keep rising with mesh refinement (singularities); real parts have radii and distributed loads."),
                [_ev("peak / p99 stress", vm.max() / p99)],
                [Suggestion("Model the real fillet radius / distribute the load, then refine the mesh locally",
                            "Separates a genuine concentration (converges with refinement) from a singularity (does not).",
                            "Trustworthy peak stress", ["More elements"], "Mesh-refinement study at the hotspot")],
                impact=0.6, location={"point": loc} if loc else None))
    freqs = [(_val(metrics, f"f{i}_Hz"), i) for i in range(1, 7)]
    bands = ctx.get("excitation_bands", EXCITATION_BANDS)
    for f, i in freqs:
        if f is None:
            continue
        for b in bands:
            if b["low"] <= f <= b["high"]:
                out.append(Insight(
                    f"modal.f{i}.{b['name'][:12]}", "structural", "advisory", f"Mode {i} ({f:.1f} Hz) lies in the {b['name']} band",
                    "The part can vibrate strongly when something shakes it at this frequency.",
                    f"Mode {i} at {f:.1f} Hz falls inside {b['name']} ({b['low']:g}-{b['high']:g} Hz). Resonance amplifies the response by about 1/(2 zeta).",
                    [_ev(f"f{i}", f, "Hz")],
                    [Suggestion("Shift the mode with stiffness (ribs, section) or mass changes",
                                "Natural frequency scales with sqrt(k/m).", "Mode moved out of the band", ["Mass/cost"],
                                "Modal analysis of the modified design")],
                    impact=0.5))
                break
    bf = ctx.get("buckling_factor")
    if bf is not None and bf < 3.0:
        out.append(Insight(
            "struct.buckling", "structural", "critical" if bf < 1.0 else "warning", "Low buckling margin",
            "Under compression, a slender part can suddenly fold before the material itself fails.",
            f"First linear buckling load factor {bf:.2f}. Imperfections typically reduce real collapse loads well below the linear prediction, so factors < 3 deserve attention.",
            [_ev("buckling load factor", bf)],
            [Suggestion("Increase the bending stiffness of the compressed member (wall thickness, diameter, stiffeners)",
                        "Euler load scales with EI / L^2.", "Higher buckling factor", ["Mass"], "Buckling analysis of the modified design")],
            impact=0.8))
    life = ctx.get("fatigue_life_cycles")
    target_life = ctx.get("target_life_cycles", 1e6)
    if life is not None and life < target_life:
        out.append(Insight(
            "struct.fatigue", "structural", "warning", "Fatigue life below target",
            "Repeated loading would crack the part before the required number of cycles.",
            f"Estimated life {life:.3g} cycles vs target {target_life:.3g} (S-N with Marin factors and Miner's rule, scatter of 3-10x is typical).",
            [_ev("fatigue life", life, "cycles")],
            [Suggestion("Reduce the stress amplitude at the critical point, improve surface finish, or add compressive residual stress (shot peening)",
                        "Life depends steeply on amplitude (Basquin exponent ~ -0.1).", "Longer life", ["Cost"], "Fatigue run with updated stresses")],
            impact=0.7))
    return out


# --------------------------------------------------------------------------- vehicle
def vehicle_rules(metrics: dict, ctx: dict) -> list[Insight]:
    out = []
    lap = ctx.get("lap")
    if lap is not None:
        dt = np.diff(lap.s, append=lap.s[-1] + (lap.s[1] - lap.s[0])) / np.maximum(lap.v, 0.5)
        share = {k: float(dt[lap.limit == i].sum() / dt.sum()) for i, k in enumerate(("cornering", "acceleration", "braking"))}
        dominant = max(share, key=share.get)
        msg = {"cornering": "grip and aerodynamic downforce", "acceleration": "power, gearing and traction",
               "braking": "braking performance and stability"}
        out.append(Insight(
            "vehicle.lap_limits", "vehicle", "info", f"Lap time is mostly limited by {dominant}",
            f"The car spends {100 * share[dominant]:.0f}% of the lap at its {dominant} limit, so changes to {msg[dominant]} matter most here.",
            "Quasi-steady-state limit classification per track point: " + ", ".join(f"{k} {100 * v:.0f}%" for k, v in share.items()) + ".",
            [_ev(f"time at {k} limit", v) for k, v in share.items()],
            [Suggestion("Run a sensitivity study on mass, power, downforce and drag",
                        "Quantifies lap-time return per unit change before committing to a direction.",
                        "Ranked list of the most valuable changes", [], "Sobol/local sensitivity on the lap simulation")],
            impact=0.4))
    v = ctx.get("vehicle")
    if v is not None:
        nf = v.natural_frequencies()
        ratio = nf["rear_hz"] / max(nf["front_hz"], 1e-9)
        if ratio < 0.97:  # a difference smaller than ~3% is within spring-rate tolerances and has no practical effect
            out.append(Insight(
                "vehicle.ride", "vehicle", "advisory", "Rear ride frequency is lower than the front",
                "Over bumps the car may pitch more than necessary.",
                f"Front {nf['front_hz']:.2f} Hz, rear {nf['rear_hz']:.2f} Hz ({100 * (ratio - 1):+.0f}%). 'Flat ride' practice for road cars "
                "keeps the rear 10-20% above the front so both ends settle together; race cars often deviate for aero platform reasons.",
                [_ev("front ride frequency", nf["front_hz"], "Hz"), _ev("rear ride frequency", nf["rear_hz"], "Hz")],
                [Suggestion("Increase rear wheel rate or reduce front", "Aligns the pitch response after a bump.",
                            "Less pitching", ["Changes roll stiffness balance"], "Virtual Proving Ground bump test")],
                impact=0.3))
    kin = ctx.get("kinematics")
    if kin:
        bs = abs(kin.get("bump_steer_deg_per_m", 0.0))
        if bs > 2.0:
            out.append(Insight(
                "vehicle.bump_steer", "vehicle", "advisory", "Noticeable bump steer",
                "The wheel steers by itself as the suspension moves, which can make the car twitchy over bumps.",
                f"Toe change {bs:.1f} deg/m ({bs / 10:.2f} deg per 100 mm). Usually the tie-rod inner point height/length does not match the arc of the wishbones.",
                [_ev("bump steer", bs, "deg/m")],
                [Suggestion("Adjust tie-rod inner pivot height (or length)", "Matching the tie-rod arc to the arms' instant centre minimises toe change.",
                            "Lower bump steer", ["Ackermann/steering geometry changes slightly"], "Kinematics sweep")],
                impact=0.4))
        cg = kin.get("camber_gain_deg_per_m")
        if cg is not None and cg > 0:
            out.append(Insight(
                "vehicle.camber_gain", "vehicle", "warning", "Wheel gains positive camber in bump",
                "When the car leans in a corner, the outside tyre tilts the wrong way and loses grip.",
                f"Camber gain {cg:+.1f} deg/m in bump (positive = top outward).",
                [_ev("camber gain", cg, "deg/m")],
                [Suggestion("Shorten the upper arm or raise its inner pivot", "Creates negative camber gain in bump.",
                            "Better outer-tyre contact in roll", ["Roll centre height changes"], "Kinematics sweep")],
                impact=0.6))
    cor = ctx.get("cornering")
    if cor:
        K = cor.get("understeer_deg_per_g")
        vc = cor.get("critical_speed")
        if K is not None and np.isfinite(K) and K < -0.05:
            out.append(Insight(
                "vehicle.oversteer", "vehicle", "warning", "The car oversteers in steady cornering",
                "As cornering builds the driver has to take steering off, and above the critical speed the car needs constant "
                "correction to stay on line.",
                f"Understeer gradient {K:+.2f} deg/g (negative = oversteer)" + (f"; critical speed {vc * 3.6:.0f} km/h." if vc else ".")
                + " Most road cars are set up with a small positive gradient.",
                [_ev("understeer gradient", K, "deg/g")] + ([_ev("critical speed", vc * 3.6, "km/h")] if vc else []),
                [Suggestion("Shift roll stiffness forward (stiffer front anti-roll bar or softer rear)",
                            "More of the load transfer goes through the front tyres, which lowers their combined grip relative to the rear.",
                            "Understeer gradient moves towards positive", ["Slower turn-in", "More front tyre wear"], "Cornering simulation"),
                 Suggestion("Move mass forward or fit grippier or wider rear tyres",
                            "The rear axle then needs a smaller share of its grip for the same cornering force.",
                            "More stable balance", ["Packaging", "Less traction for front-drive cars"], "Cornering simulation")],
                impact=0.7))
        if str(cor.get("reason", "")).startswith("rear"):
            out.append(Insight(
                "vehicle.limit_oversteer", "vehicle", "advisory", "At the limit the rear tyres let go first",
                "Pushed past the limit on this corner the car will spin rather than run wide, which most drivers find harder to catch.",
                f"On a {cor.get('radius', 0):g} m radius the rear axle reaches its grip first at {cor.get('limit_kmh', 0):.0f} km/h.",
                [_ev("limit speed", cor.get("limit_kmh"), "km/h")],
                [Suggestion("Rebalance roll stiffness towards the front, or add rear grip",
                            "The front axle should saturate first for a forgiving limit.", "Limit understeer instead of oversteer",
                            ["A little less peak cornering speed"], "Cornering simulation")],
                impact=0.5))
        elif cor.get("reason") == "inside wheel lifts":
            out.append(Insight(
                "vehicle.wheel_lift", "vehicle", "advisory", "The inside wheel lifts before the tyres reach their grip",
                "The car runs out of load on its inside wheels before it runs out of grip, so it is close to tipping or "
                "the anti-roll bars carry too much of the load transfer.",
                f"On a {cor.get('radius', 0):g} m radius an inside wheel reaches zero load at {cor.get('limit_kmh', 0):.0f} km/h.",
                [_ev("limit speed", cor.get("limit_kmh"), "km/h")],
                [Suggestion("Lower the centre of gravity or widen the track", "Both reduce the lateral load transfer.",
                            "Wheels stay loaded to a higher lateral acceleration", ["Packaging"], "Cornering simulation")],
                impact=0.6))
    ride = ctx.get("ride")
    if ride:
        if ride.get("flags"):
            out.append(Insight(
                "vehicle.ride_limits", "vehicle", "warning", "Wheels leave the road or the suspension reaches its stop",
                "Over the road or obstacles you tested, the tyres lose contact or the suspension runs out of travel, which "
                "costs grip and braking and is felt as a harsh hit.",
                " ".join(ride["flags"]) + " Point contact overstates sharp edges, so check with a test or a finer tyre model.",
                [], [Suggestion("More bump travel, softer springs with more damping, or less unsprung mass",
                                "Keeps the wheel following the road and the suspension off its stop.",
                                "Fewer contact losses and bump-stop hits", ["Body control and ride height"], "Ride simulation")],
                impact=0.6))
        tr = ride.get("tyre_rms_pct")
        if tr is not None and tr > 30:
            out.append(Insight(
                "vehicle.ride_grip", "vehicle", "advisory", "Large tyre-load variation on this road",
                "The tyre load swings so much that grip on this road is noticeably lower than on a smooth one.",
                f"RMS dynamic tyre load {tr:.0f}% of the static load on a class {ride.get('road_class')} road at "
                f"{ride.get('speed_kmh', 0):g} km/h. A common rule of thumb treats more than about 30% as a noticeable loss of grip and braking.",
                [_ev("dynamic tyre load RMS", tr, "%")],
                [Suggestion("Tune damping near the wheel-hop frequency, or reduce unsprung mass",
                            "Wheel hop is what makes the tyre load swing.", "Lower tyre-load variation",
                            ["Ride comfort may change"], "Ride simulation")],
                impact=0.4))
    hills = ctx.get("hills")
    if hills and hills.get("park_down") is not None and hills["park_down"] < 0.20:
        out.append(Insight(
            "vehicle.parking_brake", "vehicle", "warning", "Parking brake may not hold the car on a 20% slope",
            "Passenger-car brake regulations (UN R13-H) ask the parking brake to hold the laden car on a 20% slope "
            "facing up and down.",
            f"Holds {100 * hills['park_up']:.0f}% facing uphill and {100 * hills['park_down']:.0f}% facing downhill with the "
            f"{hills.get('parking_brake', 'rear')} wheels braked. This is an engineering estimate, not a type-approval test.",
            [_ev("hold facing downhill", 100 * hills["park_down"], "%")],
            [Suggestion("Brake more wheels or raise the parking brake's holding torque",
                        "Facing downhill the load moves off the rear axle, so a rear-only brake loses grip first.",
                        "Higher hold grade", ["Cost and packaging"], "Hills simulation")],
            impact=0.6))
    brake_T = ctx.get("brake_peak_temp")
    if brake_T is not None and brake_T > ctx.get("brake_max_temp", 700.0):
        out.append(Insight(
            "vehicle.brakes", "thermal", "warning", "Brake discs exceed their temperature limit",
            "The brakes get too hot over a lap, risking fade.",
            f"Peak disc temperature {brake_T:.0f} C (ROM, +/-25%).",
            [_ev("peak disc temperature", brake_T, "C")],
            [Suggestion("Add brake cooling ducts or larger/heavier discs", "More convection or thermal mass lowers the peak.",
                        "Lower disc temperature", ["Drag (ducts), unsprung mass (discs)"], "Brake ROM with updated parameters")],
            impact=0.7))
    return out


def thermal_rules(metrics: dict, ctx: dict) -> list[Insight]:
    out = []
    Tmax = ctx.get("max_temperature")
    limit = ctx.get("temperature_limit")
    if Tmax is not None and limit is not None and Tmax > limit:
        out.append(Insight(
            "thermal.limit", "thermal", "critical" if Tmax > limit + 50.0 else "warning", "Temperature exceeds the material limit",
            "Part of the component gets hotter than its material is rated for.",
            f"Peak {Tmax - 273.15:.0f} °C vs maximum service temperature {limit - 273.15:.0f} °C (temperatures passed in K).",
            [_ev("max temperature", Tmax), _ev("limit", limit)],
            [Suggestion("Improve heat removal (fins, higher convection, conductive path) or use a higher-temperature material",
                        "Lowers peak temperature or raises the allowable.", "Margin restored", ["Mass/cost"], "Thermal re-run")],
            impact=0.9))
    return out


RULESETS = {"aero": aero_rules, "structural": structural_rules, "vehicle": vehicle_rules, "thermal": thermal_rules}


def aero_context(forces: dict, summary: dict | None = None, **extra) -> dict:
    """Context for ``aero_rules`` from post.wall_forces (+ summarize_history): convergence,
    the window-averaged axial breakdown when available, per-part drag, reference area."""
    summary = summary or {}
    ctx = {"convergence": summary, "drag_bins": summary.get("bins") or forces.get("bins"),
           "ref_area": forces.get("ref_area"),
           "part_cd": {k: v["Cd"] for k, v in (forces.get("parts") or {}).items()}}
    ctx.update(extra)
    return ctx


def analyze(metrics: dict, ctx: dict | None = None, kinds: list | None = None) -> list[dict]:
    ctx = ctx or {}
    out = []
    for k in (kinds or RULESETS):
        out.extend(RULESETS[k](metrics, ctx))
    out.sort(key=lambda i: (-SEVERITY_RANK[i.severity], -i.impact))
    return [i.to_dict() for i in out]
