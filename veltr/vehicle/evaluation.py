"""Evaluation of automated driving sessions.

Turns the laps driven by the automated drivers (``driver.drive``) into:

* measures taken from the simulated telemetry (sideslip, grip use per axle, lock-ups, wheelspin, tyre
  temperatures, ride height, time on the rev limiter, steering gradient...),
* 0-100 scores for drivability, stability, predictability, difficulty, mistake recovery and overall
  performance,
* engineering feedback per corner and phase (entry, mid-corner, exit) and for the whole lap,
* suggested vehicle changes, each checked by driving the changed car again (``verify``),
* lap comparisons (time difference along the lap, time per corner) and the adaptation summary.

Every number carries its basis:

``calculated``  read from the simulated telemetry of the physics model (as good as the model and its inputs)
``estimated``   a fit or a statistic over few samples (for example the adaptation time constant)
``judgement``   a scoring rule that turns calculated measures into a grade; the rule is stated with the score

None of this is a safety assessment or a substitute for physical testing.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

import numpy as np

from . import driver as DR
from . import dynamics as D
from .model import G, Vehicle

BASIS = {
    "calculated": "Read from the simulated telemetry of the vehicle model.",
    "estimated": "A fit or statistic over few samples; indicative.",
    "judgement": "A scoring rule applied to calculated measures; the rule is stated.",
}

SCORE_RULES = {
    "stability": "100 x exp(-max(time per lap with the rear tyres past their peak slip angle and ahead of the fronts - "
                 "0.2 s, 0) / 1.5 s) x exp(-(incidents per 100 km of the advanced, professional and optimal drivers + 0.25 x "
                 "those of the beginner and intermediate) / 8).",
    "predictability": "100 x exp(-max(lap time spread - 0.3 %, 0) / 1 %) x exp(-max(drop in understeer gradient from low "
                      "to high lateral g, 0) / 1.5 deg/g) x exp(-max(spread of the minimum corner speeds - 1 %, 0) / 2 %). "
                      "Spreads are taken after the driver settled, with any remaining trend removed.",
    "drivability": "100 x exp(-max(intermediate's best lap / optimal best lap - 1.08, 0) / 0.15) x exp(-incidents per 100 km "
                   "of the beginner and intermediate / 15).",
    "difficulty": "100 x (0.45 x min(beginner's gap to the optimal lap / 35 %, 1) + 0.35 x min(beginner and intermediate "
                  "incidents per 100 km / 12, 1) + 0.2 x min(laps the professional needs to settle / 8, 1)). Higher is harder.",
    "mistake_recovery": "100 x share of the drivers' mistakes not followed by a spin or excursion in the same corner x "
                        "exp(-mean time lost in that corner / 1.5 s).",
    "overall": "Weighted mean of the available scores: pace 30 % (quasi-steady lap time / optimal driver's best lap), "
               "drivability 20 %, stability 20 %, predictability 15 %, mistake recovery 15 %.",
}


# ------------------------------------------------------------------ per-lap measures
def _stations(road: D.Road, s: np.ndarray) -> np.ndarray:
    N = len(road.table)
    idx = np.round(np.asarray(s) / (road.length / N)).astype(int)
    return idx % N if road.closed else np.clip(idx, 0, N - 1)


def _driven(vehicle: Vehicle) -> list[int]:
    ax = vehicle.powertrain.driven_axle
    return [0, 1] if ax == "front" else [2, 3] if ax == "rear" else [0, 1, 2, 3]


def _spin_slip(vehicle: Vehicle) -> float:
    """Slip ratio above which a driven tyre is past its peak (wheelspin), at the static load of a driven wheel."""
    driven = _driven(vehicle)
    t = vehicle.tire_front if driven[0] < 2 else vehicle.tire_rear
    fz = vehicle.mass * G * (vehicle.weight_front if driven[0] < 2 else 1 - vehicle.weight_front) / 2
    try:
        _f, k = t.peak_longitudinal(fz)
        return float(abs(k)) * 1.3
    except Exception:
        return 0.15


def _peak_alpha_deg(vehicle: Vehicle) -> tuple[float, float]:
    """Slip angle of peak side force of the front and rear tyres at their static loads (deg)."""
    W = vehicle.mass * G
    out = []
    for tyre, share in ((vehicle.tire_front, vehicle.weight_front), (vehicle.tire_rear, 1 - vehicle.weight_front)):
        try:
            out.append(math.degrees(float(tyre.peak_lateral(W * share / 2)[1])))
        except Exception:
            out.append(8.0)
    return out[0], out[1]


def _saturation(d: dict, vehicle: Vehicle) -> tuple[np.ndarray, np.ndarray]:
    """Front and rear axle slip angle as a share of the tyres' peak slip angle (1 = at the peak of side force)."""
    pf, pr = _peak_alpha_deg(vehicle)
    sf = 0.5 * (np.abs(np.asarray(d["alpha_fl"], float)) + np.abs(np.asarray(d["alpha_fr"], float))) / pf
    sr = 0.5 * (np.abs(np.asarray(d["alpha_rl"], float)) + np.abs(np.asarray(d["alpha_rr"], float))) / pr
    return sf, sr


def lap_measures(lap: DR.LapRecord, vehicle: Vehicle, road: D.Road, zone: np.ndarray, phase: np.ndarray) -> dict:
    """Calculated measures of one lap (all from its telemetry)."""
    d = {k: np.asarray(v, float) for k, v in lap.data.items()}
    t = d["t"] - d["t"][0]
    dt = np.clip(np.diff(t, append=t[-1]), 0.0, 1.0)
    st = _stations(road, lap.s)
    z, ph = zone[st], phase[st]
    beta = np.abs(d["beta"])
    ay = np.abs(d["ay"])
    corner = ay > 3.0
    brake, thr = d["brake"], d["throttle"]
    kap = np.stack([d[f"kappa_{w}"] for w in ("fl", "fr", "rl", "rr")])
    driven = _driven(vehicle)
    kspin = _spin_slip(vehicle)
    mid = (ph == 2) & (brake < 0.1) & (thr < 0.5) & corner
    sat_f, sat_r = _saturation(d, vehicle)
    brk = brake > 0.1
    trac = thr > 0.3
    out = {
        "lap": lap.number, "time": lap.time, "valid": lap.valid,
        "beta_p95_deg": float(np.percentile(beta[corner], 95)) if corner.any() else 0.0,
        "rear_sat_p95": float(np.percentile(sat_r[corner], 95)) if corner.any() else 0.0,
        "rear_slide_s": float(dt[(sat_r > 1.1) & (sat_r > sat_f)].sum()),
        "beta_max_deg": float(beta.max()),
        "grip_front_mid": float(d["grip_f"][mid].mean()) if mid.any() else None,
        "grip_rear_mid": float(d["grip_r"][mid].mean()) if mid.any() else None,
        "lock_front_share": float((kap[:2].min(axis=0)[brk] < -0.10).mean()) if brk.any() else 0.0,
        "lock_rear_share": float((kap[2:].min(axis=0)[brk] < -0.07).mean()) if brk.any() else 0.0,
        "abs_share": float((d["abs"][brk] > 0.5).mean()) if brk.any() else 0.0,
        "wheelspin_share": float((kap[driven].max(axis=0)[trac] > kspin).mean()) if trac.any() else 0.0,
        "max_decel_g": float(max(-d["ax"].min(), 0.0) / G),
        "max_lat_g": float(ay.max() / G),
        "v_max_kmh": float(d["v"].max() * 3.6),
        "tyre_mean_c": [float(d[f"tyre_{w}"].mean()) for w in ("fl", "fr", "rl", "rr")],
        "tyre_max_c": [float(d[f"tyre_{w}"].max()) for w in ("fl", "fr", "rl", "rr")],
        "ride_min_mm": [float(d["rh_f"].min()), float(d["rh_r"].min())],
    }
    unit = vehicle.powertrain.unit
    red = float(getattr(unit, "redline_rpm", 0.0) or getattr(unit, "max_rpm", 0.0) or 0.0)
    out["limiter_share"] = float(dt[d["rpm"] >= 0.985 * red].sum() / max(t[-1], 1e-6)) if red > 0 else 0.0
    out["top_gear_share"] = float(dt[d["gear"] >= len(vehicle.powertrain.gear_ratios)].sum() / max(t[-1], 1e-6))
    full = thr > 0.9
    out["lugging_share"] = float((d["rpm"][full] < 0.6 * red).mean()) if (red > 0 and full.any()) else 0.0
    # steering gradient: road-wheel angle beyond the kinematic (Ackermann) angle, per g, in steady cornering
    v = np.maximum(d["v"], 1.0)
    steady = (ph == 2) & (brake < 0.05) & (beta < 3.0) & (ay > 2.0) & (thr < 0.6)
    kin = vehicle.wheelbase * d["r"] / v  # deg (r in deg/s)
    sgn = np.sign(d["ay"])
    excess = (d["steer"] - kin) * sgn
    g = ay / G
    out["steer_gradient"] = {}
    if steady.sum() > 20:
        gmax = float(g[steady].max())
        for name, lo, hi in (("low", 0.2, 0.5), ("high", 0.5, max(gmax, 0.55))):
            m = steady & (g >= lo) & (g < hi)
            if m.sum() > 10:
                out["steer_gradient"][name] = float(np.median(excess[m] / g[m]))
    # minimum speed per corner (where the zone's mid-corner phase is)
    vmin = {}
    for ci in np.unique(z[z >= 0]):
        m = (z == ci) & (ph == 2)
        if m.any():
            vmin[int(ci)] = float(d["v"][m].min())
    out["v_min_corner"] = vmin
    return out


# ------------------------------------------------------------------ scores for one test case
@dataclass
class CaseResult:
    """All automated runs of one vehicle on one track in one weather, by skill (each skill may have repeats)."""
    vehicle: Vehicle
    road: D.Road
    weather: D.Weather
    runs: dict  # skill key -> list[DriveResult]
    qss_time: float | None = None
    label: str = ""
    meta: dict = field(default_factory=dict)


def _laps(runs: list) -> list:
    return [lp for r in runs for lp in r.laps]


def _incidents_per_100km(runs: list, road_len: float) -> float:
    n = sum(lp.incidents for r in runs for lp in r.laps)
    km = sum(len(r.laps) for r in runs) * road_len / 1000.0
    return 100.0 * n / km if km > 0 else 0.0


def _best(runs: list) -> float | None:
    t = [lp.time for lp in _laps(runs) if lp.valid]
    return float(min(t)) if t else None


def _detrended_spread(vals) -> float:
    """Standard deviation relative to the mean after removing a straight-line trend (lap-to-lap scatter, not learning)."""
    y = np.asarray(vals, float)
    x = np.arange(len(y))
    if len(y) >= 3:
        y = y - np.polyval(np.polyfit(x, y, 1), x) + y.mean()
    return float(np.std(y, ddof=1 if len(y) > 2 else 0) / max(np.mean(y), 1e-9))


def qss_on_line(vehicle: Vehicle, road: D.Road, line, rho: float = 1.204) -> float:
    """Quasi-steady lap time on the automated drivers' racing line (the calculated limit to compare them with)."""
    from .lapsim import Track, simulate_lap
    T = road.table
    tr = Track("racing line", np.asarray(line.x, float), np.asarray(line.y, float), np.asarray(T[:, D.T_Z], float),
               np.asarray(T[:, D.T_BK], float), width=2 * road.half_width, closed=road.closed)
    return float(simulate_lap(vehicle, tr, ds=2.0, rho=rho).lap_time)


def _zone_arrays(case: CaseResult):
    any_run = next(r for rs in case.runs.values() for r in rs)
    return DR.zones(case.road, any_run.corners)


def scores(case: CaseResult, measures: dict | None = None) -> dict:
    """Scores (0-100) of one test case with the measures they come from. ``measures``: skill -> [lap_measures]."""
    zone, phase = _zone_arrays(case)
    L = case.road.length
    if measures is None:
        measures = {k: [lap_measures(lp, case.vehicle, case.road, zone, phase) for lp in _laps(rs)] for k, rs in case.runs.items()}
    have = [k for k in DR.SKILL_ORDER if k in case.runs]
    best = {k: _best(case.runs[k]) for k in have}
    inc = {k: _incidents_per_100km(case.runs[k], L) for k in have}
    ref_key = "optimal" if best.get("optimal") else next((k for k in reversed(have) if best.get(k)), None)
    hi = [k for k in have if k in ("advanced", "professional", "optimal")]
    lo = [k for k in have if k in ("beginner", "intermediate")]
    inc_hi = float(np.mean([inc[k] for k in hi])) if hi else 0.0
    inc_lo = float(np.mean([inc[k] for k in lo])) if lo else 0.0
    out: dict = {"measures": {}, "scores": {}, "rules": SCORE_RULES}

    def meas(name, value, unit, basis="calculated", label=""):
        out["measures"][name] = {"value": value, "unit": unit, "basis": basis, "label": label or name}

    for k in have:
        meas(f"best_lap_{k}", best[k], "s", label=f"Best clean lap ({DR.SKILLS[k].name})")
        meas(f"incidents_per_100km_{k}", inc[k], "1/100 km", label=f"Spins and excursions ({DR.SKILLS[k].name})")
    if case.qss_time:
        meas("qss_lap", case.qss_time, "s", label="Quasi-steady lap time (calculated limit on the same line)")

    # ---- stability
    ref_laps = [m for k in (hi or have) for m in measures[k] if m["valid"]]
    if ref_laps:
        b95 = float(np.median([m["beta_p95_deg"] for m in ref_laps]))
        meas("beta_p95", b95, "deg", label="95th percentile body sideslip in corners (expert laps)")
        r95 = float(np.median([m["rear_sat_p95"] for m in ref_laps]))
        meas("rear_saturation_p95", r95, "", label="95th percentile rear slip angle / peak slip angle in corners")
        slide = float(np.median([m["rear_slide_s"] for m in ref_laps]))
        meas("slide_time", slide, "s/lap", label="Time with the rear past its peak slip and ahead of the front (expert laps)")
        stab = 100 * math.exp(-max(slide - 0.2, 0) / 1.5) * math.exp(-(inc_hi + 0.25 * inc_lo) / 8.0)
        out["scores"]["stability"] = {"value": stab, "basis": "judgement"}
    # ---- predictability
    pro = "professional" if "professional" in have else (hi[-1] if hi else (have[-1] if have else None))
    if pro:
        res0 = case.runs[pro]
        cvs, dks, vcv = [], [], []
        for r in res0:
            ad = r.adaptation or DR.adaptation(r)
            start = (ad.get("settled_lap") or max(1, len(r.laps) // 2)) - 1
            tt = [lp.time for lp in r.laps[start:] if lp.valid]
            if len(tt) >= 3:
                cvs.append(100 * _detrended_spread(tt))
        pm = [m for m in measures[pro] if m["valid"]]
        pm = pm[len(pm) // 2:] if len(pm) >= 4 else pm  # the later laps: less of the learning in the spread
        for m in pm:
            sg = m["steer_gradient"]
            if "low" in sg and "high" in sg:
                dks.append(sg["low"] - sg["high"])
        if pm:
            corners = sorted({c for m in pm for c in m["v_min_corner"]})
            for c in corners:
                vals = [m["v_min_corner"][c] for m in pm if c in m["v_min_corner"]]
                if len(vals) >= 3:
                    vcv.append(100 * _detrended_spread(vals))
        cv = float(np.mean(cvs)) if cvs else None
        dk = float(np.median(dks)) if dks else None
        vc = float(np.mean(vcv)) if vcv else None
        meas("lap_spread", cv, "%", label=f"Lap time spread after settling ({DR.SKILLS[pro].name})")
        meas("understeer_drop", dk, "deg/g", label="Drop of the steering gradient from low to high lateral g")
        meas("corner_speed_spread", vc, "%", label="Spread of minimum corner speeds lap to lap")
        if cv is not None or dk is not None:
            pr = 100 * math.exp(-max((cv or 0) - 0.3, 0) / 1.0) * math.exp(-max(dk or 0, 0) / 1.5) * math.exp(-max((vc or 0) - 1.0, 0) / 2.0)
            out["scores"]["predictability"] = {"value": pr, "basis": "judgement"}
        sgs = [m["steer_gradient"] for m in pm if m["steer_gradient"]]
        if sgs:
            lo_g = [s["low"] for s in sgs if "low" in s]
            hi_g = [s["high"] for s in sgs if "high" in s]
            meas("steer_gradient_low", float(np.median(lo_g)) if lo_g else None, "deg/g", label="Steering gradient 0.2-0.5 g (understeer > 0)")
            meas("steer_gradient_high", float(np.median(hi_g)) if hi_g else None, "deg/g", label="Steering gradient above 0.5 g")
    # ---- drivability and difficulty
    if ref_key and best.get(ref_key):
        tref = best[ref_key]
        if best.get("intermediate"):
            gap_i = best["intermediate"] / tref - 1
            meas("gap_intermediate", 100 * gap_i, "%", label="Intermediate driver's best lap behind the reference")
            out["scores"]["drivability"] = {"value": 100 * math.exp(-max(gap_i - 0.08, 0) / 0.15) * math.exp(-inc_lo / 15.0),
                                            "basis": "judgement"}
        if best.get("beginner"):
            gap_b = best["beginner"] / tref - 1
            meas("gap_beginner", 100 * gap_b, "%", label="Beginner's best lap behind the reference")
            settle = None
            if pro:
                sl = [(r.adaptation or {}).get("settled_lap") for r in case.runs[pro]]
                sl = [x for x in sl if x]
                settle = float(np.median(sl)) if sl else float(max(len(r.laps) for r in case.runs[pro]))
            dif = 100 * (0.45 * min(gap_b / 0.35, 1) + 0.35 * min(inc_lo / 12.0, 1) + 0.2 * min((settle or 0) / 8.0, 1))
            out["scores"]["difficulty"] = {"value": float(np.clip(dif, 0, 100)), "basis": "judgement"}
        if case.qss_time:
            pot = case.qss_time / tref
            meas("usable_potential", 100 * pot, "%", label=f"Quasi-steady lap / {DR.SKILLS[ref_key].name} driver's best lap")
            out["scores"]["pace"] = {"value": float(np.clip(100 * pot, 0, 100)), "basis": "judgement"}
    # ---- mistake recovery
    rec = mistake_recovery(case)
    if rec["mistakes"]:
        meas("mistakes", rec["mistakes"], "", label="Mistakes made by the drivers (simulated)")
        meas("mistakes_recovered", 100 * rec["recovered_share"], "%", label="Mistakes without a spin or excursion")
        meas("mistake_time_loss", rec["mean_loss_s"], "s", label="Mean time lost in the corner of a mistake")
        out["scores"]["mistake_recovery"] = {"value": 100 * rec["recovered_share"] * math.exp(-max(rec["mean_loss_s"] or 0, 0) / 1.5),
                                             "basis": "judgement"}
    out["mistake_detail"] = rec
    # ---- overall
    w = {"pace": 0.30, "drivability": 0.20, "stability": 0.20, "predictability": 0.15, "mistake_recovery": 0.15}
    num = sum(w[k] * out["scores"][k]["value"] for k in w if k in out["scores"])
    den = sum(w[k] for k in w if k in out["scores"])
    if den > 0:
        out["scores"]["overall"] = {"value": num / den, "basis": "judgement",
                                    "from": [k for k in w if k in out["scores"]]}
    return out


def mistake_recovery(case: CaseResult) -> dict:
    """Mistakes the drivers made (late braking, too fast in, lifting, early throttle, off line), whether a spin or
    excursion followed in the same corner, and the time lost there (calculated against the driver's median
    time for that corner on clean laps)."""
    total, ok, losses, by_kind = 0, 0, [], {}
    for k, runs in case.runs.items():
        for r in runs:
            med = {}
            clean = [lp for lp in r.laps if lp.valid and lp.zone_times]
            if clean:
                zt = np.array([[np.nan if x is None else x for x in lp.zone_times] for lp in clean], float)
                med = {i: float(np.nanmedian(zt[:, i])) for i in range(zt.shape[1]) if np.isfinite(zt[:, i]).any()}
            evs = r.events
            for lp in r.laps:
                for e in lp.mistakes:
                    total += 1
                    kind = e.get("mistake")
                    after = [x for x in evs if x["kind"] in ("spin", "off", "stuck") and x["corner"] == e["corner"]
                             and 0 <= x["t"] - e["t"] < 12.0]
                    b = by_kind.setdefault(kind, {"n": 0, "recovered": 0})
                    b["n"] += 1
                    if not after:
                        ok += 1
                        b["recovered"] += 1
                        ci = e["corner"]
                        if lp.zone_times and ci < len(lp.zone_times) and lp.zone_times[ci] is not None and ci in med:
                            losses.append(lp.zone_times[ci] - med[ci])
    return {"mistakes": total, "recovered": ok, "recovered_share": ok / total if total else None,
            "mean_loss_s": float(np.mean(losses)) if losses else None, "by_kind": by_kind, "basis": "calculated"}


# ------------------------------------------------------------------ engineering feedback
PHASES = {1: "entry", 2: "mid-corner", 3: "exit"}


def feedback(case: CaseResult) -> list[dict]:
    """Findings per corner and phase and for the whole lap, from the expert drivers' clean laps."""
    zone, phase = _zone_arrays(case)
    v = case.vehicle
    have = [k for k in DR.SKILL_ORDER if k in case.runs]
    use = [k for k in have if k in ("professional", "optimal")] or have[-1:]
    laps = [lp for k in use for lp in _laps(case.runs[k]) if lp.valid] or [lp for k in use for lp in _laps(case.runs[k])]
    if not laps:
        return []
    corners = next(r for rs in case.runs.values() for r in rs).corners
    driven = _driven(v)
    kspin = _spin_slip(v)
    out: list[dict] = []

    def add(kind, title, text, severity, value, unit, threshold, corner=None, ph=None, suggest=()):
        out.append({"kind": kind, "title": title, "text": text, "severity": float(np.clip(severity, 0, 1)),
                    "value": value, "unit": unit, "threshold": threshold, "corner": corner, "phase": ph,
                    "laps": len(laps), "basis": "calculated", "suggest": list(suggest)})

    cat = {k: np.concatenate([np.asarray(lp.data[k], float) for lp in laps]) for k in laps[0].data}
    st = np.concatenate([_stations(case.road, lp.s) for lp in laps])
    z, ph = zone[st], phase[st]
    kap = np.stack([cat[f"kappa_{w}"] for w in ("fl", "fr", "rl", "rr")])
    sf, sr = _saturation(cat, v)
    for ci, c in enumerate(corners):
        cid = c["id"]
        where = f"corner {cid} ({c['name'] + ', ' if c.get('name') else ''}{c['direction']}, R{c['radius']:.0f} m)"
        # entry: braking into the corner
        m = (z == ci) & ((ph == 1) | (ph == 2)) & (cat["brake"] > 0.1)
        if m.sum() > 5:
            lead = float(np.percentile(sr[m] - sf[m], 95))  # how far the rear runs ahead of the front
            r95 = float(np.percentile(sr[m], 95))
            f50 = float(np.median(sf[m] - sr[m]))
            lr = float((kap[2:, m].min(axis=0) < -0.07).mean())
            if r95 > 0.9 and lead > 0.1:
                add("entry_oversteer", "Rear-limited on the brakes",
                    f"At {where} the rear tyres reach {100 * r95:.0f} % of their peak slip angle under braking, "
                    f"{100 * lead:.0f} points ahead of the fronts: the car rotates on entry and less experienced drivers "
                    f"spin here.", max((r95 - 0.85) / 0.4, (lead - 0.05) / 0.3), 100 * r95, "% of peak slip", 90, cid, "entry",
                    ("brake_bias_fwd", "rear_arb_soft"))
            elif f50 > 0.25 and float(np.percentile(sf[m], 95)) > 0.9 and lr < 0.05:
                add("entry_understeer", "Front-limited on the brakes",
                    f"At {where} the fronts are at their limit under braking while the rears have grip in hand (front slip "
                    f"{100 * f50:.0f} points nearer its peak): turn-in on the brakes pushes wide.",
                    (f50 - 0.2) / 0.3, 100 * f50, "points", 25, cid, "entry", ("brake_bias_rwd",))
        # mid-corner balance
        m = (z == ci) & (ph == 2) & (cat["brake"] < 0.1) & (cat["throttle"] < 0.5) & (np.abs(cat["ay"]) > 3.0)
        if m.sum() > 5:
            bal = float(np.mean(cat["grip_f"][m] - cat["grip_r"][m]))
            if bal > 0.10:
                add("mid_understeer", "Understeer mid-corner",
                    f"At {where} the front tyres use {bal:.2f} more of their grip than the rears: the front axle limits the "
                    f"cornering speed.", (bal - 0.05) / 0.3, bal, "", 0.10, cid, "mid-corner", ("front_arb_soft", "rear_arb_stiff"))
            elif bal < -0.10:
                add("mid_oversteer", "Oversteer mid-corner",
                    f"At {where} the rear tyres use {-bal:.2f} more of their grip than the fronts: the rear axle limits the "
                    f"cornering speed and the car needs correcting.", (-bal - 0.05) / 0.3, bal, "", -0.10, cid, "mid-corner",
                    ("rear_arb_soft", "front_arb_stiff"))
        # exit: traction
        m = (z == ci) & ((ph == 3) | (ph == 2)) & (cat["throttle"] > 0.3)
        if m.sum() > 5:
            spin = float((kap[driven][:, m].max(axis=0) > kspin).mean())
            pairs = [(0, 1)] if driven == [0, 1] else [(2, 3)] if driven == [2, 3] else [(0, 1), (2, 3)]
            inside = float(np.mean([np.mean(np.abs(kap[a, m] - kap[b, m]) > 0.05) for a, b in pairs]))
            rex = float(np.percentile(sr[m] - sf[m], 95))
            r95x = float(np.percentile(sr[m], 95))
            if spin > 0.15:
                sug = ("lsd",) if v.powertrain.differential.kind == "open" and inside > 0.08 else ("tc",)
                add("exit_wheelspin", "Wheelspin on the exit",
                    f"At {where} a driven wheel is past its peak slip for {100 * spin:.0f} % of the exit"
                    + (f"; mostly the inside wheel ({100 * inside:.0f} % with a left-right slip difference), typical of an open "
                       f"differential" if inside > 0.08 else "") + ".", (spin - 0.1) / 0.4, 100 * spin, "%", 15, cid, "exit", sug)
            if r95x > 1.0 and rex > 0.1 and driven != [0, 1]:
                add("exit_oversteer", "Power oversteer on the exit",
                    f"At {where} the rear tyres pass their peak slip angle under power ({100 * r95x:.0f} % of it) ahead of "
                    f"the fronts: the car slides at the rear on the exit.", (r95x - 0.9) / 0.4, 100 * r95x, "% of peak slip", 100,
                    cid, "exit", ("rear_arb_soft", "lsd" if v.powertrain.differential.kind == "open" else "tc"))
    # ---- whole lap
    ms = [lap_measures(lp, v, case.road, zone, phase) for lp in laps]
    tm = np.array([m["tyre_mean_c"] for m in ms]).mean(axis=0)
    names = ("front left", "front right", "rear left", "rear right")
    for i, tyre in enumerate((v.tire_front, v.tire_front, v.tire_rear, v.tire_rear)):
        hot = tyre.T_opt + 0.5 * tyre.T_window
        cold = tyre.T_opt - 0.5 * tyre.T_window
        if tm[i] > hot:
            add("tyre_hot", f"{names[i].capitalize()} tyre overheats",
                f"The {names[i]} tyre averages {tm[i]:.0f} °C over a lap, above its window ({tyre.T_opt:.0f} ± {tyre.T_window / 2:.0f} °C): "
                "grip falls as the stint goes on.", (tm[i] - hot) / tyre.T_window, float(tm[i]), "°C", hot, None, None,
                ("rear_arb_soft",) if i >= 2 else ("front_arb_soft",))
        elif tm[i] < cold:
            add("tyre_cold", f"{names[i].capitalize()} tyre below its window",
                f"The {names[i]} tyre averages {tm[i]:.0f} °C, below its window ({tyre.T_opt:.0f} ± {tyre.T_window / 2:.0f} °C): "
                "it does not reach its best grip at this pace.", (cold - tm[i]) / tyre.T_window, float(tm[i]), "°C", cold)
    rmin = np.array([m["ride_min_mm"] for m in ms]).min(axis=0)
    for i, ax in enumerate(("front", "rear")):
        if rmin[i] < 5.0:
            add("bottoming", f"{ax.capitalize()} bottoms out", f"The {ax} ride height drops to {rmin[i]:.0f} mm: the floor or the "
                "bump stops take load, which upsets grip and aero.", (5.0 - rmin[i]) / 20.0, float(rmin[i]), "mm", 5.0, None, None,
                (f"{ax}_springs_stiff",))
    lim = float(np.mean([m["limiter_share"] for m in ms]))
    if lim > 0.01:
        add("limiter", "On the rev limiter", f"The engine sits on the rev limiter for {100 * lim:.1f} % of the lap: a longer final "
            "drive or top gear would let the car keep accelerating.", lim / 0.05, 100 * lim, "%", 1.0, None, None, ("final_longer",))
    lug = float(np.mean([m["lugging_share"] for m in ms]))
    if lug > 0.25:
        add("gearing_long", "Gearing long for this track", f"At full throttle the engine runs below 60 % of its maximum speed for "
            f"{100 * lug:.0f} % of the time: a shorter final drive would keep it nearer its power peak out of the corners.",
            (lug - 0.2) / 0.4, 100 * lug, "%", 25, None, None, ("final_shorter",))
    # brake balance against the ideal distribution at the deceleration reached
    dmax = float(np.median([m["max_decel_g"] for m in ms]))
    if dmax > 0.3:
        b = v.wheelbase * v.weight_front  # CG to rear axle
        ideal = (b + v.cg_height * dmax) / v.wheelbase
        lf = float(np.mean([m["lock_front_share"] for m in ms]))
        lr = float(np.mean([m["lock_rear_share"] for m in ms]))
        if v.brake_bias_front < ideal - 0.03 or lr > lf + 0.1:
            add("brake_rear_biased", "Brake balance behind the ideal",
                f"Front brake share {100 * v.brake_bias_front:.0f} % against an ideal of {100 * ideal:.0f} % at the {dmax:.2f} g reached "
                "(rigid-body load transfer): the rears reach their limit first.", (ideal - v.brake_bias_front) / 0.1, 100 * v.brake_bias_front,
                "%", 100 * ideal, None, None, ("brake_bias_fwd",))
        elif v.brake_bias_front > ideal + 0.08 and lf > 0.2:
            add("brake_front_biased", "Brake balance well forward of the ideal",
                f"Front brake share {100 * v.brake_bias_front:.0f} % against an ideal of {100 * ideal:.0f} % at {dmax:.2f} g: the "
                "rear brakes are under-used and stopping distances grow.", (v.brake_bias_front - ideal - 0.05) / 0.1,
                100 * v.brake_bias_front, "%", 100 * ideal, None, None, ("brake_bias_rwd",))
    laps_total = sum(len(r.laps) for rs in case.runs.values() for r in rs)
    out.extend(_incident_findings(case, incident_causes(case), laps_total))
    out.sort(key=lambda f: -f["severity"])
    return out


def incident_causes(case: CaseResult) -> list[dict]:
    """Where the drivers spun or went off, by corner, with what the telemetry shows in the 2.5 s before each one."""
    v = case.vehicle
    spots: dict[int, dict] = {}
    for k, runs in case.runs.items():
        for r in runs:
            for e in r.events:
                if e["kind"] not in ("spin", "off", "stuck"):
                    continue
                lp = next((x for x in r.laps if float(x.data["t"][0]) - 1.0 <= e["t"] <= float(x.data["t"][-1]) + 4.0), None)
                cause = "unknown"
                if e.get("mistake"):
                    cause = f"driver mistake ({e['mistake'].replace('_', ' ')})"
                elif lp is not None:
                    d = {c: np.asarray(lp.data[c], float) for c in ("t", "brake", "throttle", "beta", "alpha_fl", "alpha_fr",
                                                                    "alpha_rl", "alpha_rr")}
                    m = (d["t"] >= e["t"] - 2.5) & (d["t"] <= e["t"])
                    if m.sum() > 3:
                        sf, sr = _saturation(d, v)
                        j = np.flatnonzero(m)
                        k0 = j[np.argmax(sr[m] - sf[m])]
                        rear_led = sr[k0] > 1.0 and sr[k0] > sf[k0] + 0.1
                        b = d["beta"][m]
                        swap = b.max() > 3.0 and b.min() < -3.0
                        if rear_led and d["brake"][k0] > 0.1:
                            cause = "rear-led slide on the brakes"
                        elif rear_led and d["throttle"][k0] > 0.3:
                            cause = "rear-led slide under power"
                        elif rear_led:
                            cause = "rear-led slide off the pedals (lift-off)"
                        elif float(np.max(sf[m])) > 1.1:
                            cause = "front-led: ran wide"
                        if swap and rear_led:
                            cause += " after a slide the other way"
                sp = spots.setdefault(e["corner"], {"corner": e["corner"] + 1 if e["corner"] >= 0 else None, "count": 0,
                                                    "by_skill": {}, "causes": {}, "kinds": {}})
                sp["count"] += 1
                sp["by_skill"][k] = sp["by_skill"].get(k, 0) + 1
                sp["causes"][cause] = sp["causes"].get(cause, 0) + 1
                sp["kinds"][e["kind"]] = sp["kinds"].get(e["kind"], 0) + 1
    out = sorted(spots.values(), key=lambda x: -x["count"])
    for sp in out:
        sp["main_cause"] = max(sp["causes"], key=sp["causes"].get)
        sp["basis"] = "calculated"
    return out


_CAUSE_FIX = {"rear-led slide on the brakes": ("brake_bias_fwd", "rear_arb_soft"),
              "rear-led slide under power": ("rear_arb_soft", "lsd", "tc"),
              "rear-led slide off the pedals (lift-off)": ("rear_arb_soft", "front_arb_stiff"),
              "front-led: ran wide": ("front_arb_soft", "rear_arb_stiff")}


def _incident_findings(case: CaseResult, spots: list[dict], laps_total: int) -> list[dict]:
    out = []
    corners = next(r for rs in case.runs.values() for r in rs).corners
    for sp in spots:
        if sp["count"] < 2 and laps_total > 6:
            continue
        cause = sp["main_cause"]
        base = cause.replace(" after a slide the other way", "")
        sug = list(_CAUSE_FIX.get(base, ()))
        if base == "rear-led slide under power" and case.vehicle.powertrain.differential.kind != "open":
            sug = [x for x in sug if x != "lsd"]
        c = corners[sp["corner"] - 1] if sp["corner"] else None
        where = f"corner {c['id']} ({c['name'] + ', ' if c.get('name') else ''}{c['direction']}, R{c['radius']:.0f} m)" if c else "a straight"
        who = ", ".join(f"{n} by the {DR.SKILLS[k].name.lower()} driver" if k in DR.SKILLS else f"{n} ({k})"
                        for k, n in sp["by_skill"].items())
        out.append({"kind": "incident_hotspot", "title": f"Incidents at {where}",
                    "text": f"{sp['count']} spin(s) or excursion(s) at {where}: {who}. Most were a {cause}.",
                    "severity": float(min(0.3 + 0.15 * sp["count"], 1.0)), "value": sp["count"], "unit": "", "threshold": 1,
                    "corner": sp["corner"], "phase": None, "laps": laps_total, "basis": "calculated", "suggest": sug})
    return out


# ------------------------------------------------------------------ suggested changes
CHANGES = {
    "front_arb_soft": ("Softer front anti-roll bar (-30 %)", [("arb_front", "mul", 0.7)]),
    "front_arb_stiff": ("Stiffer front anti-roll bar (+30 %)", [("arb_front", "mul", 1.3)]),
    "rear_arb_soft": ("Softer rear anti-roll bar (-30 %)", [("arb_rear", "mul", 0.7)]),
    "rear_arb_stiff": ("Stiffer rear anti-roll bar (+30 %)", [("arb_rear", "mul", 1.3)]),
    "brake_bias_fwd": ("Brake balance 3 % forward", [("brake_bias_front", "add", 0.03)]),
    "brake_bias_rwd": ("Brake balance 3 % rearward", [("brake_bias_front", "add", -0.03)]),
    "lsd": ("Limited-slip differential (clutch type, 40 % drive / 20 % coast locking, 50 N m preload)",
            [("powertrain.differential.kind", "set", "lsd"), ("powertrain.differential.locking_power", "set", 0.4),
             ("powertrain.differential.locking_coast", "set", 0.2), ("powertrain.differential.preload", "set", 50.0)]),
    "tc": ("Traction control on", [("@aids.tc", "set", True)]),
    "final_longer": ("Final drive 7 % longer", [("powertrain.final_drive", "mul", 0.93)]),
    "final_shorter": ("Final drive 7 % shorter", [("powertrain.final_drive", "mul", 1.07)]),
    "front_springs_stiff": ("Front springs 20 % stiffer", [("wheel_rate_front", "mul", 1.2)]),
    "rear_springs_stiff": ("Rear springs 20 % stiffer", [("wheel_rate_rear", "mul", 1.2)]),
}


def suggestions(findings: list[dict], limit: int = 4) -> list[dict]:
    """Candidate changes ranked by the severity of the findings they address."""
    score: dict[str, float] = {}
    why: dict[str, list] = {}
    for f in findings:
        for i, key in enumerate(f.get("suggest") or []):
            w = f["severity"] * (1.0 if i == 0 else 0.6)
            score[key] = score.get(key, 0.0) + w
            why.setdefault(key, []).append(f["title"] + (f" (corner {f['corner']})" if f.get("corner") else ""))
    keys = sorted(score, key=lambda k: -score[k])
    # never suggest both directions of the same change
    opposite = {"front_arb_soft": "front_arb_stiff", "rear_arb_soft": "rear_arb_stiff", "brake_bias_fwd": "brake_bias_rwd",
                "final_longer": "final_shorter"}
    opposite.update({b: a for a, b in opposite.items()})
    out = []
    for k in keys:
        if any(o["key"] == opposite.get(k) for o in out):
            continue
        title, ops = CHANGES[k]
        out.append({"key": k, "title": title, "changes": [{"path": p, "op": op, "value": val} for p, op, val in ops],
                    "addresses": sorted(set(why[k])), "weight": score[k], "verified": None})
        if len(out) >= limit:
            break
    return out


def apply_changes(vehicle: Vehicle, changes: list[dict], aids: dict | None = None) -> tuple[Vehicle, dict]:
    """A copy of the vehicle (and driving aids) with the changes applied. Paths are dotted attribute names."""
    v = copy.deepcopy(vehicle)
    aids = dict(aids or {})
    for c in changes:
        path, op, val = c["path"], c["op"], c["value"]
        if path.startswith("@aids."):
            aids[path[6:]] = val
            continue
        obj = v
        parts = path.split(".")
        for p in parts[:-1]:
            obj = getattr(obj, p)
        cur = getattr(obj, parts[-1])
        new = val if op == "set" else cur * val if op == "mul" else cur + val
        if parts[-1] == "brake_bias_front":
            new = float(np.clip(new, 0.4, 0.9))
        setattr(obj, parts[-1], new)
    return v, aids


VERIFY_SKILL = DR.Skill(**{**DR.SKILLS["professional"].to_dict(), "key": "verification", "name": "Verification driver",
                           "steer_noise": 0.0, "pedal_noise": 0.0, "consistency": 0.0, "mistakes": 0.0, "perception": 0.0})


def verify_drive(vehicle: Vehicle, road: D.Road, weather: D.Weather, belief: DR.Belief | None, laps: int = 4,
                 seed: int = 11, aids: dict | None = None, tyres: str = "warm", line=None, corners=None,
                 options: D.Options | None = None, progress=None, stop=None) -> dict:
    """One verification drive: the professional without random variation, starting from what was learned about the
    base car; summarised over its last two laps (after re-adapting to any change)."""
    r = DR.drive(vehicle, road, weather, VERIFY_SKILL, laps=laps, seed=seed, options=options, line=line, corners=corners,
                 belief=belief.copy() if belief is not None else None, aids=aids, tyres=tyres, stop=stop, progress=progress)
    last = r.laps[-min(2, len(r.laps)):] if r.laps else []
    zone, phase = DR.zones(road, r.corners)
    ms = [lap_measures(lp, vehicle, road, zone, phase) for lp in last]
    bal = [m["grip_front_mid"] - m["grip_rear_mid"] for m in ms if m["grip_front_mid"] is not None]
    return {"lap_times": [lp.time for lp in r.laps], "mean_last": float(np.mean([lp.time for lp in last])) if last else None,
            "incidents": int(sum(lp.incidents for lp in r.laps)),
            "beta_p95": float(np.median([m["beta_p95_deg"] for m in ms])) if ms else None,
            "rear_slide_s": float(np.median([m["rear_slide_s"] for m in ms])) if ms else None,
            "balance_mid": float(np.median(bal)) if bal else None}


def verdict(base_run: dict, cand: dict, run: dict) -> dict:
    """Compare a changed car's verification drive with the base car's."""
    dt = (run["mean_last"] - base_run["mean_last"]) if (run["mean_last"] and base_run["mean_last"]) else None
    if dt is None:
        word = "no clean laps"
    elif run["incidents"] > base_run["incidents"]:
        word = "worse (more incidents)"
    elif dt < -0.002 * base_run["mean_last"]:
        word = "faster"
    elif dt > 0.003 * base_run["mean_last"]:
        word = "slower"
    elif (run["rear_slide_s"] is not None and base_run["rear_slide_s"] is not None
          and run["rear_slide_s"] < base_run["rear_slide_s"] - 0.3):
        word = "same pace, more stable"
    elif run["incidents"] < base_run["incidents"]:
        word = "same pace, fewer incidents"
    else:
        word = "no clear effect"
    c2 = dict(cand)
    c2["verified"] = {**run, "delta_s": dt, "verdict": word, "basis": "calculated"}
    return c2


VERIFY_NOTE = ("Professional without random variation (steering and pedal noise, lap-to-lap scatter and mistakes off), "
               "starting from what was learned about the base car; the last two laps of each drive are compared.")


def verify(base: Vehicle, road: D.Road, weather: D.Weather, candidates: list[dict], belief: DR.Belief | None,
           laps: int = 4, seed: int = 11, aids: dict | None = None, tyres: str = "warm", line=None, corners=None,
           options: D.Options | None = None, progress=None, stop=None) -> dict:
    """Drive the base car and each changed car with the same driver (sequentially; see ``verify_drive``)."""
    aids = aids or {}
    if line is None:
        line = DR.racing_line(road, car_width=max(base.track_front, base.track_rear) + 0.25)
    corners = corners if corners is not None else DR.find_corners(road, line)
    n = len(candidates) + 1

    def run(v, a, k):
        return verify_drive(v, road, weather, belief, laps, seed, a, tyres, line, corners, options, stop=stop,
                            progress=(lambda f, m: progress((k + f) / n, m)) if progress else None)

    base_run = run(base, aids, 0)
    out = {"driver": VERIFY_NOTE, "laps": laps, "base": base_run, "candidates": []}
    for k, c in enumerate(candidates, start=1):
        if stop is not None and stop():
            break
        v2, a2 = apply_changes(base, c["changes"], aids)
        out["candidates"].append(verdict(base_run, c, run(v2, a2, k)))
    return out


# ------------------------------------------------------------------ lap comparison
def delta_time(ref: DR.LapRecord, cmp: DR.LapRecord) -> dict:
    """Time gained or lost along the lap (cmp - ref, positive = slower), on the common distance grid."""
    s = np.asarray(ref.s, float)
    t1 = np.asarray(ref.data["t"], float) - float(ref.data["t"][0])
    t2 = np.interp(s, np.asarray(cmp.s, float), np.asarray(cmp.data["t"], float) - float(cmp.data["t"][0]))
    return {"s": s, "delta": t2 - t1, "v_ref": np.asarray(ref.data["v"], float),
            "v_cmp": np.interp(s, np.asarray(cmp.s, float), np.asarray(cmp.data["v"], float))}


def corner_times(case: CaseResult) -> dict:
    """Best clean time through each corner zone (approach, corner and exit), by skill."""
    out = {}
    for k in [k for k in DR.SKILL_ORDER if k in case.runs]:
        laps = [lp for lp in _laps(case.runs[k]) if lp.valid and lp.zone_times]
        if not laps:
            continue
        zt = np.array([[np.nan if x is None else x for x in lp.zone_times] for lp in laps], float)
        out[k] = [None if not np.isfinite(zt[:, i]).any() else float(np.nanmin(zt[:, i])) for i in range(zt.shape[1])]
    return out


def adaptation_summary(case: CaseResult) -> dict:
    """How long each automated driver took to get used to the car (from ``driver.adaptation`` per run)."""
    out = {}
    for k in [k for k in DR.SKILL_ORDER if k in case.runs]:
        reps = [r.adaptation or DR.adaptation(r) for r in case.runs[k]]
        adapted = [a for a in reps if a.get("status") == "adapted"]
        row = {"runs": len(reps), "adapted_runs": len(adapted), "status": reps[0].get("status") if len(reps) == 1 else
               (f"adapted in {len(adapted)} of {len(reps)} runs"), "detail": reps}
        if adapted:
            row["settled_lap"] = float(np.median([a["settled_lap"] for a in adapted]))
            row["time_to_adapt_s"] = float(np.median([a["time_to_adapt"] for a in adapted]))
            row["distance_to_adapt_m"] = float(np.median([a["distance_to_adapt"] for a in adapted]))
            row["improvement_pct"] = float(np.median([a["improvement_pct"] for a in adapted]))
        fits = [a["fit"] for a in reps if a.get("fit") and 0.1 <= a["fit"].get("tau_laps", 0) <= 2 * max(len(a["lap_times"]), 1)]
        if fits:
            row["tau_laps"] = float(np.median([f["tau_laps"] for f in fits]))
            row["fit_basis"] = "estimated"
        out[k] = row
    return out


def evaluate(case: CaseResult) -> dict:
    """The complete evaluation of one test case."""
    zone, phase = _zone_arrays(case)
    measures = {k: [lap_measures(lp, case.vehicle, case.road, zone, phase) for lp in _laps(rs)] for k, rs in case.runs.items()}
    sc = scores(case, measures)
    fb = feedback(case)
    return {"label": case.label, "scores": sc["scores"], "measures": sc["measures"], "rules": sc["rules"],
            "mistakes": sc["mistake_detail"], "incidents": incident_causes(case), "findings": fb, "suggestions": suggestions(fb),
            "adaptation": adaptation_summary(case), "corner_times": corner_times(case), "lap_measures": measures,
            "basis": BASIS}
