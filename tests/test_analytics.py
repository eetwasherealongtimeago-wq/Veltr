"""Comparison verdicts, insight rules and report generation."""
import numpy as np

from veltr.analytics import compare, insights, metrics, report
from veltr.analytics.metrics import Metric
from veltr.vehicle.lapsim import handling_circuit, simulate_lap
from veltr.vehicle.model import Vehicle


def test_comparison_respects_uncertainty_and_direction():
    base = {"Cd": Metric("Cd", 0.300, uncertainty=0.004, direction="min"),
            "downforce_N": Metric("downforce_N", 500.0, "N", uncertainty=10.0, direction="max"),
            "mass_kg": Metric("mass_kg", 10.0, "kg", direction="min"),
            "f1_Hz": Metric("f1_Hz", 40.0, "Hz")}
    new = {"Cd": Metric("Cd", 0.295, uncertainty=0.004, direction="min"),  # 0.005 < 2*0.0057 -> within
           "downforce_N": Metric("downforce_N", 560.0, "N", uncertainty=10.0, direction="max"),  # 60 > 28 -> improved
           "mass_kg": Metric("mass_kg", 10.5, "kg", direction="min"),  # 5% > 0.5% floor -> regressed
           "f1_Hz": Metric("f1_Hz", 45.0, "Hz", verified=False)}
    rows = {r["metric"]: r for r in compare.compare_metrics(base, new)}
    assert rows["Cd"]["verdict"] == "within uncertainty"
    assert rows["downforce_N"]["verdict"] == "improved"
    assert rows["mass_kg"]["verdict"] == "regressed"
    assert rows["f1_Hz"]["verdict"] == "changed" and not rows["f1_Hz"]["verified"]
    h = compare.headline(list(rows.values()))
    assert h["improved"] == ["downforce_N"] and h["regressed"] == ["mass_kg"] and h["unverified_changes"] == ["f1_Hz"]


def _md(**kw):
    return {k: Metric(k, v).to_dict() for k, v in kw.items()}


def test_aero_rules_trigger_on_evidence_only():
    m = _md(Cl=-0.4, downforce_N=800.0, aero_balance_front=0.62, blockage_ratio=0.02)
    ins = insights.analyze(m, {"weight_front": 0.45}, kinds=["aero"])
    ids = [i["id"] for i in ins]
    assert "aero.balance" in ids and "aero.blockage" not in ids and "aero.lift" not in ids
    bal = next(i for i in ins if i["id"] == "aero.balance")
    assert "oversteer" in bal["summary"]
    assert all(s["confidence"].startswith("hypothesis") for s in bal["suggestions"])
    # no data -> no insight (rules never guess)
    assert insights.analyze({}, {}, kinds=["aero"]) == []


def test_structural_rules_and_ordering():
    m = _md(min_safety_factor=0.8, max_von_mises_MPa=400.0, f1_Hz=12.5)
    vm = np.concatenate([np.full(5000, 50e6), [400e6]])
    ins = insights.analyze(m, {"von_mises": vm, "buckling_factor": 2.0, "max_stress_location": [0.1, 0, 0]}, kinds=["structural"])
    assert ins[0]["severity"] == "critical" and ins[0]["id"] == "struct.failure"
    ids = [i["id"] for i in ins]
    assert "struct.concentration" in ids and "struct.buckling" in ids and any(i.startswith("modal.f1") for i in ids)
    assert ins[0]["location"] == {"point": [0.1, 0, 0]}


def test_vehicle_rules_and_lap_metrics():
    v = Vehicle()
    lap = simulate_lap(v, handling_circuit())
    m = {k: x.to_dict() for k, x in metrics.lap(lap).items()}
    ins = insights.analyze(m, {"lap": lap, "vehicle": v, "kinematics": {"bump_steer_deg_per_m": 7.7, "camber_gain_deg_per_m": -41}},
                           kinds=["vehicle"])
    ids = [i["id"] for i in ins]
    assert "vehicle.lap_limits" in ids and "vehicle.bump_steer" in ids and "vehicle.camber_gain" not in ids


def test_report_is_self_contained_html(tmp_path):
    x = np.linspace(0, 10, 50)
    html = report.build_report("Test report", [
        {"type": "heading", "text": "Results"},
        {"type": "metrics", "metrics": {"Cd": Metric("Cd", 0.31, uncertainty=0.002, basis="statistical")}},
        {"type": "line", "series": [{"name": "Cd", "x": x, "y": np.exp(-x) + 0.3}, {"name": "Cl", "x": x, "y": 0.1 * x}],
         "x_label": "iteration", "y_label": "coefficient", "ref_lines": [{"name": "target", "value": 0.5}]},
        {"type": "bar", "labels": ["body", "wheels"], "values": [0.22, -0.05]},
        {"type": "insights", "items": insights.analyze(_md(min_safety_factor=0.5), {}, kinds=["structural"])},
        {"type": "assumptions", "items": ["Steady RANS"]},
    ])
    assert html.startswith("<!DOCTYPE html>") and "http" not in html.split("<style>")[0]
    assert "<svg" in html and "Data table" in html and report.DISCLAIMER[:40] in html
    assert "<script" not in html  # no active content in archived reports
    (tmp_path / "r.html").write_text(html)


def test_window_bins_and_net_drag_regions():
    from veltr.cfd.openfoam.post import summarize_history
    x = np.linspace(0.0, 1.0, 20)
    # stagnation peak at the nose cancelled by nose suction; base drag dominates the net
    base = np.where(x < 0.05, 30.0, 0.0) + np.where((x > 0.05) & (x < 0.15), -14.0, 0.0) + np.where(x > 0.9, 12.0, 0.2)
    hist = [{"iteration": 100.0 * i, "Cd": 0.3 + 0.001 * (-1) ** i, "Cl": 0.1,
             "bins": {"x": x.tolist(), "drag": (base * (1 + 0.01 * i)).tolist(), "lift": [0.0] * 20}} for i in range(1, 21)]
    s = summarize_history(hist, 0.3)
    assert s["bins"]["samples"] == 6
    assert np.allclose(s["bins"]["drag"], base * (1 + 0.01 * np.arange(15, 21).mean()))
    ins = insights.analyze({}, {"drag_bins": s["bins"], "convergence": s}, kinds=["aero"])
    reg = next(i for i in ins if i["id"] == "aero.drag_regions")
    assert "rear" in reg["summary"] and "%" in reg["summary"]
    share = float(reg["summary"].split("about ")[1].split("%")[0])
    assert 0 < share <= 100            # net shares, never > 100 %
    assert "pushing forward" in reg["detail"]


def test_report_number_formatting():
    from veltr.analytics.report import _spread, _tick_labels, _ticks, fmt
    assert fmt(1000) == "1,000" and fmt(12345.6) == "12,346" and fmt(206.8) == "206.8"
    assert _tick_labels(_ticks(300, 1500, 6))[3] == "1,000"
    assert _tick_labels(_ticks(-0.3, 0.3)) == ["-0.2", "0.0", "0.2"]
    ys = _spread([100.0, 101.0, 50.0], 13.0, 10.0, 200.0)
    assert abs(ys[1] - ys[0]) >= 13 and ys[2] == 50.0
    assert max(_spread([195.0, 199.0], 13.0, 10.0, 200.0)) <= 200.0
