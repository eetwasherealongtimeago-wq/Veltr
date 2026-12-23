"""Engineering reports for finished runs.

A report is built only from what the run stored: its metrics (with uncertainty
and source), charts, insights, assumptions, solver and validation notes, and the
setup snapshot it ran with. Nothing is re-derived or extrapolated here, so the
report says exactly what the run says, including its limitations.
"""
from __future__ import annotations

import datetime as _dt

from ..analytics import compare
from ..analytics.report import build_report

STATUS_TEXT = {
    "done": None,
    "partial": "This run stopped early (time budget or cancellation). Results use the data available at that point and "
               "may not be converged.",
    "failed": "This run failed. No results are available.",
    "cancelled": "This run was cancelled before it produced results.",
}

SIM_STATUS_TEXT = {
    "validated": "Validated: the solver is checked against analytic solutions or published reference data (listed below).",
    "verified": "Verified: the solver is checked against analytic solutions; it has not been compared with experiments.",
    "experimental": "Experimental: this simulation type has limited validation. Treat results as indicative.",
}


def _when(iso: str | None) -> str:
    if not iso:
        return ""
    try:
        return _dt.datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone().strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return iso


def _chart_block(name: str, c: dict) -> dict | None:
    series = [s for s in c.get("series", []) if len(s.get("x", [])) and len(s.get("y", []))]
    if not series:
        return None
    kind = c.get("kind")
    if kind == "bar":
        s = series[0]
        labels = c.get("categories") or [str(x) for x in s["x"]]
        unit = ""
        yl = c.get("y_label", "")
        if "(" in yl and yl.endswith(")"):
            unit = yl[yl.rindex("(") + 1:-1]
        return {"type": "bar", "title": c.get("title") or name, "labels": labels, "values": s["y"], "unit": unit}
    mode = "scatter" if kind == "scatter" else "step" if (kind == "bar_x" or c.get("step")) else "line"
    block = {"type": "line", "title": c.get("title") or name, "series": series[:8], "x_label": c.get("x_label", ""),
             "y_label": c.get("y_label", ""), "mode": mode, "log_x": bool(c.get("log_x"))}
    if c.get("shade_from") is not None:
        block["shade_from"] = c["shade_from"]
        block["caption"] = "Shaded: the averaging window used for the reported values."
    if len(c.get("series", [])) > 8:
        block["caption"] = (block.get("caption", "") + f" Showing 8 of {len(c['series'])} series.").strip()
    return block


def _params_rows(params: dict) -> list[list]:
    rows = []
    for k, v in sorted((params or {}).items()):
        if isinstance(v, (dict, list)):
            v = str(v)
            v = v if len(v) < 120 else v[:117] + "..."
        rows.append([k, "–" if v is None else v if isinstance(v, str) else str(v)])
    return rows


def run_report(project, rid: str, compare_to: str | None = None, level: str = "beginner") -> str:
    """HTML report for one run. compare_to: a baseline run id ("auto" = the run's own headline baseline)."""
    from .sims import get_type

    run = project.run_record(rid)
    try:
        st = get_type(run.get("type", ""))
        type_name = st.name
    except LookupError:
        type_name = run.get("type", "Simulation")
    title = f"{type_name}: {run.get('setup_name') or run.get('setup') or rid}"
    sub = " · ".join(x for x in (run.get("label"), f"Run {rid}", _when(run.get("finished")),
                                 (run.get("preset") or "").title() and f"{(run.get('preset') or '').title()} preset") if x)
    blocks: list[dict] = []

    status = run.get("status", "done")
    msg = STATUS_TEXT.get(status)
    if msg:
        blocks.append({"type": "text", "title": "Run status", "text": msg + (f" Error: {run['error']}" if run.get("error") else "")})
    if run.get("stale"):
        blocks.append({"type": "text", "title": "Out of date",
                       "text": "The model or setup has changed since this run. Its results describe the earlier inputs."})

    metrics = run.get("metrics") or {}
    if metrics:
        blocks.append({"type": "heading", "text": "Results"})
        blocks.append({"type": "metrics", "metrics": metrics,
                       "caption": "± values are the stated uncertainty of each metric (basis in brackets) where the solver provides one."})

    base_id = compare_to
    if base_id == "auto" or (base_id is None and run.get("headline")):
        base_id = (run.get("headline") or {}).get("baseline_run")
    if base_id and base_id != rid:
        try:
            base = project.run_record(base_id)
        except KeyError:
            base = None
        if base and base.get("metrics") and metrics:
            rows = compare.compare_metrics(base["metrics"], metrics)
            if rows:
                h = compare.headline(rows)
                blocks.append({"type": "heading", "text": "Change from baseline"})
                summary = (f"Compared with run {base_id} ({base.get('label') or base.get('setup_name') or ''}, "
                           f"{_when(base.get('finished'))}): {len(h['improved'])} improved, {len(h['regressed'])} regressed, "
                           f"{h['unchanged']} within uncertainty.")
                if h["unverified_changes"]:
                    summary += (" Some changes have no uncertainty estimate and are compared against a 0.5% floor; "
                                "treat them as unverified.")
                blocks.append({"type": "comparison", "rows": rows, "caption": summary})

    charts = run.get("charts") or {}
    if charts:
        blocks.append({"type": "heading", "text": "Charts"})
        for name, c in charts.items():
            b = _chart_block(name, c)
            if b:
                blocks.append(b)

    blocks.append({"type": "heading", "text": "Findings and suggestions"})
    blocks.append({"type": "insights", "items": run.get("insights") or [], "level": level,
                   "caption": "Suggestions are hypotheses from rules applied to these results. None is verified until "
                              "the suggested change is simulated and compared."})

    blocks.append({"type": "heading", "text": "Method, assumptions and limits"})
    method = []
    if run.get("solver"):
        method.append(f"Solver: {run['solver']}.")
    if run.get("fidelity_note"):
        method.append(f"Fidelity: {run['fidelity_note']}")
    if run.get("sim_status") in SIM_STATUS_TEXT:
        method.append(SIM_STATUS_TEXT[run["sim_status"]])
    if method:
        blocks.append({"type": "text", "title": "Method", "text": " ".join(method)})
    if run.get("validation"):
        blocks.append({"type": "text", "title": "Validation basis", "text": run["validation"]})
    if run.get("checks"):
        blocks.append({"type": "table", "title": "Checks of this solve", "columns": ["Check", "Result", "Limit", "Passed"],
                       "rows": [[c["name"], c.get("value", ""), c.get("limit", ""), "yes" if c.get("ok") else "NO"]
                                for c in run["checks"]],
                       "caption": " ".join(c.get("detail", "") for c in run["checks"] if c.get("detail"))})
    items = list(run.get("assumptions") or [])
    if items:
        blocks.append({"type": "assumptions", "items": items})
    if run.get("notes"):
        blocks.append({"type": "assumptions", "title": "Run notes", "items": run["notes"]})

    blocks.append({"type": "heading", "text": "Provenance"})
    prov = [["Run", rid], ["Simulation type", run.get("type", "")], ["Setup", run.get("setup_name") or run.get("setup") or ""],
            ["Started", _when(run.get("started"))], ["Finished", _when(run.get("finished"))],
            ["Wall time", f"{run['duration_s']:.1f} s" if isinstance(run.get("duration_s"), (int, float)) else "–"],
            ["Inputs hash", run.get("inputs_hash") or "–"]]
    if run.get("cached_from"):
        prov.append(["Result source", f"Reused from cached run {run['cached_from']} with identical inputs"])
    for mid, rev in (run.get("model_revisions") or {}).items():
        name = project.data.get("models", {}).get(mid, {}).get("name", mid)
        prov.append([f"Model {name}", f"revision {rev}"])
    blocks.append({"type": "table", "columns": ["Item", "Value"], "rows": prov})
    if run.get("params"):
        blocks.append({"type": "table", "title": "Parameters", "columns": ["Parameter", "Value"], "rows": _params_rows(run["params"])})

    return build_report(title, blocks, subtitle=sub, project=project.data.get("name", ""), level=level)


def comparison_report(project, run_ids: list[str], level: str = "beginner") -> str:
    """One report comparing several runs against the first (the baseline)."""
    if len(run_ids) < 2:
        raise ValueError("Pick at least two runs to compare")
    recs = [project.run_record(r) for r in run_ids]
    base = recs[0]
    blocks: list[dict] = [{"type": "text", "text": f"Baseline: run {base['id']} ({base.get('label') or base.get('setup_name')}, "
                                                    f"{_when(base.get('finished'))})."}]
    for r in recs[1:]:
        rows = compare.compare_metrics(base.get("metrics") or {}, r.get("metrics") or {})
        if not rows:
            blocks.append({"type": "text", "title": f"Run {r['id']}", "text": "No metrics in common with the baseline."})
            continue
        h = compare.headline(rows)
        blocks.append({"type": "heading", "text": f"Run {r['id']}: {r.get('label') or r.get('setup_name') or ''}"})
        blocks.append({"type": "comparison", "rows": rows,
                       "caption": f"{len(h['improved'])} improved, {len(h['regressed'])} regressed, {h['unchanged']} within uncertainty."})
    common = set.intersection(*[set(r.get("metrics") or {}) for r in recs]) if recs else set()
    for name in sorted(common)[:6]:
        m0 = base["metrics"][name]
        unit = m0.get("unit", "")
        blocks.append({"type": "bar", "title": f"{m0.get('label') or name}" + (f" ({unit})" if unit else ""),
                       "labels": [r.get("label") or r["id"] for r in recs], "values": [r["metrics"][name]["value"] for r in recs],
                       "unit": unit})
    return build_report("Design comparison", blocks, subtitle=f"{len(recs)} runs", project=project.data.get("name", ""), level=level)
