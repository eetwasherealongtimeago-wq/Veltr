"""Self-contained HTML engineering reports with inline SVG charts.

Charts follow Veltr's data-viz rules: categorical hues in fixed order, 2px
lines, hairline grids, a legend for two or more series, text in text tokens
(never series colours), native hover titles on marks, and a data table under
every chart. The file has no external dependencies, so it can be emailed or
archived as is, and it prints cleanly.
"""
from __future__ import annotations

import datetime as _dt
import html
import math

import numpy as np

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SERIES_DARK = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
STATUS = {"good": "#0aac23", "warning": "#fbb315", "serious": "#f18a59", "critical": "#dc3c3d"}
SEVERITY_STATUS = {"critical": "critical", "warning": "serious", "advisory": "warning", "info": "good"}
SEVERITY_ICON = {"critical": "&#9632;", "warning": "&#9650;", "advisory": "&#9679;", "info": "&#9675;"}

DISCLAIMER = ("Simulation results are engineering estimates under the stated assumptions. They are not a safety certification "
              "and do not replace physical testing, design codes or review by a qualified engineer.")

CSS = """
.vr{color-scheme:light;--surface:#ffffff;--page:#f9f9f9;--ink:#191919;--ink2:#666666;--grid:#e7e7e7;--axis:#c2c2c2;
--ring:rgba(11,11,11,.10);--up:#006c10;%s}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .vr{color-scheme:dark;--surface:#191919;--page:#0b0b0b;
--ink:#efefef;--ink2:#9c9c9c;--grid:#303030;--axis:#474747;--ring:rgba(255,255,255,.10);--up:#53c556;%s}}
*{box-sizing:border-box}body{margin:0}
.vr{font:14px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;background:var(--page);color:var(--ink);padding:32px 0}
.vr main{max-width:960px;margin:0 auto;padding:0 24px}
.vr h1{font-size:22px;font-weight:600;margin:0 0 4px}.vr h2{font-size:16px;font-weight:600;margin:28px 0 8px}
.vr .sub{color:var(--ink2);font-size:13px}
.vr section.card{background:var(--surface);border:1px solid var(--ring);border-radius:6px;padding:16px 18px;margin:12px 0}
.vr .tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:8px}
.vr .tile{background:var(--surface);border:1px solid var(--ring);border-radius:6px;padding:10px 12px}
.vr .tile .l{color:var(--ink2);font-size:12px}.vr .tile .v{font-size:20px;font-weight:600}
.vr .tile .u{color:var(--ink2);font-size:12px;margin-left:3px}.vr .tile .e{color:var(--ink2);font-size:11px}
.vr table{border-collapse:collapse;width:100%%;font-size:12.5px}
.vr th,.vr td{text-align:left;padding:4px 8px;border-bottom:1px solid var(--grid)}
.vr td.n,.vr th.n{text-align:right;font-variant-numeric:tabular-nums}
.vr th{color:var(--ink2);font-weight:500}
.vr details{margin-top:6px}.vr summary{color:var(--ink2);font-size:12px;cursor:pointer}
.vr .ins{border-left:3px solid var(--axis);padding:6px 12px;margin:10px 0}
.vr .ins .t{font-weight:600}.vr .ins .sev{font-size:12px;color:var(--ink2);margin-right:6px}
.vr .ins ul{margin:4px 0 0;padding-left:18px}.vr .hyp{color:var(--ink2);font-size:12px}
.vr .note{color:var(--ink2);font-size:12px}.vr svg text{fill:var(--ink2);font-size:11px}
.vr .vk{display:inline-block;width:1.1em;font-weight:700}.vr .vk-improved{color:var(--up)}.vr .vk-regressed{color:#dc3c3d}.vr .vk-changed,.vr .vk-within{color:var(--ink2)}
.vr ul.assume{margin:0;padding-left:18px;color:var(--ink2)}
.vr .legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12px;color:var(--ink2);margin:2px 0 6px}
.vr .legend i{display:inline-block;width:14px;height:2px;margin-right:5px;vertical-align:middle}
@media print{.vr{background:#fff;padding:0}.vr section.card{break-inside:avoid}}
"""


def _vars(series):
    return "".join(f"--s{i + 1}:{c};" for i, c in enumerate(series))


def esc(x) -> str:
    return html.escape(str(x))


def fmt(v, digits: int = 4) -> str:
    if v is None:
        return "–"
    if isinstance(v, str):
        return v
    v = float(v)
    if not math.isfinite(v):
        return "–"
    if v != 0 and (abs(v) >= 1e7 or abs(v) < 1e-3):
        return f"{v:.3g}"
    if abs(v) >= 1000:  # never exponent notation for ordinary magnitudes; keep all integer digits
        return f"{v:,.{max(0, digits - len(str(int(abs(v)))))}f}"
    return f"{v:.{digits}g}"


def _tick_labels(ticks: list) -> list[str]:
    """Labels with the decimals implied by the tick step (0, 0.5, 1.0 -> '0.0', '0.5', '1.0')."""
    if len(ticks) < 2:
        return [fmt(t, 3) for t in ticks]
    step = abs(ticks[1] - ticks[0])
    if step >= 1e7 or step < 1e-4:
        return [f"{t:.3g}" for t in ticks]
    dec = 0
    while dec < 6 and abs(round(step, dec) - step) > 1e-9 * max(1.0, step):
        dec += 1
    return [f"{0.0 if abs(t) < step * 1e-9 else t:,.{dec}f}" for t in ticks]


def _spread(ys: list[float], gap: float, lo: float, hi: float) -> list[float]:
    """Move label positions apart to at least ``gap`` px, keeping order and staying within [lo, hi]."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = [0.0] * len(ys)
    prev = lo - gap
    for i in order:
        out[i] = max(ys[i], prev + gap)
        prev = out[i]
    over = prev - hi
    if over > 0:
        for i in order:
            out[i] -= over
        prev = hi + gap
        for i in reversed(order):  # re-pack downward from the top limit
            out[i] = min(out[i], prev - gap)
            prev = out[i]
    return out


def _ticks(lo, hi, n=5):
    if hi <= lo:
        hi = lo + 1.0
    span = hi - lo
    step = 10 ** math.floor(math.log10(span / n))
    for m in (1, 2, 2.5, 5, 10):
        if span / (step * m) <= n:
            step *= m
            break
    t0 = math.ceil(lo / step) * step
    return [t0 + i * step for i in range(int((hi - t0) / step) + 1)]


def _log_ticks(lo: float, hi: float, count: int = 8) -> list[float]:
    """1-2-5 ticks between 10**lo and 10**hi (decades only if that gives too many)."""
    for mult in ((1, 2, 5), (1,)):
        out = [m * 10.0 ** k for k in range(math.floor(lo), math.ceil(hi) + 1) for m in mult
               if lo - 1e-9 <= math.log10(m * 10.0 ** k) <= hi + 1e-9]
        if len(out) <= count:
            break
    return out


def line_chart(series: list[dict], x_label: str = "", y_label: str = "", width: int = 880, height: int = 260,
               ref_lines: list[dict] | None = None, mode: str = "line", shade_from: float | None = None, log_x: bool = False) -> str:
    """series: [{name, x, y}] (<= 8). ref_lines: [{name, value}] dashed horizontal references.

    mode: "line", "step" (held values, e.g. gear) or "scatter" (8 px dots, translucent so density reads).
    shade_from: shade x >= this value (e.g. the averaging window of a transient run).
    """
    pad_l, pad_r, pad_t, pad_b = 56, 110 if len(series) <= 4 else 20, 12, 36
    def tx(v):
        v = np.asarray(v, float)
        if not log_x:
            return v
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(v > 0, np.log10(np.where(v > 0, v, 1.0)), np.nan)
    xs = tx(np.concatenate([np.asarray(s["x"], float) for s in series]))
    ys = np.concatenate([np.asarray(s["y"], float) for s in series] + [np.array([r["value"] for r in ref_lines or []], float)])
    ys = ys[np.isfinite(ys)]
    x0, x1 = float(np.nanmin(xs)), float(np.nanmax(xs))
    yt = _ticks(float(ys.min()), float(ys.max()))
    y0, y1 = min(yt[0], ys.min()), max(yt[-1], ys.max())
    W, H = width - pad_l - pad_r, height - pad_t - pad_b
    X = lambda v: pad_l + (float(tx(v)) - x0) / max(x1 - x0, 1e-12) * W
    Y = lambda v: pad_t + H - (v - y0) / max(y1 - y0, 1e-12) * H
    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="{esc(y_label)} vs {esc(x_label)}">']
    for t, lab in zip(yt, _tick_labels(yt)):
        parts.append(f'<line x1="{pad_l}" x2="{pad_l + W}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" stroke="var(--grid)" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 6}" y="{Y(t) + 4:.1f}" text-anchor="end">{lab}</text>')
    xt = _log_ticks(x0, x1) if log_x else _ticks(x0, x1, 6)
    for t, lab in zip(xt, [fmt(t, 2) for t in xt] if log_x else _tick_labels(xt)):
        parts.append(f'<text x="{X(t):.1f}" y="{pad_t + H + 16}" text-anchor="middle">{lab}</text>')
    if shade_from is not None and x0 <= shade_from < x1:
        parts.append(f'<rect x="{X(shade_from):.1f}" y="{pad_t}" width="{pad_l + W - X(shade_from):.1f}" height="{H}" fill="var(--grid)" opacity=".45">'
                     f'<title>Averaging window from {fmt(shade_from)}</title></rect>')
    parts.append(f'<line x1="{pad_l}" x2="{pad_l + W}" y1="{pad_t + H}" y2="{pad_t + H}" stroke="var(--axis)" stroke-width="1"/>')
    parts.append(f'<text x="{pad_l + W / 2}" y="{height - 4}" text-anchor="middle">{esc(x_label)}</text>')
    parts.append(f'<text x="12" y="{pad_t + H / 2}" text-anchor="middle" transform="rotate(-90 12 {pad_t + H / 2})">{esc(y_label)}</text>')
    for r in ref_lines or []:
        yy = Y(r["value"])
        parts.append(f'<line x1="{pad_l}" x2="{pad_l + W}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="var(--ink2)" stroke-width="1.5" stroke-dasharray="6 4"/>')
        parts.append(f'<text x="{pad_l + W - 4}" y="{yy - 5:.1f}" text-anchor="end">{esc(r["name"])} {fmt(r["value"], 3)}</text>')
    ends = []
    for i, s in enumerate(series[:8]):
        x, y = np.asarray(s["x"], float), np.asarray(s["y"], float)
        ok = np.isfinite(tx(x)) & np.isfinite(y)
        col = f"var(--s{i + 1})"
        if mode == "scatter":
            step = max(1, int(ok.sum() / 1500))
            parts.append(f'<g fill="{col}" fill-opacity=".35">' + "".join(
                f'<circle cx="{X(a):.1f}" cy="{Y(b):.1f}" r="4"/>' for a, b in list(zip(x[ok], y[ok]))[::step]) + "</g>")
        else:
            xa, ya = x[ok], y[ok]
            if mode == "step" and len(xa) > 1:
                xa, ya = np.repeat(xa, 2)[1:], np.repeat(ya, 2)[:-1]
            pts = " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in zip(xa, ya))
            parts.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
        if ok.any() and mode != "scatter":
            xe, ye = x[ok][-1], y[ok][-1]
            parts.append(f'<circle cx="{X(xe):.1f}" cy="{Y(ye):.1f}" r="4" fill="{col}" stroke="var(--surface)" stroke-width="2">'
                         f'<title>{esc(s["name"])}: {fmt(ye)} at {fmt(xe)}</title></circle>')
            ends.append((X(xe), Y(ye), s["name"]))
        # sparse invisible hover targets
        step = max(1, int(ok.sum() / 60))
        for a, b in list(zip(x[ok], y[ok]))[::step]:
            parts.append(f'<circle cx="{X(a):.1f}" cy="{Y(b):.1f}" r="7" fill="transparent"><title>{esc(s["name"])}: {fmt(b)} at {esc(x_label)} {fmt(a)}</title></circle>')
    if len(series) <= 4 and ends:  # direct end labels, pushed apart so they never overlap
        ly = _spread([e[1] + 4 for e in ends], 13.0, pad_t + 8, pad_t + H + 4)
        for (xe, _, name), yy in zip(ends, ly):
            parts.append(f'<text x="{xe + 8:.1f}" y="{yy:.1f}">{esc(name)}</text>')
    parts.append("</svg>")
    legend = ""
    if len(series) >= 2:
        legend = '<div class="legend">' + "".join(f'<span><i style="background:var(--s{i + 1})"></i>{esc(s["name"])}</span>' for i, s in enumerate(series[:8])) + "</div>"
    return legend + "".join(parts) + _table_view(series, x_label)


def _table_view(series, x_label, max_rows: int = 200) -> str:
    n = max(len(s["x"]) for s in series)
    step = max(1, n // max_rows)
    head = f"<tr><th>{esc(x_label)}</th>" + "".join(f'<th class="n">{esc(s["name"])}</th>' for s in series) + "</tr>"
    rows = []
    base = np.asarray(series[0]["x"], float)
    for i in range(0, len(base), step):
        cells = []
        for s in series:
            y = np.asarray(s["y"], float)
            cells.append(f'<td class="n">{fmt(y[i]) if i < len(y) else "–"}</td>')
        rows.append(f'<tr><td class="n">{fmt(base[i])}</td>{"".join(cells)}</tr>')
    return f"<details><summary>Data table</summary><table>{head}{''.join(rows)}</table></details>"


def bar_chart(labels: list, values: list, unit: str = "", width: int = 880, bar: int = 18) -> str:
    """Horizontal bars (one series), value at the tip, zero baseline."""
    vals = np.asarray(values, float)
    n = len(vals)
    pad_l, pad_r = 170, 70
    gap = 10
    height = n * (bar + gap) + 20
    vmin, vmax = min(0.0, vals.min()), max(0.0, vals.max())
    W = width - pad_l - pad_r
    X = lambda v: pad_l + (v - vmin) / max(vmax - vmin, 1e-12) * W
    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img">']
    parts.append(f'<line x1="{X(0):.1f}" x2="{X(0):.1f}" y1="0" y2="{height - 10}" stroke="var(--axis)" stroke-width="1"/>')
    for i, (lab, v) in enumerate(zip(labels, vals)):
        y = 6 + i * (bar + gap)
        xa, xb = sorted((X(0), X(v)))
        w = max(xb - xa, 1)
        r = min(4, w / 2)
        # rounded data end, square at the baseline
        if v >= 0:
            d = f"M{xa:.1f},{y} h{w - r:.1f} a{r},{r} 0 0 1 {r},{r} v{bar - 2 * r} a{r},{r} 0 0 1 -{r},{r} h-{w - r:.1f} z"
        else:
            d = f"M{xb:.1f},{y} h-{w - r:.1f} a{r},{r} 0 0 0 -{r},{r} v{bar - 2 * r} a{r},{r} 0 0 0 {r},{r} h{w - r:.1f} z"
        parts.append(f'<path d="{d}" fill="var(--s1)"><title>{esc(lab)}: {fmt(v)} {esc(unit)}</title></path>')
        parts.append(f'<text x="{pad_l - 8}" y="{y + bar / 2 + 4}" text-anchor="end">{esc(lab)}</text>')
        tx = X(v) + (6 if v >= 0 else -6)
        parts.append(f'<text x="{tx:.1f}" y="{y + bar / 2 + 4}" text-anchor="{"start" if v >= 0 else "end"}">{fmt(v, 3)}</text>')
    parts.append("</svg>")
    table = "<details><summary>Data table</summary><table><tr><th>Item</th><th class='n'>Value</th></tr>" + "".join(
        f"<tr><td>{esc(l)}</td><td class='n'>{fmt(v)} {esc(unit)}</td></tr>" for l, v in zip(labels, vals)) + "</table></details>"
    return "".join(parts) + table


# --------------------------------------------------------------------------- blocks
def _metric_tiles(metrics: dict) -> str:
    out = ['<div class="tiles">']
    for k, m in metrics.items():
        m = m if isinstance(m, dict) else m.to_dict()
        unc = f'<div class="e">± {fmt(m["uncertainty"], 2)} ({esc(m.get("basis", ""))})</div>' if m.get("uncertainty") else ""
        src = m.get("source", {}).get("solver", "")
        out.append(f'<div class="tile" title="{esc(src)}"><div class="l">{esc(m.get("label") or k)}</div>'
                   f'<div><span class="v">{fmt(m["value"])}</span><span class="u">{esc(m.get("unit", ""))}</span></div>{unc}</div>')
    out.append("</div>")
    return "".join(out)


def _insights(items: list[dict], level: str = "beginner") -> str:
    if not items:
        return '<p class="note">No issues detected by the rule set for the data available.</p>'
    out = []
    for it in items:
        st = SEVERITY_STATUS[it["severity"]]
        sugg = "".join(
            f'<li>{esc(s["action"])} <span class="hyp">— {esc(s["reasoning"])} Expected: {esc(s["expected_effect"])}. '
            f'{("Trade-offs: " + esc(", ".join(s["tradeoffs"])) + ". ") if s["tradeoffs"] else ""}'
            f'Verify with: {esc(s["verify_with"])}. Status: {esc(s["confidence"])}.</span></li>' for s in it["suggestions"])
        ev = "; ".join(f'{esc(e["metric"])} = {fmt(e["value"])} {esc(e["unit"])}' for e in it["evidence"] if e["value"] is not None)
        body = esc(it["summary"]) if level == "beginner" else esc(it["detail"])
        out.append(f'<div class="ins" style="border-left-color:{STATUS[st]}"><div><span class="sev" aria-label="{it["severity"]}">'
                   f'<span style="color:{STATUS[st]}">{SEVERITY_ICON[it["severity"]]}</span> {esc(it["severity"].title())}</span>'
                   f'<span class="t">{esc(it["title"])}</span></div><div>{body}</div>'
                   f'{"<div class=note>Evidence: " + ev + "</div>" if ev else ""}{"<ul>" + sugg + "</ul>" if sugg else ""}</div>')
    return "".join(out)


def _comparison(rows: list[dict]) -> str:
    head = "<tr><th>Metric</th><th class='n'>Baseline</th><th class='n'>New</th><th class='n'>Change</th><th>Verdict</th><th>Threshold</th></tr>"
    body = []
    for r in rows:
        rel = f" ({100 * r['relative']:+.1f}%)" if r["relative"] is not None else ""
        verdict = r["verdict"] + ("" if r["verified"] else " (unverified estimate)")
        key = r["verdict"].split()[0]
        mark = {"improved": "✓", "regressed": "✕", "changed": "◆"}.get(key, "–")
        unit = f" ({esc(r['unit'])})" if r.get("unit") else ""
        body.append(f"<tr><td>{esc(r['label'])}{unit}</td><td class='n'>{fmt(r['base'])}</td><td class='n'>{fmt(r['new'])}</td>"
                    f"<td class='n'>{fmt(r['delta'], 3)}{rel}</td><td><span class='vk vk-{key}' aria-hidden='true'>{mark}</span>{esc(verdict)}</td>"
                    f"<td class='note'>{esc(r['threshold_basis'])}</td></tr>")
    return f"<table>{head}{''.join(body)}</table>"


def build_report(title: str, blocks: list[dict], subtitle: str = "", project: str = "", level: str = "beginner",
                 dark_series: bool = True) -> str:
    """blocks: dicts with 'type' in heading/text/metrics/line/bar/table/insights/comparison/assumptions/html."""
    body = []
    for b in blocks:
        t = b["type"]
        if t == "heading":
            body.append(f"<h2>{esc(b['text'])}</h2>")
            continue
        inner = ""
        if t == "text":
            inner = f"<p>{esc(b['text'])}</p>"
        elif t == "metrics":
            inner = _metric_tiles(b["metrics"])
        elif t == "line":
            inner = line_chart(b["series"], b.get("x_label", ""), b.get("y_label", ""), ref_lines=b.get("ref_lines"),
                               mode=b.get("mode", "line"), shade_from=b.get("shade_from"), log_x=bool(b.get("log_x")))
        elif t == "bar":
            inner = bar_chart(b["labels"], b["values"], b.get("unit", ""))
        elif t == "table":
            head = "".join(f"<th>{esc(c)}</th>" for c in b["columns"])
            rows = "".join("<tr>" + "".join(f"<td>{esc(fmt(c) if not isinstance(c, str) else c)}</td>" for c in r) + "</tr>" for r in b["rows"])
            inner = f"<table><tr>{head}</tr>{rows}</table>"
        elif t == "insights":
            inner = _insights(b["items"], b.get("level", level))
        elif t == "comparison":
            inner = _comparison(b["rows"])
        elif t == "assumptions":
            b = {"title": "Assumptions", **b}
            inner = '<ul class="assume">' + "".join(f"<li>{esc(a)}</li>" for a in b["items"]) + "</ul>"
        elif t == "html":
            inner = b["html"]  # trusted, generated by Veltr
        cap = f'<div class="sub">{esc(b["caption"])}</div>' if b.get("caption") else ""
        ttl = f'<div style="font-weight:600;margin-bottom:6px">{esc(b["title"])}</div>' if b.get("title") else ""
        body.append(f'<section class="card">{ttl}{inner}{cap}</section>')
    now = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    css = CSS % (_vars(SERIES), _vars(SERIES_DARK if dark_series else SERIES))
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>{esc(title)}</title><style>{css}</style></head><body><div class=\"vr\"><main>"
            f"<h1>{esc(title)}</h1><div class=\"sub\">{esc(subtitle)}{' · ' if subtitle else ''}{esc(project)}{' · ' if project else ''}Generated by Veltr {now}</div>"
            f"{''.join(body)}<h2>Limitations</h2><p class=\"note\">{esc(DISCLAIMER)}</p></main></div></body></html>")
