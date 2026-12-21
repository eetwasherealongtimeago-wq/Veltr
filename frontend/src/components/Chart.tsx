import { useEffect, useId, useMemo, useRef, useState } from "react";
import type { ChartSpec } from "../api";
import { CATEGORICAL } from "../viz/colormaps";
import { fmt, fmtTick, niceTicks } from "../viz/format";

interface Props {
  spec: ChartSpec;
  height?: number;
  highlight?: number; // index of a highlighted point (scatter)
  onPick?: (series: number, index: number) => void;
}

const M = { l: 52, r: 12, t: 8, b: 34 };

function useWidth(ref: React.RefObject<HTMLDivElement | null>) {
  const [w, setW] = useState(400);
  useEffect(() => {
    if (!ref.current) return;
    const ro = new ResizeObserver((e) => setW(Math.max(160, e[0].contentRect.width)));
    ro.observe(ref.current);
    return () => ro.disconnect();
  }, [ref]);
  return w;
}

/** Ticks for a log axis spanning 10^lo..10^hi: 1-2-5 steps, or decades only when that would be too many. */
function logTicks(lo: number, hi: number, count: number): number[] {
  const out: number[] = [];
  for (const mult of [[1, 2, 5], [1]]) {
    out.length = 0;
    for (let k = Math.floor(lo); k <= Math.ceil(hi); k++)
      for (const m of mult) {
        const v = m * 10 ** k;
        if (Math.log10(v) >= lo - 1e-9 && Math.log10(v) <= hi + 1e-9) out.push(v);
      }
    if (out.length <= count) break;
  }
  return out;
}

export function Chart({ spec, height = 200, highlight, onPick }: Props) {
  const host = useRef<HTMLDivElement>(null);
  const width = useWidth(host);
  const [table, setTable] = useState(false);
  const [hover, setHover] = useState<{ x: number; y: number; i: number; s?: number } | null>(null);
  const clipId = useId().replace(/:/g, "");
  const kind = spec.kind === "bar" ? "bar" : spec.kind === "scatter" ? "scatter" : spec.step || spec.kind === "step" ? "step" : "line";
  const series = spec.series.slice(0, 8); // a 9th series is never a generated colour
  const many = series.length > 4;
  const endLabels = kind !== "bar" && kind !== "scatter" && series.length >= 2 && series.length <= 4;
  const lx = !!spec.log_x && kind !== "bar"; // logarithmic x axis (spectra)
  const tx = (v: number) => (lx ? (v > 0 ? Math.log10(v) : NaN) : v);
  const marginR = endLabels ? 96 : M.r;

  const geo = useMemo(() => {
    const xs: number[] = [], ys: number[] = [], ysWin: number[] = [];
    const win = kind !== "bar" && spec.shade_from !== undefined ? spec.shade_from : null;
    for (const s of series)
      for (let i = 0; i < s.x.length; i++)
        if (Number.isFinite(tx(s.x[i])) && Number.isFinite(s.y[i])) {
          xs.push(tx(s.x[i]));
          ys.push(s.y[i]);
          if (win !== null && s.x[i] >= win) ysWin.push(s.y[i]);
        }
    if (!xs.length) return null;
    let x0 = Math.min(...xs), x1 = Math.max(...xs);
    // with an averaging window, scale y to the window so start-up spikes do not flatten the settled signal
    const yy = ysWin.length > 4 ? ysWin : ys;
    let y0 = Math.min(...yy), y1 = Math.max(...yy);
    if (yy === ysWin) {
      const span = y1 - y0 || Math.abs(y1) || 1;
      y0 -= 0.5 * span;
      y1 += 0.5 * span;
    }
    const clipped = Math.min(...ys) < y0 || Math.max(...ys) > y1;
    if (kind === "bar") {
      y0 = Math.min(0, y0);
      y1 = Math.max(0, y1);
      x0 = -0.5;
      x1 = Math.max(...series.map((s) => s.x.length)) - 0.5;
    }
    if (y1 === y0) { y0 -= 1; y1 += 1; }
    if (x1 === x0) { x0 -= 1; x1 += 1; }
    const pad = (y1 - y0) * 0.06;
    if (kind !== "bar") { y0 -= pad; y1 += pad; } else y1 += pad;
    const yt = niceTicks(y0, y1, Math.max(3, Math.round(height / 45)));
    const xt = kind === "bar" ? [] : lx ? logTicks(x0, x1, Math.max(3, Math.round(width / 70))) : niceTicks(x0, x1, Math.max(3, Math.round(width / 90)));
    return { x0, x1, y0, y1, yt, xt, clipped };
  }, [series, kind, width, height, spec.shade_from, lx]); // eslint-disable-line react-hooks/exhaustive-deps

  // categories: drop a shared "group/" prefix (shown once in the axis title) and fit labels to their slot
  const cats = useMemo(() => {
    const raw = (spec.categories || series[0]?.x.map(String) || []).map(String);
    let prefix = "";
    if (raw.length > 1) {
      const first = raw[0];
      const cut = first.lastIndexOf("/");
      if (cut > 0) {
        const p = first.slice(0, cut + 1);
        if (raw.every((c) => c.startsWith(p))) prefix = p;
      }
    }
    return { prefix, labels: raw.map((c) => c.slice(prefix.length)) };
  }, [spec.categories, series]);

  if (!geo) return <div className="hint">No data</div>;
  const iw = width - M.l - marginR, ih = height - M.t - M.b;
  const X = (v: number) => M.l + ((tx(v) - geo.x0) / (geo.x1 - geo.x0)) * iw;
  const Y = (v: number) => M.t + (1 - (v - geo.y0) / (geo.y1 - geo.y0)) * ih;
  const ystep = geo.yt.length > 1 ? geo.yt[1] - geo.yt[0] : 1;
  const xstep = geo.xt.length > 1 ? geo.xt[1] - geo.xt[0] : 1;

  const path = (s: { x: number[]; y: number[] }) => {
    let d = "";
    let pen = false;
    for (let i = 0; i < s.x.length; i++) {
      if (!Number.isFinite(s.y[i]) || !Number.isFinite(tx(s.x[i]))) { pen = false; continue; }
      if (kind === "step" && pen && i > 0) d += `L${X(s.x[i]).toFixed(1)},${Y(s.y[i - 1]).toFixed(1)}`;
      d += `${pen ? "L" : "M"}${X(s.x[i]).toFixed(1)},${Y(s.y[i]).toFixed(1)}`;
      pen = true;
    }
    return d;
  };

  // end labels, spread so they do not collide
  let labels: { name: string; y: number; c: string }[] = [];
  if (endLabels) {
    labels = series.map((s, k) => {
      let j = s.y.length - 1;
      while (j > 0 && !Number.isFinite(s.y[j])) j--;
      return { name: s.name, y: Y(s.y[j]), c: CATEGORICAL[k] };
    }).sort((a, b) => a.y - b.y);
    for (let i = 1; i < labels.length; i++) if (labels[i].y - labels[i - 1].y < 13) labels[i].y = labels[i - 1].y + 13;
  }

  const onMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const r = (e.currentTarget as SVGSVGElement).getBoundingClientRect();
    const px = e.clientX - r.left, py = e.clientY - r.top;
    if (px < M.l || px > M.l + iw) return setHover(null);
    if (kind === "bar") {
      const i = Math.round(geo.x0 + ((px - M.l) / iw) * (geo.x1 - geo.x0));
      return setHover({ x: px, y: py, i });
    }
    if (kind === "scatter") {
      let best = { d: 1e9, i: -1, s: 0 };
      series.forEach((s, k) => s.x.forEach((x, i) => {
        const d = Math.hypot(X(x) - px, Y(s.y[i]) - py);
        if (d < best.d) best = { d, i, s: k };
      }));
      return setHover(best.d < 24 ? { x: px, y: py, i: best.i, s: best.s } : null);
    }
    const xv = geo.x0 + ((px - M.l) / iw) * (geo.x1 - geo.x0);
    const s0 = series[0];
    let bi = 0, bd = Infinity;
    for (let i = 0; i < s0.x.length; i++) { const d = Math.abs(tx(s0.x[i]) - xv); if (d < bd) { bd = d; bi = i; } }
    setHover({ x: px, y: py, i: bi });
  };

  const nbars = series.length;
  const bw = kind === "bar" ? (iw / (geo.x1 - geo.x0)) * 0.7 / nbars : 0;

  return (
    <div className="chart" ref={host}>
      <div className="chart-head">
        <span className="t">{spec.title}</span>
        <div className="seg" role="group" aria-label="Chart or table">
          <button aria-pressed={!table} onClick={() => setTable(false)}>Chart</button>
          <button aria-pressed={table} onClick={() => setTable(true)}>Table</button>
        </div>
      </div>
      {series.length >= 2 && !table && (
        <div className="legend">
          {series.map((s, k) => (
            <span key={s.name}><i style={{ background: CATEGORICAL[k], height: kind === "scatter" ? 8 : 3, width: kind === "scatter" ? 8 : 10, borderRadius: kind === "scatter" ? 4 : 1 }} />{s.name}</span>
          ))}
          {spec.series.length > 8 && <span className="hint">{spec.series.length - 8} more series in the table</span>}
        </div>
      )}
      {table ? (
        <DataTable spec={spec} />
      ) : (
        <svg width={width} height={height} onMouseMove={onMove} onMouseLeave={() => setHover(null)} role="img"
          aria-label={`${spec.title}: ${spec.y_label} against ${spec.x_label || "category"}`}
          onClick={() => hover && hover.i >= 0 && onPick?.(hover.s ?? 0, hover.i)}>
          <defs>
            <clipPath id={clipId}><rect x={M.l} y={M.t} width={iw} height={ih} /></clipPath>
          </defs>
          <g className="grid">
            {geo.yt.map((t) => <line key={t} x1={M.l} x2={M.l + iw} y1={Y(t)} y2={Y(t)} />)}
          </g>
          {spec.shade_from !== undefined && spec.shade_from < geo.x1 && (
            <rect x={X(Math.max(spec.shade_from, geo.x0))} y={M.t} width={X(geo.x1) - X(Math.max(spec.shade_from, geo.x0))} height={ih} fill="#e4e7ea" opacity={0.05} />
          )}
          <g className="axis">
            <line x1={M.l} x2={M.l + iw} y1={M.t + ih} y2={M.t + ih} />
            {geo.yt.map((t) => <text key={t} x={M.l - 6} y={Y(t) + 4} textAnchor="end">{fmtTick(t, ystep)}</text>)}
            {kind === "bar"
              ? cats.labels.map((c, i) => {
                  const fit = Math.max(3, Math.floor((iw / Math.max(cats.labels.length, 1)) / 6.2));
                  return (
                    <text key={i} x={X(i)} y={M.t + ih + 14} textAnchor="middle">
                      <title>{cats.prefix + c}</title>
                      {c.length > fit ? c.slice(0, fit - 1) + "…" : c}
                    </text>
                  );
                })
              : geo.xt.map((t) => <text key={t} x={X(t)} y={M.t + ih + 14} textAnchor="middle">{lx ? String(+t.toPrecision(2)) : fmtTick(t, xstep)}</text>)}
          </g>
          <text className="axis-title" x={M.l + iw / 2} y={height - 4} textAnchor="middle">{spec.x_label || (kind === "bar" && cats.prefix ? cats.prefix.replace(/\/$/, "") : "")}</text>
          <text className="axis-title" transform={`translate(11,${M.t + ih / 2}) rotate(-90)`} textAnchor="middle">{spec.y_label}</text>
          {kind === "bar" &&
            series.map((s, k) => s.y.map((v, i) => {
              const x = X(i) - (nbars * bw) / 2 + k * bw + 1;
              const y = Math.min(Y(v), Y(0));
              const h = Math.max(Math.abs(Y(v) - Y(0)), 1);
              return <rect key={`${k}-${i}`} x={x} y={y} width={Math.max(bw - 2, 2)} height={h} rx={Math.min(4, bw / 4)} fill={CATEGORICAL[k]} opacity={hover && hover.i !== i ? 0.6 : 1} />;
            }))}
          {kind === "scatter" &&
            series.map((s, k) => s.x.map((x, i) => (
              <circle key={`${k}-${i}`} cx={X(x)} cy={Y(s.y[i])} r={highlight === i && k === 0 ? 6 : 4} fill={CATEGORICAL[k]}
                fillOpacity={0.8} stroke={highlight === i && k === 0 ? "#e4e7ea" : "#242a30"} strokeWidth={highlight === i && k === 0 ? 2 : 1} />
            )))}
          {(kind === "line" || kind === "step") &&
            series.map((s, k) => <path key={s.name} d={path(s)} clipPath={`url(#${clipId})`} fill="none" stroke={CATEGORICAL[k]} strokeWidth={many ? 1.5 : 2} strokeLinejoin="round" />)}
          {labels.map((l) => <text key={l.name} className="end-label" x={M.l + iw + 6} y={l.y + 4}>{l.name.length > 14 ? l.name.slice(0, 13) + "…" : l.name}</text>)}
          {hover && (kind === "line" || kind === "step") && (
            <g pointerEvents="none">
              <line x1={X(series[0].x[hover.i])} x2={X(series[0].x[hover.i])} y1={M.t} y2={M.t + ih} stroke="#9ba4ae" strokeDasharray="3 3" />
              {series.map((s, k) => Number.isFinite(s.y[hover.i]) && (
                <circle key={k} cx={X(s.x[hover.i])} cy={Y(s.y[hover.i])} r={4} fill={CATEGORICAL[k]} stroke="#242a30" strokeWidth={2} />
              ))}
            </g>
          )}
        </svg>
      )}
      {hover && !table && hover.i >= 0 && (
        <div className="chart-tip" style={{ left: Math.min(hover.x + 12, width - 170), top: Math.max(hover.y - 10, 0) }}>
          {kind === "bar" ? (
            <>
              <div>{cats.prefix + (cats.labels[hover.i] ?? hover.i)}</div>
              {series.map((s, k) => <div className="r" key={k}><i style={{ background: CATEGORICAL[k] }} />{s.name}: {fmt(s.y[hover.i])}</div>)}
            </>
          ) : kind === "scatter" ? (
            <>
              <div className="r"><i style={{ background: CATEGORICAL[hover.s ?? 0] }} />{series[hover.s ?? 0].name}</div>
              <div>{spec.x_label}: {fmt(series[hover.s ?? 0].x[hover.i])}</div>
              <div>{spec.y_label}: {fmt(series[hover.s ?? 0].y[hover.i])}</div>
            </>
          ) : (
            <>
              <div>{spec.x_label}: {fmt(series[0].x[hover.i])}</div>
              {series.map((s, k) => <div className="r" key={k}><i style={{ background: CATEGORICAL[k] }} />{s.name}: {fmt(s.y[hover.i])}</div>)}
            </>
          )}
        </div>
      )}
      {spec.shade_from !== undefined && !table && (
        <div className="hint" style={{ fontSize: 11 }}>
          Shaded: averaging window. The axis is scaled to it{geo.clipped ? "; the start-up transient runs off the scale (see the table for its values)" : ""}.
        </div>
      )}
    </div>
  );
}

function DataTable({ spec }: { spec: ChartSpec }) {
  const s0 = spec.series[0];
  const rows = Math.max(...spec.series.map((s) => s.x.length));
  const step = Math.max(1, Math.ceil(rows / 500));
  const idx: number[] = [];
  for (let i = 0; i < rows; i += step) idx.push(i);
  const sameX = spec.series.every((s) => s.x.length === s0.x.length && s.x.every((v, i) => v === s0.x[i]));
  return (
    <div style={{ maxHeight: 260, overflow: "auto" }}>
      {step > 1 && <div className="hint">Every {step}th of {rows} rows</div>}
      <table className="data">
        <thead>
          <tr>
            {sameX ? <th className="num">{spec.x_label || "Category"}</th> : null}
            {spec.series.map((s) => (sameX ? <th key={s.name} className="num">{s.name}</th> : <th key={s.name} className="num" colSpan={2}>{s.name}</th>))}
          </tr>
        </thead>
        <tbody>
          {idx.map((i) => (
            <tr key={i}>
              {sameX && <td className="num">{spec.categories ? spec.categories[i] : fmt(s0.x[i])}</td>}
              {spec.series.map((s) => (sameX ? <td key={s.name} className="num">{fmt(s.y[i])}</td> : [
                <td key={s.name + "x"} className="num">{fmt(s.x[i])}</td>, <td key={s.name + "y"} className="num">{fmt(s.y[i])}</td>,
              ]))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
