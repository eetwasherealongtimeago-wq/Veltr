import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { create } from "zustand";
import { api, apiUrl, f32, u32, type FieldInfo, type Insight, type Metric, type RunRecord, type RunSummary } from "../api";
import { TubeResults, isFrame } from "./Frame";
import { errorToast, useStore } from "../store";
import { useFetch, useRun, useSimType } from "../hooks";
import { runSurface, surfaceToMeshes, type SurfacePayload } from "../viewport/content";
import type { MeshData } from "../viewport/scene";
import { useScene, useVp, type LegendSpec } from "../viewport/Viewport";
import { Icon } from "../components/Icon";
import { Chart } from "../components/Chart";
import { DeleteButton, Empty, MetricRow, RunState, Section, Severity, SimStatus } from "../components/ui";
import { colorize, mapFor, paintLegend, type MapSpec } from "../viz/colormaps";
import { contourLevels } from "../viz/contours";
import { displayUnit, duration, fmt, when } from "../viz/format";
import { CopyStats, type StatRow } from "../components/CopyStats";
import { EngineSoundButton } from "../sound/SoundPanel";
import type { WorkspaceDef } from "./types";

type Slice = { axis: 0 | 1 | 2; pos: number; field: string };
interface AnUi {
  field: string | null;
  deform: number; // multiple of the automatic exaggeration; 0 = undeformed
  trueScale: boolean;
  mode: number;
  animate: boolean;
  streamlines: boolean;
  particles: boolean;
  slice: Slice | null;
  arrows: boolean;
  arrowCount: number;
  arrowScale: number;
  lineDensity: "stored" | "sparse" | "medium" | "dense" | "dense2";
  particleCount: number;
  particleSpeed: number;
  contours: boolean;
  sliceContours: boolean;
  contourCount: number;
  frame: number;
  playing: boolean;
  level: "beginner" | "advanced";
  tab: "results" | "insights" | "details";
  set: (p: Partial<AnUi>) => void;
}
export const useAn = create<AnUi>((set) => ({
  field: null, deform: 1, trueScale: false, mode: 1, animate: true, streamlines: false, particles: true, slice: null,
  arrows: false, arrowCount: 2500, arrowScale: 1, lineDensity: "stored", particleCount: 6, particleSpeed: 1,
  contours: false, sliceContours: false, contourCount: 12, frame: 0, playing: false, level: "beginner", tab: "results",
  set: (p) => set(p),
}));

/** Streamline rake sizes (columns x rows) for the density choices; "stored" is the rake the run used. */
const RAKES: Record<Exclude<AnUi["lineDensity"], "stored">, [number, number]> = { sparse: [8, 5], medium: [14, 9], dense: [24, 14], dense2: [36, 20] };

const SEVERITY_ORDER: Record<string, number> = { critical: 0, warning: 1, advisory: 2, info: 3 };

function useSelectedRun() {
  const rid = useStore((s) => s.sel.run);
  return useRun(rid);
}

function legendFor(info: FieldInfo | undefined, name: string, range: number[] | null | undefined, note?: string): LegendSpec | null {
  if (!range) return null;
  const spec = mapFor(info, range);
  const du = displayUnit(info?.unit, Math.max(Math.abs(spec.min), Math.abs(spec.max)));
  const clipped = range.length >= 4 && (range[0] > range[2] || range[1] < range[3]);
  return {
    title: info?.label || name,
    unit: du.unit,
    k: du.k,
    spec,
    note: note ?? (clipped && spec.kind !== "status" ? `Scale clipped to the 1st to 99th percentile; full range ${fmt(range[2] * du.k, 3)} to ${fmt(range[3] * du.k, 3)}` : undefined),
  };
}

// ------------------------------------------------------------------ outline
function RunsOutline() {
  const project = useStore((s) => s.project)!;
  const sel = useStore((s) => s.sel);
  const select = useStore((s) => s.select);
  const [showStudy, setShowStudy] = useState(false);
  const bySetup = new Map<string, RunSummary[]>();
  for (const r of Object.values(project.runs)) {
    if (r.study && !showStudy) continue;
    if (!bySetup.has(r.setup)) bySetup.set(r.setup, []);
    bySetup.get(r.setup)!.push(r);
  }
  const nStudy = Object.values(project.runs).filter((r) => r.study).length;
  return (
    <div className="tree">
      {!bySetup.size && <div className="tree-empty" style={{ paddingTop: 8 }}>No runs yet. Run a setup in the Simulation workspace and its results appear here.</div>}
      {[...bySetup.entries()].map(([sid, runs]) => (
        <div key={sid}>
          <div className="tree-group" title={project.setups[sid]?.name || runs[0].setup_name}>
            <span className="spacer" style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{project.setups[sid]?.name || runs[0].setup_name}</span>
          </div>
          {runs.sort((a, b) => (b.created || "").localeCompare(a.created || "")).map((r) => (
            <div key={r.id} className="row" style={{ gap: 0 }}>
              <button className="tree-item" aria-selected={sel.run === r.id} onClick={() => select({ run: r.id })}>
                <span className="name">{r.label || when(r.created)}</span>
                {r.stale && <Icon name="warn" size={12} title="Out of date: inputs changed since this run" />}
                <span className="meta">{r.status === "done" ? "" : r.status}</span>
              </button>
              {r.status === "done" && sel.run !== r.id && (
                <button className="icon-btn" aria-pressed={sel.compare === r.id} title={sel.compare === r.id ? "Baseline for comparison (click to clear)" : "Use as the baseline for comparison"}
                  onClick={() => select({ compare: sel.compare === r.id ? undefined : r.id })}>
                  <Icon name="link" size={14} />
                </button>
              )}
            </div>
          ))}
        </div>
      ))}
      {nStudy > 0 && (
        <div className="pad">
          <label className="row hint"><input type="checkbox" checked={showStudy} onChange={(e) => setShowStudy(e.target.checked)} />Show {nStudy} study runs</label>
        </div>
      )}
    </div>
  );
}

// ------------------------------------------------------------------ scene
function useSurface(run: RunRecord | null) {
  const [surf, setSurf] = useState<{ rid: string; payload: SurfacePayload; meshes: MeshData[] } | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let alive = true;
    setError(null);
    if (!run?.viewport?.surface || (run.status !== "done" && run.status !== "partial")) {
      setSurf(null);
      return;
    }
    runSurface(run.id).then((p) => alive && setSurf({ rid: run.id, payload: p, meshes: surfaceToMeshes(p) })).catch((e) => alive && setError(String(e.message || e)));
    return () => {
      alive = false;
    };
  }, [run?.id, run?.status, run?.viewport?.surface]); // eslint-disable-line react-hooks/exhaustive-deps
  return { surf: surf && surf.rid === run?.id ? surf : null, error };
}

function fieldInfo(run: RunRecord, payload: SurfacePayload | null, name: string): FieldInfo | undefined {
  return payload?.fields?.[name] || run.viewport?.fields?.[name];
}

function vectorsOf(payload: SurfacePayload | null): string[] {
  const out = new Set<string>();
  for (const p of payload?.parts || []) for (const k of Object.keys(p.vectors || {})) out.add(k);
  return [...out];
}

function scalarsOf(payload: SurfacePayload | null): string[] {
  const out = new Set<string>();
  for (const p of payload?.parts || []) for (const k of Object.keys(p.scalars || {})) out.add(k);
  return [...out];
}

function AnalyticsScene() {
  const scene = useScene();
  const { run, error: runError } = useSelectedRun();
  const { surf, error } = useSurface(run);
  const an = useAn();
  const legend = useVp((s) => s.legend);
  const extra = useVp((s) => s.extra);
  const lastFit = useRef<string | null>(null);
  const frames = useFetch<{ times: number[]; n_frames: number; n_vertices: number; data: string; range: number[] }>(run?.viewport?.frames && surf ? `/runs/${run.id}/frames` : null);
  const frameData = useMemo(() => (frames.data ? f32(frames.data.data) : null), [frames.data]);
  const payload = surf?.payload ?? null;
  const fields = scalarsOf(payload);
  const field = an.field && fields.includes(an.field) ? an.field : run?.viewport?.default_field && fields.includes(run.viewport.default_field) ? run.viewport.default_field : fields[0] || null;
  const vectors = vectorsOf(payload);
  const showFrames = !!(frameData && frames.data && field === "temperature");

  // surfaces
  useEffect(() => {
    if (!scene) return;
    scene.setMeshes("models", []);
    scene.setMeshes("results", surf?.meshes || []);
    if (surf && lastFit.current !== surf.rid) {
      const prev = lastFit.current;
      lastFit.current = surf.rid;
      if (!prev || useStore.getState().project?.runs[prev]?.setup !== run?.setup) scene.fit("iso");
    }
  }, [scene, surf]); // eslint-disable-line react-hooks/exhaustive-deps

  // default legend for the chosen field
  useEffect(() => {
    if (!run || !payload || !field) return useVp.getState().setLegend(null);
    const info = fieldInfo(run, payload, field);
    if (showFrames) {
      useVp.getState().setLegend(legendFor(info, field, [frames.data!.range[0], frames.data!.range[1], frames.data!.range[0], frames.data!.range[1]], "Scale fixed over the whole transient so frames compare directly"));
    } else useVp.getState().setLegend(legendFor(info, field, payload.ranges[field]));
  }, [run, payload, field, showFrames, frames.data]);

  // colour (follows legend range edits)
  useEffect(() => {
    if (!scene || !surf) return;
    if (showFrames && frameData) {
      const nv = frames.data!.n_vertices;
      const f = Math.min(an.frame, frames.data!.n_frames - 1);
      let o = 0;
      for (const m of surf.meshes) {
        const n = m.positions.length / 3;
        m.scalars = { ...(m.scalars || {}), __frame: frameData.subarray(f * nv + o, f * nv + o + n) };
        o += n;
      }
      scene.setField("__frame", legend?.spec || null);
    } else scene.setField(field, field && legend ? legend.spec : null);
  }, [scene, surf, field, legend, showFrames, frameData, an.frame, frames.data]);

  // deformation and mode shapes
  useEffect(() => {
    if (!scene || !surf) return;
    const box = new THREE.Box3();
    for (const m of surf.meshes) for (let i = 0; i < m.positions.length; i += 3) box.expandByPoint(new THREE.Vector3(m.positions[i], m.positions[i + 1], m.positions[i + 2]));
    const diag = box.getSize(new THREE.Vector3()).length() || 1;
    const nModes = Number(run?.viewport?.modes || 0);
    const vec = nModes ? `mode${an.mode}` : vectors.includes("displacement") ? "displacement" : null;
    if (!vec || !vectors.includes(vec) || an.deform === 0) return scene.setDeformation(null);
    let vmax = 0;
    for (const m of surf.meshes) {
      const v = m.vectors?.[vec];
      if (v) for (let i = 0; i < v.length; i += 3) vmax = Math.max(vmax, Math.hypot(v[i], v[i + 1], v[i + 2]));
    }
    const auto = vmax > 0 ? (0.06 * diag) / vmax : 1;
    const scale = an.trueScale && !nModes ? 1 : auto * an.deform;
    scene.setDeformation(vec, scale, nModes > 0 && an.animate);
  }, [scene, surf, an.mode, an.deform, an.trueScale, an.animate, run?.viewport?.modes]); // eslint-disable-line react-hooks/exhaustive-deps

  // streamlines
  const rake = an.lineDensity === "stored" ? "" : `?ny=${RAKES[an.lineDensity][0]}&nz=${RAKES[an.lineDensity][1]}`;
  const lines = useFetch<{ points: string; speed: string; offsets: string; n_lines: number; speed_range: number[] | null }>(an.streamlines && run?.viewport?.streamlines ? `/runs/${run.id}/streamlines${rake}` : null);
  const slice = useFetch<{ axis: number; origin: number[]; dx: number; shape: [number, number]; T: number[][]; fields: Record<string, string>; ranges: Record<string, number[] | null>; info: Record<string, FieldInfo>; position: number }>(
    an.slice && run?.viewport?.field ? `/runs/${run.id}/slice?axis=${an.slice.axis}&position=${an.slice.pos}&fields=${an.slice.field}` : null,
  );
  type Arrows = { points: string; vectors: string; speed: string; n: number; spacing: number; speed_range: number[] | null };
  const arrowUrl = an.arrows && run?.viewport?.field
    ? `/runs/${run.id}/arrows?count=${an.arrowCount}` + (an.slice ? `&axis=${an.slice.axis}&position=${an.slice.pos}` : "&axis=-1")
    : null;
  const arrows = useFetch<Arrows>(arrowUrl);
  const toBody = useMemo(() => (slice.data?.T ? new THREE.Matrix4().set(...(slice.data.T.flat() as [number, number, number, number, number, number, number, number, number, number, number, number, number, number, number, number])).invert() : undefined), [slice.data]);

  // flow legends
  useEffect(() => {
    const ex: LegendSpec[] = [];
    if (an.streamlines && lines.data?.speed_range) {
      const l = legendFor({ label: "Streamline speed / U∞", unit: "", colormap: "sequential" }, "speed", lines.data.speed_range, "");
      if (l) ex.push({ ...l, title: "Streamlines: local speed / U∞", note: undefined });
    }
    if (an.slice && slice.data && slice.data.fields[an.slice.field]) {
      const l = legendFor(slice.data.info[an.slice.field], an.slice.field, slice.data.ranges[an.slice.field]);
      if (l) ex.push({ ...l, title: `Slice: ${l.title}` });
    }
    // over a slice coloured by speed, the arrows are drawn in one colour (their length still shows the speed)
    if (an.arrows && arrows.data?.speed_range && !(an.slice?.field === "speed")) {
      const l = legendFor({ label: "Arrow speed / U∞", unit: "", colormap: "sequential" }, "speed", arrows.data.speed_range, "");
      if (l) ex.push({ ...l, title: "Arrows: local speed / U∞", note: undefined });
    }
    useVp.getState().set({ extra: ex });
  }, [an.streamlines, an.slice, an.arrows, lines.data, slice.data, arrows.data]);

  useEffect(() => {
    if (!scene) return;
    scene.clearFlow();
    const ex = useVp.getState().extra;
    const ls = ex.find((l) => l.title.startsWith("Streamlines"));
    if (an.streamlines && lines.data && ls) {
      // grid velocities are stored relative to the free stream, so the line speed is |u| / U∞
      scene.setStreamlines(f32(lines.data.points), f32(lines.data.speed), u32(lines.data.offsets), ls.spec, an.particles, undefined,
        { perLine: an.particleCount, rate: an.particleSpeed });
    }
    const sl = ex.find((l) => l.title.startsWith("Slice"));
    if (an.slice && slice.data && sl && slice.data.fields[an.slice.field]) {
      const d = slice.data;
      const ax = [0, 1, 2].filter((a) => a !== d.axis);
      const du = new THREE.Vector3().setComponent(ax[0], d.dx);
      const dv = new THREE.Vector3().setComponent(ax[1], d.dx);
      scene.setSlice(new THREE.Vector3(...(d.origin as [number, number, number])), du, dv, d.shape[0], d.shape[1], f32(d.fields[an.slice.field]), sl.spec, toBody);
      scene.setSliceContours(an.sliceContours ? contourLevels(sl.spec.min, sl.spec.max, an.contourCount) : []);
    }
    const la = ex.find((l) => l.title.startsWith("Arrows"));
    if (an.arrows && arrows.data && arrows.data.n > 0) {
      // arrows come in the body frame already (no grid transform)
      scene.setArrows(f32(arrows.data.points), f32(arrows.data.vectors), f32(arrows.data.speed), la ? la.spec : null, 0.9 * arrows.data.spacing * an.arrowScale);
    }
  }, [scene, extra, an.streamlines, an.particles, an.particleCount, an.particleSpeed, an.slice, an.sliceContours, an.contourCount,
    an.arrows, an.arrowScale, lines.data, slice.data, arrows.data, toBody]); // eslint-disable-line react-hooks/exhaustive-deps

  // contour lines of the surface field
  useEffect(() => {
    if (!scene || !surf) return;
    const on = an.contours && field && legend && !showFrames;
    scene.setSurfaceContours(on ? field : null, on ? contourLevels(legend!.spec.min, legend!.spec.max, an.contourCount) : []);
  }, [scene, surf, field, legend, showFrames, an.contours, an.contourCount]);

  // transient playback
  useEffect(() => {
    if (!an.playing || !frames.data) return;
    const id = window.setInterval(() => {
      const s = useAn.getState();
      s.set({ frame: (s.frame + 1) % frames.data!.n_frames });
    }, 120);
    return () => window.clearInterval(id);
  }, [an.playing, frames.data]);

  useEffect(() => {
    let empty: { title: string; text: string } | null = null;
    if (!run && !runError) empty = { title: "No run selected", text: "Select a run in the outline to inspect its results." };
    else if (runError) empty = { title: "The run could not be loaded", text: runError };
    else if (run && (run.status === "running" || run.status === "queued")) empty = { title: "Running", text: "Results appear when the run finishes. Progress is in the Jobs panel." };
    else if (run && (run.status === "failed" || run.status === "error")) empty = { title: "This run failed", text: run.error || "See the log for details." };
    else if (error) empty = { title: "Results could not be loaded", text: error };
    useVp.getState().set({ empty });
  }, [run, runError, error]);

  useEffect(() => () => useVp.getState().set({ extra: [], legend: null }), []);

  if (run && !run.viewport?.surface && (run.status === "done" || run.status === "partial")) return <ChartsPage run={run} />;
  return null;
}

/** Runs without 3D results (vehicle dynamics): charts and the track map take the main view. */
function ChartsPage({ run }: { run: RunRecord }) {
  const series = useFetch<Record<string, number[]>>(run.viewport?.track_map ? `/runs/${run.id}/series` : null);
  const charts = Object.entries(run.charts || {});
  return (
    <div className="page" style={{ zIndex: 1 }}>
      <div style={{ padding: "16px 20px", display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(420px, 1fr))", gap: "20px 28px" }}>
        {series.data?.x && <TrackMap s={series.data} />}
        {charts.map(([k, c]) => (
          <div key={k}>
            <Chart spec={c} height={220} />
          </div>
        ))}
        {!charts.length && !series.data && <div className="hint">This run has no charts. Its numbers are in the inspector.</div>}
      </div>
    </div>
  );
}

function TrackMap({ s }: { s: Record<string, number[]> }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const x = s.x, y = s.y, v = s.v.map((q) => q * 3.6);
  const lo = Math.min(...v), hi = Math.max(...v);
  const spec: MapSpec = { kind: "sequential", min: lo, max: hi };
  const [hover, setHover] = useState<number | null>(null);
  useEffect(() => {
    if (ref.current) paintLegend(ref.current, spec);
  }, [lo, hi]); // eslint-disable-line react-hooks/exhaustive-deps
  const xmin = Math.min(...x), xmax = Math.max(...x), ymin = Math.min(...y), ymax = Math.max(...y);
  const W = 420, H = 300, pad = 12;
  const k = Math.min((W - 2 * pad) / (xmax - xmin || 1), (H - 2 * pad) / (ymax - ymin || 1));
  const px = (i: number) => pad + (x[i] - xmin) * k, py = (i: number) => H - pad - (y[i] - ymin) * k;
  const rgb = new Float32Array(v.length * 3);
  colorize(v, spec, rgb);
  const segs = [];
  for (let i = 0; i < x.length - 1; i += 1) {
    const c = `rgb(${rgb[i * 3] * 255 | 0},${rgb[i * 3 + 1] * 255 | 0},${rgb[i * 3 + 2] * 255 | 0})`;
    segs.push(<line key={i} x1={px(i)} y1={py(i)} x2={px(i + 1)} y2={py(i + 1)} stroke={c} strokeWidth={3} strokeLinecap="round" />);
  }
  return (
    <div>
      <div className="chart-head"><span className="t">Track map: speed</span></div>
      <svg width="100%" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Track map coloured by speed"
        onMouseMove={(e) => {
          const r = (e.currentTarget as SVGSVGElement).getBoundingClientRect();
          const mx = ((e.clientX - r.left) / r.width) * W, my = ((e.clientY - r.top) / r.height) * H;
          let best = 0, bd = Infinity;
          for (let i = 0; i < x.length; i += 2) { const d = (px(i) - mx) ** 2 + (py(i) - my) ** 2; if (d < bd) { bd = d; best = i; } }
          setHover(bd < 400 ? best : null);
        }} onMouseLeave={() => setHover(null)}>
        {segs}
        {hover !== null && <circle cx={px(hover)} cy={py(hover)} r={5} fill="none" stroke="var(--ink)" strokeWidth={2} />}
      </svg>
      <div className="row" style={{ gap: 8, fontSize: 11 }}>
        <span className="hint">{fmt(lo, 3)}</span>
        <canvas ref={ref} width={160} height={1} style={{ width: 160, height: 10 }} />
        <span className="hint">{fmt(hi, 3)} km/h</span>
        <span style={{ flex: 1 }} />
        {hover !== null && <span>{fmt(s.s[hover], 4)} m: <b>{fmt(v[hover], 3)} km/h</b>{s.gear && `, gear ${s.gear[hover]}`}</span>}
      </div>
    </div>
  );
}

// ------------------------------------------------------------------ tools
function AnalyticsTools() {
  const { run } = useSelectedRun();
  const { surf } = useSurface(run);
  const an = useAn();
  const payload = surf?.payload ?? null;
  if (!run) return null;
  const fields = scalarsOf(payload);
  const field = an.field && fields.includes(an.field) ? an.field : run.viewport?.default_field || fields[0];
  const vectors = vectorsOf(payload);
  const nModes = Number(run.viewport?.modes || 0);
  const hasFlow = !!run.viewport?.field;
  const freqs: number[] = run.summary?.frequencies || run.summary?.load_factors || [];
  return (
    <>
      {fields.length > 0 && (
        <div className="group">
          <label className="label" htmlFor="an-field">Field</label>
          <select id="an-field" style={{ width: 190, height: 22 }} value={field || ""} onChange={(e) => an.set({ field: e.target.value })}>
            {fields.map((f) => <option key={f} value={f}>{fieldInfo(run, payload, f)?.label || f}</option>)}
          </select>
        </div>
      )}
      {nModes > 0 && (
        <div className="group">
          <label className="label" htmlFor="an-mode">Mode</label>
          <select id="an-mode" style={{ width: 132, height: 22 }} value={an.mode} onChange={(e) => an.set({ mode: +e.target.value, field: `mode${e.target.value}_magnitude` })}>
            {Array.from({ length: nModes }, (_, i) => (
              <option key={i} value={i + 1}>{i + 1}{freqs[i] != null ? `: ${fmt(freqs[i], 4)}${run.type === "structural.modal" ? " Hz" : ""}` : ""}</option>
            ))}
          </select>
          <button className="icon-btn" aria-pressed={an.animate} title={an.animate ? "Stop the mode animation" : "Animate the mode shape"} onClick={() => an.set({ animate: !an.animate })}>
            <Icon name={an.animate ? "stop" : "play"} />
          </button>
        </div>
      )}
      {(vectors.includes("displacement") || nModes > 0) && (
        <div className="group">
          <span className="label">Deformation</span>
          {nModes === 0 && (
            <div className="seg" role="group" aria-label="Deformation scale">
              <button aria-pressed={an.deform === 0} onClick={() => an.set({ deform: 0 })}>Off</button>
              <button aria-pressed={an.deform > 0 && an.trueScale} onClick={() => an.set({ deform: 1, trueScale: true })}>True</button>
              <button aria-pressed={an.deform > 0 && !an.trueScale} onClick={() => an.set({ deform: an.deform || 1, trueScale: false })}>Exaggerated</button>
            </div>
          )}
          {(!an.trueScale || nModes > 0) && an.deform > 0 && (
            <input type="range" min={0.2} max={4} step={0.1} style={{ width: 70 }} aria-label="Exaggeration" value={an.deform} onChange={(e) => an.set({ deform: +e.target.value })} />
          )}
          {nModes > 0 && <span className="hint" title="Mode shapes have no physical amplitude">normalised</span>}
        </div>
      )}
      {run.viewport?.frames && <FrameControls />}
      {hasFlow && <FlowTools run={run} />}
    </>
  );
}

function FrameControls() {
  const { run } = useSelectedRun();
  const an = useAn();
  const frames = useFetch<{ times: number[]; n_frames: number }>(run?.viewport?.frames ? `/runs/${run.id}/frames` : null);
  if (!frames.data) return null;
  const f = Math.min(an.frame, frames.data.n_frames - 1);
  return (
    <div className="group">
      <button className="icon-btn" aria-pressed={an.playing} title={an.playing ? "Pause" : "Play the transient"} onClick={() => an.set({ playing: !an.playing, field: "temperature" })}><Icon name={an.playing ? "stop" : "play"} /></button>
      <input type="range" min={0} max={frames.data.n_frames - 1} step={1} style={{ width: 110 }} aria-label="Time step" value={f} onChange={(e) => an.set({ frame: +e.target.value, field: "temperature" })} />
      <span className="hint" style={{ minWidth: 60 }}>t = {fmt(frames.data.times[f], 3)} s</span>
    </div>
  );
}

function FlowTools({ run }: { run: RunRecord }) {
  const an = useAn();
  const grid = useFetch<{ shape: number[]; dx: number; origin: number[]; T: number[][]; fields: Record<string, FieldInfo & { range: number[] | null }> }>(`/runs/${run.id}/field`);
  const g = grid.data;
  const names = g ? Object.keys(g.fields).filter((k) => !["ux", "uy", "uz"].includes(k) || true) : [];
  // slice range in the grid frame along the chosen axis
  const ax = an.slice?.axis ?? 1;
  const lo = g ? g.origin[ax] : 0, hi = g ? g.origin[ax] + (g.shape[ax] - 1) * g.dx : 1;
  return (
    <>
      {run.viewport?.streamlines && (
        <div className="group">
          <button className="icon-btn text" aria-pressed={an.streamlines} title="Streamlines seeded upstream, coloured by local speed" onClick={() => an.set({ streamlines: !an.streamlines })}>Streamlines</button>
          {an.streamlines && <button className="icon-btn text" aria-pressed={an.particles} title="Animated particles moving with the local speed" onClick={() => an.set({ particles: !an.particles })}>Particles</button>}
        </div>
      )}
      {g && g.fields.ux && (
        <div className="group">
          <button className="icon-btn text" aria-pressed={an.arrows}
            title={an.slice ? "Velocity arrows on the slice plane, sized and coloured by the local speed" : "Velocity arrows round the body where the air is disturbed (free-stream air is left out), sized and coloured by the local speed"}
            onClick={() => an.set({ arrows: !an.arrows })}>Arrows</button>
        </div>
      )}
      {g && (
        <div className="group">
          <span className="label">Slice</span>
          <div className="seg" role="group" aria-label="Slice plane">
            {(["Off", "x", "y", "z"] as const).map((a, i) => (
              <button key={a} aria-pressed={i === 0 ? !an.slice : an.slice?.axis === i - 1}
                onClick={() => {
                  if (i === 0) return an.set({ slice: null });
                  const axis = (i - 1) as 0 | 1 | 2;
                  const mid = g.origin[axis] + ((g.shape[axis] - 1) * g.dx) / 2;
                  an.set({ slice: { axis, pos: an.slice?.axis === axis ? an.slice.pos : mid, field: an.slice?.field || (names.includes("speed") ? "speed" : names[0]) } });
                }}>
                {a}
              </button>
            ))}
          </div>
          {an.slice && (
            <>
              <input type="range" style={{ width: 100 }} aria-label="Slice position" min={lo} max={hi} step={g.dx} value={an.slice.pos} onChange={(e) => an.set({ slice: { ...an.slice!, pos: +e.target.value } })} />
              <select style={{ width: 150, height: 22 }} aria-label="Slice field" value={an.slice.field} onChange={(e) => an.set({ slice: { ...an.slice!, field: e.target.value } })}>
                {names.map((n) => <option key={n} value={n}>{g.fields[n].label || n}</option>)}
              </select>
            </>
          )}
        </div>
      )}
    </>
  );
}

// ------------------------------------------------------------------ inspector
/** Flow visualisation controls: arrows, streamlines, particles and contour lines, with their density and scale. */
function FlowDisplay({ run }: { run: RunRecord }) {
  const an = useAn();
  const grid = useFetch<{ dx: number; speed: number; fields: Record<string, FieldInfo> }>(`/runs/${run.id}/field`);
  const g = grid.data;
  const hasVel = !!g?.fields?.ux;
  // particles step 0.5 grid cells per streamline point at 40 x rate points/s per unit speed: shown speed / true speed
  const slow = g && g.speed > 0 ? g.speed / (20 * 0.12 * an.particleSpeed * g.dx) : null;
  const id = (k: string) => `fd-${k}`;
  return (
    <Section title="Flow display">
      <div className="props">
        {hasVel && (
          <>
            <label htmlFor={id("arrows")}>Velocity arrows</label>
            <input id={id("arrows")} type="checkbox" checked={an.arrows} onChange={(e) => an.set({ arrows: e.target.checked })} />
            {an.arrows && (
              <>
                <label htmlFor={id("ad")}>Arrow density</label>
                <select id={id("ad")} value={an.arrowCount} onChange={(e) => an.set({ arrowCount: +e.target.value })}>
                  <option value={900}>Sparse</option>
                  <option value={2500}>Medium</option>
                  <option value={6000}>Dense</option>
                  <option value={12000}>Very dense</option>
                </select>
                <label htmlFor={id("as")}>Arrow scale</label>
                <div className="row" style={{ gap: 6 }}>
                  <input id={id("as")} type="range" min={0.3} max={3} step={0.05} value={an.arrowScale} onChange={(e) => an.set({ arrowScale: +e.target.value })} style={{ flex: 1 }} />
                  <span className="mono-num hint" style={{ width: 40, textAlign: "right" }}>{fmt(an.arrowScale, 2)}×</span>
                </div>
              </>
            )}
          </>
        )}
        {run.viewport?.streamlines && (
          <>
            <label htmlFor={id("sl")}>Streamlines</label>
            <input id={id("sl")} type="checkbox" checked={an.streamlines} onChange={(e) => an.set({ streamlines: e.target.checked })} />
            {an.streamlines && (
              <>
                <label htmlFor={id("sd")}>Streamline density</label>
                <select id={id("sd")} value={an.lineDensity} onChange={(e) => an.set({ lineDensity: e.target.value as AnUi["lineDensity"] })}>
                  <option value="stored">As run</option>
                  <option value="sparse">Sparse (8 × 5)</option>
                  <option value="medium">Medium (14 × 9)</option>
                  <option value="dense">Dense (24 × 14)</option>
                  <option value="dense2">Very dense (36 × 20)</option>
                </select>
                <label htmlFor={id("pt")}>Particles</label>
                <input id={id("pt")} type="checkbox" checked={an.particles} onChange={(e) => an.set({ particles: e.target.checked })} />
                {an.particles && (
                  <>
                    <label htmlFor={id("pc")}>Particles per line</label>
                    <div className="row" style={{ gap: 6 }}>
                      <input id={id("pc")} type="range" min={1} max={24} step={1} value={an.particleCount} onChange={(e) => an.set({ particleCount: +e.target.value })} style={{ flex: 1 }} />
                      <span className="mono-num hint" style={{ width: 40, textAlign: "right" }}>{an.particleCount}</span>
                    </div>
                    <label htmlFor={id("ps")}>Particle speed</label>
                    <div className="row" style={{ gap: 6 }}>
                      <input id={id("ps")} type="range" min={0.25} max={4} step={0.05} value={an.particleSpeed} onChange={(e) => an.set({ particleSpeed: +e.target.value })} style={{ flex: 1 }} />
                      <span className="mono-num hint" style={{ width: 40, textAlign: "right" }}>{fmt(an.particleSpeed, 2)}×</span>
                    </div>
                  </>
                )}
              </>
            )}
          </>
        )}
        <label htmlFor={id("ct")}>Contour lines</label>
        <input id={id("ct")} type="checkbox" checked={an.contours} onChange={(e) => an.set({ contours: e.target.checked })} />
        <label htmlFor={id("cs")}>Contours on the slice</label>
        <input id={id("cs")} type="checkbox" checked={an.sliceContours} disabled={!an.slice} onChange={(e) => an.set({ sliceContours: e.target.checked })} />
        {(an.contours || an.sliceContours) && (
          <>
            <label htmlFor={id("cl")}>Contour levels</label>
            <div className="row" style={{ gap: 6 }}>
              <input id={id("cl")} type="range" min={4} max={30} step={1} value={an.contourCount} onChange={(e) => an.set({ contourCount: +e.target.value })} style={{ flex: 1 }} />
              <span className="mono-num hint" style={{ width: 40, textAlign: "right" }}>~{an.contourCount}</span>
            </div>
          </>
        )}
      </div>
      <div className="help" style={{ marginTop: 6 }}>
        Arrows point along the local velocity, their length and colour follow its speed; they fill the air close to the body and its wake
        (air still moving as the free stream is left out), or the slice plane when a slice is shown.
        {an.particles && an.streamlines && slow && slow > 1 && <> Particles move along the streamlines at the local air speed, shown about {fmt(slow, 2)} times slower than real.</>}
        {" "}Contour lines follow the field shown on the surface (choose pressure coefficient for pressure contours) and on the slice, at round values of its colour scale.
      </div>
    </Section>
  );
}

function ConvergenceView({ c }: { c: Record<string, any> }) {
  const states: Record<string, [string, string, string]> = {
    converged: ["good", "check", "Converged"], oscillating: ["warning", "warn", "Oscillating"], drifting: ["serious", "warn", "Still drifting"], insufficient: ["serious", "warn", "Too few samples"],
  };
  const rows = Object.entries(c).filter(([k, v]) => k !== "state" && typeof v === "object");
  return (
    <div className="stack" style={{ gap: 6 }}>
      <table className="data">
        <thead><tr><th>Quantity</th><th>State</th><th className="num">Mean</th><th className="num">± std. error</th><th className="num">Drift</th></tr></thead>
        <tbody>
          {rows.map(([k, v]) => {
            const [cls, icon, label] = states[v.state] || ["", "info", v.state];
            return (
              <tr key={k}>
                <td>{k}</td>
                <td><span className={`badge ${cls}`}><Icon name={icon} size={12} />{label}</span></td>
                <td className="num">{fmt(v.mean, 4)}</td><td className="num">{fmt(v.sem, 2)}</td><td className="num">{v.drift != null ? `${fmt(v.drift * 100, 2)} %` : ""}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <div className="help">{c.group ? `Statistics for ${c.group}, over the averaging window.` : "Statistics over the averaging window."} A drifting value has not settled: run longer before relying on it.</div>
    </div>
  );
}

function groupMetrics(metrics: Record<string, Metric>) {
  const g = new Map<string, Metric[]>();
  for (const m of Object.values(metrics)) {
    const key = m.name.includes(".") ? m.name.split(".")[0] : "";
    if (!g.has(key)) g.set(key, []);
    g.get(key)!.push(m);
  }
  return [...g.entries()].sort((a, b) => (a[0] === "" ? -1 : b[0] === "" ? 1 : a[0].localeCompare(b[0])));
}

/** Drop the body name the backend appends to each label ("Drag coefficient (Concept GT)") when the
 *  section heading already names it, so labels stay short; returns the heading suffix to show. */
function sectionLabels(group: string, ms: Metric[]): { owner: string; label: (m: Metric) => string } {
  const tail = (l: string) => /\s\(([^()]+)\)$/.exec(l)?.[1];
  let owner = group;
  if (!group) {
    const tails = new Set(ms.map((m) => tail(m.label || "")).filter(Boolean));
    const n = ms.filter((m) => tail(m.label || "")).length;
    owner = tails.size === 1 && n >= 2 ? [...tails][0]! : "";
  }
  return {
    owner,
    label: (m) => {
      const l = m.label || m.name;
      return owner && tail(l) === owner ? l.slice(0, l.length - owner.length - 3) : l;
    },
  };
}

function InsightCard({ ins, level }: { ins: Insight; level: "beginner" | "advanced" }) {
  return (
    <div className="insight">
      <div className="head">
        <Severity severity={ins.severity} />
        <span className="title">{ins.title}</span>
      </div>
      <div className="summary">{level === "beginner" ? ins.summary : ins.detail || ins.summary}</div>
      {level === "advanced" && ins.evidence && ins.evidence.length > 0 && (
        <div className="hint" style={{ marginTop: 4 }}>
          Evidence: {ins.evidence.map((e) => `${e.metric} = ${fmt(e.value, 4)}${e.unit ? ` ${e.unit}` : ""}`).join("; ")}
        </div>
      )}
      {(ins.suggestions || []).map((s, i) => (
        <div key={i} className="suggestion">
          <div className="row" style={{ alignItems: "flex-start" }}>
            <span className="what" style={{ flex: 1 }}>{s.action}</span>
            <span className="badge" title="A suggestion to test, not a measured result"><Icon name="flask" size={12} />Untested</span>
          </div>
          <div className="why">{s.reasoning}</div>
          {s.expected_effect && <div className="why">Expected: {s.expected_effect}</div>}
          {s.tradeoffs && s.tradeoffs.length > 0 && <div className="tradeoffs">Trade-offs: {s.tradeoffs.join(", ")}</div>}
          {level === "advanced" && s.verify_with && <div className="tradeoffs">Verify with: {s.verify_with}</div>}
        </div>
      ))}
    </div>
  );
}

function AnalyticsInspector() {
  const { run, error } = useSelectedRun();
  const project = useStore((s) => s.project)!;
  const sel = useStore((s) => s.sel);
  const select = useStore((s) => s.select);
  const an = useAn();
  const st = useSimType(run?.type);
  const [label, setLabel] = useState("");
  useEffect(() => setLabel(run?.label || ""), [run?.label, run?.id]);
  if (error) return <Empty title="Run could not be loaded">{error}</Empty>;
  if (!run) return <Empty title="No run selected">Select a run in the outline.</Empty>;
  const base = sel.compare && sel.compare !== run.id ? project.runs[sel.compare] : undefined;
  const others = Object.values(project.runs).filter((r) => r.id !== run.id && r.status === "done" && !r.study).sort((a, b) => (a.type === run.type ? 0 : 1) - (b.type === run.type ? 0 : 1) || (b.created || "").localeCompare(a.created || ""));
  const insights = [...(run.insights || [])].sort((a, b) => (SEVERITY_ORDER[a.severity] ?? 9) - (SEVERITY_ORDER[b.severity] ?? 9) || Number(b.impact || 0) - Number(a.impact || 0));
  const conv = run.summary?.convergence;
  return (
    <>
      <div className="pad" style={{ borderBottom: "1px solid var(--line-soft)" }}>
        <div style={{ fontWeight: 500, fontSize: 15 }}>{run.setup_name}</div>
        <div className="row wrap" style={{ marginTop: 4, gap: 6 }}>
          <RunState status={run.status} stale={run.stale} />
          <SimStatus status={run.sim_status || st?.status} title={run.validation} />
          {run.preset && <span className="badge">{run.preset === "high" ? "High fidelity" : run.preset[0].toUpperCase() + run.preset.slice(1)}</span>}
        </div>
        <div className="hint" style={{ marginTop: 4 }}>
          {run.solver} · {when(run.finished || run.created)}{run.duration_s != null && ` · ${duration(run.duration_s)}`}{run.cached_from && " · reused from cache (identical inputs)"}
        </div>
        <div className="row wrap" style={{ marginTop: 6, gap: 6 }}>
          <CopyStats title={`${run.setup_name}${run.label ? ` [${run.label}]` : ""}`} what="values (results, settings and assumptions)"
            rows={() => runStatRows(run, st?.name, base)} />
          {run.summary?.engine_trace && <EngineSoundButton run={run} />}
        </div>
      </div>
      <div className="tabs" role="tablist">
        {(["results", "insights", "details"] as const).map((t) => (
          <button key={t} role="tab" className="tab" aria-selected={an.tab === t} onClick={() => an.set({ tab: t })}>
            {t === "results" ? "Results" : t === "insights" ? `Findings${insights.length ? ` (${insights.length})` : ""}` : "Details"}
          </button>
        ))}
      </div>
      {an.tab === "results" && (
        <>
          <div className="pad" style={{ paddingBottom: 6 }}>
            <div className="props">
              <label htmlFor="an-base">Compare with</label>
              <select id="an-base" value={base?.id || ""} onChange={(e) => select({ compare: e.target.value || undefined })}>
                <option value="">No baseline</option>
                {others.map((r) => <option key={r.id} value={r.id}>{r.setup_name}: {r.label || when(r.created)}</option>)}
              </select>
            </div>
            {base && base.type !== run.type && <div className="callout warning" style={{ marginTop: 6 }}>Different analysis types: only shared quantities are compared.</div>}
          </div>
          {run.viewport?.field && <FlowDisplay run={run} />}
          {run.stale && <div className="callout warning" style={{ margin: "0 10px 8px" }}>The model or setup changed after this run. These numbers describe the earlier inputs.</div>}
          {run.status === "partial" && <div className="callout warning" style={{ margin: "0 10px 8px" }}>Partial result: the run stopped early. Values are from the last completed step.</div>}
          {run.summary?.sharp_corner && <CornerWarning c={run.summary.sharp_corner} />}
          {groupMetrics(run.metrics || {}).map(([g, ms]) => {
            const sl = sectionLabels(g, ms);
            return (
              <Section key={g || "main"} title={g || (sl.owner ? `Key results: ${sl.owner}` : "Key results")} open={!g}>
                <div className="metric-list" style={{ margin: "0 -10px" }}>
                  {ms.map((m) => <MetricRow key={m.name} m={{ ...m, label: sl.label(m) }} base={base?.metrics?.[m.name]} />)}
                </div>
              </Section>
            );
          })}
          {!!run.checks?.length && (
            <Section title="Checks">
              <div className="stack" style={{ gap: 6 }}>
                {run.checks.map((c) => (
                  <div key={c.name} className="check-row" title={c.detail}>
                    <span className={c.ok ? "good" : "critical"}><Icon name={c.ok ? "check" : "warn"} size={13} title={c.ok ? "Passed" : "Failed"} /></span>
                    <span className="check-name">{c.name}</span>
                    <span className="v">{c.value}</span>
                    <span className="hint check-limit">{c.ok ? "passed" : "failed"}, {c.limit}</span>
                  </div>
                ))}
              </div>
            </Section>
          )}
          {conv && (
            <Section title="Convergence">
              <ConvergenceView c={conv} />
            </Section>
          )}
          {run.fidelity_note && (
            <Section title="Accuracy">
              <div className="muted" style={{ fontSize: 12 }}>{run.fidelity_note}</div>
            </Section>
          )}
        </>
      )}
      {an.tab === "insights" && (
        <>
          <div className="pad row" style={{ paddingBottom: 6 }}>
            <span className="hint" style={{ flex: 1 }}>Explanations for</span>
            <div className="seg" role="group" aria-label="Explanation level">
              <button aria-pressed={an.level === "beginner"} onClick={() => an.set({ level: "beginner" })}>Overview</button>
              <button aria-pressed={an.level === "advanced"} onClick={() => an.set({ level: "advanced" })}>Engineering detail</button>
            </div>
          </div>
          {!insights.length && <div className="pad hint">No findings for this run: nothing crossed a warning threshold.</div>}
          {insights.map((i) => <InsightCard key={i.id} ins={i} level={an.level} />)}
          <div className="pad hint">Findings come from rules applied to this run's results. Suggestions are hypotheses until a new run confirms them.</div>
        </>
      )}
      {an.tab === "details" && (
        <>
          <Section title="Run">
            <div className="props">
              <label htmlFor="an-label">Label</label>
              <input id="an-label" type="text" value={label} placeholder="e.g. Baseline" onChange={(e) => setLabel(e.target.value)} onBlur={() => label !== (run.label || "") && api.patch(`/runs/${run.id}`, { label }).catch(errorToast)} />
              <span className="k">Analysis</span><span className="v">{st?.name || run.type}</span>
              <span className="k">Started</span><span className="v">{when(run.started)}</span>
              {Object.entries(run.estimate || {}).filter(([, v]) => typeof v === "number").slice(0, 4).map(([k, v]) => (
                <FragmentKV key={k} k={k === "seconds" ? "Estimated time" : k.replace(/_/g, " ")} v={k === "seconds" ? duration(v as number) : k === "memory_bytes" ? `${fmt((v as number) / 1e9, 3)} GB` : Number(v).toLocaleString()} />
              ))}
            </div>
            <div className="row wrap" style={{ marginTop: 8 }}>
              <a className="btn small" href={apiUrl(`/runs/${run.id}/report?level=${an.level}${base ? `&compare_to=${base.id}` : ""}`)} target="_blank" rel="noreferrer"><Icon name="report" size={12} />Open report</a>
              <a className="btn small" href={apiUrl(`/runs/${run.id}/report?level=${an.level}&download=true${base ? `&compare_to=${base.id}` : ""}`)}>Download report</a>
              <DeleteButton what="run" name={run.setup_name || run.id} label="Delete run" onConfirm={() => api.del(`/runs/${run.id}`).then(() => select({ run: undefined }))}
                detail={<div className="hint">Its results and files are removed from the project. The setup stays and can be run again.</div>} />
            </div>
          </Section>
          <Section title="Assumptions and limits">
            <ul style={{ margin: 0, paddingLeft: 16, fontSize: 12 }} className="muted">
              {(run.assumptions || []).map((a, i) => <li key={i} style={{ marginBottom: 3 }}>{a}</li>)}
            </ul>
          </Section>
          {run.validation && (
            <Section title="Validation">
              <div className="muted" style={{ fontSize: 12 }}>{run.validation}</div>
              <div className="hint" style={{ marginTop: 6 }}>Results support design decisions; they are not a safety certification.</div>
            </Section>
          )}
          <Section title="Settings used" open={false}>
            <table className="data">
              <tbody>{Object.entries(run.params || {}).map(([k, v]) => <tr key={k}><td>{k}</td><td className="num">{typeof v === "object" ? JSON.stringify(v) : String(v)}</td></tr>)}</tbody>
            </table>
          </Section>
          {run.notes?.length > 0 && (
            <Section title="Solver notes" open={false}>
              <ul style={{ margin: 0, paddingLeft: 16, fontSize: 12 }} className="muted">{run.notes.map((n, i) => <li key={i}>{n}</li>)}</ul>
            </Section>
          )}
        </>
      )}
    </>
  );
}

function runStatRows(run: RunRecord, typeName: string | undefined, base?: RunSummary): StatRow[] {
  const rows: StatRow[] = [
    ["Run", "Setup", run.setup_name], ["Run", "Label", run.label || undefined], ["Run", "Analysis", typeName || run.type],
    ["Run", "Status", run.status, "", run.stale ? "stale: inputs changed after this run" : ""], ["Run", "Solver", run.solver],
    ["Run", "Preset", run.preset], ["Run", "Finished", run.finished || run.created], ["Run", "Duration", run.duration_s, "s"],
  ];
  for (const [g, ms] of groupMetrics(run.metrics || {})) {
    const sl = sectionLabels(g, ms);
    for (const m of ms) {
      const b = base?.metrics?.[m.name];
      const notes = [m.uncertainty != null ? `± ${+m.uncertainty.toPrecision(3)}` : "", m.verified ? "verified" : "", m.basis || "",
        b ? `baseline ${+b.value.toPrecision(6)} (${b.value ? (((m.value - b.value) / Math.abs(b.value)) * 100).toFixed(1) + "%" : "n/a"})` : ""].filter(Boolean);
      rows.push([g ? `Results: ${g}` : "Results", sl.label(m), m.value, m.unit, notes.join("; ")]);
    }
  }
  if (run.fidelity_note) rows.push(["Accuracy", "Note", run.fidelity_note]);
  for (const [k, v] of Object.entries(run.params || {})) rows.push(["Settings used", k, typeof v === "object" ? JSON.stringify(v) : (v as any)]);
  (run.assumptions || []).forEach((a, i) => rows.push(["Assumptions", `${i + 1}`, a]));
  (run.insights || []).forEach((x) => rows.push(["Findings", x.severity, x.title]));
  return rows;
}

/** The peak stress sits on a sharp inside corner: it may be a mesh effect; the stress a short distance away. */
function CornerWarning({ c }: { c: { point: number[]; peak: number; read_distance: number; stress_at_distance: number | null } }) {
  const show = () => useVp.getState().set({
    tool: "probe",
    probe: { point: new THREE.Vector3(c.point[0], c.point[1], c.point[2]), text: `${fmt(c.peak / 1e6, 4)} MPa`, name: "Peak on a sharp inside corner" },
  });
  return (
    <div className="callout warning" style={{ margin: "0 10px 8px" }}>
      The peak stress sits on a sharp inside corner, so it may be a mesh effect: there the computed stress keeps rising as
      the mesh is refined, and the safety factor taken from it falls.
      {c.stress_at_distance != null && <> {fmt(c.read_distance * 1000, 2)} mm from the corner it is <b>{fmt(c.stress_at_distance / 1e6, 4)} MPa</b>.</>}
      {" "}Model the real fillet radius for a trustworthy peak.
      <div className="row" style={{ marginTop: 6 }}>
        <button className="btn small" onClick={show}>Show the corner</button>
      </div>
    </div>
  );
}

function FragmentKV({ k, v }: { k: string; v: string }) {
  return (
    <>
      <span className="k">{k}</span>
      <span className="v">{v}</span>
    </>
  );
}

// ------------------------------------------------------------------ docks
function ChartsDock() {
  const { run } = useSelectedRun();
  if (!run) return <div className="pad hint">No run selected.</div>;
  if (!run.viewport?.surface) return <div className="pad hint">This run's charts fill the main view.</div>;
  const charts = Object.entries(run.charts || {});
  if (!charts.length) return <div className="pad hint">This run has no charts.</div>;
  return (
    <div style={{ padding: "8px 12px", display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(360px, 1fr))", gap: "12px 24px" }}>
      {charts.map(([k, c]) => <Chart key={k} spec={c} height={170} />)}
    </div>
  );
}

interface CompareRow { metric: string; label: string; unit: string; base: number; new: number; delta: number; relative: number | null; threshold: number; threshold_basis: string; verdict: string; verified: boolean }

function CompareDock() {
  const rid = useStore((s) => s.sel.run);
  const cid = useStore((s) => s.sel.compare);
  const cmp = useFetch<{ rows: CompareRow[]; warning?: string; headline: any }>(rid && cid && rid !== cid ? `/compare?a=${cid}&b=${rid}` : null);
  if (!rid || !cid) return <div className="pad hint">Choose a baseline in the inspector (or with the link button next to a run) to list every shared result with its change and whether the change exceeds the uncertainty.</div>;
  if (cmp.error) return <div className="pad err">{cmp.error}</div>;
  if (!cmp.data) return <div className="pad hint">Comparing</div>;
  const verdict: Record<string, [string, string, string]> = {
    improved: ["good", "check", "Improved"], regressed: ["critical", "warn", "Regressed"], changed: ["", "info", "Changed"], "within uncertainty": ["", "info", "No demonstrated change"],
  };
  return (
    <div>
      {cmp.data.warning && <div className="callout warning" style={{ margin: 8 }}>{cmp.data.warning}</div>}
      <table className="data">
        <thead><tr><th>Quantity</th><th className="num">Baseline</th><th className="num">This run</th><th className="num">Change</th><th>Verdict</th><th>Test</th></tr></thead>
        <tbody>
          {cmp.data.rows.map((r) => {
            const [cls, icon, label] = verdict[r.verdict] || ["", "info", r.verdict];
            const du = displayUnit(r.unit, Math.max(Math.abs(r.base), Math.abs(r.new)));
            return (
              <tr key={r.metric}>
                <td>{r.label}</td>
                <td className="num">{fmt(r.base * du.k, 4)} {du.unit}</td>
                <td className="num">{fmt(r.new * du.k, 4)} {du.unit}</td>
                <td className="num">{r.delta > 0 ? "+" : ""}{fmt(r.delta * du.k, 3)}{r.relative != null && ` (${r.relative > 0 ? "+" : ""}${fmt(r.relative * 100, 2)} %)`}</td>
                <td><span className={`badge ${cls}`}><Icon name={icon} size={12} />{label}</span>{!r.verified && r.verdict !== "within uncertainty" && <span className="hint"> (estimate)</span>}</td>
                <td className="hint">{r.threshold_basis}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function TubesDock() {
  const { run } = useSelectedRun();
  return <TubeResults run={run} />;
}

function LogDock() {
  const rid = useStore((s) => s.sel.run);
  const log = useFetch<{ log: string[] }>(rid ? `/runs/${rid}/log` : null);
  if (!rid) return <div className="pad hint">No run selected.</div>;
  return (
    <pre style={{ margin: 0, padding: "6px 10px", fontSize: 11, lineHeight: 1.45, color: "var(--ink-2)", whiteSpace: "pre-wrap" }}>
      {log.data?.log.length ? log.data.log.join("\n") : "The log is kept while Veltr is running; runs from earlier sessions keep their results but not their log."}
    </pre>
  );
}

export const analyticsWs: WorkspaceDef = {
  id: "analytics",
  label: "Analytics",
  needsProject: true,
  Outline: RunsOutline,
  outlineTitle: "Runs",
  Inspector: AnalyticsInspector,
  inspectorTitle: "Results",
  Tools: AnalyticsTools,
  Scene: AnalyticsScene,
  docks: [
    { id: "charts", label: "Charts", C: ChartsDock },
    { id: "compare", label: "Comparison", C: CompareDock },
    { id: "tubes", label: "Tubes", C: TubesDock, when: (s) => isFrame(s.project?.runs[s.sel.run || ""]?.type) },
    { id: "log", label: "Log", C: LogDock },
  ],
};
