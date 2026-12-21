import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import * as THREE from "three";
import { create } from "zustand";
import { ViewportScene, type PickHit, type ViewPreset } from "./scene";
import { useStore } from "../store";
import { paintLegend, type MapSpec } from "../viz/colormaps";
import { fmt, fmtTick, niceTicks } from "../viz/format";
import { Icon } from "../components/Icon";

export interface LegendSpec {
  title: string;
  unit: string;
  k: number; // display factor applied to values
  spec: MapSpec;
  note?: string;
}

type Tool = "orbit" | "measure" | "probe";

interface VpState {
  legend: LegendSpec | null;
  /** Further colour scales (streamlines, slices), stacked above the surface legend. */
  extra: LegendSpec[];
  tool: Tool;
  section: { axis: 0 | 1 | 2 | null; pos: number; flip: boolean };
  opacity: number;
  grid: boolean;
  measure: THREE.Vector3[];
  probe: { point: THREE.Vector3; text: string; name: string } | null;
  empty: { title: string; text: string } | null;
  /** Set by a workspace to receive plain clicks in the orbit tool (face picking). */
  onPick: ((hit: PickHit | null, e: { ctrl: boolean; shift: boolean }) => void) | null;
  /** Text labels pinned to points in the scene (metres). */
  tags: { point: number[]; text: string }[];
  setLegend: (l: LegendSpec | null) => void;
  set: (p: Partial<VpState>) => void;
}

export const useVp = create<VpState>((set) => ({
  legend: null,
  extra: [],
  tool: "orbit",
  section: { axis: null, pos: 0, flip: false },
  opacity: 1,
  grid: true,
  measure: [],
  probe: null,
  empty: null,
  onPick: null,
  tags: [],
  setLegend: (legend) => set({ legend }),
  set: (p) => set(p),
}));

let sceneSingleton: ViewportScene | null = null;
const listeners = new Set<(s: ViewportScene) => void>();

/** The shared scene, once the canvas exists. Workspaces push their content into it from effects. */
export function useScene(): ViewportScene | null {
  const [s, setS] = useState<ViewportScene | null>(sceneSingleton);
  useEffect(() => {
    if (sceneSingleton) setS(sceneSingleton);
    const l = (x: ViewportScene) => setS(x);
    listeners.add(l);
    return () => void listeners.delete(l);
  }, []);
  return s;
}

export function Viewport({ hidden }: { hidden?: boolean }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const hostRef = useRef<HTMLDivElement>(null);
  const [scene, setScene] = useState<ViewportScene | null>(null);
  const [, force] = useState(0);
  const quality = useStore((s) => s.quality);
  const vp = useVp();

  useEffect(() => {
    const sc = new ViewportScene(canvasRef.current!);
    sceneSingleton = sc;
    setScene(sc);
    listeners.forEach((l) => l(sc));
    sc.onCameraChange = () => force((x) => x + 1);
    const ro = new ResizeObserver(() => {
      const r = hostRef.current!.getBoundingClientRect();
      if (r.width > 0 && r.height > 0) sc.resize(r.width, r.height);
    });
    ro.observe(hostRef.current!);
    return () => {
      ro.disconnect();
      sc.dispose();
      sceneSingleton = null;
    };
  }, []);

  useEffect(() => scene?.setQuality(quality), [scene, quality]);
  useEffect(() => scene?.setSection(vp.section.axis, vp.section.pos, vp.section.flip), [scene, vp.section]);
  useEffect(() => scene?.setOpacity(vp.opacity), [scene, vp.opacity]);
  useEffect(() => scene?.setGridVisible(vp.grid), [scene, vp.grid]);
  useEffect(() => scene?.setMarkers(vp.tool === "measure" ? vp.measure : vp.probe ? [vp.probe.point] : [], vp.tool === "measure"), [scene, vp.measure, vp.probe, vp.tool]);

  // click tools (distinguish a click from an orbit drag)
  const down = useRef<{ x: number; y: number } | null>(null);
  const onPointerDown = (e: React.PointerEvent) => (down.current = { x: e.clientX, y: e.clientY });
  const onPointerUp = (e: React.PointerEvent) => {
    const d = down.current;
    down.current = null;
    if (!scene || !d || Math.hypot(e.clientX - d.x, e.clientY - d.y) > 4 || e.button !== 0) return;
    const hit = scene.pick(e.clientX, e.clientY);
    const st = useVp.getState();
    if (st.tool === "orbit") {
      st.onPick?.(hit, { ctrl: e.ctrlKey || e.metaKey, shift: e.shiftKey });
    } else if (st.tool === "measure") {
      if (!hit) return;
      const pts = st.measure.length >= 2 ? [hit.point] : [...st.measure, hit.point];
      st.set({ measure: pts });
    } else if (st.tool === "probe") {
      if (!hit) return st.set({ probe: null });
      const lg = st.legend;
      const text = hit.value !== undefined && lg ? `${fmt(hit.value * lg.k, 4)} ${lg.unit}`.trim() : "";
      st.set({ probe: { point: hit.point, text, name: hit.meshName } });
    }
  };

  const m = vp.measure;
  const dist = m.length === 2 ? m[0].distanceTo(m[1]) : null;
  const tagAt = (p: THREE.Vector3, text: string, key: string) => {
    if (!scene) return null;
    const s = scene.project(p);
    return s.visible ? <div key={key} className="vp-tag" style={{ left: s.x, top: s.y }}>{text}</div> : null;
  };

  return (
    <div ref={hostRef} className="stage" style={hidden ? { visibility: "hidden" } : undefined}>
      <canvas ref={canvasRef} className="vp-canvas" tabIndex={0} aria-label="3D viewport" onPointerDown={onPointerDown} onPointerUp={onPointerUp}
        style={{ cursor: vp.tool === "orbit" ? (vp.onPick ? "pointer" : "grab") : "crosshair" }} />
      {vp.empty && (
        <div className="vp-overlay vp-empty">
          <div>
            <h2>{vp.empty.title}</h2>
            <div>{vp.empty.text}</div>
          </div>
        </div>
      )}
      {(vp.legend || vp.extra.length > 0) && (
        <div className="vp-legends">
          {vp.extra.map((l, i) => (
            <Legend key={l.title} lg={l} onChange={(spec) => vp.set({ extra: vp.extra.map((x, j) => (j === i ? { ...x, spec } : x)) })} />
          ))}
          {vp.legend && <Legend lg={vp.legend} onChange={(spec) => vp.setLegend({ ...vp.legend!, spec })} />}
        </div>
      )}
      {scene && <AxisGizmo scene={scene} />}
      {(vp.tool === "measure" && m.length > 0) || (vp.tool === "probe" && vp.probe) ? (
        <div className="vp-overlay vp-readout">
          {vp.tool === "measure" ? (
            m.length === 1 ? (
              <span className="k">Click a second point</span>
            ) : (
              <>
                <div><span className="k">Distance </span><b>{fmt(dist! * 1000, 5)} mm</b></div>
                <div className="k">
                  Δx {fmt((m[1].x - m[0].x) * 1000, 4)}, Δy {fmt((m[1].y - m[0].y) * 1000, 4)}, Δz {fmt((m[1].z - m[0].z) * 1000, 4)} mm
                </div>
              </>
            )
          ) : (
            vp.probe && (
              <>
                <div><span className="k">{vp.probe.name} </span>{vp.probe.text && <b>{vp.probe.text}</b>}</div>
                <div className="k">
                  x {fmt(vp.probe.point.x, 4)}, y {fmt(vp.probe.point.y, 4)}, z {fmt(vp.probe.point.z, 4)} m
                </div>
              </>
            )
          )}
        </div>
      ) : null}
      {vp.tool === "measure" && m.length === 2 && tagAt(m[0].clone().lerp(m[1], 0.5), `${fmt(dist! * 1000, 4)} mm`, "dist")}
      {vp.tags.map((t, i) => tagAt(new THREE.Vector3(t.point[0], t.point[1], t.point[2]), t.text, `tag${i}`))}
    </div>
  );
}

function Legend({ lg, onChange }: { lg: LegendSpec; onChange: (spec: MapSpec) => void }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const [range, setRange] = useState<[string, string] | null>(null);
  useEffect(() => {
    if (ref.current) paintLegend(ref.current, lg.spec);
    setRange(null);
  }, [lg]);
  const lo = lg.spec.min * lg.k, hi = lg.spec.max * lg.k;
  const ticks = lg.spec.kind === "status" ? [] : niceTicks(lo, hi, 5);
  const step = ticks.length > 1 ? ticks[1] - ticks[0] : Math.abs(hi - lo) || 1;
  const th = lg.spec.thresholds || [1, 1.5, 3];
  return (
    <div className="vp-legend" role="figure" aria-label={`Colour scale: ${lg.title}`}>
      <div className="lg-title">{lg.title}{lg.unit && <span className="u">{lg.unit}</span>}</div>
      {lg.spec.kind === "status" ? (
        <div className="stack" style={{ gap: 3, marginTop: 6, fontSize: 11 }}>
          {[["critical", `below ${th[0]}`], ["serious", `${th[0]} to ${th[1]}`], ["warning", `${th[1]} to ${th[2]}`], ["good", `${th[2]} and above`]].map(([k, t]) => (
            <div key={k} className="row"><span className="badge" style={{ width: 14, height: 10, padding: 0, background: `var(--${k === "good" ? "good" : k})`, border: 0 }} />{t}</div>
          ))}
        </div>
      ) : (
        <>
          <canvas ref={ref} width={236} height={1} />
          <div className="tickmarks">{ticks.map((t) => <i key={t} style={{ left: `${((t - lo) / (hi - lo)) * 100}%` }} />)}</div>
          <div className="ticks">
            {ticks.map((t, i) => (
              <span key={t} style={{ left: `${((t - lo) / (hi - lo)) * 100}%`, transform: i === 0 && (t - lo) / (hi - lo) < 0.06 ? "none" : undefined }}>
                {fmtTick(t, step)}
              </span>
            ))}
          </div>
          <div className="lg-range">
            <span>Range</span>
            <input type="number" aria-label="Scale minimum" value={range ? range[0] : +fmt(lo, 4).replace(/,/g, "")}
              onChange={(e) => setRange([e.target.value, range ? range[1] : String(hi)])}
              onBlur={() => range && Number.isFinite(+range[0]) && Number.isFinite(+range[1]) && +range[0] < +range[1] && onChange({ ...lg.spec, min: +range[0] / lg.k, max: +range[1] / lg.k })} />
            <input type="number" aria-label="Scale maximum" value={range ? range[1] : +fmt(hi, 4).replace(/,/g, "")}
              onChange={(e) => setRange([range ? range[0] : String(lo), e.target.value])}
              onBlur={() => range && Number.isFinite(+range[0]) && Number.isFinite(+range[1]) && +range[0] < +range[1] && onChange({ ...lg.spec, min: +range[0] / lg.k, max: +range[1] / lg.k })} />
          </div>
          {lg.note && <div className="hint" style={{ fontSize: 11, marginTop: 3 }}>{lg.note}</div>}
        </>
      )}
    </div>
  );
}

function AxisGizmo({ scene }: { scene: ViewportScene }) {
  const q = scene.camera.quaternion.clone().invert();
  const axes = [
    { n: "x", v: new THREE.Vector3(1, 0, 0), c: "#eb6263" },
    { n: "y", v: new THREE.Vector3(0, 1, 0), c: "#0aac23" },
    { n: "z", v: new THREE.Vector3(0, 0, 1), c: "#338ced" },
  ].map((a) => ({ ...a, p: a.v.applyQuaternion(q) }));
  axes.sort((a, b) => a.p.z - b.p.z);
  return (
    <svg className="vp-overlay vp-axes" viewBox="-32 -32 64 64" aria-hidden="true">
      {axes.map((a) => (
        <g key={a.n} opacity={a.p.z < -0.2 ? 0.5 : 1}>
          <line x1={0} y1={0} x2={a.p.x * 22} y2={-a.p.y * 22} stroke={a.c} strokeWidth={2} />
          <text x={a.p.x * 28} y={-a.p.y * 28 + 4} fill="#e4e7ea" fontSize={10} textAnchor="middle">{a.n}</text>
        </g>
      ))}
    </svg>
  );
}

/** A small panel anchored under a toolbar button (portalled: the toolbar clips overflow). */
function Popover({ anchor, onClose, children }: { anchor: HTMLElement; onClose: () => void; children: React.ReactNode }) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const down = (e: PointerEvent) => {
      if (!ref.current?.contains(e.target as Node) && !anchor.contains(e.target as Node)) onClose();
    };
    const key = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("pointerdown", down);
    window.addEventListener("keydown", key);
    return () => {
      window.removeEventListener("pointerdown", down);
      window.removeEventListener("keydown", key);
    };
  }, [anchor, onClose]);
  const r = anchor.getBoundingClientRect();
  return createPortal(
    <div ref={ref} className="popover" role="dialog" style={{ top: r.bottom + 4, right: Math.max(8, window.innerWidth - r.right) }}>
      {children}
    </div>,
    document.body,
  );
}

/** Viewport tools shown at the right of the contextual toolbar. */
export function ViewportTools() {
  const scene = useScene();
  const vp = useVp();
  const quality = useStore((s) => s.quality);
  const setQuality = useStore((s) => s.setQuality);
  const [display, setDisplay] = useState<HTMLElement | null>(null);
  const views: [ViewPreset, string][] = [
    ["iso", "Three-quarter"], ["front", "Front (looking rearward)"], ["rear", "Rear"], ["left", "Left side"], ["right", "Right side"], ["top", "Top"], ["bottom", "Underside"],
  ];
  const box = scene?.bounds();
  const lo = box && !box.isEmpty() ? box.min : new THREE.Vector3(-1, -1, -1);
  const hi = box && !box.isEmpty() ? box.max : new THREE.Vector3(1, 1, 1);
  const ax = vp.section.axis;
  const save = () => {
    if (!scene) return;
    const a = document.createElement("a");
    a.href = scene.screenshot();
    a.download = `veltr-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-")}.png`;
    a.click();
  };
  return (
    <>
      <div className="group">
        <select aria-label="Camera view" title="Camera view" style={{ width: 112, height: 22 }} value="" onChange={(e) => e.target.value && scene?.fit(e.target.value as ViewPreset)}>
          <option value="">View</option>
          {views.map(([v, label]) => <option key={v} value={v}>{label}</option>)}
        </select>
        <button className="icon-btn" title="Fit to view" onClick={() => scene?.fit(null)}><Icon name="fit" /></button>
      </div>
      <div className="group">
        <button className="icon-btn" title="Orbit, pan and zoom" aria-pressed={vp.tool === "orbit"} onClick={() => vp.set({ tool: "orbit" })}><Icon name="orbit" /></button>
        <button className="icon-btn" title="Measure distance between two points" aria-pressed={vp.tool === "measure"} onClick={() => vp.set({ tool: "measure", measure: [] })}><Icon name="ruler" /></button>
        <button className="icon-btn" title="Probe: read the value under the cursor" aria-pressed={vp.tool === "probe"} onClick={() => vp.set({ tool: "probe", probe: null })}><Icon name="probe" /></button>
      </div>
      <div className="group">
        <span className="label">Section</span>
        <div className="seg" role="group" aria-label="Section plane">
          {(["Off", "x", "y", "z"] as const).map((a, i) => (
            <button key={a} aria-pressed={i === 0 ? ax === null : ax === i - 1}
              onClick={() => vp.set({ section: { ...vp.section, axis: i === 0 ? null : ((i - 1) as 0 | 1 | 2), pos: i === 0 ? 0 : (lo.getComponent(i - 1) + hi.getComponent(i - 1)) / 2 } })}>
              {a}
            </button>
          ))}
        </div>
        {ax !== null && (
          <>
            <input type="range" style={{ width: 100 }} aria-label="Section position" min={lo.getComponent(ax)} max={hi.getComponent(ax)}
              step={(hi.getComponent(ax) - lo.getComponent(ax)) / 400} value={vp.section.pos}
              onChange={(e) => vp.set({ section: { ...vp.section, pos: +e.target.value } })} />
            <span className="hint" style={{ minWidth: 56 }}>{fmt(vp.section.pos * 1000, 4)} mm</span>
            <button className="icon-btn" title="Flip the kept side" onClick={() => vp.set({ section: { ...vp.section, flip: !vp.section.flip } })}><Icon name="flip" /></button>
          </>
        )}
      </div>
      <div className="group">
        <button className="icon-btn" title="Display: opacity, grid and rendering quality" aria-pressed={!!display} aria-haspopup="dialog" onClick={(e) => setDisplay(display ? null : e.currentTarget)}><Icon name="eye" /></button>
        <button className="icon-btn" title="Save an image of the viewport" onClick={save}><Icon name="camera" /></button>
      </div>
      {display && (
        <Popover anchor={display} onClose={() => setDisplay(null)}>
          <div className="props" style={{ width: 260 }}>
            <label htmlFor="vp-op">Model opacity</label>
            <input id="vp-op" type="range" min={0.15} max={1} step={0.05} value={vp.opacity} onChange={(e) => vp.set({ opacity: +e.target.value })} />
            <label htmlFor="vp-grid">Ground grid</label>
            <span className="row">
              <input id="vp-grid" type="checkbox" checked={vp.grid} onChange={() => vp.set({ grid: !vp.grid })} />
              {scene?.gridStep() && <span className="hint">{fmt(scene.gridStep()! * 1000, 3)} mm squares</span>}
            </span>
            <label htmlFor="vp-q">Rendering</label>
            <select id="vp-q" value={quality} onChange={(e) => setQuality(e.target.value as any)}>
              <option value="low">Fast (no shadows)</option>
              <option value="medium">Balanced</option>
              <option value="high">Best (sharper shadows)</option>
            </select>
            <div className="help">Display settings change only how results are drawn, never the simulation accuracy, which is set per setup.</div>
          </div>
        </Popover>
      )}
    </>
  );
}
