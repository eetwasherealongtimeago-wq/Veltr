// Supports, loads and thermal boundary conditions for solid (FEM) setups, with face picking on the volume mesh's surface.
import { useEffect, useState } from "react";
import { create } from "zustand";
import { api, f32, u32, type Job, type Setup } from "../api";
import { errorToast, useStore } from "../store";
import type { MeshData } from "../viewport/scene";
import { Icon } from "../components/Icon";
import { fmt } from "../viz/format";

export interface Patch { id: number; name: string; region: number; area: number; centroid: number[]; normal: number[]; faces: number }
export interface MeshInfo {
  setup: string;
  key: string;
  patches: Patch[];
  summary: Record<string, any>;
  quality: { min: number; mean: number; p01: number; inverted: number; poor_fraction: number; histogram?: number[]; [k: string]: any };
  meshes: MeshData[];
}
type ListName = "supports" | "loads" | "thermal_bcs";

interface SimUi {
  mesh: MeshInfo | null;
  meshing: string | null; // setup id being meshed
  picking: { list: ListName; index: number } | null;
  picked: number[];
  /** Picking the point a remote force acts at: a click on the part's surface calls onPoint with it (metres). */
  pointPick: { index: number; onPoint: (p: number[]) => void } | null;
  set: (p: Partial<SimUi>) => void;
}
export const useSimUi = create<SimUi>((set) => ({ mesh: null, meshing: null, picking: null, picked: [], pointPick: null, set: (p) => set(p) }));

export const isSolid = (type: string) => (type.startsWith("structural.") && type !== "structural.frame") || type.startsWith("thermal.conduction") || type.startsWith("multiphysics.");
const lists = (type: string): ListName[] =>
  type === "thermal.conduction" ? ["thermal_bcs"] : type === "structural.modal" ? ["supports"] : type.startsWith("multiphysics") ? ["supports", "loads", "thermal_bcs"] : ["supports", "loads"];

/** Split the surface into one mesh per patch so a click identifies the patch. */
function patchMeshes(positions: Float32Array, indices: Uint32Array, facePatch: Float32Array): MeshData[] {
  const byPatch = new Map<number, number[]>();
  for (let f = 0; f < facePatch.length; f++) {
    const p = facePatch[f];
    if (!byPatch.has(p)) byPatch.set(p, []);
    byPatch.get(p)!.push(f);
  }
  const out: MeshData[] = [];
  for (const [pid, faces] of byPatch) {
    const remap = new Map<number, number>();
    const pos: number[] = [];
    const idx = new Uint32Array(faces.length * 3);
    faces.forEach((f, k) => {
      for (let j = 0; j < 3; j++) {
        const v = indices[3 * f + j];
        let n = remap.get(v);
        if (n === undefined) {
          n = remap.size;
          remap.set(v, n);
          pos.push(positions[3 * v], positions[3 * v + 1], positions[3 * v + 2]);
        }
        idx[3 * k + j] = n;
      }
    });
    out.push({ id: `patch:${pid}`, name: `Face ${pid}`, positions: new Float32Array(pos), indices: idx });
  }
  return out;
}

/** Volume-mesh the setup (background job) and load the surface patches for picking. */
export function meshSetup(s: Setup) {
  const ui = useSimUi.getState();
  ui.set({ meshing: s.id });
  api.post<{ job: Job }>(`/setups/${s.id}/mesh`).then(({ job }) => {
    const unsub = useStore.subscribe((st) => {
      const j = st.jobs[job.id];
      if (!j || !["done", "failed", "cancelled"].includes(j.status)) return;
      unsub();
      if (j.status !== "done") {
        useSimUi.getState().set({ meshing: null });
        if (j.status === "failed") useStore.getState().toast(`Meshing failed: ${j.error}`, "error");
        return;
      }
      api.get<any>(`/jobs/${job.id}`).then(async (r) => {
        const res = r.result;
        const surf = await api.get<{ positions: string; indices: string; face_patch: string }>(`/setups/${s.id}/mesh-surface?key=${encodeURIComponent(res.key)}`);
        useSimUi.getState().set({
          meshing: null,
          mesh: { setup: s.id, key: res.key, patches: res.patches, summary: res.summary, quality: res.quality, meshes: patchMeshes(f32(surf.positions), u32(surf.indices), f32(surf.face_patch)) },
        });
      }).catch((e) => { useSimUi.getState().set({ meshing: null }); errorToast(e); });
    });
  }).catch((e) => { ui.set({ meshing: null }); errorToast(e); });
}

function selectionLabel(sel: any): string {
  if (!sel) return "Nothing selected";
  if (sel.label) return sel.label;
  if (sel.kind === "all") return "All outer faces";
  if (sel.kind === "patch") return `${sel.ids?.length ?? 0} picked faces`;
  if (sel.kind === "plane") return `Plane through (${(sel.point || []).map((x: number) => fmt(x * 1000, 4)).join(", ")}) mm`;
  return sel.kind;
}

const LOAD_TYPES: [string, string, string][] = [["force", "Force (total, spread over the faces)", "N"], ["pressure", "Pressure (positive pushes in)", "Pa"], ["moment", "Moment", "N·m"], ["remote_force", "Remote force (acts at a point, carried by the faces)", "N"], ["acceleration", "Acceleration of the whole part (g load)", "m/s²"]];

/** A default point for a remote force: the plane's point, or the area-weighted centre of picked faces. */
export function selectionCentre(sel: any): number[] | null {
  if (sel?.kind === "plane" && Array.isArray(sel.point)) return sel.point;
  const sig: { centroid: number[]; area: number }[] = sel?.kind === "patch" ? sel.signatures || [] : [];
  const A = sig.reduce((a, g) => a + g.area, 0);
  if (!sig.length || A <= 0) return null;
  return [0, 1, 2].map((k) => sig.reduce((a, g) => a + g.centroid[k] * g.area, 0) / A);
}

/** Point of a remote force: typed in millimetres, or picked on the part. */
function PointEditor({ s, index, point, onChange }: { s: Setup; index: number; point: number[]; onChange: (p: number[]) => void }) {
  const ui = useSimUi();
  const picking = ui.pointPick?.index === index;
  const hasMesh = ui.mesh?.setup === s.id;
  const start = () => {
    if (!hasMesh) meshSetup(s);
    ui.set({ picking: null, picked: [], pointPick: { index, onPoint: (p) => { onChange(p); useSimUi.getState().set({ pointPick: null }); } } });
  };
  return (
    <div className="stack" style={{ gap: 4 }}>
      <VecField label="Point" value={point.map((x) => Math.round(x * 1e5) / 100)} unit="mm" onCommit={(v) => onChange(v.map((x) => x / 1000))} />
      {!picking && <div className="row"><button className="btn small" onClick={start} disabled={ui.meshing === s.id}>{ui.meshing === s.id ? "Meshing" : "Pick point"}</button></div>}
      {picking && (
        <div className="callout">
          {!hasMesh ? "Meshing the part so a point on it can be picked." : "Click the part where the force acts, or type the point above (it can lie off the part: a bolt centre, a wheel centre)."}
          <div className="row" style={{ marginTop: 6 }}>
            <button className="btn small ghost" onClick={() => ui.set({ pointPick: null })}>Cancel</button>
          </div>
        </div>
      )}
    </div>
  );
}
const THERMAL_TYPES: [string, string][] = [["temperature", "Fixed temperature"], ["flux", "Heat input"], ["convection", "Convection"], ["radiation", "Radiation"]];

export function VecField({ value, onCommit, unit, label }: { value: number[]; onCommit: (v: number[]) => void; unit: string; label: string }) {
  const [t, setT] = useState(value.map(String));
  useEffect(() => setT(value.map(String)), [value]);
  const commit = () => {
    const v = t.map(Number);
    if (v.some((x) => !Number.isFinite(x))) return setT(value.map(String));
    if (v.some((x, i) => x !== value[i])) onCommit(v);
  };
  return (
    <div className="with-unit">
      <div className="vec3" style={{ flex: 1 }} role="group" aria-label={label}>
        {["x", "y", "z"].map((a, i) => (
          <input key={a} type="number" step="any" title={a} aria-label={`${label} ${a}`} value={t[i]} onChange={(e) => setT(t.map((s, j) => (j === i ? e.target.value : s)))} onBlur={commit} onKeyDown={(e) => e.key === "Enter" && commit()} />
        ))}
      </div>
      <span className="unit">{unit}</span>
    </div>
  );
}

export function NumField({ value, onCommit, unit, label }: { value: number | undefined; onCommit: (v: number) => void; unit: string; label: string }) {
  const [t, setT] = useState(value != null ? String(value) : "");
  useEffect(() => setT(value != null ? String(value) : ""), [value]);
  const commit = () => {
    const v = Number(t);
    if (!Number.isFinite(v) || t === "") return setT(value != null ? String(value) : "");
    if (v !== value) onCommit(v);
  };
  return (
    <div className="with-unit">
      <input type="number" step="any" aria-label={label} value={t} onChange={(e) => setT(e.target.value)} onBlur={commit} onKeyDown={(e) => e.key === "Enter" && commit()} />
      <span className="unit">{unit}</span>
    </div>
  );
}

function SelectionEditor({ s, list, index, sel, onChange }: { s: Setup; list: ListName; index: number; sel: any; onChange: (sel: any) => void }) {
  const ui = useSimUi();
  const picking = ui.picking?.list === list && ui.picking.index === index;
  const hasMesh = ui.mesh?.setup === s.id;
  const [axis, setAxis] = useState<number>(0);
  const [pos, setPos] = useState("0");
  const start = () => {
    if (!hasMesh) meshSetup(s);
    ui.set({ picking: { list, index }, picked: sel?.kind === "patch" ? sel.ids || [] : [], pointPick: null });
  };
  const usePicked = () => {
    const patches = ui.mesh!.patches.filter((p) => ui.picked.includes(p.id));
    const area = patches.reduce((a, p) => a + p.area, 0);
    onChange({ kind: "patch", ids: patches.map((p) => p.id), signatures: patches.map((p) => ({ centroid: p.centroid, normal: p.normal, area: p.area })), label: `${patches.length} picked ${patches.length === 1 ? "face" : "faces"} (${fmt(area * 1e6, 4)} mm²)` });
    ui.set({ picking: null, picked: [] });
  };
  return (
    <div className="stack" style={{ gap: 4 }}>
      <div className="row">
        <span style={{ flex: 1, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }} title={selectionLabel(sel)}>{selectionLabel(sel)}</span>
        {!picking && <button className="btn small" onClick={start} disabled={ui.meshing === s.id}>{ui.meshing === s.id ? "Meshing" : "Pick faces"}</button>}
      </div>
      {picking && (
        <div className="callout">
          {!hasMesh ? "Meshing the part so its faces can be picked." : `Click faces in the viewport to add or remove them. ${ui.picked.length} picked.`}
          <div className="row" style={{ marginTop: 6 }}>
            <button className="btn small primary" disabled={!ui.picked.length} onClick={usePicked}>Use picked faces</button>
            <button className="btn small" onClick={() => { onChange({ kind: "all", label: "All outer faces" }); ui.set({ picking: null, picked: [] }); }}>All faces</button>
            <button className="btn small ghost" onClick={() => ui.set({ picking: null, picked: [] })}>Cancel</button>
          </div>
          <div className="row" style={{ marginTop: 6 }}>
            <span className="hint">Or faces on the plane</span>
            <select style={{ width: 48 }} value={axis} aria-label="Plane axis" onChange={(e) => setAxis(+e.target.value)}>{["x", "y", "z"].map((a, i) => <option key={a} value={i}>{a}</option>)}</select>
            <input type="number" step="any" style={{ width: 70 }} aria-label="Plane position in mm" value={pos} onChange={(e) => setPos(e.target.value)} />
            <span className="hint">mm</span>
            <button className="btn small" onClick={() => {
              const point = [0, 0, 0], normal = [0, 0, 0];
              point[axis] = Number(pos) / 1000;
              normal[axis] = 1;
              onChange({ kind: "plane", point, normal, tol: 1e-4, label: `Faces on ${"xyz"[axis]} = ${pos} mm` });
              ui.set({ picking: null, picked: [] });
            }}>Use plane</button>
          </div>
        </div>
      )}
    </div>
  );
}

export function BoundaryConditions({ s }: { s: Setup }) {
  const patch = (list: ListName, items: any[]) => api.patch(`/entities/setups/${s.id}`, { [list]: items }).catch(errorToast);
  const ls = lists(s.type);
  return (
    <div className="stack" style={{ gap: 12 }}>
      {ls.map((list) => {
        const items: any[] = s[list] || [];
        const title = list === "supports" ? "Supports" : list === "loads" ? "Loads" : "Thermal boundary conditions";
        const upd = (i: number, change: any) => patch(list, items.map((x, j) => (j === i ? { ...x, ...change } : x)));
        const add = () => {
          const base = list === "supports" ? { name: `Support ${items.length + 1}`, selection: null, dofs: [1, 1, 1] }
            : list === "loads" ? { name: `Load ${items.length + 1}`, type: "force", selection: null, value: [0, 0, -1000] }
            : { name: `Condition ${items.length + 1}`, type: "convection", selection: { kind: "all", label: "All outer faces" }, h: 25, t_inf: 20 };
          patch(list, [...items, base]);
        };
        return (
          <div key={list}>
            <div className="row" style={{ marginBottom: 4 }}>
              <span className="section-title" style={{ padding: 0, height: "auto", flex: 1 }}>{title}</span>
              <button className="icon-btn" title={`Add ${title.toLowerCase()}`} onClick={add}><Icon name="plus" /></button>
            </div>
            {!items.length && <div className="hint">{list === "supports" ? "No supports: the part is free (modal runs then find rigid-body modes at 0 Hz)." : list === "loads" ? "No loads." : "Add at least one temperature, heat input, convection or radiation condition."}</div>}
            {items.map((it, i) => (
              <div key={i} style={{ padding: "6px 0", borderTop: "1px solid var(--line-soft)" }}>
                <div className="props">
                  <label>Name</label>
                  <div className="row">
                    <input type="text" aria-label="Name" defaultValue={it.name} key={it.name} onBlur={(e) => e.target.value !== it.name && upd(i, { name: e.target.value })} />
                    <button className="icon-btn" title="Remove" onClick={() => patch(list, items.filter((_, j) => j !== i))}><Icon name="trash" size={14} /></button>
                  </div>
                  <span className="k">Faces</span>
                  <SelectionEditor s={s} list={list} index={i} sel={it.selection} onChange={(sel) => upd(i, { selection: sel })} />
                  {list === "supports" && (
                    <>
                      <span className="k">Fixed directions</span>
                      <div className="row">
                        {["x", "y", "z"].map((a, d) => (
                          <label key={a} className="row" style={{ gap: 3 }}>
                            <input type="checkbox" checked={!!(it.dofs || [1, 1, 1])[d]} onChange={(e) => upd(i, { dofs: (it.dofs || [1, 1, 1]).map((v: number, k: number) => (k === d ? (e.target.checked ? 1 : 0) : v)) })} />{a}
                          </label>
                        ))}
                      </div>
                    </>
                  )}
                  {list === "loads" && (
                    <>
                      <span className="k">Type</span>
                      <select aria-label="Load type" value={it.type} onChange={(e) => {
                        const t = e.target.value;
                        const { point: _p, ...rest } = it;
                        const value = t === "pressure" ? 1e5 : [0, 0, t === "acceleration" ? -9.81 : -1000];
                        patch(list, items.map((x, j) => (j === i ? (t === "remote_force" ? { ...rest, type: t, value, point: selectionCentre(it.selection) || [0, 0, 0] } : { ...rest, type: t, value }) : x)));
                      }}>
                        {LOAD_TYPES.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
                      </select>
                      <span className="k">{it.type === "remote_force" ? "Force" : "Value"}</span>
                      {it.type === "pressure"
                        ? <NumField label="Pressure" value={it.value} unit="Pa" onCommit={(v) => upd(i, { value: v })} />
                        : <VecField label={it.type === "remote_force" ? "Force" : "Value"} value={it.value || [0, 0, 0]} unit={LOAD_TYPES.find((t) => t[0] === it.type)?.[2] || ""} onCommit={(v) => upd(i, { value: v })} />}
                      {it.type === "remote_force" && (
                        <>
                          <span className="k">Acts at</span>
                          <PointEditor s={s} index={i} point={it.point || [0, 0, 0]} onChange={(p) => upd(i, { point: p })} />
                        </>
                      )}
                    </>
                  )}
                  {list === "thermal_bcs" && (
                    <>
                      <span className="k">Type</span>
                      <select aria-label="Condition type" value={it.type} onChange={(e) => {
                        const t = e.target.value;
                        const keep = { name: it.name, selection: it.selection, type: t };
                        patch(list, items.map((x, j) => (j === i ? (t === "temperature" ? { ...keep, value: 20 } : t === "flux" ? { ...keep, power: 100 } : t === "convection" ? { ...keep, h: 25, t_inf: 20 } : { ...keep, emissivity: 0.8, t_amb: 20 }) : x)));
                      }}>
                        {THERMAL_TYPES.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
                      </select>
                      {it.type === "temperature" && <><span className="k">Temperature</span><NumField label="Temperature" value={it.value} unit="°C" onCommit={(v) => upd(i, { value: v })} /></>}
                      {it.type === "flux" && ("power" in it
                        ? <><span className="k">Total power</span><NumField label="Power" value={it.power} unit="W" onCommit={(v) => upd(i, { power: v })} /></>
                        : <><span className="k">Heat flux</span><NumField label="Heat flux" value={it.value} unit="W/m²" onCommit={(v) => upd(i, { value: v })} /></>)}
                      {it.type === "convection" && (
                        <>
                          <span className="k">Coefficient h</span><NumField label="Heat transfer coefficient" value={it.h} unit="W/m²K" onCommit={(v) => upd(i, { h: v })} />
                          <span className="k">Air temperature</span><NumField label="Air temperature" value={it.t_inf} unit="°C" onCommit={(v) => upd(i, { t_inf: v })} />
                        </>
                      )}
                      {it.type === "radiation" && (
                        <>
                          <span className="k">Emissivity</span><NumField label="Emissivity" value={it.emissivity} unit="" onCommit={(v) => upd(i, { emissivity: Math.min(1, Math.max(0, v)) })} />
                          <span className="k">Surroundings</span><NumField label="Surrounding temperature" value={it.t_amb} unit="°C" onCommit={(v) => upd(i, { t_amb: v })} />
                        </>
                      )}
                      {it.curve && <div className="help">Follows a time curve with {it.curve.length} points (set in the example or by script).</div>}
                    </>
                  )}
                </div>
              </div>
            ))}
          </div>
        );
      })}
      <div className="help">
        Face picks are stored with each face's position, direction and area, so they follow the part through geometry updates and remeshing.
        If a face disappears, the run stops and asks you to pick again instead of guessing.
      </div>
    </div>
  );
}

export function MeshQuality() {
  const ui = useSimUi();
  const setupId = useStore((s) => s.sel.setup);
  const setup = useStore((s) => (setupId ? s.project?.setups[setupId] : undefined));
  if (!setup || !isSolid(setup.type)) return <div className="pad hint">Mesh quality applies to structural and thermal setups.</div>;
  const m = ui.mesh?.setup === setup.id ? ui.mesh : null;
  if (!m) {
    return (
      <div className="pad stack" style={{ gap: 6 }}>
        <div className="hint">Mesh the part to check element quality before running. The run meshes automatically if you skip this.</div>
        <button className="btn small" style={{ alignSelf: "flex-start" }} disabled={ui.meshing === setup.id} onClick={() => meshSetup(setup)}>{ui.meshing === setup.id ? "Meshing" : "Mesh now"}</button>
      </div>
    );
  }
  const q = m.quality;
  const sm = m.summary;
  const hist: number[] | undefined = q.histogram;
  const max = hist ? Math.max(...hist, 1) : 1;
  return (
    <div className="pad" style={{ display: "grid", gridTemplateColumns: "minmax(220px, 320px) 1fr", gap: 24 }}>
      <div className="props">
        {Object.entries(sm).filter(([, v]) => typeof v === "number" || typeof v === "string").slice(0, 8).map(([k, v]) => (
          <FragmentKV key={k} k={k.replace(/_/g, " ")} v={typeof v === "number" ? fmt(v, 5) : String(v)} />
        ))}
        <FragmentKV k="Worst element quality" v={fmt(q.min, 3)} />
        <FragmentKV k="Mean quality" v={fmt(q.mean, 3)} />
        <FragmentKV k="Below 0.2 (poor)" v={`${fmt(q.poor_fraction * 100, 3)} %`} />
        <FragmentKV k="Inverted elements" v={String(q.inverted)} />
        <div className="help">Quality 1 is a regular tetrahedron, 0 is flat. A few elements below 0.2 are usually harmless; inverted elements are not.</div>
      </div>
      {hist && (
        <div>
          <div className="chart-head"><span className="t">Element quality distribution</span></div>
          <svg width="100%" height={120} viewBox="0 0 400 120" preserveAspectRatio="none" role="img" aria-label="Histogram of element quality from 0 to 1">
            {hist.map((h, i) => (
              <rect key={i} x={i * 40 + 2} width={36} y={110 - (h / max) * 100} height={(h / max) * 100} rx={2} fill={i < 2 ? "var(--serious)" : "var(--s1)"} />
            ))}
            <line x1={0} x2={400} y1={110} y2={110} stroke="var(--line)" />
          </svg>
          <div className="row hint" style={{ justifyContent: "space-between", fontSize: 11 }}><span>0 (flat)</span><span>quality</span><span>1 (regular)</span></div>
        </div>
      )}
    </div>
  );
}

function FragmentKV({ k, v }: { k: string; v: string }) {
  return (
    <>
      <span className="k" style={{ textTransform: "none" }}>{k}</span>
      <span className="v">{v}</span>
    </>
  );
}
