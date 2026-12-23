// Tube-frame setups: joints, tubes, fixed joints, joint loads and the torsion test; CSV import and export; the frame
// drawn in the viewport; and the per-tube results table in Analytics.
import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import * as THREE from "three";
import { create } from "zustand";
import { api, apiUrl, type Setup } from "../api";
import { errorToast, useStore } from "../store";
import { useFetch } from "../hooks";
import { Icon } from "../components/Icon";
import { NumField, VecField } from "./Boundary";
import { useMaterials } from "./Model";
import { openDock } from "../App";
import { fmt } from "../viz/format";
import type { MeshData } from "../viewport/scene";

export const isFrame = (type?: string) => type === "structural.frame";

export interface Joint { name: string; x: number; y: number; z: number }
export interface Tube { name: string; a: string; b: string; od: number; wall: number; material?: string; group?: string }
interface Support { joint: string; dofs: number[] }
interface JointLoad { joint: string; force: number[]; moment: number[] }
interface TorsionTest { front_left: string; front_right: string; rear_left: string; rear_right: string; torque_Nm: number }
export interface FrameDesc { joints: Joint[]; tubes: Tube[]; supports: Support[]; loads: JointLoad[]; torsion_test: TorsionTest | null }
interface FrameCheck { ok: boolean; problem?: string | null; joints?: number; tubes?: number; tube_length_m?: number; mass_kg?: number | null }

export const frameOf = (s: Setup | undefined): FrameDesc => ({ joints: [], tubes: [], supports: [], loads: [], torsion_test: null, ...(s?.frame || {}) });

/** Joint or tube picked in the tables or the viewport. */
export const useFrameSel = create<{ tube: string | null; joint: string | null; set: (p: { tube?: string | null; joint?: string | null }) => void }>((set) => ({
  tube: null, joint: null, set: (p) => set(p),
}));

function saveFrame(s: Setup, part: Partial<FrameDesc>) {
  return api.post<{ setup: Setup; check: FrameCheck }>(`/setups/${s.id}/frame`, { ...part, unit: "m" }).catch(errorToast);
}

const DOFS = ["x", "y", "z", "rx", "ry", "rz"];
const mm = (v: number) => +(v * 1000).toPrecision(7);

// ------------------------------------------------------------------ inspector sections
export function FrameInspector({ s }: { s: Setup }) {
  const f = frameOf(s);
  const check = useFetch<FrameCheck>(`/setups/${s.id}/frame/check`, [JSON.stringify(s.frame), JSON.stringify(s.params)]);
  const file = useRef<HTMLInputElement>(null);
  const toast = useStore((x) => x.toast);
  const jointNames = f.joints.map((j) => j.name);
  const importFiles = async (files: FileList | null) => {
    if (!files?.length) return;
    const body: Record<string, string> = { unit: "mm" };
    for (const fl of Array.from(files)) {
      const text = await fl.text();
      const head = (text.replace(/^\uFEFF/, "").split(/\r?\n/).find((l) => l.trim() && !l.trim().startsWith("#")) || "").toLowerCase();
      const isTubes = /(^|[,;\t ])(joint_a|a|from|start|node_a|i|end_a)([,;\t _]|$)/.test(head) || /\bod\b|od_|diameter|wall/.test(head);
      body[isTubes ? "tubes" : "joints"] = text;
    }
    api.post<{ notes: string[]; counts: Record<string, number> }>(`/setups/${s.id}/frame/csv`, body)
      .then((r) => toast([...Object.entries(r.counts).map(([k, n]) => `Imported ${n} ${k}.`), ...r.notes.filter((n) => !n.startsWith("Read "))].join(" "), "info"))
      .catch(errorToast)
      .finally(() => file.current && (file.current.value = ""));
  };
  const c = check.data;
  return (
    <>
      <div className="props">
        <span className="k">Joints</span><span className="v">{f.joints.length}</span>
        <span className="k">Tubes</span><span className="v">{f.tubes.length}</span>
        {c?.tube_length_m != null && <><span className="k">Total tube length</span><span className="v">{fmt(c.tube_length_m, 4)} m</span></>}
        {c?.mass_kg != null && <><span className="k">Mass</span><span className="v">{fmt(c.mass_kg, 4)} kg</span></>}
      </div>
      {c && !c.ok && c.problem && <div className="callout warning" style={{ marginTop: 8 }}>To fix before running: {c.problem}</div>}
      <div className="row wrap" style={{ marginTop: 8 }}>
        <button className="btn small" onClick={() => openDock("frame")}><Icon name="grid" size={12} />Edit joints and tubes</button>
        <button className="btn small" onClick={() => file.current?.click()}><Icon name="upload" size={12} />Import CSV</button>
        <input ref={file} type="file" accept=".csv,.txt,text/csv" multiple hidden onChange={(e) => importFiles(e.target.files)} />
        <a className={`btn small ${f.joints.length ? "" : "disabled"}`} href={apiUrl(`/setups/${s.id}/frame/csv?what=joints&download=true`)}><Icon name="download" size={12} />Joints CSV</a>
        <a className={`btn small ${f.tubes.length ? "" : "disabled"}`} href={apiUrl(`/setups/${s.id}/frame/csv?what=tubes&download=true`)}><Icon name="download" size={12} />Tubes CSV</a>
      </div>
      <div className="help" style={{ marginTop: 6 }}>
        CSV: joints with name, x, y, z; tubes with name, joint_a, joint_b, od, wall, material. Put the unit in the column name (x_mm, od_in);
        columns without one are read as millimetres. Choose both files together when joint names change.
      </div>
      {!f.tubes.length && <StartFrame s={s} />}
      <div className="section-title" style={{ padding: "12px 0 4px", height: "auto" }}>Fixed joints</div>
      <SupportsEditor s={s} f={f} joints={jointNames} />
      <div className="section-title" style={{ padding: "12px 0 4px", height: "auto" }}>Joint loads</div>
      <LoadsEditor s={s} f={f} joints={jointNames} />
      <div className="section-title" style={{ padding: "12px 0 4px", height: "auto" }}>Torsion test</div>
      <TorsionEditor s={s} f={f} joints={jointNames} />
    </>
  );
}

function StartFrame({ s }: { s: Setup }) {
  const start = () => api.get<FrameDesc>("/frame-template").then((t) => saveFrame(s, t)).catch(errorToast);
  return (
    <div className="callout" style={{ marginTop: 8 }}>
      No tubes yet. Import your joints and tubes as CSV, add them in the table, or start from a generic five-bay space frame.
      <div className="row" style={{ marginTop: 6 }}><button className="btn small" onClick={start}>Start from a space frame</button></div>
    </div>
  );
}

function JointSelect({ value, joints, onChange, label }: { value: string; joints: string[]; onChange: (v: string) => void; label: string }) {
  return (
    <select aria-label={label} value={joints.includes(value) ? value : ""} onChange={(e) => onChange(e.target.value)}>
      {!joints.includes(value) && <option value="">Choose a joint</option>}
      {joints.map((j) => <option key={j} value={j}>{j}</option>)}
    </select>
  );
}

function SupportsEditor({ s, f, joints }: { s: Setup; f: FrameDesc; joints: string[] }) {
  const set = (supports: Support[]) => saveFrame(s, { supports });
  return (
    <div className="stack" style={{ gap: 4 }}>
      {!f.supports.length && <div className="hint">None. A load case needs joints fixed so the frame cannot move as a whole; the torsion test holds the frame itself.</div>}
      {f.supports.map((sp, i) => (
        <div key={i} className="row wrap" style={{ gap: 6, paddingTop: 4, borderTop: i ? "1px solid var(--line-soft)" : 0 }}>
          <JointSelect label="Fixed joint" value={sp.joint} joints={joints} onChange={(v) => set(f.supports.map((x, j) => (j === i ? { ...x, joint: v } : x)))} />
          {DOFS.map((d, k) => (
            <label key={d} className="row" style={{ gap: 2 }} title={k < 3 ? `Movement along ${d}` : `Rotation about ${d.slice(1)}`}>
              <input type="checkbox" checked={!!sp.dofs[k]} onChange={(e) => set(f.supports.map((x, j) => (j === i ? { ...x, dofs: x.dofs.map((v, m) => (m === k ? (e.target.checked ? 1 : 0) : v)) } : x)))} />{d}
            </label>
          ))}
          <button className="icon-btn" title="Remove" onClick={() => set(f.supports.filter((_, j) => j !== i))}><Icon name="trash" size={14} /></button>
        </div>
      ))}
      <div className="row">
        <button className="btn small" disabled={!joints.length} onClick={() => set([...f.supports, { joint: joints[0], dofs: [1, 1, 1, 1, 1, 1] }])}><Icon name="plus" size={12} />Clamped joint</button>
        <button className="btn small" disabled={!joints.length} onClick={() => set([...f.supports, { joint: joints[0], dofs: [1, 1, 1, 0, 0, 0] }])}><Icon name="plus" size={12} />Pinned joint</button>
      </div>
    </div>
  );
}

function LoadsEditor({ s, f, joints }: { s: Setup; f: FrameDesc; joints: string[] }) {
  const set = (loads: JointLoad[]) => saveFrame(s, { loads });
  return (
    <div className="stack" style={{ gap: 4 }}>
      {!f.loads.length && <div className="hint">None.</div>}
      {f.loads.map((ld, i) => (
        <div key={i} className="stack" style={{ gap: 3, paddingTop: 4, borderTop: i ? "1px solid var(--line-soft)" : 0 }}>
          <div className="row">
            <JointSelect label="Loaded joint" value={ld.joint} joints={joints} onChange={(v) => set(f.loads.map((x, j) => (j === i ? { ...x, joint: v } : x)))} />
            <button className="icon-btn" title="Remove" onClick={() => set(f.loads.filter((_, j) => j !== i))}><Icon name="trash" size={14} /></button>
          </div>
          <span className="hint">Force Fx, Fy, Fz</span>
          <VecField label="Force" unit="N" value={ld.force || [0, 0, 0]} onCommit={(v) => set(f.loads.map((x, j) => (j === i ? { ...x, force: v } : x)))} />
          <span className="hint">Moment Mx, My, Mz</span>
          <VecField label="Moment" unit="N·m" value={ld.moment || [0, 0, 0]} onCommit={(v) => set(f.loads.map((x, j) => (j === i ? { ...x, moment: v } : x)))} />
        </div>
      ))}
      <button className="btn small" style={{ alignSelf: "flex-start" }} disabled={!joints.length}
        onClick={() => set([...f.loads, { joint: joints[0], force: [0, 0, -1000], moment: [0, 0, 0] }])}><Icon name="plus" size={12} />Add load</button>
    </div>
  );
}

const TEST_JOINTS: [keyof TorsionTest, string][] = [["front_left", "Front left"], ["front_right", "Front right"], ["rear_left", "Rear left"], ["rear_right", "Rear right"]];

function TorsionEditor({ s, f, joints }: { s: Setup; f: FrameDesc; joints: string[] }) {
  const tt = f.torsion_test;
  if (!tt) {
    return (
      <div className="stack" style={{ gap: 4 }}>
        <div className="hint">Twists the frame between the front and rear suspension mounts to measure torsional stiffness (N·m/deg) and each tube's share of the twist.</div>
        <button className="btn small" style={{ alignSelf: "flex-start" }} disabled={joints.length < 4}
          onClick={() => saveFrame(s, { torsion_test: { front_left: joints[0], front_right: joints[1], rear_left: joints[2], rear_right: joints[3], torque_Nm: 1000 } })}>
          <Icon name="plus" size={12} />Add torsion test
        </button>
      </div>
    );
  }
  const set = (patch: Partial<TorsionTest>) => saveFrame(s, { torsion_test: { ...tt, ...patch } });
  return (
    <div className="props">
      {TEST_JOINTS.map(([k, label]) => (
        <FragmentRow key={k} label={label}><JointSelect label={`${label} mount`} value={tt[k] as string} joints={joints} onChange={(v) => set({ [k]: v })} /></FragmentRow>
      ))}
      <span className="k">Torque</span>
      <NumField label="Torque" unit="N·m" value={tt.torque_Nm} onCommit={(v) => set({ torque_Nm: v })} />
      <div className="help">The rear mounts are held, the front mounts get equal and opposite vertical forces making this torque, and the
        front pivots about its centre line. Twist is the front axle's rotation minus the rear's.</div>
      <button className="btn small ghost" style={{ justifySelf: "start" }} onClick={() => saveFrame(s, { torsion_test: null })}>Remove torsion test</button>
    </div>
  );
}

function FragmentRow({ label, children }: { label: string; children: ReactNode }) {
  return (<><span className="k">{label}</span>{children}</>);
}

// ------------------------------------------------------------------ joints and tubes tables (dock)
function CellNum({ value, onCommit, label }: { value: number; onCommit: (v: number) => void; label: string }) {
  const [t, setT] = useState(String(mm(value)));
  useEffect(() => setT(String(mm(value))), [value]);
  const commit = () => {
    const v = Number(t);
    if (!Number.isFinite(v) || t.trim() === "") return setT(String(mm(value)));
    if (v !== mm(value)) onCommit(v / 1000);
  };
  return <input className="cell" type="number" step="any" aria-label={label} value={t} onChange={(e) => setT(e.target.value)} onBlur={commit} onKeyDown={(e) => e.key === "Enter" && commit()} />;
}

function CellText({ value, onCommit, label }: { value: string; onCommit: (v: string) => void; label: string }) {
  const [t, setT] = useState(value);
  useEffect(() => setT(value), [value]);
  const commit = () => (t.trim() && t.trim() !== value ? onCommit(t.trim()) : setT(value));
  return <input className="cell" type="text" aria-label={label} value={t} onChange={(e) => setT(e.target.value)} onBlur={commit} onKeyDown={(e) => e.key === "Enter" && commit()} />;
}

function renameJoint(f: FrameDesc, from: string, to: string): Partial<FrameDesc> {
  const r = (n: string) => (n === from ? to : n);
  return {
    joints: f.joints.map((j) => (j.name === from ? { ...j, name: to } : j)),
    tubes: f.tubes.map((t) => ({ ...t, a: r(t.a), b: r(t.b) })),
    supports: f.supports.map((x) => ({ ...x, joint: r(x.joint) })),
    loads: f.loads.map((x) => ({ ...x, joint: r(x.joint) })),
    torsion_test: f.torsion_test ? { ...f.torsion_test, front_left: r(f.torsion_test.front_left), front_right: r(f.torsion_test.front_right), rear_left: r(f.torsion_test.rear_left), rear_right: r(f.torsion_test.rear_right) } : null,
  };
}

function freeName(prefix: string, taken: string[]) {
  let k = taken.length + 1;
  while (taken.includes(`${prefix}${k}`)) k++;
  return `${prefix}${k}`;
}

export function FrameTables() {
  const sid = useStore((x) => x.sel.setup);
  const s = useStore((x) => (sid ? x.project?.setups[sid] : undefined));
  const sel = useFrameSel();
  const mats = useMaterials();
  if (!s || !isFrame(s.type)) return <div className="pad hint">Joints and tubes belong to tube-frame setups.</div>;
  const f = frameOf(s);
  const names = f.joints.map((j) => j.name);
  const used = new Set(f.tubes.flatMap((t) => [t.a, t.b]));
  const setJoints = (joints: Joint[]) => saveFrame(s, { joints });
  const setTubes = (tubes: Tube[]) => saveFrame(s, { tubes });
  const solids = Object.values(mats?.solids || {}).filter((m: any) => m.E);
  const last = f.tubes[f.tubes.length - 1];
  return (
    <div style={{ display: "grid", gridTemplateColumns: "minmax(300px, 2fr) minmax(520px, 5fr)", gap: 16, padding: "6px 10px", alignItems: "start" }}>
      <div>
        <div className="row" style={{ marginBottom: 4 }}>
          <span className="section-title" style={{ padding: 0, height: "auto", flex: 1 }}>Joints ({f.joints.length})</span>
          <button className="icon-btn" title="Add joint" onClick={() => {
            const p = f.joints.find((j) => j.name === sel.joint) || f.joints[f.joints.length - 1];
            setJoints([...f.joints, { name: freeName("J", names), x: p ? p.x + 0.1 : 0, y: p?.y ?? 0, z: p?.z ?? 0 }]);
          }}><Icon name="plus" /></button>
        </div>
        <table className="data frame-table">
          <thead><tr><th>Name</th><th className="num">x (mm)</th><th className="num">y (mm)</th><th className="num">z (mm)</th><th></th></tr></thead>
          <tbody>
            {f.joints.map((j, i) => (
              <tr key={j.name} aria-selected={sel.joint === j.name} onClick={() => sel.set({ joint: j.name, tube: null })}>
                <td><CellText label="Joint name" value={j.name} onCommit={(v) => names.includes(v) ? errorToast(new Error(`a joint is already named ${v}`)) : saveFrame(s, renameJoint(f, j.name, v))} /></td>
                {(["x", "y", "z"] as const).map((a) => <td key={a} className="num"><CellNum label={`${j.name} ${a}`} value={j[a]} onCommit={(v) => setJoints(f.joints.map((x, k) => (k === i ? { ...x, [a]: v } : x)))} /></td>)}
                <td><button className="icon-btn" disabled={used.has(j.name)} title={used.has(j.name) ? "Tubes end here: remove them first" : "Remove joint"} onClick={() => setJoints(f.joints.filter((_, k) => k !== i))}><Icon name="trash" size={13} /></button></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div>
        <div className="row" style={{ marginBottom: 4 }}>
          <span className="section-title" style={{ padding: 0, height: "auto", flex: 1 }}>Tubes ({f.tubes.length})</span>
          <button className="icon-btn" title="Add tube" disabled={names.length < 2} onClick={() => setTubes([...f.tubes, {
            name: freeName("T", f.tubes.map((t) => t.name)), a: names[0], b: names[1], od: last?.od ?? 0.0254, wall: last?.wall ?? 0.00165, material: last?.material || "steel_4130_n",
          }])}><Icon name="plus" /></button>
        </div>
        <table className="data frame-table">
          <thead><tr><th>Name</th><th>Joint A</th><th>Joint B</th><th className="num">OD (mm)</th><th className="num">Wall (mm)</th><th>Material</th><th>Group</th><th></th></tr></thead>
          <tbody>
            {f.tubes.map((t, i) => {
              const upd = (patch: Partial<Tube>) => setTubes(f.tubes.map((x, k) => (k === i ? { ...x, ...patch } : x)));
              return (
                <tr key={t.name} aria-selected={sel.tube === t.name} onClick={() => sel.set({ tube: t.name, joint: null })}>
                  <td><CellText label="Tube name" value={t.name} onCommit={(v) => upd({ name: v })} /></td>
                  <td><JointSelect label="Joint A" value={t.a} joints={names} onChange={(v) => upd({ a: v })} /></td>
                  <td><JointSelect label="Joint B" value={t.b} joints={names} onChange={(v) => upd({ b: v })} /></td>
                  <td className="num"><CellNum label={`${t.name} outside diameter`} value={t.od} onCommit={(v) => upd({ od: v })} /></td>
                  <td className="num"><CellNum label={`${t.name} wall`} value={t.wall} onCommit={(v) => upd({ wall: v })} /></td>
                  <td>
                    <select aria-label="Material" value={t.material || ""} onChange={(e) => upd({ material: e.target.value })}>
                      <option value="">Default ({s.params?.default_material || "steel_4130_n"})</option>
                      {solids.map((m: any) => <option key={m.id} value={m.id}>{m.name}</option>)}
                      {t.material && !solids.some((m: any) => m.id === t.material) && <option value={t.material}>{t.material} (unknown)</option>}
                    </select>
                  </td>
                  <td><CellText label="Group" value={t.group || ""} onCommit={(v) => upd({ group: v })} /></td>
                  <td><button className="icon-btn" title="Remove tube" onClick={() => setTubes(f.tubes.filter((_, k) => k !== i))}><Icon name="trash" size={13} /></button></td>
                </tr>
              );
            })}
          </tbody>
        </table>
        {!f.tubes.length && <div className="hint" style={{ padding: 6 }}>No tubes. Add joints first, then tubes between them, or import CSV files from the setup panel.</div>}
      </div>
    </div>
  );
}

// ------------------------------------------------------------------ 3D
const _v = (j: Joint) => new THREE.Vector3(j.x, j.y, j.z);

/** One cylinder mesh per tube (id "tube:<name>"), real outside diameter. */
export function frameMeshes(f: FrameDesc, segments = 14): MeshData[] {
  const pos = new Map(f.joints.map((j) => [j.name, _v(j)]));
  const out: MeshData[] = [];
  for (const t of f.tubes) {
    const p0 = pos.get(t.a), p1 = pos.get(t.b);
    if (!p0 || !p1 || p0.distanceTo(p1) < 1e-9) continue;
    const ax = p1.clone().sub(p0).normalize();
    const ref = Math.abs(ax.z) < 0.9 ? new THREE.Vector3(0, 0, 1) : new THREE.Vector3(1, 0, 0);
    const u = ax.clone().cross(ref).normalize();
    const v = ax.clone().cross(u);
    const r = t.od / 2;
    const positions = new Float32Array(segments * 2 * 3);
    const indices = new Uint32Array(segments * 6);
    for (let k = 0; k < segments; k++) {
      const a = (k / segments) * Math.PI * 2;
      const off = u.clone().multiplyScalar(Math.cos(a) * r).add(v.clone().multiplyScalar(Math.sin(a) * r));
      for (const [e, p] of [[0, p0], [1, p1]] as const) {
        const q = p.clone().add(off);
        positions.set([q.x, q.y, q.z], (e * segments + k) * 3);
      }
      const k2 = (k + 1) % segments;
      indices.set([k, k2, segments + k2, k, segments + k2, segments + k], k * 6);
    }
    out.push({ id: `tube:${t.name}`, name: t.name, positions, indices });
  }
  return out;
}

export function useFrameScene(s: Setup | undefined) {
  const f = useMemo(() => frameOf(s), [s?.frame]); // eslint-disable-line react-hooks/exhaustive-deps
  const meshes = useMemo(() => (s && isFrame(s.type) ? frameMeshes(f) : []), [f, s?.type]); // eslint-disable-line react-hooks/exhaustive-deps
  const held = useMemo(() => {
    const pos = new Map(f.joints.map((j) => [j.name, _v(j)]));
    return [...f.supports.map((x) => x.joint), ...f.loads.map((x) => x.joint)].map((n) => pos.get(n)).filter(Boolean) as THREE.Vector3[];
  }, [f]);
  return { frame: f, meshes, markers: held };
}

// ------------------------------------------------------------------ results: per-tube table (Analytics dock)
type TubeRow = Record<string, any>;
const RESULT_COLS: [string, string, (v: any) => string][] = [
  ["safety_factor", "Safety factor", (v) => fmt(v, 3)],
  ["von_mises_MPa", "Stress (MPa)", (v) => fmt(v, 4)],
  ["axial_force_N", "Axial (N)", (v) => fmt(v, 4)],
  ["max_displacement_mm", "Movement (mm)", (v) => fmt(v, 3)],
  ["buckling_factor", "Buckling factor", (v) => (v == null ? "tension" : fmt(v, 3))],
  ["torsion_share_pct", "Share of twist (%)", (v) => fmt(v, 3)],
  ["torsional_stiffness_Nm_per_deg", "G·J/L (N·m/deg)", (v) => fmt(v, 4)],
  ["length_mm", "Length (mm)", (v) => fmt(v, 4)],
];

export function TubeResults({ run }: { run: { summary?: Record<string, any> } | null }) {
  const [sort, setSort] = useState<{ key: string; asc: boolean }>({ key: "safety_factor", asc: true });
  const tubes: TubeRow[] | undefined = run?.summary?.tubes;
  if (!run) return <div className="pad hint">No run selected.</div>;
  if (!tubes) return <div className="pad hint">Per-tube results belong to tube-frame runs.</div>;
  const cols = RESULT_COLS.filter(([k]) => tubes.some((t) => k in t));
  const key = cols.some(([k]) => k === sort.key) ? sort.key : cols[0]?.[0];
  const rows = [...tubes].sort((a, b) => {
    const va = a[key] ?? Infinity, vb = b[key] ?? Infinity;
    return (va < vb ? -1 : va > vb ? 1 : 0) * (sort.asc ? 1 : -1);
  });
  return (
    <table className="data">
      <thead>
        <tr>
          <th>Tube</th><th>Joints</th><th className="num">OD × wall (mm)</th><th>Material</th>
          {cols.map(([k, label]) => (
            <th key={k} className="num" style={{ cursor: "pointer" }} aria-sort={key === k ? (sort.asc ? "ascending" : "descending") : "none"}
              onClick={() => setSort({ key: k, asc: key === k ? !sort.asc : k === "safety_factor" || k === "buckling_factor" })}>
              {label}{key === k ? (sort.asc ? " ▲" : " ▼") : ""}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {rows.map((t) => (
          <tr key={t.name}>
            <td>{t.name}{t.group && <span className="hint"> {t.group}</span>}</td>
            <td className="hint">{t.a} – {t.b}</td>
            <td className="num">{fmt(t.od_mm, 4)} × {fmt(t.wall_mm, 3)}</td>
            <td>{t.material}</td>
            {cols.map(([k, , f]) => <td key={k} className="num">{k in t ? f(t[k]) : ""}</td>)}
          </tr>
        ))}
      </tbody>
    </table>
  );
}
