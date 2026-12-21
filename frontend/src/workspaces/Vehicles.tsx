import { useEffect, useMemo, useState } from "react";
import { create } from "zustand";
import { api, type ChartSpec, type Setup } from "../api";
import { errorToast, useStore } from "../store";
import { useFetch } from "../hooks";
import { Icon } from "../components/Icon";
import { DeleteButton, Modal, Section } from "../components/ui";
import { Chart } from "../components/Chart";
import { fmt, when } from "../viz/format";
import { CopyStats, type StatRow } from "../components/CopyStats";
import { BuildVehicleDialog } from "./Components";
import { EngineSoundPanel } from "../sound/SoundPanel";
import { PhysicalSoundPanel, SoundSourceSelect, useSoundDesign } from "../sound/SynthPanel";
import type { WorkspaceDef } from "./types";

// ------------------------------------------------------------------ selection
type Pick = { kind: "vehicle" | "track" | "builtin"; id: string } | null;
const useVeh = create<{ pick: Pick; set: (p: Pick) => void }>((set) => ({ pick: null, set: (pick) => set({ pick }) }));

function useCurrent() {
  const project = useStore((s) => s.project)!;
  const pick = useVeh((s) => s.pick);
  const vehicles = project.vehicles as Record<string, any>;
  const tracks = project.tracks as Record<string, any>;
  if (pick?.kind === "vehicle" && vehicles[pick.id]) return pick;
  if (pick?.kind === "track" && tracks[pick.id]) return pick;
  if (pick?.kind === "builtin") return pick;
  const v = Object.keys(vehicles)[0];
  if (v) return { kind: "vehicle" as const, id: v };
  const t = Object.keys(tracks)[0];
  return t ? { kind: "track" as const, id: t } : null;
}

const patchVehicle = (id: string, body: Record<string, unknown>) => api.patch(`/entities/vehicles/${id}`, body).catch(errorToast);
const patchTrack = (id: string, body: Record<string, unknown>) => api.patch(`/entities/tracks/${id}`, body).catch(errorToast);

// ------------------------------------------------------------------ outline
function Outline() {
  const project = useStore((s) => s.project)!;
  const cur = useCurrent();
  const set = useVeh((s) => s.set);
  const [adding, setAdding] = useState<"vehicle" | "track" | null>(null);
  const builtin = useFetch<Record<string, { name: string; length_m: number }>>("/tracks/builtin");
  const vehicles = Object.values(project.vehicles as Record<string, any>);
  const tracks = Object.values(project.tracks as Record<string, any>);
  return (
    <div className="tree">
      <div className="tree-group">
        <span className="spacer">Vehicles</span>
        <button className="icon-btn" title="New vehicle" onClick={() => setAdding("vehicle")}><Icon name="plus" /></button>
      </div>
      {!vehicles.length && <div className="tree-empty">A vehicle holds the mass, suspension, tyres, powertrain and aero used by the vehicle simulations. Start one from a template.</div>}
      {vehicles.map((v) => (
        <button key={v.id} className="tree-item" aria-selected={cur?.kind === "vehicle" && cur.id === v.id} onClick={() => set({ kind: "vehicle", id: v.id })}>
          <span className="name">{v.name}</span>
          <span className="meta">{Math.round(v.mass)} kg</span>
        </button>
      ))}
      <div className="tree-group">
        <span className="spacer">Tracks and roads</span>
        <button className="icon-btn" title="New track" onClick={() => setAdding("track")}><Icon name="plus" /></button>
      </div>
      {!tracks.length && <div className="tree-empty">Build your own circuit or road from straights and corners, with climbs, descents and banking.</div>}
      {tracks.map((t) => (
        <button key={t.id} className="tree-item" aria-selected={cur?.kind === "track" && cur.id === t.id} onClick={() => set({ kind: "track", id: t.id })}>
          <span className="name">{t.name}</span>
          <span className="meta">{t.closed === false ? "road" : "loop"}</span>
        </button>
      ))}
      <div className="tree-group"><span className="spacer">Built-in tracks</span></div>
      {Object.entries(builtin.data || {}).map(([k, t]) => (
        <button key={k} className="tree-item" aria-selected={cur?.kind === "builtin" && cur.id === k} onClick={() => set({ kind: "builtin", id: k })}>
          <span className="name">{t.name}</span>
          <span className="meta">{(t.length_m / 1000).toFixed(2)} km</span>
        </button>
      ))}
      {adding === "vehicle" && <NewVehicle onClose={() => setAdding(null)} />}
      {adding === "track" && <NewTrack onClose={() => setAdding(null)} />}
    </div>
  );
}

function NewVehicle({ onClose }: { onClose: () => void }) {
  const list = useFetch<{ templates: { id: string; name: string; description: string }[] }>("/vehicles/templates");
  const [tpl, setTpl] = useState("coupe");
  const [name, setName] = useState("");
  const set = useVeh((s) => s.set);
  const project = useStore((s) => s.project)!;
  const withParts = Object.values(project.models).filter((m) => Object.keys(m.assemblies || {}).length);
  const [fromModel, setFromModel] = useState<string | null>(null);
  const fm = fromModel ? project.models[fromModel] : undefined;
  if (fm) return <BuildVehicleDialog m={fm} onClose={onClose} />;
  const create = () =>
    api.post<{ id: string }>("/vehicles", { template: tpl, name: name.trim() || undefined })
      .then((v) => { set({ kind: "vehicle", id: v.id }); onClose(); }).catch(errorToast);
  return (
    <Modal title="New vehicle" onClose={onClose} foot={
      <>
        <button className="btn" onClick={onClose}>Cancel</button>
        <button className="btn primary" onClick={create}>Create vehicle</button>
      </>
    }>
      <div className="stack">
        <div className="list" role="radiogroup" aria-label="Starting point">
          {(list.data?.templates || []).map((t) => (
            <button key={t.id} className="list-row" role="radio" aria-checked={tpl === t.id} onClick={() => setTpl(t.id)}
              style={tpl === t.id ? { background: "var(--raised)", boxShadow: "inset 2px 0 0 var(--clay)" } : undefined}>
              <span className="n">{t.name}</span>
              <span className="d">{t.description}</span>
            </button>
          ))}
        </div>
        <div className="props">
          <label htmlFor="nv-name">Name</label>
          <input id="nv-name" type="text" value={name} placeholder={list.data?.templates.find((t) => t.id === tpl)?.name} onChange={(e) => setName(e.target.value)} />
        </div>
        <div className="hint">Templates hold representative values for the class of car, not data for a real model. Replace them with your measurements; "Measure from model" takes the wheelbase, tracks and tyre size from your CAD.</div>
        {withParts.length > 0 && (
          <div className="row wrap" style={{ gap: 6 }}>
            <span className="hint">Or build it from a model's components (wheels, engine, gearbox, seats ...):</span>
            {withParts.map((m) => <button key={m.id} className="btn small" onClick={() => setFromModel(m.id)}><Icon name="wheel" size={12} />{m.name}</button>)}
          </div>
        )}
      </div>
    </Modal>
  );
}

type Seg = { type: "straight" | "corner"; length?: number; radius?: number; angle?: number; grade?: number; bank?: number };
const TRACK_STARTS: { id: string; name: string; d: string; closed: boolean; auto_close?: boolean; segments: Seg[] }[] = [
  { id: "loop", name: "Loop", d: "Four straights and four 90° corners; edit from here.", closed: true, auto_close: true, segments: [
    { type: "straight", length: 400 }, { type: "corner", radius: 60, angle: 90 }, { type: "straight", length: 200 }, { type: "corner", radius: 60, angle: 90 },
    { type: "straight", length: 400 }, { type: "corner", radius: 60, angle: 90 }, { type: "straight", length: 200 }, { type: "corner", radius: 60, angle: 90 }] },
  { id: "oval", name: "Banked oval", d: "Two straights and two 180° turns banked at 12°.", closed: true, segments: [
    { type: "straight", length: 500 }, { type: "corner", radius: 150, angle: 180, bank: 12 }, { type: "straight", length: 500 }, { type: "corner", radius: 150, angle: 180, bank: 12 }] },
  { id: "hill", name: "Mountain road", d: "An open road that climbs through hairpins, then descends.", closed: false, segments: [
    { type: "straight", length: 250, grade: 6 }, { type: "corner", radius: 25, angle: 160, grade: 7, bank: 3 }, { type: "straight", length: 200, grade: 8 },
    { type: "corner", radius: 30, angle: -150, grade: 6, bank: 3 }, { type: "straight", length: 300, grade: 3 }, { type: "corner", radius: 80, angle: 40 },
    { type: "straight", length: 350, grade: -7 }, { type: "corner", radius: 50, angle: -70, grade: -5 }, { type: "straight", length: 300, grade: -4 }] },
  { id: "blank", name: "Empty road", d: "A single straight to build on.", closed: false, segments: [{ type: "straight", length: 200 }] },
];

function NewTrack({ onClose }: { onClose: () => void }) {
  const project = useStore((s) => s.project)!;
  const [start, setStart] = useState("loop");
  const set = useVeh((s) => s.set);
  const create = () => {
    const t = TRACK_STARTS.find((x) => x.id === start)!;
    api.post<{ id: string }>("/entities/tracks", {
      name: `${t.name} ${Object.keys(project.tracks).length + 1}`, kind: "segments", closed: t.closed, auto_close: !!t.auto_close,
      width: 10, ds: 1, segments: t.segments,
    }).then((x) => { set({ kind: "track", id: x.id }); onClose(); }).catch(errorToast);
  };
  return (
    <Modal title="New track" onClose={onClose} foot={
      <>
        <button className="btn" onClick={onClose}>Cancel</button>
        <button className="btn primary" onClick={create}>Create track</button>
      </>
    }>
      <div className="list" role="radiogroup" aria-label="Starting shape">
        {TRACK_STARTS.map((t) => (
          <button key={t.id} className="list-row" role="radio" aria-checked={start === t.id} onClick={() => setStart(t.id)}
            style={start === t.id ? { background: "var(--raised)", boxShadow: "inset 2px 0 0 var(--clay)" } : undefined}>
            <span className="n">{t.name}</span>
            <span className="d">{t.d}</span>
            <span className="side-txt">{t.closed ? "loop" : "road"}</span>
          </button>
        ))}
      </div>
    </Modal>
  );
}

// ------------------------------------------------------------------ page
function Page() {
  const cur = useCurrent();
  if (!cur) {
    return (
      <div className="page-inner">
        <h1>Vehicles and tracks</h1>
        <p className="lede">Vehicle simulations (lap time, cornering, hills, ride, performance, brakes) need a vehicle definition. Create one from a template in the list on the left, then add tracks and roads to drive it on.</p>
      </div>
    );
  }
  return cur.kind === "vehicle" ? <VehiclePage vid={cur.id} /> : <TrackPage tid={cur.id} builtin={cur.kind === "builtin"} />;
}

const QUICK_SIMS: [string, string][] = [
  ["vehicle.cornering", "Cornering"], ["vehicle.hills", "Hills and slopes"], ["vehicle.ride", "Ride over rough roads"],
  ["vehicle.lapsim", "Lap time"], ["vehicle.performance", "Straight-line performance"],
];

function VehiclePage({ vid }: { vid: string }) {
  const project = useStore((s) => s.project)!;
  const v = (project.vehicles as Record<string, any>)[vid];
  const ch = useFetch<Record<string, any>>(`/vehicles/${vid}/characteristics`, [v?.modified]);
  const setups = Object.values(project.setups).filter((s) => s.vehicle === vid);
  const setWorkspace = useStore((s) => s.setWorkspace);
  const select = useStore((s) => s.select);
  if (!v) return null;
  const pt = v.powertrain || {};
  const newSetup = (type: string, label: string) =>
    api.post<Setup>("/entities/setups", { name: `${label}, ${v.name}`, type, vehicle: vid, preset: "standard", params: {}, ...(type === "vehicle.lapsim" ? { track: "handling" } : {}) })
      .then((s) => { select({ setup: s.id }); setWorkspace("simulation"); }).catch(errorToast);
  return (
    <div className="page-inner">
      <div className="row" style={{ alignItems: "baseline" }}>
        <h1 style={{ flex: 1 }}>{v.name}</h1>
        <CopyStats title={v.name} what="values (parameters and characteristics)"
          rows={() => api.get<{ rows: StatRow[] }>(`/vehicles/${vid}/stats`).then((r) => r.rows)} />
      </div>
      <p className="lede">
        {fmt(v.mass, 4)} kg, {fmt(100 * v.weight_front, 3)}% on the front axle, {pt.driven_axle === "awd" ? "all-wheel" : pt.driven_axle === "front" ? "front-wheel" : "rear-wheel"} drive
        {pt.unit?.kind === "ev" ? ", electric" : ""}. {v.notes}
      </p>
      <SideView v={v} />
      <div className="two-col" style={{ marginTop: 8 }}>
        <div>
          <h2>Characteristics</h2>
          {ch.error && <div className="callout critical">{ch.error}</div>}
          {ch.data && <Characteristics c={ch.data} />}
          {ch.data && <p className="hint" style={{ marginTop: 8 }}>{ch.data.notes} Run the simulations for the full non-linear picture.</p>}
        </div>
        <div>
          <h2>Simulations with this vehicle</h2>
          {!setups.length && <p className="hint">None yet.</p>}
          <div className="list">
            {setups.map((s) => (
              <button key={s.id} className="list-row" onClick={() => { select({ setup: s.id }); setWorkspace("simulation"); }}>
                <span className="n">{s.name}</span>
                <span className="side-txt">Open</span>
              </button>
            ))}
          </div>
          <h2>Start a simulation</h2>
          <div className="row wrap">
            {QUICK_SIMS.map(([t, l]) => <button key={t} className="btn small" onClick={() => newSetup(t, l)}><Icon name="plus" size={12} />{l}</button>)}
          </div>
        </div>
      </div>
    </div>
  );
}

function Characteristics({ c }: { c: Record<string, any> }) {
  const rows: [string, string | null, string, number?][] = [
    ["Balance and ride", null, ""],
    ["Front ride frequency", "front_body_hz", "Hz"], ["Rear ride frequency", "rear_body_hz", "Hz"],
    ["Front wheel-hop frequency", "front_hop_hz", "Hz"], ["Rear wheel-hop frequency", "rear_hop_hz", "Hz"],
    ["Centre of gravity to front axle", "cg_to_front_axle_m", "mm", 1000],
    ["Handling", null, ""],
    ["Understeer gradient (+ understeer)", "understeer_deg_per_g", "°/g"],
    ["Characteristic speed", "characteristic_speed_kmh", "km/h"], ["Critical speed (oversteer)", "critical_speed_kmh", "km/h"],
    ["Roll gradient", "roll_gradient_deg_per_g", "°/g"],
    ["Lateral grip at 60 km/h", "lateral_g_60kmh", "g"], ["Lateral grip at 150 km/h", "lateral_g_150kmh", "g"],
    ["Static stability factor (t/2h)", "static_stability_factor", ""],
    ["Performance", null, ""],
    ["Peak power", "peak_power_kw", "kW"], ["Power to mass", "power_to_mass_w_per_kg", "W/kg"],
    ["Top speed by gearing (rev limit)", "top_speed_by_gearing_kmh", "km/h"],
    ["Drag area CdA", "drag_area_m2", "m²"], ["Downforce at 150 km/h (− = lift)", "downforce_150kmh_N", "N"],
  ];
  return (
    <table className="data">
      <tbody>
        {rows.map(([label, key, unit, k]) => key === null ? (
          <tr key={label}><th colSpan={2} style={{ position: "static", paddingTop: 10 }}>{label}</th></tr>
        ) : c[key] == null ? null : (
          <tr key={key}><td>{label}</td><td className="num">{fmt(c[key] * (k || 1), 3)} <span className="muted">{unit}</span></td></tr>
        ))}
      </tbody>
    </table>
  );
}

/** Side elevation to scale: wheels, wheelbase and centre of gravity. */
function SideView({ v }: { v: any }) {
  const L = v.wheelbase, h = v.cg_height;
  const Rf = v.tire_front?.R0 ?? 0.31, Rr = v.tire_rear?.R0 ?? 0.31;
  const a = L * (1 - v.weight_front);
  const W = 560, H = 170, pad = 46;
  const span = L + Rf + Rr + 0.8;
  const k = (W - 2 * pad) / span;
  const gx = pad + (0.4 + Rf) * k; // front axle x
  const ground = H - 30;
  const X = (x: number) => gx + x * k;
  const Y = (z: number) => ground - z * k;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ maxWidth: 680, display: "block" }} role="img"
      aria-label={`Side view: wheelbase ${fmt(L * 1000, 4)} mm, centre of gravity ${fmt(a * 1000, 4)} mm behind the front axle and ${fmt(h * 1000, 4)} mm high`}>
      <line x1={pad / 2} x2={W - pad / 2} y1={ground} y2={ground} stroke="var(--line)" />
      <circle cx={X(0)} cy={Y(Rf)} r={Rf * k} fill="none" stroke="var(--ink-2)" strokeWidth={2} />
      <circle cx={X(L)} cy={Y(Rr)} r={Rr * k} fill="none" stroke="var(--ink-2)" strokeWidth={2} />
      <circle cx={X(0)} cy={Y(Rf)} r={2} fill="var(--ink-2)" />
      <circle cx={X(L)} cy={Y(Rr)} r={2} fill="var(--ink-2)" />
      <line x1={X(0)} x2={X(L)} y1={Y(Rf)} y2={Y(Rr)} stroke="var(--line)" strokeDasharray="4 4" />
      {/* centre of gravity */}
      <g>
        <circle cx={X(a)} cy={Y(h)} r={7} fill="none" stroke="var(--clay)" strokeWidth={2} />
        <path d={`M${X(a) - 7},${Y(h)}h14M${X(a)},${Y(h) - 7}v14`} stroke="var(--clay)" strokeWidth={1.5} />
        <line x1={X(a)} x2={X(a)} y1={Y(h) + 8} y2={ground} stroke="var(--clay-dim)" strokeDasharray="3 3" />
        <text x={X(a) + 11} y={Y(h) - 8} fill="var(--ink)" fontSize={12}>CG, {fmt(h * 1000, 4)} mm high</text>
      </g>
      {/* dimensions */}
      <g fontSize={11} fill="var(--ink-2)">
        <line x1={X(0)} x2={X(L)} y1={ground + 14} y2={ground + 14} stroke="var(--ink-3)" />
        <line x1={X(0)} x2={X(0)} y1={ground + 9} y2={ground + 19} stroke="var(--ink-3)" />
        <line x1={X(L)} x2={X(L)} y1={ground + 9} y2={ground + 19} stroke="var(--ink-3)" />
        <text x={(X(0) + X(L)) / 2} y={ground + 27} textAnchor="middle">wheelbase {fmt(L * 1000, 4)} mm</text>
        <text x={X(0)} y={Y(2 * Rf) - 6} textAnchor="middle">front, R {fmt(Rf * 1000, 3)} mm</text>
        <text x={X(L)} y={Y(2 * Rr) - 6} textAnchor="middle">rear, R {fmt(Rr * 1000, 3)} mm</text>
        <text x={X(a / 2)} y={ground - 6} textAnchor="middle">{fmt(a * 1000, 4)} mm</text>
      </g>
      <text x={pad / 2} y={14} fontSize={11} fill="var(--ink-3)">Side view to scale, front on the left</text>
    </svg>
  );
}

// ------------------------------------------------------------------ track page
interface TrackGeo {
  name: string; length_m: number; closed: boolean; s: number[]; x: number[]; y: number[]; z: number[];
  grade_pct: number[]; bank_deg: number[]; curvature: number[]; warnings: string[]; closure_error_m: number | null; climb_m: number;
  segments: any[] | null;
}

function TrackPage({ tid, builtin }: { tid: string; builtin: boolean }) {
  const project = useStore((s) => s.project)!;
  const t = builtin ? null : (project.tracks as Record<string, any>)[tid];
  const geo = useFetch<TrackGeo>(`/tracks/${tid}/geometry`, [t?.modified]);
  const set = useVeh((s) => s.set);
  const g = geo.data;
  const charts = useMemo(() => {
    if (!g) return [];
    const out: ChartSpec[] = [];
    const step = Math.max(1, Math.floor(g.s.length / 800));
    const pick = (a: number[]) => a.filter((_, i) => i % step === 0);
    const s = pick(g.s);
    if (g.z.some((z) => Math.abs(z) > 1e-6)) out.push({ title: "Elevation", x_label: "Distance (m)", y_label: "Height (m)", series: [{ name: "Height", x: s, y: pick(g.z) }] });
    if (g.bank_deg.some((b) => Math.abs(b) > 1e-6)) out.push({ title: "Banking (+ raises the right-hand edge)", x_label: "Distance (m)", y_label: "Bank (°)", series: [{ name: "Bank", x: s, y: pick(g.bank_deg) }], step: true });
    out.push({ title: "Curvature (1 / corner radius)", x_label: "Distance (m)", y_label: "Curvature (1/m, + = left)", series: [{ name: "Curvature", x: s, y: pick(g.curvature) }] });
    return out;
  }, [g]);
  const copy = () => g && api.post<{ id: string }>("/entities/tracks", {
    name: `${g.name} (copy)`, kind: "segments", closed: g.closed, ds: 1, width: 12, segments: g.segments,
  }).then((x) => set({ kind: "track", id: x.id })).catch(errorToast);
  const maxGrade = g ? Math.max(...g.grade_pct.map(Math.abs)) : 0;
  return (
    <div className="page-inner">
      <h1>{t?.name || g?.name || tid}</h1>
      {geo.error && <div className="callout critical">{geo.error}</div>}
      {g && (
        <p className="lede">
          {g.closed ? "Loop" : "Open road"}, {fmt(g.length_m / 1000, 3)} km. {g.climb_m > 0.05 ? `Climbs ${fmt(g.climb_m, 3)} m in total, steepest ${fmt(maxGrade, 2)}%.` : "Flat."}
          {builtin ? " Built-in track: make a copy to change it." : ""}
        </p>
      )}
      {g?.warnings.map((w) => <div key={w} className="callout warning" style={{ marginBottom: 8 }}>{w}</div>)}
      {g && <PlanView g={g} />}
      {builtin && g?.segments && <button className="btn small" onClick={copy}><Icon name="copy" size={12} />Copy as an editable track</button>}
      {t && t.kind === "segments" && <SegmentEditor t={t} />}
      {t && t.kind !== "segments" && <p className="hint">This track was imported as points and is shown as it is; its shape cannot be edited here.</p>}
      <div className="stack" style={{ marginTop: 16, gap: 16 }}>
        {charts.map((c) => <Chart key={c.title} spec={c} height={170} />)}
      </div>
    </div>
  );
}

function PlanView({ g }: { g: TrackGeo }) {
  const W = 680, H = 300, pad = 16;
  const x0 = Math.min(...g.x), x1 = Math.max(...g.x), y0 = Math.min(...g.y), y1 = Math.max(...g.y);
  const k = Math.min((W - 2 * pad) / Math.max(x1 - x0, 1), (H - 2 * pad) / Math.max(y1 - y0, 1));
  const X = (x: number) => pad + (x - x0) * k + ((W - 2 * pad) - (x1 - x0) * k) / 2;
  const Y = (y: number) => H - pad - (y - y0) * k - ((H - 2 * pad) - (y1 - y0) * k) / 2;
  const d = g.x.map((x, i) => `${i ? "L" : "M"}${X(x).toFixed(1)},${Y(g.y[i]).toFixed(1)}`).join("") + (g.closed ? "Z" : "");
  const n = g.x.length;
  const i1 = Math.min(n - 1, 3);
  const ang = Math.atan2(-(g.y[i1] - g.y[0]), g.x[i1] - g.x[0]) * 180 / Math.PI;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ maxWidth: W, display: "block", background: "var(--panel)", borderRadius: "var(--radius)" }}
      role="img" aria-label={`Plan view of ${g.name}`}>
      <path d={d} fill="none" stroke="var(--line)" strokeWidth={7} strokeLinejoin="round" />
      <path d={d} fill="none" stroke="var(--ink-2)" strokeWidth={1.5} strokeLinejoin="round" />
      <g transform={`translate(${X(g.x[0])},${Y(g.y[0])}) rotate(${ang})`}>
        <path d="M-6,-6L6,0L-6,6Z" fill="var(--clay)" />
      </g>
      {!g.closed && <circle cx={X(g.x[n - 1])} cy={Y(g.y[n - 1])} r={4} fill="none" stroke="var(--clay)" strokeWidth={2} />}
      <text x={X(g.x[0]) + 9} y={Y(g.y[0]) - 9} fontSize={11} fill="var(--ink)">Start</text>
    </svg>
  );
}

function SegmentEditor({ t }: { t: any }) {
  const segs: Seg[] = (t.segments || []).map((s: any) => Array.isArray(s)
    ? (s[0] === "straight" ? { type: "straight", length: s[1], grade: s[2] || 0, bank: s[3] || 0 } : { type: "corner", radius: s[1], angle: s[2], grade: s[3] || 0, bank: s[4] || 0 })
    : s);
  const save = (next: Seg[]) => patchTrack(t.id, { segments: next });
  const upd = (i: number, p: Partial<Seg>) => save(segs.map((s, j) => (j === i ? { ...s, ...p } : s)));
  const move = (i: number, d: number) => {
    const j = i + d;
    if (j < 0 || j >= segs.length) return;
    const n = [...segs];
    [n[i], n[j]] = [n[j], n[i]];
    save(n);
  };
  const turn = segs.filter((s) => s.type === "corner").reduce((a, s) => a + (s.angle || 0), 0);
  return (
    <>
      <h2>Segments</h2>
      <p className="hint" style={{ marginTop: 0 }}>
        Corner angle: + turns left. Grade: + climbs. Banking on a corner: + tilts the road into the turn; on a straight, + raises the right-hand edge.
        {t.closed !== false && Math.abs(Math.abs(turn) - 360) > 0.5 && ` The corners turn ${fmt(turn, 4)}° in total; a loop needs ±360°.`}
      </p>
      <table className="data">
        <thead>
          <tr><th>#</th><th>Type</th><th className="num">Length / radius (m)</th><th className="num">Angle (°)</th><th className="num">Grade (%)</th><th className="num">Bank (°)</th><th /></tr>
        </thead>
        <tbody>
          {segs.map((s, i) => (
            <tr key={i}>
              <td className="muted">{i + 1}</td>
              <td>
                <select aria-label={`Segment ${i + 1} type`} value={s.type} onChange={(e) => upd(i, e.target.value === "corner"
                  ? { type: "corner", radius: 50, angle: 90, length: undefined } : { type: "straight", length: 100, radius: undefined, angle: undefined })}>
                  <option value="straight">Straight</option>
                  <option value="corner">Corner</option>
                </select>
              </td>
              <td className="num"><Cell label={`Segment ${i + 1} ${s.type === "corner" ? "radius" : "length"}`} value={s.type === "corner" ? s.radius : s.length} min={s.type === "corner" ? 1 : 0}
                onCommit={(x) => upd(i, s.type === "corner" ? { radius: x } : { length: x })} /></td>
              <td className="num">{s.type === "corner" ? <Cell label={`Segment ${i + 1} angle`} value={s.angle} onCommit={(x) => upd(i, { angle: x })} /> : <span className="muted">–</span>}</td>
              <td className="num"><Cell label={`Segment ${i + 1} grade`} value={s.grade || 0} min={-40} max={40} onCommit={(x) => upd(i, { grade: x })} /></td>
              <td className="num"><Cell label={`Segment ${i + 1} banking`} value={s.bank || 0} min={-45} max={45} onCommit={(x) => upd(i, { bank: x })} /></td>
              <td>
                <div className="row" style={{ gap: 0 }}>
                  <button className="icon-btn" title="Move up" disabled={i === 0} onClick={() => move(i, -1)}><span style={{ display: "inline-flex", transform: "rotate(180deg)" }}><Icon name="chevronDown" size={12} /></span></button>
                  <button className="icon-btn" title="Move down" disabled={i === segs.length - 1} onClick={() => move(i, 1)}><Icon name="chevronDown" size={12} /></button>
                  <button className="icon-btn" title="Remove segment" disabled={segs.length <= 1} onClick={() => save(segs.filter((_, j) => j !== i))}><Icon name="trash" size={12} /></button>
                </div>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <div className="row" style={{ marginTop: 8 }}>
        <button className="btn small" onClick={() => save([...segs, { type: "straight", length: 100, grade: 0, bank: 0 }])}><Icon name="plus" size={12} />Add straight</button>
        <button className="btn small" onClick={() => save([...segs, { type: "corner", radius: 50, angle: 90, grade: 0, bank: 0 }])}><Icon name="plus" size={12} />Add corner</button>
      </div>
    </>
  );
}

function Cell({ value, onCommit, label, min, max }: { value: number | undefined; onCommit: (v: number) => void; label: string; min?: number; max?: number }) {
  const [txt, setTxt] = useState(value == null ? "" : String(value));
  useEffect(() => setTxt(value == null ? "" : String(value)), [value]);
  const commit = () => {
    let x = parseFloat(txt);
    if (!Number.isFinite(x)) return setTxt(value == null ? "" : String(value));
    x = Math.min(max ?? Infinity, Math.max(min ?? -Infinity, x));
    setTxt(String(x));
    if (x !== value) onCommit(x);
  };
  return <input aria-label={label} type="number" step="any" value={txt} style={{ width: 84, textAlign: "right" }}
    onChange={(e) => setTxt(e.target.value)} onBlur={commit} onKeyDown={(e) => e.key === "Enter" && commit()} />;
}

// ------------------------------------------------------------------ inspector
function Inspector() {
  const cur = useCurrent();
  if (!cur) return <div className="hint" style={{ padding: 10 }}>Nothing selected.</div>;
  if (cur.kind === "vehicle") return <VehicleInspector vid={cur.id} />;
  if (cur.kind === "track") return <TrackInspector tid={cur.id} />;
  return <div className="hint" style={{ padding: 10 }}>Built-in tracks are fixed. Copy one to edit it, or pick it directly in a lap-time setup.</div>;
}

type F = [string, string, string, number, number?, number?]; // key, label, unit, display factor, min, max
const GEOMETRY: F[] = [["mass", "Mass with driver", "kg", 1, 50], ["weight_front", "Weight on front axle", "%", 100, 1, 99],
  ["cg_height", "Centre of gravity height", "mm", 1000, 50], ["wheelbase", "Wheelbase", "mm", 1000, 500],
  ["track_front", "Front track", "mm", 1000, 300], ["track_rear", "Rear track", "mm", 1000, 300]];
const SUSPENSION: F[] = [["wheel_rate_front", "Front wheel rate", "N/mm", 0.001, 1], ["wheel_rate_rear", "Rear wheel rate", "N/mm", 0.001, 1],
  ["arb_front", "Front anti-roll bar", "N·m/°", 1, 0], ["arb_rear", "Rear anti-roll bar", "N·m/°", 1, 0],
  ["roll_stiffness_front", "Front share of roll stiffness", "%", 100, 1, 99], ["roll_center_front", "Front roll-centre height", "mm", 1000],
  ["roll_center_rear", "Rear roll-centre height", "mm", 1000], ["damping_ratio", "Damping ratio", "", 1, 0.01, 2],
  ["unsprung_mass_front", "Front unsprung mass per corner", "kg", 1, 1], ["unsprung_mass_rear", "Rear unsprung mass per corner", "kg", 1, 1],
  ["bump_travel_front", "Front bump travel", "mm", 1000, 1], ["bump_travel_rear", "Rear bump travel", "mm", 1000, 1]];
const CONTROLS: F[] = [["steering_ratio", "Steering ratio", ":1", 1, 1], ["max_steer_deg", "Maximum road-wheel angle", "°", 1, 1],
  ["brake_bias_front", "Front brake bias", "%", 100, 0, 100], ["max_brake_torque", "Maximum brake torque (total)", "N·m", 1, 0]];
const TYRE: F[] = [["R0", "Unloaded radius", "mm", 1000, 100], ["kz", "Vertical stiffness", "N/mm", 0.001, 10],
  ["pDy1", "Peak lateral friction", "μ", 1, 0.1, 3], ["pDx1", "Peak longitudinal friction", "μ", 1, 0.1, 3],
  ["qsy1", "Rolling resistance coefficient", "", 1, 0, 0.1]];
const AERO: F[] = [["ref_area", "Reference area", "m²", 1, 0.1], ["Cd", "Drag coefficient Cd", "", 1, 0], ["Cl_front", "Front lift coefficient (− = downforce)", "", 1],
  ["Cl_rear", "Rear lift coefficient (− = downforce)", "", 1]];

function Num({ id, label, unit, value, k, min, max, onCommit }: { id: string; label: string; unit: string; value: number | undefined; k: number; min?: number; max?: number; onCommit: (v: number) => void }) {
  const show = (x: number | undefined) => (x == null ? "" : String(+(x * k).toPrecision(6)));
  const [t, setT] = useState(show(value));
  useEffect(() => setT(show(value)), [value]); // eslint-disable-line react-hooks/exhaustive-deps
  const commit = () => {
    let x = parseFloat(t);
    if (!Number.isFinite(x)) return setT(show(value));
    x = Math.min(max ?? Infinity, Math.max(min ?? -Infinity, x));
    setT(String(x));
    if (value == null || Math.abs(x / k - value) > 1e-12 * Math.max(1, Math.abs(value))) onCommit(x / k);
  };
  return (
    <>
      <label htmlFor={id} title={label}>{label}</label>
      <div className="with-unit">
        <input id={id} type="number" step="any" value={t} onChange={(e) => setT(e.target.value)} onBlur={commit} onKeyDown={(e) => e.key === "Enter" && commit()} />
        {unit && <span className="unit">{unit}</span>}
      </div>
    </>
  );
}

const fields = (list: F[], obj: any, wrap: (k: string, v: number) => Record<string, unknown>, vid: string, prefix = "") =>
  list.map(([k, label, unit, f, min, max]) => (
    <Num key={prefix + k} id={`v-${prefix}${k}`} label={label} unit={unit} value={obj?.[k]} k={f} min={min} max={max} onCommit={(x) => patchVehicle(vid, wrap(k, x))} />
  ));

function TextField({ id, label, value, onCommit, placeholder }: { id: string; label: string; value: string; onCommit: (v: string) => void; placeholder?: string }) {
  const [t, setT] = useState(value);
  useEffect(() => setT(value), [value]);
  return (
    <>
      <label htmlFor={id}>{label}</label>
      <input id={id} type="text" value={t} placeholder={placeholder} onChange={(e) => setT(e.target.value)}
        onBlur={() => t !== value && onCommit(t)} onKeyDown={(e) => e.key === "Enter" && (e.target as HTMLInputElement).blur()} />
    </>
  );
}

const listText = (a: number[] | undefined) => (a || []).map((x) => +x.toPrecision(5)).join(", ");
const parseList = (s: string) => s.split(/[,;\s]+/).map((x) => parseFloat(x)).filter((x) => Number.isFinite(x));

export function VehicleEditor({ vid }: { vid: string }) {
  const project = useStore((s) => s.project)!;
  const v = (project.vehicles as Record<string, any>)[vid];
  if (!v) return <div className="hint">Vehicle not found.</div>;
  const pt = v.powertrain || {};
  const unit = pt.unit || {};
  const ev = unit.kind === "ev";
  const torqueText = (unit.rpm || []).map((r: number, i: number) => `${r}:${unit.torque?.[i]}`).join(", ");
  return (
    <>
      <Section title="Mass and dimensions">
        <div className="props">{fields(GEOMETRY, v, (k, x) => ({ [k]: x }), vid)}</div>
      </Section>
      <Section title="Suspension" open={false}>
        <div className="props">{fields(SUSPENSION, v, (k, x) => ({ [k]: x }), vid)}</div>
      </Section>
      <Section title="Steering and brakes" open={false}>
        <div className="props">{fields(CONTROLS, v, (k, x) => ({ [k]: x }), vid)}</div>
      </Section>
      <Section title="Tyres" open={false}>
        <div className="stack">
          {(["tire_front", "tire_rear"] as const).map((key) => (
            <div key={key} className="props">
              <span className="k" style={{ gridColumn: "1 / -1", color: "var(--ink)" }}>{key === "tire_front" ? "Front" : "Rear"}: {v[key]?.name}</span>
              {fields(TYRE, v[key], (k, x) => ({ [key]: { [k]: x } }), vid, key)}
            </div>
          ))}
          <div className="help">Friction values are for dry asphalt; the road surface of each simulation scales them. For quantitative work fit the Magic Formula coefficients to your tyre's data.</div>
        </div>
      </Section>
      <Section title="Powertrain" open={false}>
        <div className="props">
          <label htmlFor="v-axle">Driven wheels</label>
          <select id="v-axle" value={pt.driven_axle} onChange={(e) => patchVehicle(vid, { powertrain: { driven_axle: e.target.value } })}>
            <option value="front">Front</option><option value="rear">Rear</option><option value="awd">All (AWD)</option>
          </select>
          {pt.driven_axle === "awd" && <Num id="v-awd" label="Torque to the front axle" unit="%" value={pt.awd_front_fraction} k={100} min={0} max={100}
            onCommit={(x) => patchVehicle(vid, { powertrain: { awd_front_fraction: x } })} />}
          <TextField id="v-gears" label="Gear ratios" value={listText(pt.gear_ratios)} placeholder="3.1, 2.1, 1.6"
            onCommit={(s) => { const g = parseList(s); if (g.length) patchVehicle(vid, { powertrain: { gear_ratios: g } }); else errorToast("Enter at least one gear ratio."); }} />
          <Num id="v-fd" label="Final drive ratio" unit=":1" value={pt.final_drive} k={1} min={0.1} onCommit={(x) => patchVehicle(vid, { powertrain: { final_drive: x } })} />
          <Num id="v-eff" label="Driveline efficiency" unit="%" value={pt.efficiency} k={100} min={10} max={100} onCommit={(x) => patchVehicle(vid, { powertrain: { efficiency: x } })} />
          <Num id="v-shift" label="Gear-shift time" unit="s" value={pt.shift_time} k={1} min={0} onCommit={(x) => patchVehicle(vid, { powertrain: { shift_time: x } })} />
          {ev ? (
            <>
              <Num id="v-mt" label="Motor peak torque" unit="N·m" value={unit.peak_torque} k={1} min={1} onCommit={(x) => patchVehicle(vid, { powertrain: { unit: { peak_torque: x } } })} />
              <Num id="v-mp" label="Motor peak power" unit="kW" value={unit.peak_power} k={0.001} min={1} onCommit={(x) => patchVehicle(vid, { powertrain: { unit: { peak_power: x } } })} />
              <Num id="v-mr" label="Motor maximum speed" unit="rpm" value={unit.max_rpm} k={1} min={100} onCommit={(x) => patchVehicle(vid, { powertrain: { unit: { max_rpm: x } } })} />
            </>
          ) : (
            <>
              <TextField id="v-torque" label="Torque curve (rpm:N·m)" value={torqueText} placeholder="1000:220, 4000:380"
                onCommit={(s) => {
                  const pts = s.split(/[,;]+/).map((p) => p.split(":").map((x) => parseFloat(x))).filter((p) => p.length === 2 && p.every(Number.isFinite)).sort((a, b) => a[0] - b[0]);
                  if (pts.length < 2) return errorToast("Enter at least two points as rpm:torque, separated by commas.");
                  patchVehicle(vid, { powertrain: { unit: { rpm: pts.map((p) => p[0]), torque: pts.map((p) => p[1]) } } });
                }} />
              <Num id="v-red" label="Rev limit" unit="rpm" value={unit.redline_rpm} k={1} min={500} onCommit={(x) => patchVehicle(vid, { powertrain: { unit: { redline_rpm: x } } })} />
            </>
          )}
        </div>
      </Section>
      <Section title="Aerodynamics" open={false}>
        <div className="props">{fields(AERO, v.aero, (k, x) => ({ aero: { [k]: x } }), vid, "aero")}</div>
        <div className="help" style={{ marginTop: 6 }}>Inputs: take them from an aero run (a setup's "Aero coefficients from run") or from measurements.</div>
      </Section>
    </>
  );
}

function MeasureFromModel({ vid }: { vid: string }) {
  const project = useStore((s) => s.project)!;
  const models = Object.values(project.models);
  const [mid, setMid] = useState(models[0]?.id || "");
  const [res, setRes] = useState<any>(null);
  const [busy, setBusy] = useState(false);
  const v = (project.vehicles as Record<string, any>)[vid];
  if (!models.length) return <div className="hint">Import a model of the car to take its wheelbase, tracks and tyre size from the geometry.</div>;
  const find = () => {
    setBusy(true);
    api.get<any>(`/models/${mid}/wheels`).then(setRes).catch(errorToast).finally(() => setBusy(false));
  };
  const m = res?.measure || {};
  const rows: [string, string, number | undefined, number | undefined][] = [
    ["wheelbase", "Wheelbase", m.wheelbase, v.wheelbase], ["track_front", "Front track", m.track_front, v.track_front],
    ["track_rear", "Rear track", m.track_rear, v.track_rear], ["radius_front", "Front tyre radius", m.radius_front, v.tire_front?.R0],
    ["radius_rear", "Rear tyre radius", m.radius_rear, v.tire_rear?.R0]];
  const apply = () => {
    const b: Record<string, any> = {};
    if (m.wheelbase) b.wheelbase = m.wheelbase;
    if (m.track_front) b.track_front = m.track_front;
    if (m.track_rear) b.track_rear = m.track_rear;
    if (m.radius_front) b.tire_front = { R0: m.radius_front };
    if (m.radius_rear) b.tire_rear = { R0: m.radius_rear };
    patchVehicle(vid, b).then(() => { useStore.getState().toast("Dimensions taken from the model"); setRes(null); });
  };
  return (
    <div className="stack" style={{ gap: 6 }}>
      <div className="row">
        <select aria-label="Model to measure" value={mid} onChange={(e) => { setMid(e.target.value); setRes(null); }} style={{ flex: 1, minWidth: 0 }}>
          {models.map((x) => <option key={x.id} value={x.id}>{x.name}</option>)}
        </select>
        <button className="btn small" disabled={busy} onClick={find}><Icon name="wheel" size={12} />Find wheels</button>
      </div>
      {res && !res.found && <div className="callout warning">{res.message || "No wheels found in this model."} In the Model workspace you can split the model into bodies and assign wheels by hand.</div>}
      {res?.found && (
        <>
          <div className="hint">{res.message}</div>
          <table className="data">
            <thead><tr><th /><th className="num">Model</th><th className="num">Vehicle now</th></tr></thead>
            <tbody>
              {rows.map(([k, l, a, b]) => (
                <tr key={k}><td>{l}</td><td className="num">{a == null ? "–" : `${fmt(a * 1000, 4)} mm`}</td><td className="num muted">{b == null ? "–" : `${fmt(b * 1000, 4)} mm`}</td></tr>
              ))}
            </tbody>
          </table>
          <div className="row"><button className="btn small primary" onClick={apply}>Use these dimensions</button></div>
        </>
      )}
    </div>
  );
}

/** Vehicles built from a model's components: when, which values, and updating them again. */
function BuiltFrom({ vid }: { vid: string }) {
  const project = useStore((s) => s.project)!;
  const v = (project.vehicles as Record<string, any>)[vid];
  const [open, setOpen] = useState<string | null>(null);
  const models = Object.values(project.models).filter((m) => Object.keys(m.assemblies || {}).length);
  const src = v?.source_model ? project.models[v.source_model] : undefined;
  if (!v || (!src && !models.length)) return null;
  const b = v.built_from_model;
  return (
    <Section title="From model components" open={!!src}>
      {src ? (
        <div className="stack" style={{ gap: 6 }}>
          <div className="hint">
            Built from <b>{src.name}</b>{b?.time ? ` ${when(b.time)}` : ""}{b?.fields?.length ? `: ${b.fields.length} values came from its components` : ""}.
            {b && src.revision !== b.model_revision && " The model has changed since."} Editing values here is fine; updating takes them from the components again.
          </div>
          <div className="row"><button className="btn small" onClick={() => setOpen(src.id)}><Icon name="refresh" size={12} />Update from {src.name}</button></div>
        </div>
      ) : (
        <div className="stack" style={{ gap: 6 }}>
          <div className="hint">Take mass, centre of gravity, wheelbase, brakes and powertrain from a model whose parts are assigned to components:</div>
          <div className="row wrap" style={{ gap: 6 }}>{models.map((m) => <button key={m.id} className="btn small" onClick={() => setOpen(m.id)}>{m.name}</button>)}</div>
        </div>
      )}
      {open && project.models[open] && <BuildVehicleDialog m={project.models[open]} vid={vid} onClose={() => setOpen(null)} />}
    </Section>
  );
}

function VehicleInspector({ vid }: { vid: string }) {
  const project = useStore((s) => s.project)!;
  const v = (project.vehicles as Record<string, any>)[vid];
  const set = useVeh((s) => s.set);
  if (!v) return null;
  return (
    <div className="stack" style={{ gap: 0 }}>
      <Section title="Vehicle">
        <div className="props">
          <TextField id="v-name" label="Name" value={v.name || ""} onCommit={(s) => s.trim() && patchVehicle(vid, { name: s.trim() })} />
          <label htmlFor="v-notes">Notes</label>
          <textarea id="v-notes" rows={3} defaultValue={v.notes || ""} key={v.modified} onBlur={(e) => e.target.value !== (v.notes || "") && patchVehicle(vid, { notes: e.target.value })} />
        </div>
        <div className="row" style={{ marginTop: 8 }}>
          <button className="btn small" onClick={() => api.post<{ id: string }>(`/entities/vehicles/${vid}/duplicate`, {}).then((x) => set({ kind: "vehicle", id: x.id })).catch(errorToast)}>
            <Icon name="copy" size={12} />Duplicate
          </button>
          <span className="spacer" />
          <DeleteButton what="vehicle" name={v.name} dependentsUrl={`/entities/vehicles/${vid}/dependents`} onConfirm={() => api.del(`/entities/vehicles/${vid}`).then(() => set(null))} />
        </div>
      </Section>
      <BuiltFrom vid={vid} />
      <VehicleEditor vid={vid} />
      <Section title="Engine sound" open={false}>
        <VehicleSound vid={vid} />
      </Section>
      <Section title="Measure from a model" open={false}>
        <MeasureFromModel vid={vid} />
      </Section>
    </div>
  );
}

function VehicleSound({ vid }: { vid: string }) {
  const [st, patch] = useSoundDesign(vid);
  if (!st) return <div className="hint">Loading…</div>;
  return (
    <div className="stack" style={{ gap: 8 }}>
      <SoundSourceSelect st={st} patch={patch} />
      {st.mode === "physical" && <PhysicalSoundPanel vid={vid} st={st} patch={patch} />}
      {st.mode === "loops" && <EngineSoundPanel vid={vid} />}
    </div>
  );
}

function TrackInspector({ tid }: { tid: string }) {
  const project = useStore((s) => s.project)!;
  const t = (project.tracks as Record<string, any>)[tid];
  const set = useVeh((s) => s.set);
  if (!t) return null;
  return (
    <Section title="Track">
      <div className="props">
        <TextField id="t-name" label="Name" value={t.name || ""} onCommit={(s) => s.trim() && patchTrack(tid, { name: s.trim() })} />
        <label htmlFor="t-closed">Loop (ends where it starts)</label>
        <input id="t-closed" type="checkbox" checked={t.closed !== false} onChange={(e) => patchTrack(tid, { closed: e.target.checked })} />
        {t.closed !== false && t.kind === "segments" && (
          <>
            <label htmlFor="t-auto" title="Lengthen or shorten two straights so the loop closes exactly">Close the loop automatically</label>
            <input id="t-auto" type="checkbox" checked={!!t.auto_close} onChange={(e) => patchTrack(tid, { auto_close: e.target.checked })} />
          </>
        )}
        <Num id="t-width" label="Road width" unit="m" value={t.width ?? 12} k={1} min={2} max={50} onCommit={(x) => patchTrack(tid, { width: x })} />
        <Num id="t-ds" label="Point spacing" unit="m" value={t.ds ?? 1} k={1} min={0.2} max={10} onCommit={(x) => patchTrack(tid, { ds: x })} />
      </div>
      {t.closed !== false && t.auto_close && <div className="help" style={{ marginTop: 6 }}>Two straights that are not parallel are lengthened or shortened so the loop meets its start.</div>}
      <div className="row" style={{ marginTop: 8 }}>
        <button className="btn small" onClick={() => api.post<{ id: string }>(`/entities/tracks/${tid}/duplicate`, {}).then((x) => set({ kind: "track", id: x.id })).catch(errorToast)}>
          <Icon name="copy" size={12} />Duplicate
        </button>
        <span className="spacer" />
        <DeleteButton what="track" name={t.name} dependentsUrl={`/entities/tracks/${tid}/dependents`} onConfirm={() => api.del(`/entities/tracks/${tid}`).then(() => set(null))} />
      </div>
    </Section>
  );
}

export const vehiclesWs: WorkspaceDef = {
  id: "vehicles", label: "Vehicles", needsProject: true, Page, Outline, outlineTitle: "Vehicles and tracks", Inspector, inspectorTitle: "Properties",
};

/** Select a vehicle or track in the Vehicles workspace (used by links from other workspaces). */
export function showVehicle(id: string) {
  useVeh.getState().set({ kind: "vehicle", id });
  useStore.getState().setWorkspace("vehicles");
}
