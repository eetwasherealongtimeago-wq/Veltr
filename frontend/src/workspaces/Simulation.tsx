import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { api, type Setup, type SimType } from "../api";
import { errorToast, runSetupAction, useStore } from "../store";
import { CATEGORY_LABEL, useFetch, useSimType } from "../hooks";
import { poseMatrix, useModelMeshes } from "../viewport/content";
import { useScene, useVp } from "../viewport/Viewport";
import { Icon } from "../components/Icon";
import { DeleteButton, Empty, Modal, RunState, Section, SimStatus } from "../components/ui";
import { showVehicle } from "./Vehicles";
import { ParamForm, PresetPicker } from "../components/ParamForm";
import { bytes, duration, fmt, when } from "../viz/format";
import { modelVersion } from "./Model";
import { BoundaryConditions, MeshQuality, isSolid, meshSetup, useSimUi } from "./Boundary";
import { openDock } from "../App";
import { LiveFlowLayer, LiveRunPanel, useSetupJob } from "./LiveRun";
import { FrameInspector, FrameTables, isFrame, useFrameScene, useFrameSel } from "./Frame";
import type { WorkspaceDef } from "./types";

function useSetup() {
  const project = useStore((s) => s.project);
  const sid = useStore((s) => s.sel.setup);
  return sid ? project?.setups[sid] : undefined;
}

function lastRun(setupId: string) {
  const runs = Object.values(useStore.getState().project?.runs || {}).filter((r) => r.setup === setupId && !r.study);
  return runs.sort((a, b) => (b.created || "").localeCompare(a.created || ""))[0];
}

const patchSetup = (s: Setup, body: Record<string, unknown>) => api.patch(`/entities/setups/${s.id}`, body).catch(errorToast);

// ------------------------------------------------------------------ outline
function SimOutline() {
  const project = useStore((s) => s.project)!;
  const simTypes = useStore((s) => s.simTypes);
  const sel = useStore((s) => s.sel);
  const select = useStore((s) => s.select);
  const jobs = useStore((s) => s.jobs);
  const [creating, setCreating] = useState(false);
  const groups = new Map<string, Setup[]>();
  for (const s of Object.values(project.setups)) {
    const cat = simTypes.find((t) => t.id === s.type)?.category || s.type.split(".")[0];
    if (!groups.has(cat)) groups.set(cat, []);
    groups.get(cat)!.push(s);
  }
  return (
    <div className="tree">
      <div className="tree-group">
        <span className="spacer">Setups</span>
        <button className="icon-btn" title="New setup" onClick={() => setCreating(true)}><Icon name="plus" /></button>
      </div>
      {!groups.size && <div className="tree-empty">A setup combines a model or environment with a solver and its settings. Create one to run a simulation.</div>}
      {[...groups.entries()].map(([cat, list]) => (
        <div key={cat}>
          <div className="tree-group" style={{ paddingLeft: 18, fontWeight: 500 }}>{CATEGORY_LABEL[cat] || cat}</div>
          {list.map((s) => {
            const r = lastRun(s.id);
            const j = r?.job ? jobs[r.job] : undefined;
            return (
              <button key={s.id} className="tree-item" aria-selected={sel.setup === s.id} onClick={() => select({ setup: s.id })}>
                <span className="name">{s.name}</span>
                <span className="meta">
                  {j && j.status === "running" ? `${Math.round(j.progress * 100)}%` : r ? (r.status === "done" ? (r.stale ? "out of date" : "done") : r.status) : "not run"}
                </span>
              </button>
            );
          })}
        </div>
      ))}
      {creating && <NewSetup onClose={() => setCreating(false)} />}
    </div>
  );
}

function NewSetup({ onClose }: { onClose: () => void }) {
  const project = useStore((s) => s.project)!;
  const simTypes = useStore((s) => s.simTypes);
  const select = useStore((s) => s.select);
  const [type, setType] = useState(simTypes.find((t) => t.available)?.id || "");
  const st = simTypes.find((t) => t.id === type);
  const [name, setName] = useState("");
  const [inputs, setInputs] = useState<Record<string, string>>({});
  const first = (o: Record<string, unknown>) => Object.keys(o)[0] || "";
  const need = st?.needs || [];
  const val = (k: string, def: string) => inputs[k] ?? def;
  const tracks = useFetch<Record<string, { name: string }>>(need.includes("track") ? "/tracks/builtin" : null);
  const body = () => {
    const b: Record<string, unknown> = { name: name.trim() || st!.name, type, preset: "standard", params: {} };
    if (need.includes("model")) b.model = val("model", first(project.models));
    if (need.includes("environment")) b.environment = val("environment", first(project.environments));
    if (need.includes("vehicle")) b.vehicle = val("vehicle", first(project.vehicles));
    if (need.includes("track")) b.track = val("track", "handling");
    if (type.startsWith("aero.") && need.includes("environment")) {
      const env = project.environments[b.environment as string];
      b.subject = env?.instances[0]?.id;
    }
    if (type === "aero.vlm") b.wings = [{ name: "Wing", span: 1.6, chord: 0.3, airfoil: "6412", incidence_deg: 6, height: 1.0, x_le: 4.0, inverted: true }];
    return b;
  };
  const missing = need.filter((n) => (n === "model" && !Object.keys(project.models).length) || (n === "environment" && !Object.keys(project.environments).length) || (n === "vehicle" && !Object.keys(project.vehicles).length));
  const cats = new Map<string, SimType[]>();
  for (const t of simTypes) {
    if (!cats.has(t.category)) cats.set(t.category, []);
    cats.get(t.category)!.push(t);
  }
  return (
    <Modal title="New setup" onClose={onClose} foot={
      <>
        <button className="btn" onClick={onClose}>Cancel</button>
        <button className="btn primary" disabled={!st || !st.available || missing.length > 0} onClick={() => api.post<Setup>("/entities/setups", body()).then((s) => { select({ setup: s.id }); onClose(); }).catch(errorToast)}>Create setup</button>
      </>
    }>
      <div className="props">
        <label htmlFor="ns-type">Analysis</label>
        <select id="ns-type" value={type} onChange={(e) => setType(e.target.value)}>
          {[...cats.entries()].map(([c, ts]) => (
            <optgroup key={c} label={CATEGORY_LABEL[c] || c}>
              {ts.map((t) => <option key={t.id} value={t.id} disabled={!t.available}>{t.name}{t.status === "experimental" ? " (experimental)" : ""}{!t.available ? " (unavailable)" : ""}</option>)}
            </optgroup>
          ))}
        </select>
        {st && <div className="help">{st.description} <SimStatus status={st.status} /></div>}
        <label htmlFor="ns-name">Name</label>
        <input id="ns-name" type="text" value={name} placeholder={st?.name} onChange={(e) => setName(e.target.value)} />
        {need.includes("model") && (
          <>
            <label htmlFor="ns-model">Model</label>
            <select id="ns-model" value={val("model", first(project.models))} onChange={(e) => setInputs({ ...inputs, model: e.target.value })}>
              {Object.values(project.models).map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
            </select>
          </>
        )}
        {need.includes("environment") && (
          <>
            <label htmlFor="ns-env">Environment</label>
            <select id="ns-env" value={val("environment", first(project.environments))} onChange={(e) => setInputs({ ...inputs, environment: e.target.value })}>
              {Object.values(project.environments).map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
            </select>
          </>
        )}
        {need.includes("vehicle") && (
          <>
            <label htmlFor="ns-veh">Vehicle</label>
            <select id="ns-veh" value={val("vehicle", first(project.vehicles))} onChange={(e) => setInputs({ ...inputs, vehicle: e.target.value })}>
              {Object.values(project.vehicles).map((m: any) => <option key={m.id} value={m.id}>{m.name}</option>)}
            </select>
          </>
        )}
        {need.includes("track") && (
          <>
            <label htmlFor="ns-track">Track</label>
            <select id="ns-track" value={val("track", "handling")} onChange={(e) => setInputs({ ...inputs, track: e.target.value })}>
              {Object.entries(tracks.data || {}).map(([k, t]) => <option key={k} value={k}>{t.name}</option>)}
              {Object.values(project.tracks).map((t: any) => <option key={t.id} value={t.id}>{t.name}</option>)}
            </select>
          </>
        )}
        {missing.length > 0 && (
          <div className="help err">
            This analysis needs {missing.join(" and ")}: add {missing.length > 1 ? "them" : "one"} first.
            {missing.includes("vehicle") && <> <button className="btn small" onClick={() => { onClose(); useStore.getState().setWorkspace("vehicles"); }}>Create a vehicle</button></>}
          </div>
        )}
      </div>
    </Modal>
  );
}

// ------------------------------------------------------------------ scene
function SimScene() {
  const scene = useScene();
  const s = useSetup();
  const st = useSimType(s?.type);
  const project = useStore((st) => st.project);
  const ui = useSimUi();
  const items = useMemo(() => {
    if (!s || !project) return [];
    if (s.model && project.models[s.model]) return [{ mid: s.model, revision: modelVersion(project.models[s.model]), prefix: s.model }];
    const env = s.environment ? project.environments[s.environment] : undefined;
    if (env && s.type.startsWith("aero.") && s.type !== "aero.vlm")
      return env.instances.filter((i) => project.models[i.model]).map((i) => ({ mid: i.model, revision: modelVersion(project.models[i.model]), matrix: poseMatrix(i.pose), prefix: i.id }));
    return [];
  }, [s, project]);
  const { meshes: modelMeshes } = useModelMeshes(items);
  const fr = useFrameScene(s);
  const frameSel = useFrameSel();
  const isFr = isFrame(s?.type);
  const meshes = isFr ? fr.meshes : modelMeshes;
  const showMesh = !!(s && ui.mesh?.setup === s.id && (ui.picking || ui.pointPick));
  // where remote forces act
  const remotePoints = useMemo(() => (s && !isFr ? (s.loads || []).filter((l: any) => l.type === "remote_force" && Array.isArray(l.point)).map((l: any) => new THREE.Vector3(l.point[0], l.point[1], l.point[2])) : []), [s, isFr]);
  const fitted = useRef<string | null>(null);

  useEffect(() => {
    if (!scene) return;
    scene.clearFlow();
  }, [scene]);
  useEffect(() => {
    if (!scene || !meshes) return;
    if (showMesh) {
      scene.setMeshes("models", []);
      scene.setMeshes("results", ui.mesh!.meshes);
    } else {
      scene.setMeshes("results", []);
      scene.setMeshes("models", meshes);
    }
    if (s && fitted.current !== s.id && meshes.length) {
      scene.fit("iso");
      fitted.current = s.id;
    }
  }, [scene, meshes, showMesh, ui.mesh, s]);
  useEffect(() => {
    if (!scene) return;
    if (showMesh) scene.setSelected(ui.picked.map((p) => `patch:${p}`));
    else if (isFr) scene.setSelected(frameSel.tube ? [`tube:${frameSel.tube}`] : []);
    else if (s?.subject && meshes) scene.setSelected([]);
  }, [scene, showMesh, ui.picked, s, meshes, isFr, frameSel.tube]);
  // fixed and loaded joints of a tube frame
  useEffect(() => {
    if (!scene) return;
    scene.setPins(isFr ? fr.markers : remotePoints);
    return () => scene.setPins([]);
  }, [scene, isFr, fr.markers, remotePoints]);
  // picking faces
  useEffect(() => {
    if (!showMesh && isFr) {
      useVp.getState().set({
        onPick: (hit) => hit?.meshId.startsWith("tube:") && useFrameSel.getState().set({ tube: hit.meshId.slice(5), joint: null }),
      });
      return () => useVp.getState().set({ onPick: null });
    }
    if (!showMesh) {
      useVp.getState().set({ onPick: null });
      return;
    }
    useVp.getState().set({
      tool: "orbit",
      onPick: (hit) => {
        const pp = useSimUi.getState().pointPick;
        if (pp) {
          if (hit) pp.onPoint([hit.point.x, hit.point.y, hit.point.z]);
          return;
        }
        if (!hit || !hit.meshId.startsWith("patch:")) return;
        const pid = +hit.meshId.slice(6);
        const cur = useSimUi.getState().picked;
        useSimUi.getState().set({ picked: cur.includes(pid) ? cur.filter((x) => x !== pid) : [...cur, pid] });
      },
    });
    return () => useVp.getState().set({ onPick: null });
  }, [showMesh, isFr]);
  useEffect(() => {
    let empty: { title: string; text: string } | null = null;
    if (!s) empty = { title: "No setup selected", text: "Select a setup in the outline or create a new one." };
    else if (s.type === "aero.vlm") empty = { title: "Wing planform analysis", text: "The vortex-lattice method uses the wing dimensions in the setup, not a 3D model." };
    else if (isFrame(s.type)) empty = meshes?.length ? null : { title: "No tubes yet", text: "Add joints and tubes, import them as CSV, or start from a space frame in the setup panel." };
    else if (st?.category === "vehicle" || s.type === "vehicle.brakes") empty = { title: "Vehicle model", text: "Vehicle dynamics setups use the vehicle definition (mass, tyres, suspension, powertrain, aero map), not 3D geometry." };
    else if (!items.length) empty = { title: "No geometry", text: "Choose a model or an environment with objects in the setup." };
    useVp.getState().set({ empty });
  }, [s, st, items.length, meshes?.length]);
  const job = useSetupJob(s?.id);
  return s?.type === "aero.lbm" ? <LiveFlowLayer job={job} /> : null;
}

// ------------------------------------------------------------------ inspector
interface Estimate { estimate: Record<string, any>; warning: string | null }

function EstimateView({ s }: { s: Setup }) {
  const est = useFetch<Estimate>(`/setups/${s.id}/estimate`, [JSON.stringify(s)]);
  const e = est.data?.estimate;
  if (est.error) return <div className="err">{est.error}</div>;
  if (!e) return <div className="hint">Estimating</div>;
  if (e.error) return <div className="callout warning">Setup incomplete: {e.error}</div>;
  const rows: [string, string][] = [];
  if (e.seconds != null) rows.push(["Run time", `about ${duration(e.seconds)}`]);
  if (e.memory_bytes != null) rows.push(["Memory", bytes(e.memory_bytes)]);
  for (const k of ["cells", "elements", "dofs", "lattice", "steps", "panels"]) if (e[k] != null) rows.push([k === "dofs" ? "Unknowns" : k[0].toUpperCase() + k.slice(1), Array.isArray(e[k]) ? e[k].join(" × ") : Number(e[k]).toLocaleString()]);
  if (typeof e.solver === "string") rows.push(["Solver", e.solver]);
  return (
    <div className="stack" style={{ gap: 6 }}>
      <div className="props">{rows.map(([k, v]) => <FragmentKV key={k} k={k} v={v} />)}</div>
      {est.data?.warning && <div className="callout warning">{est.data.warning}</div>}
      {typeof e.basis === "string" && <div className="help">{e.basis}</div>}
      <div className="help">Times are from the problem size, measured on a 4-core PC; the first run of a solver also compiles it once.</div>
    </div>
  );
}

/** What would stop the run (a part without a material...), shown beside the Run button before anything is meshed. */
function RunProblems({ s }: { s: Setup }) {
  const project = useStore((st) => st.project);
  const models = s.model && project ? project.models[s.model] : undefined;
  const r = useFetch<{ problems: string[] }>(`/setups/${s.id}/problems`, [JSON.stringify(s), JSON.stringify(models?.components?.map((c: any) => [c.key, c.material]) || [])]);
  const list = r.data?.problems || [];
  if (!list.length) return null;
  return <div className="stack" style={{ gap: 6, marginTop: 8 }}>{list.map((p, i) => <div key={i} className="callout warning">{p}</div>)}</div>;
}

function FragmentKV({ k, v }: { k: string; v: string }) {
  return (
    <>
      <span className="k">{k}</span>
      <span className="v">{v}</span>
    </>
  );
}

function RunButton({ s, small }: { s: Setup; small?: boolean }) {
  const st = useSimType(s.type);
  const [askForce, setAskForce] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const run = (force = false, no_cache = false) => {
    setBusy(true);
    runSetupAction(s.id, { force, no_cache })
      .then(() => openDock("jobs"))
      .catch((e) => e?.status === 409 && /memory|RAM/i.test(String(e.message)) && setAskForce(String(e.message)))
      .finally(() => setBusy(false));
  };
  return (
    <>
      <button className={`btn primary ${small ? "small" : ""}`} disabled={!st?.available || busy} onClick={() => run()} title={st?.available ? "Run this setup in the background" : st?.unavailable_reason}>
        <Icon name="play" size={small ? 12 : 14} />Run
      </button>
      {askForce && (
        <Modal title="Not enough memory for this run" onClose={() => setAskForce(null)} foot={
          <>
            <button className="btn" onClick={() => setAskForce(null)}>Cancel</button>
            <button className="btn danger" onClick={() => { setAskForce(null); run(true); }}>Run anyway</button>
          </>
        }>
          <p style={{ marginTop: 0 }}>{askForce}</p>
          <p className="hint" style={{ marginBottom: 0 }}>Running anyway can make the computer swap heavily or stop the run. Lowering the preset or the resolution is safer.</p>
        </Modal>
      )}
    </>
  );
}

const VEHICLE_FIELDS: [string, string, string, number][] = [
  ["mass", "Mass", "kg", 1], ["weight_front", "Weight on front axle", "%", 100], ["cg_height", "Centre of gravity height", "mm", 1000],
  ["wheelbase", "Wheelbase", "mm", 1000], ["track_front", "Front track", "mm", 1000], ["track_rear", "Rear track", "mm", 1000],
  ["wheel_rate_front", "Front wheel rate", "N/mm", 0.001], ["wheel_rate_rear", "Rear wheel rate", "N/mm", 0.001],
  ["roll_stiffness_front", "Front roll stiffness share", "%", 100], ["damping_ratio", "Damping ratio", "", 1],
  ["brake_bias_front", "Front brake bias", "%", 100], ["max_brake_torque", "Maximum brake torque", "N·m", 1],
  ["steering_ratio", "Steering ratio", ":1", 1],
];
const AERO_FIELDS: [string, string, string, number][] = [["ref_area", "Reference area", "m²", 1], ["Cd", "Drag coefficient Cd", "", 1], ["Cl_front", "Front lift coefficient", "", 1], ["Cl_rear", "Rear lift coefficient", "", 1]];

function VehicleEditor({ vid }: { vid: string }) {
  const v = useStore((s) => s.project?.vehicles[vid]);
  if (!v) return <div className="hint">Vehicle not found.</div>;
  const patch = (body: Record<string, unknown>) => api.patch(`/entities/vehicles/${vid}`, body).catch(errorToast);
  const field = ([k, label, unit, f]: [string, string, string, number], obj: any, wrap: (val: number) => Record<string, unknown>) => (
    <FragmentNum key={k} id={`v-${k}`} label={label} unit={unit} value={obj?.[k]} k={f} onCommit={(x) => patch(wrap(x))} />
  );
  return (
    <div className="props">
      {VEHICLE_FIELDS.map((d) => field(d, v, (x) => ({ [d[0]]: x })))}
      {v.aero && AERO_FIELDS.map((d) => field(d, v.aero, (x) => ({ aero: { [d[0]]: x } })))}
      <div className="help">Shared by every setup that uses this vehicle. Coefficients here are inputs: take them from an aero run or from measurements.</div>
    </div>
  );
}

function FragmentNum({ id, label, unit, value, k, onCommit }: { id: string; label: string; unit: string; value: number | undefined; k: number; onCommit: (v: number) => void }) {
  const show = (x: number | undefined) => (x == null ? "" : String(+(x * k).toPrecision(6)));
  const [t, setT] = useState(show(value));
  useEffect(() => setT(show(value)), [value]); // eslint-disable-line react-hooks/exhaustive-deps
  const commit = () => {
    const x = parseFloat(t);
    if (!Number.isFinite(x)) return setT(show(value));
    if (value == null || Math.abs(x / k - value) > 1e-12 * Math.max(1, Math.abs(value))) onCommit(x / k);
  };
  return (
    <>
      <label htmlFor={id}>{label}</label>
      <div className="with-unit">
        <input id={id} type="number" step="any" value={t} onChange={(e) => setT(e.target.value)} onBlur={commit} onKeyDown={(e) => e.key === "Enter" && commit()} />
        {unit && <span className="unit">{unit}</span>}
      </div>
    </>
  );
}

const WING_FIELDS: [string, string, string][] = [["span", "Span", "m"], ["chord", "Chord", "m"], ["incidence_deg", "Incidence", "°"], ["height", "Height above ground", "m"], ["x_le", "Leading edge x", "m"]];

function WingsEditor({ s }: { s: Setup }) {
  // setups made before the Wings list kept their wings in the 'wings' setting; the first edit moves them here
  const wings: any[] = s.wings ?? s.params?.wings ?? [];
  const set = (w: any[]) => patchSetup(s, { wings: w });
  return (
    <div className="stack" style={{ gap: 8 }}>
      {wings.map((w, i) => (
        <div key={i} className="props" style={{ paddingTop: i ? 8 : 0, borderTop: i ? "1px solid var(--line-soft)" : 0 }}>
          <label>Name</label>
          <div className="row">
            <input type="text" aria-label="Wing name" defaultValue={w.name} key={w.name} onBlur={(e) => e.target.value !== w.name && set(wings.map((x, j) => (j === i ? { ...x, name: e.target.value } : x)))} />
            <button className="icon-btn" title="Remove wing" onClick={() => set(wings.filter((_, j) => j !== i))}><Icon name="trash" size={14} /></button>
          </div>
          <label>Aerofoil (NACA)</label>
          <input type="text" aria-label="NACA aerofoil" defaultValue={w.airfoil} key={w.airfoil} onBlur={(e) => e.target.value !== w.airfoil && set(wings.map((x, j) => (j === i ? { ...x, airfoil: e.target.value } : x)))} />
          {WING_FIELDS.map(([k, l, u]) => <FragmentNum key={k} id={`w${i}-${k}`} label={l} unit={u} value={w[k]} k={1} onCommit={(v) => set(wings.map((x, j) => (j === i ? { ...x, [k]: v } : x)))} />)}
          <label htmlFor={`w${i}-inv`}>Inverted (downforce)</label>
          <input id={`w${i}-inv`} type="checkbox" checked={!!w.inverted} onChange={(e) => set(wings.map((x, j) => (j === i ? { ...x, inverted: e.target.checked } : x)))} />
        </div>
      ))}
      <button className="btn small" style={{ alignSelf: "flex-start" }} onClick={() => set([...wings, { name: `Wing ${wings.length + 1}`, span: 1.2, chord: 0.25, airfoil: "4412", incidence_deg: 4, height: 0.3, x_le: 0, inverted: true }])}>
        <Icon name="plus" size={12} />Add wing
      </button>
    </div>
  );
}

function SimInspector() {
  const s = useSetup();
  const st = useSimType(s?.type);
  const project = useStore((x) => x.project)!;
  const select = useStore((x) => x.select);
  const [name, setName] = useState("");
  const tracks = useFetch<Record<string, { name: string }>>(st?.needs.includes("track") ? "/tracks/builtin" : null);
  const job = useSetupJob(s?.id);
  useEffect(() => setName(s?.name || ""), [s?.name]);
  if (!s) return <Empty title="No setup selected">Select a setup in the outline, or create one with the + button.</Empty>;
  if (!st) return <Empty title={s.name}>Unknown analysis type {s.type}.</Empty>;
  const env = s.environment ? project.environments[s.environment] : undefined;
  return (
    <>
      <Section title="Setup">
        <div className="props">
          <label htmlFor="s-name">Name</label>
          <input id="s-name" type="text" value={name} onChange={(e) => setName(e.target.value)} onBlur={() => name.trim() && name !== s.name && patchSetup(s, { name: name.trim() })} />
          <span className="k">Analysis</span><span className="v" title={st.description}>{st.name}</span>
          <span className="k">Solver</span><span className="v">{st.solver}</span>
          <span className="k">Status</span><span className="v"><SimStatus status={st.status} title={st.validation} /></span>
        </div>
        {!st.available && <div className="callout critical" style={{ marginTop: 8 }}>Unavailable: {st.unavailable_reason}</div>}
        <RunProblems s={s} />
        <div className="row" style={{ marginTop: 8 }}>
          <RunButton s={s} small />
          <button className="btn small" onClick={() => api.post<Setup>(`/entities/setups/${s.id}/duplicate`, {}).then((n) => select({ setup: n.id })).catch(errorToast)}><Icon name="copy" size={12} />Duplicate</button>
          <DeleteButton what="setup" name={s.name} dependentsUrl={`/entities/setups/${s.id}/dependents`} onConfirm={() => api.del(`/entities/setups/${s.id}`)}
            detail={<div className="hint">Its runs stay in Analytics.</div>} />
        </div>
      </Section>
      {job && (
        <Section title="Running now">
          <LiveRunPanel job={job} hasFlow={s.type === "aero.lbm"} />
        </Section>
      )}
      {(st.needs.length > 0 || s.environment) && <Section title="Inputs">
        <div className="props">
          {st.needs.includes("model") && (
            <>
              <label htmlFor="s-model">Model</label>
              <select id="s-model" value={s.model || ""} onChange={(e) => patchSetup(s, { model: e.target.value })}>
                {Object.values(project.models).map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
              </select>
            </>
          )}
          {(st.needs.includes("environment") || s.environment) && (
            <>
              <label htmlFor="s-env">Environment</label>
              <select id="s-env" value={s.environment || ""} onChange={(e) => patchSetup(s, { environment: e.target.value, subject: project.environments[e.target.value]?.instances[0]?.id })}>
                {!st.needs.includes("environment") && <option value="">None</option>}
                {Object.values(project.environments).map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
              </select>
            </>
          )}
          {s.type.startsWith("aero.") && env && (
            <>
              <label htmlFor="s-subj">Forces reported for</label>
              <select id="s-subj" value={s.subject || env.instances[0]?.id || ""} onChange={(e) => patchSetup(s, { subject: e.target.value })}>
                {env.instances.map((i) => <option key={i.id} value={i.id}>{i.name || i.id}</option>)}
              </select>
              <div className="help">Every object is simulated; headline drag and lift belong to this one. Per-object forces are listed too.</div>
            </>
          )}
          {st.needs.includes("vehicle") && (
            <>
              <label htmlFor="s-veh">Vehicle</label>
              <select id="s-veh" value={s.vehicle || ""} onChange={(e) => patchSetup(s, { vehicle: e.target.value })}>
                {Object.values(project.vehicles).map((m: any) => <option key={m.id} value={m.id}>{m.name}</option>)}
              </select>
            </>
          )}
          {st.needs.includes("track") && (
            <>
              <label htmlFor="s-track">Track</label>
              <select id="s-track" value={s.track || ""} onChange={(e) => patchSetup(s, { track: e.target.value })}>
                {Object.entries(tracks.data || {}).map(([k, t]) => <option key={k} value={k}>{t.name}</option>)}
                {Object.values(project.tracks).map((t: any) => <option key={t.id} value={t.id}>{t.name}</option>)}
              </select>
            </>
          )}
        </div>
      </Section>}
      {isFrame(s.type) && (
        <Section title="Tube frame">
          <FrameInspector s={s} />
        </Section>
      )}
      {isSolid(s.type) && (
        <Section title="Boundary conditions">
          <BoundaryConditions s={s} />
        </Section>
      )}
      {s.type === "aero.vlm" && (
        <Section title="Wings">
          <WingsEditor s={s} />
        </Section>
      )}
      <Section title="Accuracy and settings">
        <div className="stack" style={{ gap: 10 }}>
          <PresetPicker st={st} preset={s.preset} onChange={(p) => patchSetup(s, { preset: p })} />
          <ParamForm st={st} preset={s.preset} params={s.params}
            onChange={(n, v) => patchSetup(s, { params: { [n]: v } })}
            onReset={(n) => {
              const rest = { ...(s.params || {}) };
              delete rest[n];
              patchSetup(s, { params: { ...rest, __replace__: true } });
            }} />
        </div>
      </Section>
      {s.vehicle && (
        <Section title="Vehicle" open={false} right={<button className="btn small" onClick={() => showVehicle(s.vehicle!)}>Open in Vehicles</button>}>
          <VehicleEditor vid={s.vehicle} />
        </Section>
      )}
      <Section title="Estimate">
        <EstimateView s={s} />
      </Section>
      <Section title="Validation">
        <div className="stack" style={{ gap: 6 }}>
          <div className="row"><SimStatus status={st.status} /></div>
          <div className="muted" style={{ fontSize: 12 }}>{st.validation}</div>
          {st.status === "experimental" && (
            <div className="callout warning">
              Experimental: results from this solver have not yet matched reference data within engineering tolerance. Use them for trends
              and comparisons between designs, and confirm decisions with a validated method.
            </div>
          )}
        </div>
      </Section>
    </>
  );
}

// ------------------------------------------------------------------ tools and docks
function SimTools() {
  const s = useSetup();
  const ui = useSimUi();
  if (!s) return null;
  return (
    <>
      <div className="group">
        <RunButton s={s} small />
      </div>
      {isSolid(s.type) && (
        <div className="group">
          <button className="btn small" disabled={ui.meshing === s.id} onClick={() => { meshSetup(s); openDock("mesh"); }}>
            <Icon name="grid" size={14} />{ui.meshing === s.id ? "Meshing" : "Mesh"}
          </button>
          {ui.picking && <span className="hint">Picking faces: {ui.picked.length} selected</span>}
          {ui.pointPick && <span className="hint">Click the part where the remote force acts</span>}
        </div>
      )}
    </>
  );
}

function SetupRuns() {
  const s = useSetup();
  const project = useStore((x) => x.project)!;
  const select = useStore((x) => x.select);
  const setWorkspace = useStore((x) => x.setWorkspace);
  if (!s) return <div className="pad hint">No setup selected.</div>;
  const runs = Object.values(project.runs).filter((r) => r.setup === s.id).sort((a, b) => (b.created || "").localeCompare(a.created || ""));
  if (!runs.length) return <div className="pad hint">This setup has not been run yet.</div>;
  const keys = new Set<string>();
  for (const r of runs) for (const m of Object.values(r.metrics || {})) if (keys.size < 4 && !m.name.includes(".")) keys.add(m.name);
  const cols = [...keys];
  const label = (k: string) => Object.values(runs).map((r) => r.metrics?.[k]).find(Boolean);
  return (
    <table className="data">
      <thead>
        <tr>
          <th>Run</th><th>State</th><th className="num">Duration</th>
          {cols.map((k) => { const m = label(k)!; return <th key={k} className="num">{m.label}{m.unit && ` (${m.unit})`}</th>; })}
          <th></th>
        </tr>
      </thead>
      <tbody>
        {runs.map((r) => (
          <tr key={r.id}>
            <td>{r.label || when(r.created)}{r.study && <span className="hint"> (study)</span>}{r.cached_from && <span className="hint" title="Identical inputs: reused the stored result"> (from cache)</span>}</td>
            <td><RunState status={r.status} stale={r.stale} /></td>
            <td className="num">{r.duration_s != null ? duration(r.duration_s) : ""}</td>
            {cols.map((k) => <td key={k} className="num">{r.metrics?.[k] ? fmt(r.metrics[k].value, 4) : ""}</td>)}
            <td style={{ textAlign: "right" }}>
              {(r.status === "done" || r.status === "partial") && <button className="btn small ghost" onClick={() => { select({ run: r.id }); setWorkspace("analytics"); }}>Results</button>}
              {r.status === "interrupted" && <button className="btn small" onClick={() => api.post(`/runs/${r.id}/resume`).catch(errorToast)}>Resume</button>}
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export const simulationWs: WorkspaceDef = {
  id: "simulation",
  label: "Simulation",
  needsProject: true,
  Outline: SimOutline,
  outlineTitle: "Setups",
  Inspector: SimInspector,
  inspectorTitle: "Setup",
  Tools: SimTools,
  Scene: SimScene,
  docks: [
    { id: "runs", label: "Runs", C: SetupRuns },
    { id: "mesh", label: "Mesh quality", C: MeshQuality, when: (s) => !isFrame(s.project?.setups[s.sel.setup || ""]?.type) },
    { id: "frame", label: "Joints and tubes", C: FrameTables, when: (s) => isFrame(s.project?.setups[s.sel.setup || ""]?.type) },
  ],
};
