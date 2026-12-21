import { useEffect, useMemo, useRef, useState } from "react";
import { create } from "zustand";
import { api, type Environment, type Instance } from "../api";
import { errorToast, useStore } from "../store";
import { poseMatrix, useModelMeshes } from "../viewport/content";
import { useScene, useVp } from "../viewport/Viewport";
import { Icon } from "../components/Icon";
import { DeleteButton, Empty, Modal, Section } from "../components/ui";
import { fmt } from "../viz/format";
import { modelVersion } from "./Model";
import { openDock } from "../App";
import type { WorkspaceDef } from "./types";

const useEnvUi = create<{ inst: string | null; interference: { pairs: { a: string; b: string; distance: number }[] } | null; set: (p: Partial<{ inst: string | null; interference: any }>) => void }>((set) => ({
  inst: null,
  interference: null,
  set: (p) => set(p),
}));

function useEnv() {
  const project = useStore((s) => s.project);
  const eid = useStore((s) => s.sel.environment);
  return eid ? project?.environments[eid] : undefined;
}

const patchEnv = (e: Environment, body: Record<string, unknown>) => api.patch(`/entities/environments/${e.id}`, body).catch(errorToast);
const setInstances = (e: Environment, instances: Instance[]) => patchEnv(e, { instances });

function Num({ id, value, onCommit, unit, step = "any", k = 1, min, max }: { id: string; value: number | undefined; onCommit: (v: number) => void; unit?: string; step?: string; k?: number; min?: number; max?: number }) {
  const [t, setT] = useState(value != null ? String(+(value * k).toPrecision(6)) : "");
  useEffect(() => setT(value != null ? String(+(value * k).toPrecision(6)) : ""), [value, k]);
  const commit = () => {
    let v = parseFloat(t);
    if (!Number.isFinite(v)) return setT(value != null ? String(value * k) : "");
    if (min != null) v = Math.max(min, v);
    if (max != null) v = Math.min(max, v);
    if (value == null || Math.abs(v / k - value) > 1e-12) onCommit(v / k);
  };
  return (
    <div className="with-unit">
      <input id={id} type="number" step={step} value={t} onChange={(e) => setT(e.target.value)} onBlur={commit} onKeyDown={(e) => e.key === "Enter" && commit()} />
      {unit && <span className="unit">{unit}</span>}
    </div>
  );
}

function EnvOutline() {
  const project = useStore((s) => s.project)!;
  const sel = useStore((s) => s.sel);
  const select = useStore((s) => s.select);
  const ui = useEnvUi();
  const [adding, setAdding] = useState(false);
  const envs = Object.values(project.environments);
  const env = sel.environment ? project.environments[sel.environment] : undefined;
  const create = () =>
    api.post<Environment>("/entities/environments", {
      name: `Environment ${envs.length + 1}`,
      air: { temperature_c: 20, pressure_pa: 101325, humidity: 0.5 },
      wind: { speed: 0, from_deg: 0 },
      ground: { type: "moving" },
      instances: [],
    }).then((e) => select({ environment: e.id })).catch(errorToast);
  return (
    <div className="tree">
      <div className="tree-group">
        <span className="spacer">Environments</span>
        <button className="icon-btn" title="New environment" onClick={create}><Icon name="plus" /></button>
      </div>
      {!envs.length && <div className="tree-empty">An environment places one or more models on the ground with the air, wind and ground conditions.</div>}
      {envs.map((e) => (
        <button key={e.id} className="tree-item" aria-selected={sel.environment === e.id && !ui.inst} onClick={() => { select({ environment: e.id }); ui.set({ inst: null, interference: null }); }}>
          <span className="name">{e.name}</span>
          <span className="meta">{e.instances.length} {e.instances.length === 1 ? "object" : "objects"}</span>
        </button>
      ))}
      {env && (
        <>
          <div className="tree-group">
            <span className="spacer">Objects in {env.name}</span>
            <button className="icon-btn" title="Add a model to this environment" onClick={() => setAdding(true)}><Icon name="plus" /></button>
          </div>
          {!env.instances.length && <div className="tree-empty">No objects. Add a model to place it in this environment.</div>}
          {env.instances.map((i) => (
            <button key={i.id} className="tree-item sub" aria-selected={ui.inst === i.id} onClick={() => ui.set({ inst: i.id })}>
              <span className="name">{i.name || i.id}</span>
              <span className="meta">{project.models[i.model]?.name || "missing model"}</span>
            </button>
          ))}
        </>
      )}
      {adding && env && <AddInstance env={env} onClose={() => setAdding(false)} />}
    </div>
  );
}

function AddInstance({ env, onClose }: { env: Environment; onClose: () => void }) {
  const project = useStore((s) => s.project)!;
  const models = Object.values(project.models);
  const [mid, setMid] = useState(models[0]?.id || "");
  const [name, setName] = useState("");
  const [x, setX] = useState("0");
  const add = () => {
    const base = (name || project.models[mid]?.name || "object").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || "object";
    let id = base, n = 2;
    while (env.instances.some((i) => i.id === id)) id = `${base}-${n++}`;
    const inst: Instance = { id, name: name || project.models[mid]?.name, model: mid, pose: { position: [parseFloat(x) || 0, 0, 0], roll_deg: 0, pitch_deg: 0, yaw_deg: 0 } };
    setInstances(env, [...env.instances, inst]).then(() => {
      useEnvUi.getState().set({ inst: id });
      onClose();
    });
  };
  return (
    <Modal title={`Add an object to ${env.name}`} onClose={onClose} foot={
      <>
        <button className="btn" onClick={onClose}>Cancel</button>
        <button className="btn primary" disabled={!mid} onClick={add}>Add object</button>
      </>
    }>
      {!models.length ? <div className="hint">Import a model in the Model workspace first.</div> : (
        <div className="props">
          <label htmlFor="ai-model">Model</label>
          <select id="ai-model" value={mid} onChange={(e) => setMid(e.target.value)}>
            {models.map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
          </select>
          <label htmlFor="ai-name">Name</label>
          <input id="ai-name" type="text" value={name} placeholder={project.models[mid]?.name} onChange={(e) => setName(e.target.value)} />
          <label htmlFor="ai-x">Position x</label>
          <div className="with-unit"><input id="ai-x" type="number" step="any" value={x} onChange={(e) => setX(e.target.value)} /><span className="unit">m</span></div>
          <div className="help">x is measured rearward, so a car following another one car-length behind sits at a positive x. The same model can be placed several times.</div>
        </div>
      )}
    </Modal>
  );
}

function EnvScene() {
  const scene = useScene();
  const env = useEnv();
  const project = useStore((s) => s.project);
  const inst = useEnvUi((s) => s.inst);
  const items = useMemo(
    () => (env && project ? env.instances.filter((i) => project.models[i.model]).map((i) => ({ mid: i.model, revision: modelVersion(project.models[i.model]), matrix: poseMatrix(i.pose), prefix: i.id })) : []),
    [env, project],
  );
  const { meshes, error } = useModelMeshes(items);
  const fitted = useRef<string | null>(null);
  useEffect(() => {
    if (!scene) return;
    scene.clearFlow();
    scene.setMeshes("results", []);
    scene.setLayerVisible("models", true);
  }, [scene]);
  useEffect(() => {
    if (!scene || !meshes) return;
    scene.setMeshes("models", meshes);
    if (env && fitted.current !== env.id && meshes.length) {
      scene.fit("iso");
      fitted.current = env.id;
    }
  }, [scene, meshes, env]);
  useEffect(() => {
    if (!scene || !meshes) return;
    scene.setSelected(inst ? meshes.filter((m) => m.id.startsWith(`${inst}:`)).map((m) => m.id) : []);
  }, [scene, meshes, inst]);
  useEffect(() => {
    useVp.getState().set({
      empty: !env ? { title: "No environment selected", text: "Create an environment to place models with air, wind and ground conditions." }
        : !env.instances.length ? { title: "This environment is empty", text: "Add a model from the outline." }
        : error ? { title: "Geometry could not be loaded", text: error } : null,
    });
  }, [env, error]);
  return null;
}

function InstanceInspector({ env, inst }: { env: Environment; inst: Instance }) {
  const project = useStore((s) => s.project)!;
  const pose = inst.pose || {};
  const pos = pose.position || [0, 0, 0];
  const update = (change: Partial<Instance>) => setInstances(env, env.instances.map((i) => (i.id === inst.id ? { ...i, ...change } : i)));
  const setPose = (p: Partial<NonNullable<Instance["pose"]>>) => update({ pose: { position: pos, roll_deg: pose.roll_deg || 0, pitch_deg: pose.pitch_deg || 0, yaw_deg: pose.yaw_deg || 0, ...p } });
  const motion = inst.motion?.kind || "auto";
  const [name, setName] = useState(inst.name || "");
  useEffect(() => setName(inst.name || ""), [inst.name]);
  return (
    <>
      <Section title="Object">
        <div className="props">
          <label htmlFor="i-name">Name</label>
          <input id="i-name" type="text" value={name} onChange={(e) => setName(e.target.value)} onBlur={() => name !== inst.name && update({ name })} />
          <span className="k">Identifier</span><span className="v">{inst.id}</span>
          <label htmlFor="i-model">Model</label>
          <select id="i-model" value={inst.model} onChange={(e) => update({ model: e.target.value })}>
            {Object.values(project.models).map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
          </select>
        </div>
      </Section>
      <Section title="Position and orientation">
        <div className="props">
          {(["x (rearward)", "y (right)", "z (up)"] as const).map((l, k) => (
            <FragmentRow key={l} id={`i-p${k}`} label={l}>
              <Num id={`i-p${k}`} value={pos[k]} unit="m" onCommit={(v) => setPose({ position: pos.map((x, j) => (j === k ? v : x)) as any })} />
            </FragmentRow>
          ))}
          <FragmentRow id="i-yaw" label="Yaw"><Num id="i-yaw" value={pose.yaw_deg || 0} unit="°" onCommit={(v) => setPose({ yaw_deg: v })} /></FragmentRow>
          <FragmentRow id="i-pitch" label="Pitch"><Num id="i-pitch" value={pose.pitch_deg || 0} unit="°" onCommit={(v) => setPose({ pitch_deg: v })} /></FragmentRow>
          <FragmentRow id="i-roll" label="Roll"><Num id="i-roll" value={pose.roll_deg || 0} unit="°" onCommit={(v) => setPose({ roll_deg: v })} /></FragmentRow>
          <div className="help">Rotations act about the model origin: yaw about z, then pitch about y, then roll about x. Ride-height and rake changes are pitch and z.</div>
        </div>
      </Section>
      <Section title="Motion in aerodynamic runs">
        <div className="props">
          <label htmlFor="i-motion">Motion</label>
          <select id="i-motion" value={motion} onChange={(e) => update({ motion: e.target.value === "auto" ? undefined : e.target.value === "static" ? { kind: "static" } : { kind: e.target.value, ...(e.target.value === "translating" ? { velocity: [0, 0, 0] } : { center: [0, 0, 0], axis: [0, 1, 0], omega: 0 }) } })}>
            <option value="auto">Travels with the vehicle; wheels rotate</option>
            <option value="static">Travels with the vehicle; nothing rotates</option>
            <option value="translating">Moves relative to the vehicle</option>
            <option value="rotating">Rotates about an axis</option>
          </select>
          {motion === "translating" && (
            <FragmentRow id="i-vel" label="Velocity x, y, z">
              <Vec id="i-vel" value={inst.motion!.velocity || [0, 0, 0]} unit="m/s" onCommit={(v) => update({ motion: { ...inst.motion!, velocity: v } })} />
            </FragmentRow>
          )}
          {motion === "rotating" && (
            <>
              <FragmentRow id="i-c" label="Centre"><Vec id="i-c" value={inst.motion!.center || [0, 0, 0]} unit="m" onCommit={(v) => update({ motion: { ...inst.motion!, center: v } })} /></FragmentRow>
              <FragmentRow id="i-ax" label="Axis"><Vec id="i-ax" value={inst.motion!.axis || [0, 1, 0]} onCommit={(v) => update({ motion: { ...inst.motion!, axis: v } })} /></FragmentRow>
              <FragmentRow id="i-om" label="Angular speed"><Num id="i-om" value={inst.motion!.omega || 0} unit="rad/s" onCommit={(v) => update({ motion: { ...inst.motion!, omega: v } })} /></FragmentRow>
            </>
          )}
          <div className="help">
            Aero runs are solved in the frame of the subject vehicle. On a moving ground, components with the wheel role spin at road speed.
            An object fixed to the road, such as a barrier, building or tunnel wall, moves relative to the vehicle: set it to move at the
            vehicle speed in +x (rearward).
          </div>
        </div>
      </Section>
      <div className="pad">
        <button className="btn danger small" onClick={() => { setInstances(env, env.instances.filter((i) => i.id !== inst.id)); useEnvUi.getState().set({ inst: null }); }}>
          <Icon name="trash" size={12} />Remove from environment
        </button>
      </div>
    </>
  );
}

function FragmentRow({ id, label, children }: { id: string; label: string; children: React.ReactNode }) {
  return (
    <>
      <label htmlFor={id}>{label}</label>
      {children}
    </>
  );
}

function Vec({ id, value, unit, onCommit }: { id: string; value: number[]; unit?: string; onCommit: (v: number[]) => void }) {
  const [t, setT] = useState(value.join(", "));
  useEffect(() => setT(value.join(", ")), [value]);
  const commit = () => {
    const v = t.split(/[,\s]+/).filter(Boolean).map(Number);
    if (v.length !== 3 || v.some((x) => !Number.isFinite(x))) return setT(value.join(", "));
    onCommit(v);
  };
  return (
    <div className="with-unit">
      <input id={id} type="text" value={t} onChange={(e) => setT(e.target.value)} onBlur={commit} onKeyDown={(e) => e.key === "Enter" && commit()} />
      {unit && <span className="unit">{unit}</span>}
    </div>
  );
}

function EnvInspector() {
  const env = useEnv();
  const inst = useEnvUi((s) => s.inst);
  const [name, setName] = useState("");
  useEffect(() => setName(env?.name || ""), [env?.name]);
  if (!env) return <Empty title="No environment selected">Create or select an environment in the outline.</Empty>;
  const i = inst ? env.instances.find((x) => x.id === inst) : undefined;
  if (i) return <InstanceInspector env={env} inst={i} />;
  const air = env.air || {}, wind = env.wind || {}, ground = env.ground || {};
  return (
    <>
      <Section title="Environment">
        <div className="props">
          <label htmlFor="e-name">Name</label>
          <input id="e-name" type="text" value={name} onChange={(e) => setName(e.target.value)} onBlur={() => name.trim() && name !== env.name && patchEnv(env, { name: name.trim() })} />
        </div>
        <div className="row" style={{ marginTop: 8 }}>
          <button className="btn small" onClick={() => api.post<Environment>(`/entities/environments/${env.id}/duplicate`, {}).then((e) => useStore.getState().select({ environment: e.id })).catch(errorToast)}>
            <Icon name="copy" size={12} />Duplicate
          </button>
          <DeleteButton what="environment" name={env.name} dependentsUrl={`/entities/environments/${env.id}/dependents`} onConfirm={() => api.del(`/entities/environments/${env.id}`)}
            detail={<div className="hint">The models it places are not deleted.</div>} />
        </div>
      </Section>
      <Section title="Air">
        <div className="props">
          <label htmlFor="e-t">Temperature</label><Num id="e-t" value={air.temperature_c ?? 20} unit="°C" onCommit={(v) => patchEnv(env, { air: { temperature_c: v } })} />
          <label htmlFor="e-p">Pressure</label><Num id="e-p" value={air.pressure_pa ?? 101325} k={0.001} unit="kPa" onCommit={(v) => patchEnv(env, { air: { pressure_pa: v } })} />
          <label htmlFor="e-h">Relative humidity</label><Num id="e-h" value={air.humidity ?? 0} k={100} unit="%" min={0} max={100} onCommit={(v) => patchEnv(env, { air: { humidity: v } })} />
          <label htmlFor="e-alt">Altitude</label><Num id="e-alt" value={air.altitude_m ?? undefined} unit="m" onCommit={(v) => patchEnv(env, { air: { altitude_m: v } })} />
          <div className="help">Density and viscosity follow from these values (ideal gas with humidity). With an altitude set, the standard atmosphere sets the pressure.</div>
        </div>
      </Section>
      <Section title="Wind">
        <div className="props">
          <label htmlFor="e-ws">Speed</label><Num id="e-ws" value={wind.speed ?? 0} k={3.6} unit="km/h" min={0} onCommit={(v) => patchEnv(env, { wind: { speed: v } })} />
          <label htmlFor="e-wd">Blowing from</label><Num id="e-wd" value={wind.from_deg ?? 0} unit="°" onCommit={(v) => patchEnv(env, { wind: { from_deg: v } })} />
          <div className="help">Measured clockwise from the nose seen from above: 0° is a headwind, 90° comes from the right. Aero runs combine it with the vehicle speed into an airspeed and yaw angle.</div>
        </div>
      </Section>
      <Section title="Ground">
        <div className="props">
          <label htmlFor="e-g">Ground</label>
          <select id="e-g" value={ground.type || "moving"} onChange={(e) => patchEnv(env, { ground: { type: e.target.value } })}>
            <option value="moving">Moving with the road (on-road)</option>
            <option value="static">Static (fixed-floor wind tunnel)</option>
          </select>
          <div className="help">A moving ground is what a car sees on the road; a static floor matches a wind tunnel without a rolling road.</div>
        </div>
      </Section>
    </>
  );
}

function EnvTools() {
  const env = useEnv();
  const ui = useEnvUi();
  const [busy, setBusy] = useState(false);
  return (
    <div className="group">
      <button className="btn small" disabled={!env || (env.instances.length < 2) || busy} title={env && env.instances.length < 2 ? "Needs two or more objects" : "Smallest distance between every pair of objects"}
        onClick={() => {
          setBusy(true);
          api.post<any>(`/environments/${env!.id}/interference`).then((r) => { ui.set({ interference: r }); openDock("clearance"); }).catch(errorToast).finally(() => setBusy(false));
        }}>
        <Icon name="ruler" size={14} />{busy ? "Checking" : "Check clearances"}
      </button>
    </div>
  );
}

function ClearanceTable() {
  const env = useEnv();
  const res = useEnvUi((s) => s.interference);
  if (!res) return <div className="pad hint">Check clearances from the toolbar to list the smallest gap between every pair of objects.</div>;
  const name = (id: string) => env?.instances.find((i) => i.id === id)?.name || id;
  return (
    <table className="data">
      <thead><tr><th>Object</th><th>Object</th><th className="num">Smallest gap</th><th>State</th></tr></thead>
      <tbody>
        {res.pairs.map((p) => (
          <tr key={p.a + p.b}>
            <td>{name(p.a)}</td><td>{name(p.b)}</td><td className="num">{fmt(p.distance * 1000, 4)} mm</td>
            <td>{p.distance <= 1e-6 ? <span className="badge critical"><Icon name="warn" size={12} />Touching or overlapping</span> : p.distance < 0.01 ? <span className="badge warning"><Icon name="warn" size={12} />Under 10 mm</span> : <span className="badge good"><Icon name="check" size={12} />Clear</span>}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export const environmentWs: WorkspaceDef = {
  id: "environment",
  label: "Environment",
  needsProject: true,
  Outline: EnvOutline,
  outlineTitle: "Environments",
  Inspector: EnvInspector,
  inspectorTitle: "Properties",
  Tools: EnvTools,
  Scene: EnvScene,
  docks: [{ id: "clearance", label: "Clearances", C: ClearanceTable }],
};
