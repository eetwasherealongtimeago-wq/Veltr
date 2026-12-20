import { useEffect, useMemo, useRef, useState } from "react";
import { create } from "zustand";
import { api, type Component, type Job, type Model } from "../api";
import { errorToast, useStore } from "../store";
import { useFetch } from "../hooks";
import { useModelMeshes } from "../viewport/content";
import { useScene, useVp } from "../viewport/Viewport";
import { Icon } from "../components/Icon";
import { Empty, Modal, Section } from "../components/ui";
import { fmt, when } from "../viz/format";
import type { WorkspaceDef } from "./types";

const ROLES = ["body", "wheel", "wing", "diffuser", "splitter", "underbody", "radiator", "brake", "battery", "glass", "ground"];
const UNITS: [string, string][] = [["", "From file (or guessed)"], ["mm", "Millimetres"], ["cm", "Centimetres"], ["m", "Metres"], ["in", "Inches"]];
const FORMATS = ".step,.stp,.iges,.igs,.brep,.stl,.obj,.ply,.off,.3mf";

const useModelUi = create<{ comp: string | null; set: (c: string | null) => void }>((set) => ({ comp: null, set: (comp) => set({ comp }) }));

export interface Materials { solids: Record<string, Mat>; fluids: Record<string, Mat> }
interface Mat { id: string; name: string; category?: string; density: number; E?: number; yield?: number; k?: number; source?: string; kind?: string }
let matPromise: Promise<Materials> | null = null;
export function useMaterials() {
  const [m, setM] = useState<Materials | null>(null);
  useEffect(() => {
    matPromise ||= api.get<Materials>("/materials");
    matPromise.then(setM).catch(() => (matPromise = null));
  }, []);
  return m;
}

export const modelVersion = (m: Model) => `${m.revision}:${JSON.stringify(m.transform || {})}`;

function useSelectedModel() {
  const project = useStore((s) => s.project);
  const mid = useStore((s) => s.sel.model);
  return mid ? project?.models[mid] : undefined;
}

function patchModel(m: Model, body: Partial<Model>) {
  return api.patch(`/entities/models/${m.id}`, body).catch(errorToast);
}

function patchComponent(m: Model, key: string, change: Partial<Component>) {
  return patchModel(m, { components: m.components.map((c) => (c.key === key ? { ...c, ...change } : c)) });
}

/** Watch an import job and select the model it creates. */
function trackImport(job: Job, onDone?: (mid: string) => void) {
  const unsub = useStore.subscribe((s) => {
    const j = s.jobs[job.id];
    if (!j || (j.status !== "done" && j.status !== "failed" && j.status !== "cancelled")) return;
    unsub();
    if (j.status === "done") {
      api.get<Job & { result?: { model: string } }>(`/jobs/${job.id}`).then((r) => {
        const mid = (r as any).result?.model;
        useStore.getState().refresh().then(() => mid && onDone?.(mid));
      });
    } else useStore.getState().toast(`Import failed: ${j.error || j.status}`, "error");
  });
}

function ImportDialog({ replace, onClose }: { replace?: Model; onClose: () => void }) {
  const [file, setFile] = useState<File | null>(null);
  const [name, setName] = useState("");
  const [unit, setUnit] = useState("");
  const [busy, setBusy] = useState(false);
  const select = useStore((s) => s.select);
  const go = () => {
    if (!file) return;
    setBusy(true);
    const fd = new FormData();
    fd.append("file", file);
    fd.append("name", name);
    fd.append("unit", unit);
    if (replace) fd.append("model_id", replace.id);
    api.form<{ job: Job }>("/models/import", fd)
      .then((r) => {
        useStore.getState().toast(`Importing ${file.name}`);
        trackImport(r.job, (mid) => select({ model: mid }));
        onClose();
      })
      .catch(errorToast)
      .finally(() => setBusy(false));
  };
  return (
    <Modal title={replace ? `Update geometry of ${replace.name}` : "Import geometry"} onClose={onClose} foot={
      <>
        <button className="btn" onClick={onClose}>Cancel</button>
        <button className="btn primary" disabled={!file || busy} onClick={go}>{replace ? "Import new revision" : "Import"}</button>
      </>
    }>
      <div className="props">
        <label htmlFor="imp-file">File</label>
        <input id="imp-file" type="file" accept={FORMATS} onChange={(e) => setFile(e.target.files?.[0] || null)} />
        {!replace && (
          <>
            <label htmlFor="imp-name">Name</label>
            <input id="imp-name" type="text" value={name} placeholder={file?.name.replace(/\.[^.]+$/, "") || "From the file name"} onChange={(e) => setName(e.target.value)} />
          </>
        )}
        <label htmlFor="imp-unit">Length unit</label>
        <select id="imp-unit" value={unit} onChange={(e) => setUnit(e.target.value)}>
          {UNITS.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
        </select>
        <div className="help">
          STEP and IGES keep the assembly structure, names and units. Mesh formats (STL, OBJ, PLY) carry no unit: check the
          dimensions after import.
          {replace && " Components are matched by name, so materials, roles and every setup that uses this model carry over."}
        </div>
      </div>
    </Modal>
  );
}

function ModelOutline() {
  const project = useStore((s) => s.project)!;
  const sel = useStore((s) => s.sel);
  const select = useStore((s) => s.select);
  const ui = useModelUi();
  const [importing, setImporting] = useState(false);
  const models = Object.values(project.models);
  return (
    <div className="tree">
      <div className="tree-group">
        <span className="spacer">Models</span>
        <button className="icon-btn" title="Import geometry" onClick={() => setImporting(true)}><Icon name="plus" /></button>
      </div>
      {!models.length && <div className="tree-empty">No models yet. Import STEP, IGES, STL or OBJ files exported from Fusion or other CAD.</div>}
      {models.map((m) => (
        <div key={m.id}>
          <button className="tree-item" aria-selected={sel.model === m.id && !ui.comp} onClick={() => { select({ model: m.id }); ui.set(null); }}>
            <span className="name">{m.name}</span>
            {m.stale && <Icon name="warn" size={12} title="Source file changed" />}
            <span className="meta">rev {m.revision}</span>
          </button>
          {sel.model === m.id && m.components.map((c) => (
            <div key={c.key} className="row" style={{ gap: 0 }}>
              <button className="tree-item sub" aria-selected={ui.comp === c.key} onClick={() => ui.set(c.key)}>
                <span className="name" style={{ color: c.visible === false ? "var(--ink-3)" : undefined }}>{c.name}</span>
                <span className="meta">{c.role}</span>
              </button>
              <button className="icon-btn" title={c.visible === false ? "Excluded: click to include in the view and in simulations" : "Included: click to hide and leave out of simulations"} onClick={() => patchComponent(m, c.key, { visible: c.visible === false })}>
                <Icon name={c.visible === false ? "eyeOff" : "eye"} size={14} />
              </button>
            </div>
          ))}
        </div>
      ))}
      {importing && <ImportDialog onClose={() => setImporting(false)} />}
    </div>
  );
}

function ModelScene() {
  const scene = useScene();
  const m = useSelectedModel();
  const comp = useModelUi((s) => s.comp);
  const items = useMemo(() => (m ? [{ mid: m.id, revision: modelVersion(m), prefix: m.id }] : []), [m]);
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
    const visible = new Map(m?.components.map((c) => [c.key, c.visible !== false]));
    scene.setMeshes("models", meshes.map((x) => ({ ...x, visible: visible.get(x.id.split(":")[1]) ?? x.visible })));
    if (m && fitted.current !== m.id) {
      scene.fit("iso");
      fitted.current = m.id;
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [scene, meshes, m?.components]);
  useEffect(() => scene?.setSelected(comp && m ? [`${m.id}:${comp}`] : []), [scene, comp, m]);
  useEffect(() => {
    useVp.getState().set({
      empty: !m ? { title: "No model selected", text: "Import geometry from the outline, or open an example project." } : error ? { title: "Geometry could not be loaded", text: error } : null,
    });
  }, [m, error]);
  return null;
}

function Vec3Input({ value, onCommit, k = 1, step = "any", label }: { value: number[]; onCommit: (v: number[]) => void; k?: number; step?: string; label: string }) {
  const [t, setT] = useState(value.map((x) => String(+(x * k).toPrecision(6))));
  useEffect(() => setT(value.map((x) => String(+(x * k).toPrecision(6)))), [value, k]);
  const commit = () => {
    const v = t.map((s) => parseFloat(s) / k);
    if (v.some((x) => !Number.isFinite(x))) return setT(value.map((x) => String(x * k)));
    if (v.some((x, i) => Math.abs(x - value[i]) > 1e-12)) onCommit(v);
  };
  return (
    <div className="vec3" role="group" aria-label={label}>
      {["x", "y", "z"].map((a, i) => (
        <input key={a} type="number" step={step} aria-label={`${label} ${a}`} title={a} value={t[i]}
          onChange={(e) => setT(t.map((s, j) => (j === i ? e.target.value : s)))} onBlur={commit} onKeyDown={(e) => e.key === "Enter" && commit()} />
      ))}
    </div>
  );
}

interface Inspect {
  extents: number[];
  bounds: number[][];
  total_mass: number | null;
  center_of_mass: number[] | null;
  import: { summary: { format: string; source_unit: string; unit_guessed: boolean; has_brep: boolean; warnings: string[] } };
  components: { key: string; name: string; topology: { watertight: boolean; faces: number; issues: string[]; boundary_edges: number; nonmanifold_edges: number }; mass_properties: { mass: number; volume: number; center_of_mass: number[]; principal_moments: number[] } | null; density_from: string | null; area: number }[];
}

function ComponentInspector({ m, c, info }: { m: Model; c: Component; info?: Inspect["components"][0] }) {
  const mats = useMaterials();
  const groups = useMemo(() => {
    const g = new Map<string, Mat[]>();
    for (const x of Object.values(mats?.solids || {})) {
      if (!g.has(x.category || "Other")) g.set(x.category || "Other", []);
      g.get(x.category || "Other")!.push(x);
    }
    return [...g.entries()];
  }, [mats]);
  const mat = c.material ? mats?.solids[c.material] : undefined;
  return (
    <>
      <Section title="Component">
        <div className="props">
          <span className="k">Name</span><span className="v">{c.name}</span>
          <label htmlFor="c-role">Role</label>
          <select id="c-role" value={c.role || "body"} onChange={(e) => patchComponent(m, c.key, { role: e.target.value })}>
            {ROLES.map((r) => <option key={r} value={r}>{r}</option>)}
          </select>
          <div className="help">Roles drive defaults: wheels rotate in aero runs, glass renders transparent, the ground is excluded from forces.</div>
          <label htmlFor="c-mat">Material</label>
          <select id="c-mat" value={c.material || ""} onChange={(e) => patchComponent(m, c.key, { material: e.target.value || null })}>
            <option value="">Not assigned</option>
            {groups.map(([g, list]) => (
              <optgroup key={g} label={g}>{list.map((x) => <option key={x.id} value={x.id}>{x.name}</option>)}</optgroup>
            ))}
          </select>
          <label htmlFor="c-vis">Include</label>
          <input id="c-vis" type="checkbox" checked={c.visible !== false} onChange={(e) => patchComponent(m, c.key, { visible: e.target.checked })} />
          <div className="help">Excluded components are hidden and left out of every simulation that uses this model.</div>
        </div>
      </Section>
      {mat && (
        <Section title="Material properties">
          <div className="props">
            <span className="k">Density</span><span className="v">{fmt(mat.density, 4)} kg/m³</span>
            {mat.E != null && <><span className="k">Young's modulus</span><span className="v">{fmt(mat.E / 1e9, 4)} GPa</span></>}
            {mat.yield != null && <><span className="k">Yield strength</span><span className="v">{fmt(mat.yield / 1e6, 4)} MPa</span></>}
            {mat.k != null && <><span className="k">Conductivity</span><span className="v">{fmt(mat.k, 3)} W/m·K</span></>}
            {mat.source && <div className="help">Source: {mat.source}. Use supplier data for final design work.</div>}
          </div>
        </Section>
      )}
      {info && (
        <Section title="Geometry">
          <div className="props">
            <span className="k">Faces</span><span className="v">{info.topology.faces.toLocaleString()}</span>
            <span className="k">Surface area</span><span className="v">{fmt(info.area, 4)} m²</span>
            <span className="k">Closed solid</span>
            <span className="v">{info.topology.watertight ? <span className="badge good"><Icon name="check" size={12} />Watertight</span> : <span className="badge warning"><Icon name="warn" size={12} />Open surface</span>}</span>
            {info.mass_properties && (
              <>
                <span className="k">Volume</span><span className="v">{fmt(info.mass_properties.volume * 1e6, 4)} cm³</span>
                <span className="k">Mass</span><span className="v">{info.density_from ? `${fmt(info.mass_properties.mass, 4)} kg` : "Assign a material"}</span>
                <span className="k">Centre of mass</span><span className="v">{info.mass_properties.center_of_mass.map((x) => (x * 1000).toFixed(1)).join(", ")} mm</span>
              </>
            )}
            {info.topology.issues.length > 0 && <div className="help err">{info.topology.issues.join("; ")}</div>}
            {!info.topology.watertight && <div className="help">Open surfaces can be used for aerodynamics after automatic repair, but not for solid stress or heat analysis.</div>}
          </div>
        </Section>
      )}
    </>
  );
}

function SectionProps({ m }: { m: Model }) {
  const sec = useVp((s) => s.section);
  const [res, setRes] = useState<{ key: string; properties: { area: number; perimeter: number; centroid: number[]; loops: number } }[] | null>(null);
  useEffect(() => setRes(null), [sec.axis, sec.pos, m.id]);
  if (sec.axis === null) return <div className="hint">Turn on a section plane in the toolbar to measure cross-section area and centroid.</div>;
  const normal = [0, 0, 0];
  normal[sec.axis] = 1;
  const origin = [0, 0, 0];
  origin[sec.axis] = sec.pos;
  return (
    <div className="stack" style={{ gap: 6 }}>
      <button className="btn small" style={{ alignSelf: "flex-start" }} onClick={() => api.post<{ sections: any[] }>(`/models/${m.id}/section`, { origin, normal }).then((r) => setRes(r.sections)).catch(errorToast)}>
        Measure section at {"xyz"[sec.axis]} = {fmt(sec.pos * 1000, 4)} mm
      </button>
      {res && !res.length && <div className="hint">The plane does not cut the model.</div>}
      {res && res.length > 0 && (
        <table className="data">
          <thead><tr><th>Component</th><th className="num">Area mm²</th><th className="num">Perimeter mm</th></tr></thead>
          <tbody>
            {res.map((r) => (
              <tr key={r.key}><td>{m.components.find((c) => c.key === r.key)?.name || r.key}</td><td className="num">{fmt(r.properties.area * 1e6, 5)}</td><td className="num">{fmt(r.properties.perimeter * 1000, 5)}</td></tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
}

function ModelInspector() {
  const m = useSelectedModel();
  const comp = useModelUi((s) => s.comp);
  const [replace, setReplace] = useState(false);
  const [name, setName] = useState("");
  const inspect = useFetch<Inspect>(m ? `/models/${m.id}/inspect` : null, [m?.revision, JSON.stringify(m?.components.map((c) => c.material))]);
  useEffect(() => setName(m?.name || ""), [m?.name]);
  if (!m) return <Empty title="No model selected">Select or import a model in the outline.</Empty>;
  const c = comp ? m.components.find((x) => x.key === comp) : undefined;
  if (c) return <ComponentInspector m={m} c={c} info={inspect.data?.components.find((x) => x.key === c.key)} />;
  const t = m.transform || { translate: [0, 0, 0], rotate_deg: [0, 0, 0], scale: 1 };
  const d = inspect.data;
  const imp = d?.import.summary;
  return (
    <>
      <Section title="Model">
        <div className="props">
          <label htmlFor="m-name">Name</label>
          <input id="m-name" type="text" value={name} onChange={(e) => setName(e.target.value)} onBlur={() => name.trim() && name !== m.name && patchModel(m, { name: name.trim() })} />
          <span className="k">Source</span><span className="v" title={m.source?.original_name}>{m.history?.[m.history.length - 1]?.file || m.source?.original_name || "unknown"}</span>
          {imp && <><span className="k">Format</span><span className="v">{imp.format}{imp.has_brep ? " (exact geometry)" : ""}</span></>}
          {imp && <><span className="k">File unit</span><span className="v">{imp.source_unit}{imp.unit_guessed && <span className="badge warning" style={{ marginLeft: 6 }}><Icon name="warn" size={12} />Guessed</span>}</span></>}
          <span className="k">Revision</span><span className="v">{m.revision}</span>
        </div>
        <div className="row" style={{ marginTop: 8 }}>
          <button className="btn small" onClick={() => setReplace(true)}><Icon name="refresh" size={12} />Update geometry</button>
        </div>
        {imp?.unit_guessed && <div className="callout warning" style={{ marginTop: 8 }}>The file has no unit, so it was guessed from the size. Check the dimensions below and re-import with the right unit if they are wrong.</div>}
        {imp?.warnings?.map((w) => <div key={w} className="callout warning" style={{ marginTop: 6 }}>{w}</div>)}
      </Section>
      <Section title="Dimensions">
        {!d ? <div className="hint">{inspect.error || "Measuring"}</div> : (
          <div className="props">
            <span className="k">Length (x)</span><span className="v">{fmt(d.extents[0] * 1000, 5)} mm</span>
            <span className="k">Width (y)</span><span className="v">{fmt(d.extents[1] * 1000, 5)} mm</span>
            <span className="k">Height (z)</span><span className="v">{fmt(d.extents[2] * 1000, 5)} mm</span>
            <span className="k">Lowest point</span><span className="v">z = {fmt(d.bounds[0][2] * 1000, 4)} mm</span>
            <span className="k">Mass</span><span className="v" title="Each closed component counts as solid material. A body modelled as a closed shell (such as a car body) is far heavier here than the real part.">{d.total_mass ? `${fmt(d.total_mass, 4)} kg (solid)` : "Assign materials to closed components"}</span>
            {d.center_of_mass && <><span className="k">Centre of mass</span><span className="v">{d.center_of_mass.map((x) => (x * 1000).toFixed(1)).join(", ")} mm</span></>}
          </div>
        )}
      </Section>
      <Section title="Placement">
        <div className="props">
          <span className="k">Translate (mm)</span>
          <Vec3Input label="Translate" k={1000} value={t.translate} onCommit={(v) => patchModel(m, { transform: { ...t, translate: v as any } })} />
          <span className="k">Rotate (deg)</span>
          <Vec3Input label="Rotate" value={t.rotate_deg} onCommit={(v) => patchModel(m, { transform: { ...t, rotate_deg: v as any } })} />
          <label htmlFor="m-scale">Scale</label>
          <input id="m-scale" type="number" step="any" defaultValue={t.scale} key={t.scale} onBlur={(e) => +e.target.value > 0 && +e.target.value !== t.scale && patchModel(m, { transform: { ...t, scale: +e.target.value } })} />
          <div className="help">Vehicle frame: x points rearward from the nose, y to the driver's right, z up, with the ground at z = 0.</div>
        </div>
      </Section>
      <Section title="Cross-section" open={false}>
        <SectionProps m={m} />
      </Section>
      {replace && <ImportDialog replace={m} onClose={() => setReplace(false)} />}
    </>
  );
}

function ComponentsTable() {
  const m = useSelectedModel();
  const ui = useModelUi();
  const inspect = useFetch<Inspect>(m ? `/models/${m.id}/inspect` : null, [m?.revision, JSON.stringify(m?.components.map((c) => c.material))]);
  if (!m) return <div className="pad hint">No model selected.</div>;
  const info = new Map(inspect.data?.components.map((c) => [c.key, c]));
  return (
    <table className="data">
      <thead>
        <tr><th>Component</th><th>Role</th><th>Material</th><th className="num">Faces</th><th>Closed</th><th className="num">Mass kg</th><th className="num">Area m²</th></tr>
      </thead>
      <tbody>
        {m.components.map((c) => {
          const i = info.get(c.key);
          return (
            <tr key={c.key} aria-selected={ui.comp === c.key} onClick={() => ui.set(c.key)} style={{ cursor: "pointer" }}>
              <td>{c.name}</td><td>{c.role}</td><td>{c.material || <span className="hint">none</span>}</td>
              <td className="num">{(c.faces ?? i?.topology.faces ?? 0).toLocaleString()}</td>
              <td>{i ? (i.topology.watertight ? "yes" : <span className="badge warning"><Icon name="warn" size={12} />open</span>) : ""}</td>
              <td className="num">{i?.mass_properties && i.density_from ? fmt(i.mass_properties.mass, 4) : ""}</td>
              <td className="num">{i ? fmt(i.area, 4) : ""}</td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

function RevisionsTable() {
  const m = useSelectedModel();
  if (!m) return <div className="pad hint">No model selected.</div>;
  return (
    <table className="data">
      <thead><tr><th className="num">Revision</th><th>File</th><th>Imported</th><th>Changes</th></tr></thead>
      <tbody>
        {[...(m.history || [])].reverse().map((h) => (
          <tr key={h.revision}>
            <td className="num">{h.revision}</td><td>{h.file}</td><td>{when(h.time)}</td>
            <td style={{ whiteSpace: "normal" }}>{h.changes ? summarizeChanges(h.changes) : h.note || "First import"}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function summarizeChanges(ch: any): string {
  if (typeof ch !== "object" || !ch) return String(ch);
  const parts: string[] = [];
  for (const [k, v] of Object.entries(ch)) {
    if (Array.isArray(v) && v.length) parts.push(`${k}: ${v.map((x: any) => (typeof x === "string" ? x : x.name || x.key)).join(", ")}`);
  }
  return parts.join("; ") || "Geometry updated";
}

export const modelWs: WorkspaceDef = {
  id: "model",
  label: "Model",
  needsProject: true,
  Outline: ModelOutline,
  outlineTitle: "Models",
  Inspector: ModelInspector,
  inspectorTitle: "Properties",
  Scene: ModelScene,
  docks: [
    { id: "components", label: "Components", C: ComponentsTable },
    { id: "revisions", label: "Revisions", C: RevisionsTable },
  ],
};
