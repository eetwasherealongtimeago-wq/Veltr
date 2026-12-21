import { useEffect, useMemo, useRef, useState } from "react";
import { create } from "zustand";
import { api, type Component, type Job, type Model } from "../api";
import { errorToast, useStore } from "../store";
import { useFetch } from "../hooks";
import { useModelMeshes } from "../viewport/content";
import { useScene, useVp } from "../viewport/Viewport";
import { Icon } from "../components/Icon";
import { DeleteButton, Empty, Modal, Section } from "../components/ui";
import { fmt, when } from "../viz/format";
import { CopyStats, type StatRow } from "../components/CopyStats";
import { AssemblyInspector, AssemblyList, AssignControl } from "./Components";
import type { WorkspaceDef } from "./types";

const ROLES = ["body", "wheel", "wing", "diffuser", "splitter", "underbody", "radiator", "brake", "battery", "glass", "ground"];
const UNITS: [string, string][] = [["", "From file (or guessed)"], ["mm", "Millimetres"], ["cm", "Centimetres"], ["m", "Metres"], ["in", "Inches"]];
const FORMATS = ".step,.stp,.iges,.igs,.brep,.stl,.obj,.ply,.off,.3mf,.gltf,.glb";
const SPLITS: [string, string][] = [
  ["auto", "Separate the bodies when the file is one mesh"],
  ["all", "Separate every part into its bodies"],
  ["none", "Keep the parts as they are in the file"],
];

type Part = Component & { group?: string | null; wheel?: string | null; parent?: string | null; bbox?: number[][]; auto_name?: boolean };

interface WheelMember { ref: [string, string | null]; name?: string; role: string; main: boolean }
interface FoundWheel { pos: string; center: number[]; radius: number; width: number; axis: string; members: WheelMember[] }
export interface WheelResult {
  found: boolean;
  message: string;
  wheels: FoundWheel[];
  frame?: { axle_axis: string; up_axis: string; long_axis: string; oriented: boolean; rotation: number[][]; flipped: boolean };
  measure?: {
    wheelbase?: number; track_front?: number | null; track_rear?: number | null; radius_front?: number; radius_rear?: number;
    length: number; width: number; height: number; wheels: number; axles: number;
  };
  needs_split?: string[];
  needs_split_names?: string[];
}

interface ModelUi {
  /** Selected part keys (empty: the model itself). */
  sel: string[];
  anchor: string | null;
  /** View only: show just the selected parts. */
  isolate: boolean;
  closed: Record<string, boolean>;
  filter: string;
  wheels: WheelResult | null;
  /** Open vehicle component (its settings replace the part inspector). */
  asm: string | null;
  set: (p: Partial<ModelUi>) => void;
  pick: (key: string, mode: "one" | "toggle" | "range", order: string[]) => void;
}

const useModelUi = create<ModelUi>((set, get) => ({
  sel: [],
  anchor: null,
  isolate: false,
  closed: {},
  filter: "",
  wheels: null,
  asm: null,
  set: (p) => set(p),
  pick: (key, mode, order) => {
    const { sel, anchor } = get();
    if (mode === "toggle") return set({ sel: sel.includes(key) ? sel.filter((k) => k !== key) : [...sel, key], anchor: key, asm: null });
    if (mode === "range" && anchor && order.includes(anchor)) {
      const [a, b] = [order.indexOf(anchor), order.indexOf(key)].sort((x, y) => x - y);
      return set({ sel: order.slice(a, b + 1), asm: null });
    }
    set({ sel: [key], anchor: key, asm: null });
  },
}));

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

function patchParts(m: Model, keys: string[], patch: Partial<Part>) {
  return api.post(`/models/${m.id}/components`, { keys, patch }).catch(errorToast);
}

/** Split, merge or delete parts: the server writes a new revision, so every edit can be undone from Revisions. */
function editParts(m: Model, ops: { op: string; keys: string[]; name?: string }[], done?: string) {
  return api.post<Model>(`/models/${m.id}/parts`, { ops }).then((r) => {
    useModelUi.getState().set({ sel: [], anchor: null, wheels: null });
    const before = m.components.length;
    const after = r.components.length;
    useStore.getState().toast(done || (after === before ? "No change" : `${after} parts (was ${before})`));
    return r;
  });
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
  const [split, setSplit] = useState<string>(replace?.import_options?.split || "auto");
  const [busy, setBusy] = useState(false);
  const select = useStore((s) => s.select);
  const go = () => {
    if (!file) return;
    setBusy(true);
    const fd = new FormData();
    fd.append("file", file);
    fd.append("name", name);
    fd.append("unit", unit);
    fd.append("split", split);
    if (replace) fd.append("model_id", replace.id);
    api.form<{ job: Job }>("/models/import", fd)
      .then((r) => {
        useStore.getState().toast(`Importing ${file.name}`);
        trackImport(r.job, (mid) => {
          select({ model: mid });
          useModelUi.getState().set({ sel: [], wheels: null });
        });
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
        <label htmlFor="imp-split">Parts</label>
        <select id="imp-split" value={split} onChange={(e) => setSplit(e.target.value)}>
          {SPLITS.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
        </select>
        <div className="help">
          STEP and IGES keep the assembly structure, names and units, and every solid becomes a part. A mesh export of a whole car
          (one STL, or an OBJ without groups) is separated into its bodies, so wheels, panels and lights can be inspected and
          assigned one by one. Mesh formats (STL, OBJ, PLY) carry no unit: check the dimensions after import.
          {replace && " Parts are matched by name and position, so materials, roles, wheel assignments and your part edits carry over."}
        </div>
      </div>
    </Modal>
  );
}

// ------------------------------------------------------------------ outline
interface Row { kind: "group"; name: string; parts: Part[] }

function partRows(parts: Part[], filter: string, asm: Record<string, { name: string }>): (Row | Part)[] {
  const f = filter.trim().toLowerCase();
  const groupOf = (c: Part) => (c.assembly && asm[c.assembly] ? asm[c.assembly].name : c.group || "");
  const match = (c: Part) => !f || c.name.toLowerCase().includes(f) || (c.role || "").includes(f) || groupOf(c).toLowerCase().includes(f);
  const groups = new Map<string, Part[]>();
  const loose: Part[] = [];
  for (const c of parts) {
    if (!match(c)) continue;
    const g = groupOf(c);
    if (g) {
      if (!groups.has(g)) groups.set(g, []);
      groups.get(g)!.push(c);
    } else loose.push(c);
  }
  const out: (Row | Part)[] = [];
  for (const [name, ps] of [...groups.entries()].sort((a, b) => a[0].localeCompare(b[0], undefined, { numeric: true }))) out.push({ kind: "group", name, parts: ps });
  out.push(...loose);
  return out;
}

function PartsTree({ m }: { m: Model }) {
  const ui = useModelUi();
  const parts = m.components as Part[];
  const asm = (m.assemblies || {}) as Record<string, { name: string }>;
  const rows = useMemo(() => partRows(parts, ui.filter, asm), [parts, ui.filter, asm]);
  const order = useMemo(() => {
    const o: string[] = [];
    for (const r of rows) {
      if ("kind" in r) { if (!ui.closed[r.name]) o.push(...r.parts.map((p) => p.key)); }
      else o.push(r.key);
    }
    return o;
  }, [rows, ui.closed]);
  const click = (e: React.MouseEvent, key: string) => ui.pick(key, e.shiftKey ? "range" : e.ctrlKey || e.metaKey ? "toggle" : "one", order);
  const item = (c: Part, depth: number) => (
    <div key={c.key} className="row" style={{ gap: 0 }}>
      <button className="tree-item sub" style={{ paddingLeft: 18 + depth * 14 }} aria-selected={ui.sel.includes(c.key)} onClick={(e) => click(e, c.key)} title={c.name}>
        <span className="name" style={{ color: c.visible === false ? "var(--ink-3)" : undefined }}>{c.name}</span>
        <span className="meta">{c.role}</span>
      </button>
      <button className="icon-btn" aria-label={c.visible === false ? `Include ${c.name}` : `Exclude ${c.name}`}
        title={c.visible === false ? "Excluded: click to include in the view and in simulations" : "Included: click to hide and leave out of simulations"}
        onClick={() => patchParts(m, [c.key], { visible: c.visible === false })}>
        <Icon name={c.visible === false ? "eyeOff" : "eye"} size={14} />
      </button>
    </div>
  );
  return (
    <>
      {parts.length > 10 && (
        <div style={{ padding: "4px 8px 4px 18px" }}>
          <input type="search" aria-label="Filter parts" placeholder={`Filter ${parts.length} parts`} value={ui.filter}
            onChange={(e) => ui.set({ filter: e.target.value })} style={{ width: "100%" }} />
        </div>
      )}
      {rows.map((r) => {
        if (!("kind" in r)) return item(r, 1);
        const open = !ui.closed[r.name];
        const allOff = r.parts.every((p) => p.visible === false);
        const keys = r.parts.map((p) => p.key);
        const allSel = keys.every((k) => ui.sel.includes(k));
        return (
          <div key={`g:${r.name}`}>
            <div className="row" style={{ gap: 0 }}>
              <button className="tree-item sub" aria-expanded={open} aria-selected={allSel}
                onClick={(e) => (e.ctrlKey || e.metaKey ? ui.set({ sel: [...new Set([...ui.sel, ...keys])], asm: null }) : ui.set({ sel: keys, anchor: keys[0], asm: null }))}>
                <span role="button" aria-label={open ? `Collapse ${r.name}` : `Expand ${r.name}`} style={{ display: "inline-flex", marginLeft: -16 }}
                  onClick={(e) => { e.stopPropagation(); ui.set({ closed: { ...ui.closed, [r.name]: open } }); }}>
                  <Icon name={open ? "chevronDown" : "chevronRight"} size={12} />
                </span>
                <span className="name">{r.name}</span>
                <span className="meta">{r.parts.length}</span>
              </button>
              <button className="icon-btn" aria-label={allOff ? `Include ${r.name}` : `Exclude ${r.name}`} title={allOff ? "Include the group" : "Exclude the group"}
                onClick={() => patchParts(m, keys, { visible: allOff })}>
                <Icon name={allOff ? "eyeOff" : "eye"} size={14} />
              </button>
            </div>
            {open && r.parts.map((c) => item(c, 2))}
          </div>
        );
      })}
      {ui.filter && !rows.length && <div className="tree-empty">No part matches "{ui.filter}".</div>}
    </>
  );
}

function ModelOutline() {
  const project = useStore((s) => s.project)!;
  const sel = useStore((s) => s.sel);
  const select = useStore((s) => s.select);
  const ui = useModelUi();
  const [importing, setImporting] = useState(false);
  const models = Object.values(project.models);
  useEffect(() => {
    // Escape clears the part selection (back to the model's properties), unless typing or in a dialog
    const key = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement | null;
      if (e.key !== "Escape" || document.querySelector(".modal") || (t && /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName))) return;
      const s = useModelUi.getState();
      if (s.sel.length || s.asm) s.set({ sel: [], anchor: null, asm: null });
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, []);
  return (
    <div className="tree">
      <div className="tree-group">
        <span className="spacer">Models</span>
        <button className="icon-btn" title="Import geometry" aria-label="Import geometry" onClick={() => setImporting(true)}><Icon name="plus" /></button>
      </div>
      {!models.length && <div className="tree-empty">No models yet. Import STEP, IGES, STL, OBJ, 3MF or glTF files exported from Fusion or other CAD.</div>}
      {models.map((m) => (
        <div key={m.id}>
          <button className="tree-item" aria-selected={sel.model === m.id && !ui.sel.length}
            onClick={() => { if (sel.model !== m.id) ui.set({ wheels: null, filter: "" }); select({ model: m.id }); ui.set({ sel: [], anchor: null }); }}>
            <span className="name">{m.name}</span>
            {m.stale && <Icon name="warn" size={12} title="Source file changed" />}
            <span className="meta">{m.components.length} part{m.components.length === 1 ? "" : "s"}</span>
          </button>
          {sel.model === m.id && <PartsTree m={m} />}
        </div>
      ))}
      {importing && <ImportDialog onClose={() => setImporting(false)} />}
    </div>
  );
}

// ------------------------------------------------------------------ viewport
function ModelScene() {
  const scene = useScene();
  const m = useSelectedModel();
  const sel = useModelUi((s) => s.sel);
  const isolate = useModelUi((s) => s.isolate);
  const wheels = useModelUi((s) => s.wheels);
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
    if (!scene || !meshes || !m) return;
    const byKey = new Map(m.components.map((c) => [c.key, c as Part]));
    const keyOf = (id: string) => id.slice(m.id.length + 1);
    scene.setMeshes("models", meshes.map((x) => {
      const c = byKey.get(keyOf(x.id));
      return { ...x, role: c?.role ?? x.role, visible: c ? c.visible !== false : x.visible };
    }));
    if (fitted.current !== m.id) {
      scene.fit("iso");
      fitted.current = m.id;
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [scene, meshes, m?.components]);
  useEffect(() => {
    if (!scene || !meshes || !m) return;
    const byKey = new Map(m.components.map((c) => [c.key, c]));
    const show = new Set(sel);
    for (const x of meshes) {
      const key = x.id.slice(m.id.length + 1);
      const inc = byKey.get(key)?.visible !== false;
      scene.setVisible(x.id, isolate && sel.length ? show.has(key) : inc);
    }
  }, [scene, meshes, m, sel, isolate]);
  useEffect(() => scene?.setSelected(m ? sel.map((k) => `${m.id}:${k}`) : []), [scene, sel, m]);
  useEffect(() => {
    if (!scene) return;
    const ws = wheels?.found ? wheels.wheels : [];
    scene.setRings(ws.map((w) => ({ center: w.center, axis: w.axis, radius: w.radius })));
    const up = wheels?.frame ? "xyz".indexOf(wheels.frame.up_axis.slice(1)) : 2;
    const sgn = wheels?.frame?.up_axis.startsWith("-") ? -1 : 1;
    useVp.getState().set({ tags: ws.map((w) => { const p = [...w.center]; p[up] += sgn * w.radius * 1.25; return { point: p, text: w.pos }; }) });
    return () => {
      scene.setRings([]);
      useVp.getState().set({ tags: [] });
    };
  }, [scene, wheels]);
  useEffect(() => {
    if (!m) return;
    useVp.getState().set({
      onPick: (hit, e) => {
        const ui = useModelUi.getState();
        if (!hit || !hit.meshId.startsWith(`${m.id}:`)) {
          if (!e.ctrl && !e.shift) ui.set({ sel: [], anchor: null });
          return;
        }
        const key = hit.meshId.slice(m.id.length + 1);
        ui.pick(key, e.ctrl || e.shift ? "toggle" : "one", []);
      },
    });
    return () => useVp.getState().set({ onPick: null });
  }, [m?.id]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    useVp.getState().set({
      empty: !m ? { title: "No model selected", text: "Import geometry from the outline, or open an example project." } : error ? { title: "Geometry could not be loaded", text: error } : null,
    });
  }, [m, error]);
  return null;
}

// ------------------------------------------------------------------ inspector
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
  import: { summary: { format: string; source_unit: string; unit_guessed: boolean; has_brep: boolean; warnings: string[]; notes?: string[] } };
  components: { key: string; name: string; topology: { watertight: boolean; faces: number; issues: { text: string }[] | string[]; boundary_edges: number; nonmanifold_edges: number }; mass_properties: { mass: number; volume: number; center_of_mass: number[]; principal_moments: number[] } | null; density_from: string | null; area: number; bounds: number[][] }[];
}

function useInspect(m?: Model) {
  return useFetch<Inspect>(m ? `/models/${m.id}/inspect` : null, [m?.revision, JSON.stringify(m?.transform), JSON.stringify(m?.components.map((c) => c.material))]);
}

function MaterialSelect({ id, value, onChange, mixed }: { id: string; value: string; onChange: (v: string | null) => void; mixed?: boolean }) {
  const mats = useMaterials();
  const groups = useMemo(() => {
    const g = new Map<string, Mat[]>();
    for (const x of Object.values(mats?.solids || {})) {
      if (!g.has(x.category || "Other")) g.set(x.category || "Other", []);
      g.get(x.category || "Other")!.push(x);
    }
    return [...g.entries()];
  }, [mats]);
  return (
    <select id={id} value={mixed ? "__mixed" : value} onChange={(e) => e.target.value !== "__mixed" && onChange(e.target.value || null)}>
      {mixed && <option value="__mixed">Mixed</option>}
      <option value="">Not assigned</option>
      {groups.map(([g, list]) => (
        <optgroup key={g} label={g}>{list.map((x) => <option key={x.id} value={x.id}>{x.name}</option>)}</optgroup>
      ))}
    </select>
  );
}

function GroupInput({ m, keys, value }: { m: Model; keys: string[]; value: string }) {
  const [g, setG] = useState(value);
  useEffect(() => setG(value), [value]);
  const groups = useMemo(() => [...new Set((m.components as Part[]).map((c) => c.group).filter(Boolean))] as string[], [m.components]);
  const commit = () => g.trim() !== value && patchParts(m, keys, { group: g.trim() || null });
  return (
    <>
      <input id="c-group" type="text" list="c-groups" value={g} placeholder="None" onChange={(e) => setG(e.target.value)} onBlur={commit} onKeyDown={(e) => e.key === "Enter" && commit()} />
      <datalist id="c-groups">{groups.map((x) => <option key={x} value={x} />)}</datalist>
    </>
  );
}

function partStatRows(m: Model, info: Inspect["components"][0], c?: Part): StatRow[] {
  const sec = c?.name || info.name;
  const mp = info.mass_properties;
  const size = info.bounds ? info.bounds[1].map((h, i) => +((h - info.bounds[0][i]) * 1000).toFixed(2)) : undefined;
  const asm = c?.assembly ? (m.assemblies || {})[c.assembly]?.name : undefined;
  return [
    [sec, "Role", c?.role], [sec, "Vehicle component", asm], [sec, "Material", c?.material || "not assigned"],
    [sec, "Faces", info.topology.faces], [sec, "Size (x, y, z)", size, "mm"], [sec, "Surface area", info.area, "m²"],
    [sec, "Closed solid", info.topology.watertight],
    [sec, "Volume", mp ? mp.volume * 1e6 : undefined, "cm³"],
    [sec, "Mass", mp && info.density_from ? mp.mass : undefined, "kg", info.density_from ? `density of ${info.density_from}` : ""],
    [sec, "Centre of mass", mp ? mp.center_of_mass.map((x) => +(x * 1000).toFixed(2)) : undefined, "mm"],
    [sec, "Principal moments", mp && info.density_from ? mp.principal_moments : undefined, "kg·m²"],
  ];
}

function modelStatRows(m: Model, d: Inspect): StatRow[] {
  const sec = "Model";
  const rows: StatRow[] = [
    [sec, "Name", m.name], [sec, "Source file", m.source?.original_name], [sec, "Format", d.import.summary.format],
    [sec, "Parts", m.components.length], [sec, "Revision", m.revision],
    [sec, "Length (x)", d.extents[0] * 1000, "mm"], [sec, "Width (y)", d.extents[1] * 1000, "mm"], [sec, "Height (z)", d.extents[2] * 1000, "mm"],
    [sec, "Mass (closed parts with a material, as solids)", d.total_mass ?? undefined, "kg"],
    [sec, "Centre of mass", d.center_of_mass ? d.center_of_mass.map((x) => +(x * 1000).toFixed(2)) : undefined, "mm"],
  ];
  for (const info of d.components) rows.push(...partStatRows(m, info, m.components.find((c) => c.key === info.key) as Part | undefined));
  return rows;
}

function issueText(i: { text: string } | string) {
  return typeof i === "string" ? i : i.text;
}

function PartInspector({ m, c, info }: { m: Model; c: Part; info?: Inspect["components"][0] }) {
  const mats = useMaterials();
  const ui = useModelUi();
  const [name, setName] = useState(c.name);
  useEffect(() => setName(c.name), [c.name]);
  const mat = c.material ? mats?.solids[c.material] : undefined;
  const rename = () => name.trim() && name.trim() !== c.name && patchParts(m, [c.key], { name: name.trim() });
  return (
    <>
      <Section title="Part">
        <div className="props">
          <label htmlFor="c-name">Name</label>
          <input id="c-name" type="text" value={name} onChange={(e) => setName(e.target.value)} onBlur={rename} onKeyDown={(e) => e.key === "Enter" && rename()} />
          <label htmlFor="c-role">Role</label>
          <select id="c-role" value={c.role || "body"} onChange={(e) => patchParts(m, [c.key], { role: e.target.value })}>
            {ROLES.map((r) => <option key={r} value={r}>{r}</option>)}
          </select>
          <div className="help">Roles drive defaults: wheels rotate in aero runs, radiators become porous zones, glass renders transparent, the ground is excluded from forces.</div>
          {c.wheel && <><span className="k">Wheel position</span><span className="v">{c.wheel}</span></>}
          <label htmlFor="c-mat">Material</label>
          <MaterialSelect id="c-mat" value={c.material || ""} onChange={(v) => patchParts(m, [c.key], { material: v })} />
          <label htmlFor="c-group">Group</label>
          <GroupInput m={m} keys={[c.key]} value={c.group || ""} />
          <label htmlFor="c-vis">Include</label>
          <input id="c-vis" type="checkbox" checked={c.visible !== false} onChange={(e) => patchParts(m, [c.key], { visible: e.target.checked })} />
          <div className="help">Excluded parts are hidden and left out of every simulation that uses this model.</div>
          {c.parent && <><span className="k">In assembly</span><span className="v" title={c.parent}>{c.parent}</span></>}
        </div>
        <div className="row wrap" style={{ marginTop: 8, gap: 6 }}>
          <button className="btn small" aria-pressed={ui.isolate} onClick={() => ui.set({ isolate: !ui.isolate })} title="Show only the selected parts (view only)">
            <Icon name="isolate" size={12} />{ui.isolate ? "Show all" : "Isolate"}
          </button>
          <button className="btn small" onClick={() => editParts(m, [{ op: "split", keys: [c.key] }]).catch(errorToast)} title="Separate the bodies (unconnected shells) inside this part">
            <Icon name="split" size={12} />Split into bodies
          </button>
          <DeleteButton what="part" name={c.name} onConfirm={() => editParts(m, [{ op: "delete", keys: [c.key] }], `Deleted ${c.name}`)}
            detail={<div className="hint">The part is removed in a new revision. Revert in Revisions to get it back, or exclude it instead to keep it in the file.</div>} />
        </div>
      </Section>
      <Section title="Vehicle component">
        <AssignControl m={m} keys={[c.key]} onOpen={(aid) => ui.set({ asm: aid })} />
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
            <span className="k">Size</span><span className="v">{info.bounds ? info.bounds[1].map((h, i) => fmt((h - info.bounds[0][i]) * 1000, 4)).join(" × ") + " mm" : ""}</span>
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
            {info.topology.issues.length > 0 && <div className="help err">{info.topology.issues.map(issueText).join(" ")}</div>}
            {!info.topology.watertight && <div className="help">Open surfaces can be used for aerodynamics after automatic repair, but not for solid stress or heat analysis.</div>}
          </div>
          <div className="row" style={{ marginTop: 8 }}><CopyStats title={`${m.name}: ${c.name}`} rows={() => partStatRows(m, info, c)} /></div>
        </Section>
      )}
    </>
  );
}

function MultiInspector({ m, keys }: { m: Model; keys: string[] }) {
  const ui = useModelUi();
  const parts = (m.components as Part[]).filter((c) => keys.includes(c.key));
  const [name, setName] = useState("");
  const same = <T,>(f: (c: Part) => T) => (parts.every((c) => f(c) === f(parts[0])) ? f(parts[0]) : undefined);
  const role = same((c) => c.role || "body");
  const material = same((c) => c.material || "");
  const group = same((c) => c.group || "");
  const vis = same((c) => c.visible !== false);
  const faces = parts.reduce((a, c) => a + (c.faces || 0), 0);
  return (
    <Section title={`${parts.length} parts selected`}>
      <div className="props">
        <span className="k">Faces</span><span className="v">{faces.toLocaleString()}</span>
        <label htmlFor="mc-role">Role</label>
        <select id="mc-role" value={role ?? "__mixed"} onChange={(e) => e.target.value !== "__mixed" && patchParts(m, keys, { role: e.target.value })}>
          {role === undefined && <option value="__mixed">Mixed</option>}
          {ROLES.map((r) => <option key={r} value={r}>{r}</option>)}
        </select>
        <label htmlFor="mc-mat">Material</label>
        <MaterialSelect id="mc-mat" value={material ?? ""} mixed={material === undefined} onChange={(v) => patchParts(m, keys, { material: v })} />
        <label htmlFor="c-group">Group</label>
        <GroupInput m={m} keys={keys} value={group ?? ""} />
        <label htmlFor="mc-vis">Include</label>
        <input id="mc-vis" type="checkbox" checked={vis !== false} ref={(el) => { if (el) el.indeterminate = vis === undefined; }}
          onChange={(e) => patchParts(m, keys, { visible: e.target.checked })} />
        <div className="help">Changes apply to every selected part. Ctrl-click or Shift-click in the outline or the viewport to change the selection.</div>
      </div>
      <div className="row wrap" style={{ marginTop: 8, gap: 6 }}>
        <button className="btn small" aria-pressed={ui.isolate} onClick={() => ui.set({ isolate: !ui.isolate })}><Icon name="isolate" size={12} />{ui.isolate ? "Show all" : "Isolate"}</button>
        <button className="btn small" onClick={() => editParts(m, [{ op: "split", keys }]).catch(errorToast)}><Icon name="split" size={12} />Split into bodies</button>
        <DeleteButton what="parts" name={`${parts.length} parts`} onConfirm={() => editParts(m, [{ op: "delete", keys }], `Deleted ${parts.length} parts`)}
          detail={<div className="hint">They are removed in a new revision. Revert in Revisions to get them back.</div>} />
      </div>
      <div className="props" style={{ marginTop: 10 }}>
        <label htmlFor="mc-merge">Merge as</label>
        <div className="row" style={{ gap: 6 }}>
          <input id="mc-merge" type="text" value={name} placeholder={parts[0]?.name} onChange={(e) => setName(e.target.value)} style={{ flex: 1, minWidth: 0 }} />
          <button className="btn small" onClick={() => editParts(m, [{ op: "merge", keys, name: name.trim() || undefined }], "Merged").catch(errorToast)}><Icon name="merge" size={12} />Merge</button>
        </div>
        <div className="help">One part for analysis: it takes the role and material of the largest one.</div>
      </div>
      <div style={{ marginTop: 12 }}>
        <AssignControl m={m} keys={keys} onOpen={(aid) => ui.set({ asm: aid })} />
      </div>
    </Section>
  );
}

function WheelFinder({ m }: { m: Model }) {
  const res = useModelUi((s) => s.wheels);
  const set = useModelUi((s) => s.set);
  const [busy, setBusy] = useState(false);
  const [orient, setOrient] = useState(true);
  const find = (flip: boolean) => {
    setBusy(true);
    api.get<WheelResult>(`/models/${m.id}/wheels?flip=${flip}`)
      .then((r) => { set({ wheels: r }); setOrient(!!r.frame && !r.frame.oriented); })
      .catch(errorToast)
      .finally(() => setBusy(false));
  };
  const apply = () => {
    if (!res) return;
    setBusy(true);
    const doOrient = orient && !!res.frame && !res.frame.oriented;
    api.post<{ assigned: number; split: string[] }>(`/models/${m.id}/wheels`, { wheels: res.wheels, orient: doOrient, rotation: res.frame?.rotation })
      .then((r) => {
        set({ wheels: null, sel: [] });
        useStore.getState().toast(`Assigned ${res.wheels.length} wheels (${r.assigned} parts)${doOrient ? ", model turned into the vehicle frame" : ""}`);
      })
      .catch(errorToast)
      .finally(() => setBusy(false));
  };
  const ms = res?.measure;
  return (
    <div className="stack" style={{ gap: 8 }}>
      <div className="row wrap" style={{ gap: 6 }}>
        <button className="btn small" disabled={busy} onClick={() => find(false)}><Icon name="wheel" size={12} />Find wheels</button>
        <button className="btn small" disabled={busy || m.components.length < 1} onClick={() => editParts(m, [{ op: "split", keys: m.components.map((c) => c.key) }]).catch(errorToast)}
          title="Separate every part into its unconnected bodies">
          <Icon name="split" size={12} />Split all into bodies
        </button>
      </div>
      {!res && <div className="hint">Finds round bodies standing on the ground, names them FL, FR, RL, RR, sets their role and attaches rims, brake discs and bolts to each wheel.</div>}
      {res && (
        <>
          <div className={`callout${res.found ? "" : " warning"}`}>{res.message}</div>
          {res.found && (
            <>
              <table className="data">
                <thead><tr><th>Wheel</th><th className="num">Radius mm</th><th className="num">Width mm</th><th className="num">Parts</th></tr></thead>
                <tbody>
                  {res.wheels.map((w) => (
                    <tr key={w.pos}><td>{w.pos}</td><td className="num">{fmt(w.radius * 1000, 4)}</td><td className="num">{fmt(w.width * 1000, 3)}</td><td className="num">{w.members.length}</td></tr>
                  ))}
                </tbody>
              </table>
              {ms && ms.wheelbase !== undefined && (
                <div className="props">
                  <span className="k">Wheelbase</span><span className="v">{fmt(ms.wheelbase * 1000, 4)} mm</span>
                  {ms.track_front != null && <><span className="k">Track front</span><span className="v">{fmt(ms.track_front * 1000, 4)} mm</span></>}
                  {ms.track_rear != null && <><span className="k">Track rear</span><span className="v">{fmt(ms.track_rear * 1000, 4)} mm</span></>}
                  <span className="k">Overall</span><span className="v">{[ms.length, ms.width, ms.height].map((x) => fmt(x * 1000, 4)).join(" × ")} mm</span>
                </div>
              )}
              {res.needs_split_names && res.needs_split_names.length > 0 && (
                <div className="hint">These parts hold more than one body and will be split so each wheel gets its own parts: {res.needs_split_names.join(", ")}.</div>
              )}
              {res.frame && !res.frame.oriented && (
                <label className="row" style={{ gap: 6 }}>
                  <input type="checkbox" checked={orient} onChange={(e) => setOrient(e.target.checked)} />
                  Turn the model into the vehicle frame and stand it on the ground
                </label>
              )}
              <div className="row wrap" style={{ gap: 6 }}>
                <button className="btn small primary" disabled={busy} onClick={apply}><Icon name="check" size={12} />Assign wheels</button>
                <button className="btn small" disabled={busy} onClick={() => find(!res.frame?.flipped)} title="Use when the front and rear axles are the wrong way round"><Icon name="flip" size={12} />Swap front and rear</button>
                <button className="btn small ghost" onClick={() => set({ wheels: null })}>Close</button>
              </div>
            </>
          )}
        </>
      )}
    </div>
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
          <thead><tr><th>Part</th><th className="num">Area mm²</th><th className="num">Perimeter mm</th></tr></thead>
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
  const sel = useModelUi((s) => s.sel);
  const asmOpen = useModelUi((s) => s.asm);
  const select = useStore((s) => s.select);
  const [replace, setReplace] = useState(false);
  const [name, setName] = useState("");
  const inspect = useInspect(m);
  useEffect(() => setName(m?.name || ""), [m?.name]);
  if (!m) return <Empty title="No model selected">Select or import a model in the outline.</Empty>;
  if (asmOpen && (m.assemblies || {})[asmOpen]) {
    return <AssemblyInspector m={m} aid={asmOpen} onClose={() => useModelUi.getState().set({ asm: null, sel: [] })}
      onSelectParts={(k) => useModelUi.getState().set({ sel: k, anchor: k[0] || null, asm: null })} />;
  }
  const keys = sel.filter((k) => m.components.some((c) => c.key === k));
  if (keys.length > 1) return <MultiInspector m={m} keys={keys} />;
  const c = keys.length === 1 ? (m.components.find((x) => x.key === keys[0]) as Part) : undefined;
  if (c) return <PartInspector m={m} c={c} info={inspect.data?.components.find((x) => x.key === c.key)} />;
  const t = m.transform || { translate: [0, 0, 0], rotate_deg: [0, 0, 0], scale: 1 };
  const d = inspect.data;
  const imp = d?.import.summary;
  const notes: string[] = m.source?.notes || imp?.notes || [];
  return (
    <>
      <Section title="Model">
        <div className="props">
          <label htmlFor="m-name">Name</label>
          <input id="m-name" type="text" value={name} onChange={(e) => setName(e.target.value)} onBlur={() => name.trim() && name !== m.name && patchModel(m, { name: name.trim() })} />
          <span className="k">Source</span><span className="v" title={m.source?.original_name}>{m.source?.original_name || "unknown"}</span>
          {imp && <><span className="k">Format</span><span className="v">{imp.format}{imp.has_brep ? " (exact geometry)" : ""}</span></>}
          {imp && <><span className="k">File unit</span><span className="v">{imp.source_unit}{imp.unit_guessed && <span className="badge warning" style={{ marginLeft: 6 }}><Icon name="warn" size={12} />Guessed</span>}</span></>}
          <span className="k">Parts</span><span className="v">{m.components.length}</span>
          <span className="k">Revision</span><span className="v">{m.revision}</span>
        </div>
        <div className="row wrap" style={{ marginTop: 8, gap: 6 }}>
          <button className="btn small" onClick={() => setReplace(true)}><Icon name="refresh" size={12} />Update geometry</button>
          <DeleteButton what="model" name={m.name} dependentsUrl={`/entities/models/${m.id}/dependents`}
            onConfirm={() => api.del(`/entities/models/${m.id}`).then(() => { select({ model: undefined }); useModelUi.getState().set({ sel: [], wheels: null }); })}
            detail={<div className="hint">It is also removed from every environment it is placed in. Its files stay in the project folder.</div>} />
        </div>
        {notes.map((w) => <div key={w} className="callout" style={{ marginTop: 6 }}>{w}</div>)}
        {imp?.unit_guessed && <div className="callout warning" style={{ marginTop: 8 }}>The file has no unit, so it was guessed from the size. Check the dimensions below and re-import with the right unit if they are wrong.</div>}
        {imp?.warnings?.map((w) => <div key={w} className="callout warning" style={{ marginTop: 6 }}>{w}</div>)}
      </Section>
      <Section title="Parts and wheels">
        <WheelFinder m={m} />
      </Section>
      <Section title="Vehicle components">
        <AssemblyList m={m} onOpen={(a) => useModelUi.getState().set({ asm: a.id, sel: a.parts, anchor: null })} />
      </Section>
      <Section title="Dimensions">
        {!d ? <div className="hint">{inspect.error || "Measuring"}</div> : (
          <div className="props">
            <span className="k">Length (x)</span><span className="v">{fmt(d.extents[0] * 1000, 5)} mm</span>
            <span className="k">Width (y)</span><span className="v">{fmt(d.extents[1] * 1000, 5)} mm</span>
            <span className="k">Height (z)</span><span className="v">{fmt(d.extents[2] * 1000, 5)} mm</span>
            <span className="k">Lowest point</span><span className="v">z = {fmt(Math.abs(d.bounds[0][2]) < 1e-9 ? 0 : d.bounds[0][2] * 1000, 4)} mm</span>
            <span className="k">Mass</span><span className="v" title="Each closed part counts as solid material. A body modelled as a closed shell (such as a car body) is far heavier here than the real part.">{d.total_mass ? `${fmt(d.total_mass, 4)} kg (solid)` : "Assign materials to closed parts"}</span>
            {d.center_of_mass && <><span className="k">Centre of mass</span><span className="v">{d.center_of_mass.map((x) => (x * 1000).toFixed(1)).join(", ")} mm</span></>}
          </div>
        )}
        {d && <div className="row" style={{ marginTop: 8 }}><CopyStats title={m.name} what="values (model and every part)" rows={() => modelStatRows(m, d)} /></div>}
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
        <div className="row" style={{ marginTop: 8 }}>
          <button className="btn small" onClick={() => api.post(`/models/${m.id}/place`, { ground: true }).catch(errorToast)}
            title="Move the model so its lowest point is on the ground, the nose at x = 0 and the wheels centred on y = 0">
            <Icon name="ground" size={12} />Place on ground
          </button>
        </div>
      </Section>
      <Section title="Cross-section" open={false}>
        <SectionProps m={m} />
      </Section>
      {replace && <ImportDialog replace={m} onClose={() => setReplace(false)} />}
    </>
  );
}

// ------------------------------------------------------------------ docks
function ComponentsTable() {
  const m = useSelectedModel();
  const ui = useModelUi();
  const inspect = useInspect(m);
  if (!m) return <div className="pad hint">No model selected.</div>;
  const info = new Map(inspect.data?.components.map((c) => [c.key, c]));
  const order = m.components.map((c) => c.key);
  return (
    <table className="data">
      <thead>
        <tr><th>Part</th><th>Group</th><th>Role</th><th>Material</th><th className="num">Faces</th><th>Closed</th><th className="num">Mass kg</th><th className="num">Area m²</th></tr>
      </thead>
      <tbody>
        {(m.components as Part[]).map((c) => {
          const i = info.get(c.key);
          return (
            <tr key={c.key} aria-selected={ui.sel.includes(c.key)} style={{ cursor: "pointer" }}
              onClick={(e) => ui.pick(c.key, e.shiftKey ? "range" : e.ctrlKey || e.metaKey ? "toggle" : "one", order)}>
              <td>{c.name}</td><td>{c.group || ""}</td><td>{c.role}</td><td>{c.material || <span className="hint">none</span>}</td>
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

const KIND_LABEL: Record<string, string> = { import: "Import", edit: "Part edit", revert: "Revert" };

function RevisionsTable() {
  const m = useSelectedModel();
  if (!m) return <div className="pad hint">No model selected.</div>;
  return (
    <table className="data">
      <thead><tr><th className="num">Revision</th><th>Kind</th><th>File</th><th>When</th><th>Changes</th><th></th></tr></thead>
      <tbody>
        {[...(m.history || [])].reverse().map((h) => (
          <tr key={h.revision}>
            <td className="num">{h.revision}</td><td>{KIND_LABEL[(h as any).kind] || "Import"}</td><td>{h.file}</td><td>{when(h.time)}</td>
            <td style={{ whiteSpace: "normal" }}>{h.changes ? summarizeChanges(h.changes) : h.note || "First import"}</td>
            <td>
              {h.revision !== m.revision && (
                <button className="btn small" title={`Make a copy of revision ${h.revision} the current geometry`}
                  onClick={() => api.post(`/models/${m.id}/revert`, { revision: h.revision }).then(() => useStore.getState().toast(`Reverted to revision ${h.revision}`)).catch(errorToast)}>
                  <Icon name="undo" size={12} />Revert
                </button>
              )}
            </td>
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
    if (Array.isArray(v) && v.length) parts.push(`${k.replace(/_/g, " ")}: ${v.length > 6 ? `${v.length}` : v.map((x: any) => (typeof x === "string" ? x : x.name || x.key)).join(", ")}`);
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
    { id: "components", label: "Parts", C: ComponentsTable },
    { id: "revisions", label: "Revisions", C: RevisionsTable },
  ],
};
