/**
 * Vehicle components of a model: which parts are the wheels, brakes, engine, gearbox, seats ..., their settings,
 * and the vehicle definition built from them. Used by the Model workspace (assign, edit) and the Vehicles workspace
 * (update a vehicle from its model).
 */
import { useEffect, useMemo, useState } from "react";
import {
  api, type AssembliesResponse, type AssemblyState, type BuildField, type BuildReport, type CompCatalogue, type CompKind,
  type CompSetting, type Model,
} from "../api";
import { errorToast, useStore } from "../store";
import { useFetch } from "../hooks";
import { Icon } from "../components/Icon";
import { DeleteButton, Modal, Section } from "../components/ui";
import { CopyStats, type StatRow } from "../components/CopyStats";
import { fmt } from "../viz/format";
import { showVehicle } from "./Vehicles";

let catPromise: Promise<CompCatalogue> | null = null;
export function useCatalogue() {
  const [c, setC] = useState<CompCatalogue | null>(null);
  useEffect(() => {
    catPromise ||= api.get<CompCatalogue>("/vehicle-components");
    catPromise.then(setC).catch(() => (catPromise = null));
  }, []);
  return c;
}

export function useAssemblies(m?: Model) {
  return useFetch<AssembliesResponse>(m ? `/models/${m.id}/assemblies` : null, [m?.modified, m?.revision]);
}

const kindOf = (cat: CompCatalogue | null, id: string) => cat?.kinds.find((k) => k.id === id);
const posLabel = (k: CompKind | undefined, p: string | null) => (k && p ? k.position_labels[k.positions.indexOf(p)] || p : "");
const massText = (a: AssemblyState) => (a.mass == null ? "no mass" : `${fmt(a.mass, 4)} kg`);
const asmOf = (m: Model) => (m.assemblies || {}) as Record<string, { id: string; kind: string; position: string | null; name: string }>;

function settingVisible(s: CompSetting, values: Record<string, any>) {
  return !s.show_if || Object.entries(s.show_if).every(([k, vals]) => vals.includes(values[k]));
}

// ------------------------------------------------------------------ settings form
function NumSetting({ id, s, value, onCommit }: { id: string; s: CompSetting; value: number | null; onCommit: (v: number | null) => void }) {
  const show = (x: number | null) => (x == null ? "" : String(+Number(x).toPrecision(6)));
  const [t, setT] = useState(show(value));
  useEffect(() => setT(show(value)), [value]);
  const commit = () => {
    if (!t.trim()) {
      if (s.optional) { if (value != null) onCommit(null); } else setT(show(value));
      return;
    }
    let x = parseFloat(t);
    if (!Number.isFinite(x)) return setT(show(value));
    x = Math.min(s.max ?? Infinity, Math.max(s.min ?? -Infinity, x));
    if (s.kind === "int") x = Math.round(x);
    setT(String(x));
    if (x !== value) onCommit(x);
  };
  return (
    <div className="with-unit">
      <input id={id} type="number" step={s.kind === "int" ? 1 : "any"} value={t} placeholder={s.optional ? "Not set" : undefined}
        onChange={(e) => setT(e.target.value)} onBlur={commit} onKeyDown={(e) => e.key === "Enter" && commit()} />
      {s.unit && <span className="unit">{s.unit}</span>}
    </div>
  );
}

function TextSetting({ id, value, onCommit }: { id: string; value: string; onCommit: (v: string) => void }) {
  const [t, setT] = useState(value);
  useEffect(() => setT(value), [value]);
  return <input id={id} type="text" value={t} onChange={(e) => setT(e.target.value)} onBlur={() => t !== value && onCommit(t)}
    onKeyDown={(e) => e.key === "Enter" && (e.target as HTMLInputElement).blur()} />;
}

export function SettingsForm({ kind, values, onCommit, idPrefix, marked }: {
  kind: Pick<CompKind, "settings">; values: Record<string, any>; onCommit: (patch: Record<string, any>) => void; idPrefix: string;
  marked?: Set<string>; // settings changed from their defaults: labelled so
}) {
  return (
    <div className="props">
      {kind.settings.filter((s) => settingVisible(s, values)).map((s) => {
        const id = `${idPrefix}-${s.key}`;
        const v = values[s.key];
        let input;
        if (s.kind === "bool") input = <input id={id} type="checkbox" checked={!!v} onChange={(e) => onCommit({ [s.key]: e.target.checked })} />;
        else if (s.kind === "choice") {
          input = (
            <select id={id} value={String(v ?? "")} onChange={(e) => onCommit({ [s.key]: e.target.value })}>
              {s.choices.map((c, i) => <option key={c} value={c}>{s.choice_labels[i] || c}</option>)}
            </select>
          );
        } else if (s.kind === "text") input = <TextSetting id={id} value={String(v ?? "")} onCommit={(t) => onCommit({ [s.key]: t })} />;
        else input = <NumSetting id={id} s={s} value={v ?? null} onCommit={(x) => onCommit({ [s.key]: x })} />;
        return (
          <FragmentRow key={s.key}>
            <label htmlFor={id} title={marked?.has(s.key) ? `${s.label} (changed from the default)` : s.label}>
              {s.label}{marked?.has(s.key) && <span className="changed-dot" aria-label="changed" />}
            </label>
            {input}
            {s.help && <div className="help">{s.help}</div>}
          </FragmentRow>
        );
      })}
    </div>
  );
}

function FragmentRow({ children }: { children: React.ReactNode }) {
  return <>{children}</>;
}

// ------------------------------------------------------------------ assign parts
/** "Vehicle component" control for the selected parts: join an existing component, start a new one, or leave. */
export function AssignControl({ m, keys, onOpen }: { m: Model; keys: string[]; onOpen: (aid: string) => void }) {
  const cat = useCatalogue();
  const asm = asmOf(m);
  const parts = m.components.filter((c) => keys.includes(c.key));
  const ids = [...new Set(parts.map((c) => (c.assembly && asm[c.assembly] ? c.assembly : "")))];
  const cur = ids.length === 1 ? ids[0] : undefined;
  const [newKind, setNewKind] = useState<CompKind | null>(null);
  const [pos, setPos] = useState("");
  useEffect(() => setNewKind(null), [keys.join("|")]);
  const existing = useMemo(() => {
    const order = cat?.categories || [];
    return Object.values(asm).sort((a, b) => order.indexOf(kindOf(cat, a.kind)?.category || "") - order.indexOf(kindOf(cat, b.kind)?.category || "") || a.name.localeCompare(b.name, undefined, { numeric: true }));
  }, [asm, cat]);
  if (!cat) return null;
  const assign = (aid: string | null) => api.post(`/models/${m.id}/assign`, { keys, assembly: aid })
    .then(() => useStore.getState().toast(aid ? `Added ${keys.length} part${keys.length > 1 ? "s" : ""} to ${asm[aid]?.name}` : "Removed from the component"))
    .catch(errorToast);
  const create = (k: CompKind, p: string | null) => api.post<AssemblyState>(`/models/${m.id}/assemblies`, { kind: k.id, position: p, keys })
    .then((a) => { setNewKind(null); useStore.getState().toast(`${a.name}: ${keys.length} part${keys.length > 1 ? "s" : ""}`); })
    .catch(errorToast);
  const pick = (v: string) => {
    if (v === "__mixed") return;
    if (v.startsWith("a:")) return assign(v.slice(2));
    if (v === "") return assign(null);
    const k = kindOf(cat, v.slice(2))!;
    if (!k.positions.length) return create(k, null);
    const used = new Set(Object.values(asm).filter((a) => a.kind === k.id).map((a) => a.position));
    setPos(k.positions.find((p) => !used.has(p)) || k.positions[0]);
    setNewKind(k);
  };
  return (
    <div className="props">
      <label htmlFor="c-asm">Vehicle component</label>
      <select id="c-asm" value={newKind ? `k:${newKind.id}` : cur === undefined ? "__mixed" : cur ? `a:${cur}` : ""} onChange={(e) => pick(e.target.value)}>
        {cur === undefined && <option value="__mixed">Mixed</option>}
        <option value="">None</option>
        {existing.length > 0 && (
          <optgroup label="Components of this model">
            {existing.map((a) => <option key={a.id} value={`a:${a.id}`}>{a.name}</option>)}
          </optgroup>
        )}
        {cat.categories.map((c) => (
          <optgroup key={c} label={`New: ${c.toLowerCase()}`}>
            {cat.kinds.filter((k) => k.category === c).map((k) => <option key={k.id} value={`k:${k.id}`}>{k.label}</option>)}
          </optgroup>
        ))}
      </select>
      {newKind && (
        <>
          <label htmlFor="c-asm-pos">Position</label>
          <div className="row" style={{ gap: 6 }}>
            <select id="c-asm-pos" value={pos} onChange={(e) => setPos(e.target.value)} style={{ flex: 1, minWidth: 0 }}>
              {newKind.positions.map((p, i) => <option key={p} value={p}>{newKind.position_labels[i]}</option>)}
            </select>
            <button className="btn small primary" onClick={() => create(newKind, pos)}>Create</button>
          </div>
        </>
      )}
      <div className="help">
        {newKind ? newKind.description || `Makes a ${newKind.label.toLowerCase()} from the selected parts.`
          : "Many parts can make one component: select a tyre, rim and bolts, then pick the wheel. Components carry settings (engine torque, gear ratios, caliper size, seat occupant) and build a vehicle definition."}
      </div>
      {cur && (
        <div style={{ gridColumn: "1 / -1" }}>
          <button className="btn small" onClick={() => onOpen(cur)}><Icon name="sliders" size={12} />Settings of {asm[cur]?.name}</button>
        </div>
      )}
    </div>
  );
}

// ------------------------------------------------------------------ list
export function AssemblyList({ m, onOpen }: { m: Model; onOpen: (a: AssemblyState) => void }) {
  const cat = useCatalogue();
  const st = useAssemblies(m);
  const [adding, setAdding] = useState(false);
  const [building, setBuilding] = useState(false);
  const list = st.data?.components || [];
  const order = cat?.categories || [];
  const groups = order.map((c) => [c, list.filter((a) => a.category === c)] as const).filter(([, l]) => l.length);
  const withMass = list.filter((a) => a.mass != null);
  const total = withMass.reduce((s, a) => s + (a.mass || 0), 0);
  return (
    <div className="stack" style={{ gap: 6 }}>
      {!list.length && (
        <div className="hint">
          Tell Veltr what the parts are: select parts (in the outline or the viewport), then choose a vehicle component for them.
          "Find wheels" above does the four wheels for you. Components without geometry (an engine that is not modelled) can be added here.
        </div>
      )}
      {groups.map(([c, l]) => (
        <div key={c}>
          <div className="hint" style={{ margin: "4px 0 2px" }}>{c}</div>
          <div className="list">
            {l.map((a) => (
              <button key={a.id} className="list-row" onClick={() => onOpen(a)} title={a.mass_note}>
                <span className="n">{a.name}</span>
                <span className="side-txt">{a.parts.length ? `${a.parts.length} part${a.parts.length > 1 ? "s" : ""}, ` : "no geometry, "}{massText(a)}</span>
              </button>
            ))}
          </div>
        </div>
      ))}
      {list.length > 0 && (
        <div className="hint">{withMass.length} of {list.length} components have a mass: {fmt(total, 4)} kg together.</div>
      )}
      <div className="row wrap" style={{ gap: 6 }}>
        <button className="btn small" onClick={() => setAdding(true)}><Icon name="plus" size={12} />Add component</button>
        <button className="btn small primary" disabled={!list.length} onClick={() => setBuilding(true)}
          title={list.length ? "Create or update a vehicle definition from these components" : "Assign some components first"}>
          <Icon name="wheel" size={12} />Build vehicle
        </button>
        {list.length > 0 && <CopyStats title={`${m.name}: vehicle components`} what="values" rows={() => assemblyRows(list, cat)} />}
      </div>
      {adding && <AddComponentDialog m={m} onClose={() => setAdding(false)} onDone={onOpen} />}
      {building && <BuildVehicleDialog m={m} onClose={() => setBuilding(false)} />}
    </div>
  );
}

function assemblyRows(list: AssemblyState[], cat: CompCatalogue | null): StatRow[] {
  const rows: StatRow[] = [];
  for (const a of list) {
    const k = kindOf(cat, a.kind);
    const sec = a.name;
    rows.push([sec, "Kind", k?.label || a.kind]);
    if (a.position) rows.push([sec, "Position", posLabel(k, a.position)]);
    rows.push([sec, "Parts", a.parts.length]);
    rows.push([sec, "Mass", a.mass, "kg", a.mass_note]);
    if (a.cg) rows.push([sec, "Centre of mass (model x, y, z)", a.cg.map((x) => +(x * 1000).toFixed(1)), "mm"]);
    if (a.size) rows.push([sec, "Size (model x, y, z)", a.size.map((x) => +(x * 1000).toFixed(1)), "mm"]);
    for (const s of k?.settings || []) {
      if (!settingVisible(s, a.settings)) continue;
      const v = a.settings[s.key];
      rows.push([sec, s.label, s.kind === "choice" ? s.choice_labels[s.choices.indexOf(v)] || v : v, s.unit]);
    }
  }
  return rows;
}

function AddComponentDialog({ m, onClose, onDone }: { m: Model; onClose: () => void; onDone: (a: AssemblyState) => void }) {
  const cat = useCatalogue();
  const [kind, setKind] = useState("engine");
  const [pos, setPos] = useState("");
  const [name, setName] = useState("");
  const k = kindOf(cat, kind);
  useEffect(() => setPos(k?.positions[0] || ""), [k]);
  const go = () => api.post<AssemblyState>(`/models/${m.id}/assemblies`, { kind, position: k?.positions.length ? pos : null, name: name.trim() || undefined })
    .then((a) => { onClose(); onDone(a); }).catch(errorToast);
  return (
    <Modal title="Add a component" onClose={onClose} foot={
      <>
        <button className="btn" onClick={onClose}>Cancel</button>
        <button className="btn primary" onClick={go}>Add component</button>
      </>
    }>
      <div className="stack">
        <div className="props">
          <label htmlFor="ac-kind">Kind</label>
          <select id="ac-kind" value={kind} onChange={(e) => setKind(e.target.value)}>
            {cat?.categories.map((c) => (
              <optgroup key={c} label={c}>{cat.kinds.filter((x) => x.category === c).map((x) => <option key={x.id} value={x.id}>{x.label}</option>)}</optgroup>
            ))}
          </select>
          {k && k.positions.length > 0 && (
            <>
              <label htmlFor="ac-pos">Position</label>
              <select id="ac-pos" value={pos} onChange={(e) => setPos(e.target.value)}>
                {k.positions.map((p, i) => <option key={p} value={p}>{k.position_labels[i]}</option>)}
              </select>
            </>
          )}
          <label htmlFor="ac-name">Name</label>
          <input id="ac-name" type="text" value={name} placeholder={k ? `${k.short}${pos && k.positions.length ? " " + pos : ""}` : ""} onChange={(e) => setName(e.target.value)} />
        </div>
        {k?.description && <div className="hint">{k.description}</div>}
        <div className="hint">The component starts without parts. Add parts later by selecting them and choosing this component, or enter its mass and position by hand.</div>
      </div>
    </Modal>
  );
}

// ------------------------------------------------------------------ one component
function Vec3Entry({ value, onCommit, label }: { value: number[] | null; onCommit: (v: number[] | null) => void; label: string }) {
  const [t, setT] = useState<string[]>((value || [null, null, null]).map((x) => (x == null ? "" : String(x))));
  useEffect(() => setT((value || [null, null, null]).map((x) => (x == null ? "" : String(x)))), [value]);
  const commit = () => {
    if (t.every((x) => !x.trim())) return value && onCommit(null);
    const v = t.map((x) => parseFloat(x));
    if (v.every(Number.isFinite) && JSON.stringify(v) !== JSON.stringify(value)) onCommit(v);
  };
  return (
    <div className="vec3" role="group" aria-label={label}>
      {["x", "y", "z"].map((ax, i) => (
        <input key={ax} type="number" step="any" aria-label={`${label} ${ax}`} placeholder={ax} value={t[i]}
          onChange={(e) => setT(t.map((x, j) => (j === i ? e.target.value : x)))} onBlur={commit} onKeyDown={(e) => e.key === "Enter" && commit()} />
      ))}
    </div>
  );
}

const SOURCE_LABEL: Record<string, string> = {
  auto: "Automatic (solid if every part is closed and has a material)", solid: "Solid: volume × material density",
  shell: "Shell: surface area × thickness × density", entered: "Entered mass",
};

export function AssemblyInspector({ m, aid, onClose, onSelectParts }: {
  m: Model; aid: string; onClose: () => void; onSelectParts: (keys: string[]) => void;
}) {
  const cat = useCatalogue();
  const st = useAssemblies(m);
  const a = st.data?.components.find((x) => x.id === aid);
  const k = a ? kindOf(cat, a.kind) : undefined;
  const [name, setName] = useState(a?.name || "");
  useEffect(() => setName(a?.name || ""), [a?.name]);
  if (st.error) return <div className="pad callout critical">{st.error}</div>;
  if (!a || !k) return <div className="pad hint">{st.loading ? "Loading component" : "This component no longer exists."}</div>;
  const patch = (body: Record<string, unknown>) => api.patch(`/models/${m.id}/assemblies/${aid}`, body).catch(errorToast);
  const partName = (key: string) => m.components.find((c) => c.key === key)?.name || key;
  return (
    <>
      <Section title={a.name} right={<button className="icon-btn" title="Back to the model" aria-label="Close component" onClick={onClose}><Icon name="x" size={14} /></button>}>
        <div className="props">
          <label htmlFor="as-name">Name</label>
          <input id="as-name" type="text" value={name} onChange={(e) => setName(e.target.value)}
            onBlur={() => name.trim() && name.trim() !== a.name && patch({ name: name.trim() })} onKeyDown={(e) => e.key === "Enter" && (e.target as HTMLInputElement).blur()} />
          <span className="k">Kind</span><span className="v">{k.label}</span>
          {k.positions.length > 0 && (
            <>
              <label htmlFor="as-pos">Position</label>
              <select id="as-pos" value={a.position || ""} onChange={(e) => patch({ position: e.target.value })}>
                {k.positions.map((p, i) => <option key={p} value={p}>{k.position_labels[i]}</option>)}
              </select>
            </>
          )}
          {k.description && <div className="help">{k.description}</div>}
        </div>
      </Section>
      {k.settings.length > 0 ? (
        <Section title="Settings">
          <SettingsForm kind={k} values={a.settings} idPrefix={`as-${aid}`} onCommit={(p) => patch({ settings: p })} />
        </Section>
      ) : (
        <div className="pad hint">This kind counts for the vehicle's mass, centre of gravity{k.unsprung ? " and unsprung mass" : ""}.</div>
      )}
      <Section title="Mass">
        <div className="props">
          <label htmlFor="as-msrc">Mass from</label>
          <select id="as-msrc" value={a.mass_source} onChange={(e) => patch({ mass_source: e.target.value })}>
            {(cat?.mass_sources || []).map((s) => <option key={s} value={s}>{SOURCE_LABEL[s] || s}</option>)}
          </select>
          {(a.mass_source === "entered" || (a.mass_source === "auto" && a.mass_source_used === "entered")) && (
            <>
              <label htmlFor="as-mass">Mass</label>
              <div className="with-unit">
                <input id="as-mass" type="number" step="any" min={0} defaultValue={a.mass_kg ?? ""} key={`${a.mass_kg}`} placeholder="Enter"
                  onBlur={(e) => { const v = e.target.value.trim() ? parseFloat(e.target.value) : null; if (v !== a.mass_kg && (v === null || v >= 0)) patch({ mass_kg: v, ...(a.mass_source === "auto" ? { mass_source: "entered" } : {}) }); }} />
                <span className="unit">kg</span>
              </div>
            </>
          )}
          {a.mass_source === "shell" && (
            <>
              <label htmlFor="as-thk">Shell thickness</label>
              <div className="with-unit">
                <input id="as-thk" type="number" step="any" min={0.01} defaultValue={a.shell_thickness_mm} key={a.shell_thickness_mm}
                  onBlur={(e) => +e.target.value > 0 && +e.target.value !== a.shell_thickness_mm && patch({ shell_thickness_mm: +e.target.value })} />
                <span className="unit">mm</span>
              </div>
            </>
          )}
          <span className="k">Result</span>
          <span className="v">{a.mass == null ? <span className="muted">{a.mass_note}</span> : <>{fmt(a.mass, 4)} kg <span className="muted">({a.mass_note.toLowerCase()})</span></>}</span>
          {a.cg && <><span className="k">Centre of mass</span><span className="v">{a.cg.map((x) => (x * 1000).toFixed(0)).join(", ")} mm (model)</span></>}
          <span className="k">Position override</span>
          <Vec3Entry label="Centre of mass in the vehicle frame (mm)" value={a.cg_mm} onCommit={(v) => patch({ cg_mm: v })} />
          <div className="help">
            {a.parts.length ? "Optional: x from the front axle (rearward), y to the right, z above the ground, in mm. Leave empty to use the parts."
              : "Needed without geometry: x from the front axle (rearward), y to the right, z above the ground, in mm."}
            {a.open_parts > 0 && a.mass_source !== "shell" && ` ${a.open_parts} part${a.open_parts > 1 ? "s are" : " is an"} open surface${a.open_parts > 1 ? "s" : ""}: use shell or an entered mass.`}
          </div>
        </div>
      </Section>
      <Section title={`Parts (${a.parts.length})`}>
        {!a.parts.length && <div className="hint">No parts. Select parts in the outline or the viewport and choose "{a.name}" under Vehicle component.</div>}
        <div className="list">
          {a.parts.map((key) => (
            <div key={key} className="row" style={{ gap: 0 }}>
              <button className="list-row" style={{ flex: 1, minWidth: 0 }} onClick={() => onSelectParts([key])} title="Select this part">
                <span className="n">{partName(key)}</span>
              </button>
              <button className="icon-btn" aria-label={`Take ${partName(key)} out of ${a.name}`} title="Take out of this component"
                onClick={() => api.post(`/models/${m.id}/assign`, { keys: [key], assembly: null }).catch(errorToast)}>
                <Icon name="x" size={12} />
              </button>
            </div>
          ))}
        </div>
        <div className="row wrap" style={{ marginTop: 8, gap: 6 }}>
          {a.parts.length > 0 && <button className="btn small" onClick={() => onSelectParts(a.parts)}><Icon name="isolate" size={12} />Select its parts</button>}
          <CopyStats title={`${m.name}: ${a.name}`} rows={() => assemblyRows([a], cat)} />
          <span className="spacer" />
          <DeleteButton what="component" name={a.name} onConfirm={() => api.del(`/models/${m.id}/assemblies/${aid}`).then(onClose)}
            detail={<div className="hint">Its settings are removed. Its parts stay in the model.</div>} />
          {a.parts.length > 0 && (
            <DeleteButton what="component and its parts" label="Delete with parts" name={`${a.name} (${a.parts.length} parts)`}
              onConfirm={() => api.del(`/models/${m.id}/assemblies/${aid}?delete_parts=true`).then(onClose)}
              detail={<div className="hint">The parts are removed in a new model revision: revert in Revisions to get them back.</div>} />
          )}
        </div>
      </Section>
    </>
  );
}

// ------------------------------------------------------------------ build a vehicle
function fieldValue(f: BuildField, v: any): string {
  if (v == null) return "–";
  const k = f.scale ?? 1;
  if (typeof v === "number") return `${fmt(v * k, 4)}${f.unit ? ` ${f.unit}` : ""}`;
  if (Array.isArray(v)) return v.map((x) => (typeof x === "number" ? fmt(x * k, 4) : String(x))).join(", ") + (f.unit && typeof v[0] === "number" ? ` ${f.unit}` : "");
  if (typeof v === "object") {
    if (v.kind === "ice") return `${fmt(Math.max(...(v.torque || [0])), 4)} N·m, rev limit ${fmt(v.redline_rpm, 4)} rpm`;
    if (v.kind === "ev") return `${fmt(v.peak_torque, 4)} N·m, ${fmt(v.peak_power / 1000, 4)} kW`;
    if ("preload" in v) return v.kind === "lsd" ? `limited slip, ${fmt(v.preload, 3)} N·m` : v.kind;
    return "set";
  }
  return String(v);
}

export function BuildVehicleDialog({ m, vid, onClose }: { m: Model; vid?: string; onClose: () => void }) {
  const project = useStore((s) => s.project)!;
  const vehicles = Object.values(project.vehicles as Record<string, any>);
  const linked = vehicles.find((v) => v.source_model === m.id);
  const [target, setTarget] = useState<"new" | "update">(vid || linked ? "update" : "new");
  const [veh, setVeh] = useState<string>(vid || linked?.id || vehicles[0]?.id || "");
  const [tpl, setTpl] = useState("coupe");
  const [name, setName] = useState(m.name);
  const [ver, setVer] = useState(0);
  const [done, setDone] = useState<{ id: string; name: string } | null>(null);
  const [busy, setBusy] = useState(false);
  const tpls = useFetch<{ templates: { id: string; name: string }[] }>("/vehicles/templates");
  const st = useAssemblies(m);
  const opts = st.data?.options;
  const q = target === "update" && veh ? `vehicle=${veh}` : `template=${tpl}`;
  const prev = useFetch<BuildReport>(`/models/${m.id}/vehicle-build?${q}`, [ver, m.modified]);
  const setOpt = (k: string, v: number | null) => api.patch(`/models/${m.id}/vehicle-build/options`, { [k]: v }).then(() => setVer((x) => x + 1)).catch(errorToast);
  const r = prev.data;
  const apply = () => {
    setBusy(true);
    api.post<{ vehicle: { id: string; name: string } }>(`/models/${m.id}/vehicle-build`, target === "update" ? { vehicle: veh } : { template: tpl, name })
      .then((x) => { setDone(x.vehicle); useStore.getState().toast(target === "update" ? `Updated ${x.vehicle.name}` : `Created ${x.vehicle.name}`); })
      .catch(errorToast).finally(() => setBusy(false));
  };
  const rows = (): StatRow[] => {
    if (!r) return [];
    const out: StatRow[] = r.fields.map((f) => ["Vehicle values", f.label, fieldValue(f, f.value).replace(` ${f.unit}`, ""), f.unit, f.source]);
    for (const x of r.masses) out.push(["Mass items", x.name, x.mass, "kg", `${x.cg_mm ? `at ${x.cg_mm.map((v) => v.toFixed(0)).join(", ")} mm; ` : ""}${x.source}`]);
    out.push(["Totals", "Mass", r.totals.mass, "kg"]);
    if (r.totals.cg_mm) out.push(["Totals", "Centre of mass (x from front axle, y right, z up)", r.totals.cg_mm.map((v) => +v.toFixed(1)), "mm"]);
    r.warnings.forEach((w, i) => out.push(["Warnings", `Warning ${i + 1}`, w]));
    return out;
  };
  return (
    <Modal wide title="Build a vehicle from the components" onClose={onClose} foot={
      done ? (
        <>
          <button className="btn" onClick={onClose}>Close</button>
          <button className="btn primary" onClick={() => { onClose(); showVehicle(done.id); }}>Open {done.name} in Vehicles</button>
        </>
      ) : (
        <>
          <button className="btn" onClick={onClose}>Cancel</button>
          {r && <CopyStats title={`${m.name}: vehicle build`} rows={rows} small={false} />}
          <button className="btn primary" disabled={!r || busy || (target === "update" && !veh)} onClick={apply}>
            {target === "update" ? "Update vehicle" : "Create vehicle"}
          </button>
        </>
      )
    }>
      <div className="stack" style={{ gap: 10 }}>
        <div className="props">
          <span className="k">Vehicle</span>
          <div className="seg" role="group" aria-label="New or existing vehicle">
            <button aria-pressed={target === "new"} onClick={() => setTarget("new")}>New vehicle</button>
            <button aria-pressed={target === "update"} disabled={!vehicles.length} onClick={() => setTarget("update")}>Update a vehicle</button>
          </div>
          {target === "new" ? (
            <>
              <label htmlFor="bv-name">Name</label>
              <input id="bv-name" type="text" value={name} onChange={(e) => setName(e.target.value)} />
              <label htmlFor="bv-tpl">Other values from</label>
              <select id="bv-tpl" value={tpl} onChange={(e) => setTpl(e.target.value)}>
                {(tpls.data?.templates || []).map((t) => <option key={t.id} value={t.id}>{t.name} template</option>)}
              </select>
              <div className="help">Values the components do not give (tyre grip, aero, roll centres ...) start from the template.</div>
            </>
          ) : (
            <>
              <label htmlFor="bv-veh">Update</label>
              <select id="bv-veh" value={veh} onChange={(e) => setVeh(e.target.value)}>
                {vehicles.map((v) => <option key={v.id} value={v.id}>{v.name}{v.source_model === m.id ? " (built from this model)" : ""}</option>)}
              </select>
              <div className="help">Only the values listed below change; everything else in the vehicle stays.</div>
            </>
          )}
          <label htmlFor="bv-kerb">Kerb mass, if known</label>
          <div className="with-unit">
            <input id="bv-kerb" type="number" step="any" min={1} placeholder="Sum of the components" defaultValue={opts?.kerb_mass_kg ?? ""} key={`k${opts?.kerb_mass_kg}`}
              onBlur={(e) => { const v = e.target.value.trim() ? +e.target.value : null; if (v !== (opts?.kerb_mass_kg ?? null)) setOpt("kerb_mass_kg", v); }} />
            <span className="unit">kg</span>
          </div>
          <div className="help">Without occupants, with fuel. The mass the components do not account for is placed at the body; occupants are added on top.</div>
          <label htmlFor="bv-p">Maximum brake line pressure</label>
          <div className="with-unit">
            <input id="bv-p" type="number" step="any" min={1} defaultValue={opts?.line_pressure_bar ?? 100} key={`p${opts?.line_pressure_bar}`}
              onBlur={(e) => +e.target.value > 0 && +e.target.value !== opts?.line_pressure_bar && setOpt("line_pressure_bar", +e.target.value)} />
            <span className="unit">bar</span>
          </div>
          <label htmlFor="bv-rp">Rear line pressure</label>
          <div className="with-unit">
            <input id="bv-rp" type="number" step="any" min={1} defaultValue={opts?.rear_pressure_pct ?? 100} key={`r${opts?.rear_pressure_pct}`}
              onBlur={(e) => +e.target.value > 0 && +e.target.value !== opts?.rear_pressure_pct && setOpt("rear_pressure_pct", +e.target.value)} />
            <span className="unit">% of front</span>
          </div>
        </div>
        {prev.error && <div className="callout critical">{prev.error}</div>}
        {done && <div className="callout good"><Icon name="check" size={12} /> {target === "update" ? "Updated" : "Created"} {done.name}. Its characteristics and simulations use these values now.</div>}
        {r && (
          <>
            {r.warnings.map((w) => <div key={w} className="callout warning">{w}</div>)}
            <table className="data">
              <thead><tr><th>Quantity</th><th className="num">From components</th><th className="num">{target === "update" ? "Vehicle now" : "Template"}</th><th>Source</th></tr></thead>
              <tbody>
                {r.fields.map((f) => (
                  <tr key={f.key}>
                    <td>{f.label}</td>
                    <td className="num">{fieldValue(f, f.value)}</td>
                    <td className="num muted">{fieldValue(f, f.previous)}</td>
                    <td className="muted" style={{ fontSize: 12, whiteSpace: "normal", minWidth: 220 }}>{f.source}</td>
                  </tr>
                ))}
                {!r.fields.length && <tr><td colSpan={4} className="hint">The components do not give any vehicle values yet: assign wheels, or add masses and settings.</td></tr>}
              </tbody>
            </table>
            <details>
              <summary className="hint" style={{ cursor: "pointer" }}>Mass items ({r.masses.length}): {fmt(r.totals.mass, 4)} kg{r.totals.cg_mm ? `, centre of mass ${r.totals.cg_mm.map((v) => v.toFixed(0)).join(", ")} mm` : ""}</summary>
              <table className="data" style={{ marginTop: 6 }}>
                <thead><tr><th>Item</th><th className="num">Mass kg</th><th className="num">x mm</th><th className="num">y mm</th><th className="num">z mm</th><th>Source</th></tr></thead>
                <tbody>
                  {r.masses.map((x, i) => (
                    <tr key={i}><td>{x.name}</td><td className="num">{fmt(x.mass, 4)}</td>
                      {(x.cg_mm || [null, null, null]).map((v, j) => <td key={j} className="num">{v == null ? "–" : v.toFixed(0)}</td>)}
                      <td className="muted" style={{ fontSize: 12, whiteSpace: "normal", minWidth: 220 }}>{x.source}</td></tr>
                  ))}
                </tbody>
              </table>
              <div className="hint" style={{ marginTop: 4 }}>x from the front axle rearward, y to the right, z above the ground under the tyres.</div>
            </details>
          </>
        )}
        {!r && !prev.error && <div className="hint">Working out the values</div>}
      </div>
    </Modal>
  );
}
