import { useEffect, useMemo, useState } from "react";
import { api, type ChartSpec, type Study } from "../api";
import { errorToast, useStore } from "../store";
import { useSimType } from "../hooks";
import { Chart } from "../components/Chart";
import { Icon } from "../components/Icon";
import { DeleteButton, Empty, Modal, RunState, Section } from "../components/ui";
import { fmt, when } from "../viz/format";
import { openDock } from "../App";
import type { WorkspaceDef } from "./types";

const METHODS: [string, string, string][] = [
  ["sweep", "Sweep one parameter", "Runs the listed values of one parameter. The clearest way to see a trend."],
  ["lhs", "Space-filling sample (Latin hypercube)", "Spreads the budget evenly over every parameter range."],
  ["nsga2", "Multi-objective optimisation (NSGA-II)", "Evolves designs toward the Pareto front of the objectives. Needs a larger budget."],
  ["bayes", "Bayesian optimisation", "Builds a surrogate model to find a good design in few runs. Best for one objective."],
  ["morris", "Screening sensitivity (Morris)", "Ranks which parameters matter most for the first objective."],
  ["local", "Local sensitivity", "Small steps around the baseline: the slope of the first objective per parameter."],
];

interface Record_ { id: number; params: Record<string, number>; outputs: Record<string, any>; status: string; seconds: number; error?: string | null; verified?: boolean }
interface StudyResult { status: string; method: string; records: Record_[]; summary: any; sensitivity: any; updated: string }

function useStudy() {
  const project = useStore((s) => s.project);
  const id = useStore((s) => s.sel.study);
  return id ? project?.studies[id] : undefined;
}
const patchStudy = (s: Study, body: Record<string, unknown>) => api.patch(`/entities/studies/${s.id}`, body).catch(errorToast);

/** Metric names the base setup produces (from its latest finished run). */
function useSetupMetrics(setupId: string | undefined) {
  const project = useStore((s) => s.project);
  return useMemo(() => {
    const runs = Object.values(project?.runs || {}).filter((r) => r.setup === setupId && r.status === "done" && r.metrics);
    runs.sort((a, b) => (b.created || "").localeCompare(a.created || ""));
    return runs[0]?.metrics || {};
  }, [project, setupId]);
}

// ------------------------------------------------------------------ outline
function StudyOutline() {
  const project = useStore((s) => s.project)!;
  const sel = useStore((s) => s.sel);
  const select = useStore((s) => s.select);
  const studies = Object.values(project.studies);
  const create = () => {
    const setup = sel.setup || Object.keys(project.setups)[0];
    if (!setup) return useStore.getState().toast("Create a setup first: a study varies the inputs of one setup.", "error");
    api.post<Study>("/entities/studies", { name: `Study ${studies.length + 1}`, setup, method: "lhs", parameters: [], objectives: [], constraints: [], method_options: { n: 12 }, budget: { max_evaluations: 12 } })
      .then((s) => select({ study: s.id })).catch(errorToast);
  };
  return (
    <div className="tree">
      <div className="tree-group">
        <span className="spacer">Studies</span>
        <button className="icon-btn" title="New study" onClick={create}><Icon name="plus" /></button>
      </div>
      {!studies.length && <div className="tree-empty">A study runs a setup many times with different inputs: sweeps, sampling, optimisation and sensitivity.</div>}
      {studies.map((s) => (
        <button key={s.id} className="tree-item" aria-selected={sel.study === s.id} onClick={() => select({ study: s.id })}>
          <span className="name">{s.name}</span>
          <span className="meta">{s.status === "running" ? "running" : s.result ? `${s.result.records?.length ?? 0} designs` : "not run"}</span>
        </button>
      ))}
    </div>
  );
}

// ------------------------------------------------------------------ inspector (definition)
function targetOptions(project: any, setupId: string): [string, string][] {
  const s = project.setups[setupId];
  if (!s) return [];
  const out: [string, string][] = [];
  const st = useStore.getState().simTypes.find((t) => t.id === s.type);
  for (const p of st?.params || []) if (p.kind === "float" || p.kind === "int") out.push([`params.${p.name}`, `Setting: ${p.label}${p.unit ? ` (${p.unit})` : ""}`]);
  if (s.vehicle && project.vehicles[s.vehicle]) {
    const v = project.vehicles[s.vehicle];
    for (const [k, x] of Object.entries(v)) if (typeof x === "number") out.push([`vehicle.${k}`, `Vehicle: ${k.replace(/_/g, " ")}`]);
    for (const [k, x] of Object.entries(v.aero || {})) if (typeof x === "number") out.push([`vehicle.aero.${k}`, `Vehicle aero: ${k}`]);
  }
  if (s.environment && project.environments[s.environment]) {
    for (const i of project.environments[s.environment].instances) {
      ["x", "y", "z"].forEach((a, k) => out.push([`environment.instances.${i.id}.pose.position.${k}`, `${i.name || i.id}: position ${a} (m)`]));
      for (const r of ["yaw_deg", "pitch_deg", "roll_deg"]) out.push([`environment.instances.${i.id}.pose.${r}`, `${i.name || i.id}: ${r.replace("_deg", "")} (deg)`]);
    }
  }
  (s.wings || []).forEach((w: any, i: number) => ["incidence_deg", "chord", "span", "height"].forEach((k) => out.push([`setup.wings.${i}.${k}`, `${w.name}: ${k.replace("_deg", "")}`])));
  return out;
}

function NumIn({ value, onCommit, label, width }: { value: number | undefined; onCommit: (v: number) => void; label: string; width?: number }) {
  const [t, setT] = useState(value != null ? String(value) : "");
  useEffect(() => setT(value != null ? String(value) : ""), [value]);
  const commit = () => {
    const v = Number(t);
    if (t === "" || !Number.isFinite(v)) return setT(value != null ? String(value) : "");
    if (v !== value) onCommit(v);
  };
  return <input type="number" step="any" aria-label={label} style={width ? { width } : undefined} value={t} onChange={(e) => setT(e.target.value)} onBlur={commit} onKeyDown={(e) => e.key === "Enter" && commit()} />;
}

function StudyInspector() {
  const s = useStudy();
  const project = useStore((x) => x.project)!;
  const metrics = useSetupMetrics(s?.setup);
  const setup = s ? project.setups[s.setup] : undefined;
  const st = useSimType(setup?.type);
  const [name, setName] = useState("");
  useEffect(() => setName(s?.name || ""), [s?.name]);
  if (!s) return <Empty title="No study selected">Create a study with the + button in the outline.</Empty>;
  const params: any[] = s.parameters || [];
  const objectives: any[] = s.objectives || [];
  const constraints: any[] = s.constraints || [];
  const opts = s.method_options || {};
  const budget = s.budget || {};
  const targets = targetOptions(project, s.setup);
  const metricNames = Object.values(metrics).map((m) => [m.name, `${m.label}${m.unit ? ` (${m.unit})` : ""}`] as [string, string]);
  const setParams = (p: any[]) => patchStudy(s, { parameters: p, ...(s.method === "sweep" && p[0] ? { method_options: { ...opts, parameter: p[0].name } } : {}) });
  const running = s.status === "running";
  return (
    <>
      <Section title="Study">
        <div className="props">
          <label htmlFor="st-name">Name</label>
          <input id="st-name" type="text" value={name} onChange={(e) => setName(e.target.value)} onBlur={() => name.trim() && name !== s.name && patchStudy(s, { name: name.trim() })} />
          <label htmlFor="st-setup">Setup</label>
          <select id="st-setup" value={s.setup} onChange={(e) => patchStudy(s, { setup: e.target.value })}>
            {Object.values(project.setups).map((x) => <option key={x.id} value={x.id}>{x.name}</option>)}
          </select>
          <label htmlFor="st-method">Method</label>
          <select id="st-method" value={s.method} onChange={(e) => patchStudy(s, { method: e.target.value, method_options: e.target.value === "sweep" ? { parameter: params[0]?.name, values: [] } : e.target.value === "nsga2" ? { pop_size: 12, generations: 6 } : e.target.value === "bayes" ? { n_init: 6 } : { n: budget.max_evaluations || 12 } })}>
            {METHODS.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
          </select>
          <div className="help">{METHODS.find((m) => m[0] === s.method)?.[2]}</div>
          {s.method === "sweep" && (
            <>
              <label htmlFor="st-values">Values</label>
              <input id="st-values" type="text" defaultValue={(opts.values || []).join(", ")} key={(opts.values || []).join(",")} placeholder="e.g. 4, 6, 8, 10"
                onBlur={(e) => {
                  const v = e.target.value.split(/[,\s]+/).filter(Boolean).map(Number).filter(Number.isFinite);
                  patchStudy(s, { method_options: { ...opts, parameter: params[0]?.name, values: v }, budget: { ...budget, max_evaluations: v.length } });
                }} />
              <div className="help">Values of the first parameter below.</div>
            </>
          )}
          {s.method === "nsga2" && (
            <>
              <label>Population</label><NumIn label="Population size" value={opts.pop_size} onCommit={(v) => patchStudy(s, { method_options: { ...opts, pop_size: Math.max(4, Math.round(v)) } })} />
              <label>Generations</label><NumIn label="Generations" value={opts.generations} onCommit={(v) => patchStudy(s, { method_options: { ...opts, generations: Math.max(1, Math.round(v)) } })} />
            </>
          )}
          {s.method !== "sweep" && (
            <>
              <label>Maximum runs</label><NumIn label="Maximum runs" value={budget.max_evaluations} onCommit={(v) => patchStudy(s, { budget: { ...budget, max_evaluations: Math.max(1, Math.round(v)) }, method_options: ["lhs", "sobol", "random"].includes(s.method) ? { ...opts, n: Math.max(1, Math.round(v)) } : opts })} />
            </>
          )}
          <label>Time limit</label>
          <div className="with-unit"><NumIn label="Time limit in hours" value={budget.max_hours} onCommit={(v) => patchStudy(s, { budget: { ...budget, max_hours: v } })} /><span className="unit">h</span></div>
          {st?.resource === "light" && (
            <><label>Parallel runs</label><NumIn label="Parallel runs" value={budget.max_parallel ?? 1} onCommit={(v) => patchStudy(s, { budget: { ...budget, max_parallel: Math.max(1, Math.round(v)) } })} /></>
          )}
        </div>
      </Section>
      <Section title="Parameters" right={<button className="icon-btn" title="Add parameter" onClick={() => setParams([...params, { name: `p${params.length + 1}`, low: 0, high: 1, unit: "", target: targets[0]?.[0] || "" }])}><Icon name="plus" /></button>}>
        {!params.length && <div className="hint">Add the inputs to vary, each with a range.</div>}
        {params.map((p, i) => (
          <div key={i} className="props" style={{ padding: "6px 0", borderTop: i ? "1px solid var(--line-soft)" : 0 }}>
            <label>Varies</label>
            <div className="row">
              <select aria-label="Parameter target" value={p.target} onChange={(e) => setParams(params.map((x, j) => (j === i ? { ...x, target: e.target.value, name: e.target.value.split(".").slice(-1)[0].replace(/^\d+$/, (d) => "xyz"[+d] || d) } : x)))}>
                {!targets.some((t) => t[0] === p.target) && <option value={p.target}>{p.target}</option>}
                {targets.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
              </select>
              <button className="icon-btn" title="Remove" onClick={() => setParams(params.filter((_, j) => j !== i))}><Icon name="trash" size={14} /></button>
            </div>
            <label>Name</label>
            <input type="text" aria-label="Parameter name" defaultValue={p.name} key={p.name} onBlur={(e) => e.target.value && e.target.value !== p.name && setParams(params.map((x, j) => (j === i ? { ...x, name: e.target.value } : x)))} />
            <label>Range</label>
            <div className="row">
              <NumIn label="Low" value={p.low} onCommit={(v) => setParams(params.map((x, j) => (j === i ? { ...x, low: v } : x)))} />
              <span className="hint">to</span>
              <NumIn label="High" value={p.high} onCommit={(v) => setParams(params.map((x, j) => (j === i ? { ...x, high: v } : x)))} />
            </div>
            <label>Baseline</label>
            <NumIn label="Baseline" value={p.baseline} onCommit={(v) => setParams(params.map((x, j) => (j === i ? { ...x, baseline: v } : x)))} />
          </div>
        ))}
      </Section>
      <Section title="Objectives" right={<button className="icon-btn" title="Add objective" onClick={() => patchStudy(s, { objectives: [...objectives, { name: metricNames[0]?.[0] || "", direction: "min", weight: 1 }] })}><Icon name="plus" /></button>}>
        {!metricNames.length && <div className="hint">Run the setup once so its result names are known.</div>}
        {objectives.map((o, i) => (
          <div key={i} className="row" style={{ marginBottom: 4 }}>
            <select aria-label="Objective" style={{ flex: 1 }} value={o.name} onChange={(e) => patchStudy(s, { objectives: objectives.map((x, j) => (j === i ? { ...x, name: e.target.value, unit: metrics[e.target.value]?.unit || "" } : x)) })}>
              {!metricNames.some((m) => m[0] === o.name) && <option value={o.name}>{o.name}</option>}
              {metricNames.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
            </select>
            <select aria-label="Direction" style={{ width: 92 }} value={o.direction} onChange={(e) => patchStudy(s, { objectives: objectives.map((x, j) => (j === i ? { ...x, direction: e.target.value } : x)) })}>
              <option value="min">Minimise</option><option value="max">Maximise</option>
            </select>
            <button className="icon-btn" title="Remove" onClick={() => patchStudy(s, { objectives: objectives.filter((_, j) => j !== i) })}><Icon name="trash" size={14} /></button>
          </div>
        ))}
      </Section>
      <Section title="Constraints" open={constraints.length > 0} right={<button className="icon-btn" title="Add constraint" onClick={() => patchStudy(s, { constraints: [...constraints, { name: metricNames[0]?.[0] || "", kind: "<=", limit: 0 }] })}><Icon name="plus" /></button>}>
        {!constraints.length && <div className="hint">Designs that break a constraint are kept in the table but never recommended.</div>}
        {constraints.map((c, i) => (
          <div key={i} className="row" style={{ marginBottom: 4 }}>
            <select aria-label="Constrained result" style={{ flex: 1 }} value={c.name} onChange={(e) => patchStudy(s, { constraints: constraints.map((x, j) => (j === i ? { ...x, name: e.target.value } : x)) })}>
              {metricNames.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
            </select>
            <select aria-label="Comparison" style={{ width: 48 }} value={c.kind} onChange={(e) => patchStudy(s, { constraints: constraints.map((x, j) => (j === i ? { ...x, kind: e.target.value } : x)) })}>
              <option value="<=">≤</option><option value=">=">≥</option>
            </select>
            <NumIn label="Limit" width={80} value={c.limit} onCommit={(v) => patchStudy(s, { constraints: constraints.map((x, j) => (j === i ? { ...x, limit: v } : x)) })} />
            <button className="icon-btn" title="Remove" onClick={() => patchStudy(s, { constraints: constraints.filter((_, j) => j !== i) })}><Icon name="trash" size={14} /></button>
          </div>
        ))}
      </Section>
      <div className="pad stack" style={{ gap: 6 }}>
        <div className="row">
          <button className="btn primary" disabled={running || !params.length || !objectives.length} onClick={() => api.post(`/studies/${s.id}/run`).then(() => openDock("jobs")).catch(errorToast)}>
            <Icon name="play" size={14} />{running ? "Running" : "Run study"}
          </button>
          <DeleteButton what="study" name={s.name} onConfirm={() => api.del(`/entities/studies/${s.id}`)}
            detail={<div className="hint">Runs it produced stay in Analytics.</div>} />
        </div>
        <div className="help">Every design is a full run of the setup at its preset. Identical designs are reused from the cache.</div>
      </div>
    </>
  );
}

// ------------------------------------------------------------------ results page
function StudyPage() {
  const s = useStudy();
  const project = useStore((x) => x.project);
  const select = useStore((x) => x.select);
  const setWorkspace = useStore((x) => x.setWorkspace);
  const [apply, setApply] = useState<Record_ | null>(null);
  if (!project) return null;
  if (!s) return <div className="page-inner"><Empty title="No study selected">Select a study in the outline, or create one to vary a setup's inputs.</Empty></div>;
  const res: StudyResult | undefined = s.result;
  const objectives: any[] = s.objectives || [];
  const params: any[] = s.parameters || [];
  const metricLabel = (n: string) => {
    for (const r of Object.values(project.runs)) if (r.metrics?.[n]) return `${r.metrics[n].label}${r.metrics[n].unit ? ` (${r.metrics[n].unit})` : ""}`;
    return n;
  };
  const ok = (res?.records || []).filter((r) => r.status === "ok" || r.status === "cached");
  const pareto = new Set<number>(res?.summary?.pareto_ids || []);
  const best = res?.summary?.best_balance_id;
  const charts: ChartSpec[] = [];
  if (res && objectives.length >= 2) {
    const [a, b] = objectives;
    const pts = ok.filter((r) => Number.isFinite(r.outputs[a.name]) && Number.isFinite(r.outputs[b.name]));
    charts.push({
      title: "Trade-off between the first two objectives", x_label: metricLabel(a.name), y_label: metricLabel(b.name), kind: "scatter",
      series: [
        { name: "Designs", x: pts.filter((r) => !pareto.has(r.id)).map((r) => r.outputs[a.name]), y: pts.filter((r) => !pareto.has(r.id)).map((r) => r.outputs[b.name]) },
        { name: "Pareto front (best trade-offs)", x: pts.filter((r) => pareto.has(r.id)).map((r) => r.outputs[a.name]), y: pts.filter((r) => pareto.has(r.id)).map((r) => r.outputs[b.name]) },
      ],
    });
  }
  if (res && (s.method === "sweep" || params.length === 1)) {
    const p = params[0];
    for (const o of objectives) {
      const pts = ok.filter((r) => Number.isFinite(r.outputs[o.name])).sort((x, y) => x.params[p.name] - y.params[p.name]);
      charts.push({ title: `${metricLabel(o.name)} against ${p.name}`, x_label: `${p.name}${p.unit ? ` (${p.unit})` : ""}`, y_label: metricLabel(o.name), series: [{ name: o.name, x: pts.map((r) => r.params[p.name]), y: pts.map((r) => r.outputs[o.name]) }] });
    }
  }
  const sens: any[] | null = Array.isArray(res?.sensitivity) ? res!.sensitivity : null;
  if (sens && sens.length) {
    const key = "mu_star" in sens[0] ? "mu_star" : "effect_over_range";
    charts.push({ title: key === "mu_star" ? `Influence on ${metricLabel(objectives[0]?.name)} (Morris μ*)` : `Change in ${metricLabel(objectives[0]?.name)} over each parameter's range`, x_label: "", y_label: key === "mu_star" ? "μ*" : "Effect", kind: "bar", categories: sens.map((r) => r.parameter), series: [{ name: "Effect", x: sens.map((_, i) => i), y: sens.map((r) => Math.abs(r[key])) }] });
  }
  const runOf = (r: Record_) => r.outputs?._run as string | undefined;
  return (
    <div className="page-inner" style={{ maxWidth: 1200 }}>
      <h1>{s.name}</h1>
      <p className="lede">
        {METHODS.find((m) => m[0] === s.method)?.[1]} of {project.setups[s.setup]?.name || "a missing setup"}
        {res && ` · ${res.status === "running" ? "running" : `finished ${when(res.updated)}`}`}
      </p>
      {!res && <div className="callout">Define parameters and objectives in the panel on the right, then run the study. Results appear here as each design finishes.</div>}
      {res && (
        <>
          <div className="row wrap" style={{ gap: 20, marginBottom: 12 }}>
            <span><b>{res.summary?.evaluations ?? ok.length}</b> <span className="hint">designs run</span></span>
            {res.summary?.cached > 0 && <span><b>{res.summary.cached}</b> <span className="hint">reused from cache</span></span>}
            {res.summary?.failed > 0 && <span><b>{res.summary.failed}</b> <span className="hint">failed</span></span>}
            {res.summary?.feasible != null && <span><b>{res.summary.feasible}</b> <span className="hint">meet every constraint</span></span>}
            {pareto.size > 0 && <span><b>{pareto.size}</b> <span className="hint">on the Pareto front</span></span>}
          </div>
          <div className="callout" style={{ marginBottom: 16 }}>
            Each design was simulated at the setup's {project.setups[s.setup]?.preset || "standard"} preset. Before adopting a design, run it on its own at high fidelity and compare it with the baseline.
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(420px, 1fr))", gap: "16px 28px" }}>
            {charts.map((c) => <Chart key={c.title} spec={c} height={240} />)}
          </div>
          <h2>Designs</h2>
          <div style={{ overflowX: "auto" }}>
            <table className="data">
              <thead>
                <tr>
                  <th className="num">#</th>
                  {params.map((p) => <th key={p.name} className="num">{p.name}{p.unit && ` (${p.unit})`}</th>)}
                  {objectives.map((o) => <th key={o.name} className="num">{metricLabel(o.name)} {o.direction === "min" ? "↓" : "↑"}</th>)}
                  <th>State</th><th></th>
                </tr>
              </thead>
              <tbody>
                {(res.records || []).map((r) => (
                  <tr key={r.id}>
                    <td className="num">{r.id}</td>
                    {params.map((p) => <td key={p.name} className="num">{fmt(r.params[p.name], 4)}</td>)}
                    {objectives.map((o) => <td key={o.name} className="num">{Number.isFinite(r.outputs?.[o.name]) ? fmt(r.outputs[o.name], 4) : ""}</td>)}
                    <td>
                      <span className="row" style={{ gap: 4 }}>
                        {r.status === "failed" ? <RunState status="failed" /> : r.status === "cached" ? <span className="badge">Cached</span> : null}
                        {pareto.has(r.id) && <span className="badge good"><Icon name="check" size={12} />Pareto</span>}
                        {best === r.id && <span className="badge">Best balance</span>}
                      </span>
                    </td>
                    <td style={{ textAlign: "right" }}>
                      {runOf(r) && project.runs[runOf(r)!] && <button className="btn small ghost" onClick={() => { select({ run: runOf(r) }); setWorkspace("analytics"); }}>Results</button>}
                      {r.status !== "failed" && <button className="btn small" onClick={() => setApply(r)}>Apply</button>}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
      {apply && (
        <Modal title={`Apply design ${apply.id}`} onClose={() => setApply(null)} foot={
          <>
            <button className="btn" onClick={() => setApply(null)}>Cancel</button>
            <button className="btn primary" onClick={() => api.post(`/studies/${s.id}/apply/${apply.id}`).then(() => useStore.getState().toast(`Applied design ${apply.id} as a new project version`)).catch(errorToast).finally(() => setApply(null))}>Apply design</button>
          </>
        }>
          <p style={{ marginTop: 0 }}>Writes these values into the setup and the models, vehicle or environment it uses, and saves a project version you can restore:</p>
          <table className="data"><tbody>{params.map((p) => <tr key={p.name}><td>{p.name}</td><td className="num">{fmt(apply.params[p.name], 5)} {p.unit}</td></tr>)}</tbody></table>
          <p className="hint" style={{ marginBottom: 0 }}>Earlier runs are kept and marked out of date.</p>
        </Modal>
      )}
    </div>
  );
}

export const optimiseWs: WorkspaceDef = {
  id: "optimise",
  label: "Optimise",
  needsProject: true,
  Outline: StudyOutline,
  outlineTitle: "Studies",
  Inspector: StudyInspector,
  inspectorTitle: "Study definition",
  Page: StudyPage,
};
