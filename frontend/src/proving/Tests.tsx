import { useEffect, useMemo, useState } from "react";
import { api, type RunRecord, type RunSummary, type Setup } from "../api";
import { Chart } from "../components/Chart";
import { CopyStats, type StatRow } from "../components/CopyStats";
import { Icon } from "../components/Icon";
import { Section, SimStatus } from "../components/ui";
import { errorToast, runSetupAction, useStore } from "../store";
import { deltaText, lapTime } from "./math";

const SKILL_NAMES: Record<string, string> = { beginner: "Beginner", intermediate: "Intermediate", advanced: "Advanced", professional: "Professional", optimal: "Optimal" };
const SCORE_ORDER = ["overall", "pace", "drivability", "stability", "predictability", "mistake_recovery", "difficulty"];
const SCORE_LABEL: Record<string, string> = { overall: "Overall", pace: "Pace", drivability: "Drivability", stability: "Stability", predictability: "Predictability", mistake_recovery: "Mistake recovery", difficulty: "Difficulty" };
const WEATHER: [string, string][] = [["dry", "Dry"], ["hot", "Dry, hot"], ["cold", "Dry, cold"], ["damp", "Damp"], ["wet", "Wet"], ["standing_water", "Standing water"], ["snow", "Packed snow"], ["ice", "Ice"]];

/** Calculated (from the physics), estimated (a fit or a model of a driver) or judgement (a scoring rule): said everywhere. */
export function Basis({ basis }: { basis?: string }) {
  if (!basis) return null;
  const b = basis.split(":")[0].split(" ")[0];
  const cls = b === "calculated" ? "good" : b === "judgement" ? "" : "warning";
  const label = b === "calculated" ? "Calculated" : b === "judgement" ? "Judgement" : b === "estimated" ? "Estimated" : b;
  return <span className={`badge ${cls}`} title={basis}>{label}</span>;
}

function fmt(x: number | null | undefined, d = 1, unit = "") {
  return x == null || !isFinite(x) ? "–" : `${x.toFixed(d)}${unit}`;
}

// ------------------------------------------------------------------ new test
function NewTest({ onCreated }: { onCreated: (sid: string) => void }) {
  const project = useStore((s) => s.project);
  const vehicles = Object.values((project?.vehicles || {}) as Record<string, { id: string; name: string }>);
  const tracks = Object.values((project?.tracks || {}) as Record<string, { id: string; name: string }>);
  const [vid, setVid] = useState(vehicles[0]?.id || "");
  const [track, setTrack] = useState("handling");
  const [weather, setWeather] = useState<string[]>(["dry"]);
  const [skills, setSkills] = useState<string[]>(["beginner", "intermediate", "professional", "optimal"]);
  const [laps, setLaps] = useState(6);
  const [verify, setVerify] = useState(true);
  const [more, setMore] = useState<string[]>([]);
  const toggle = (list: string[], k: string) => (list.includes(k) ? list.filter((x) => x !== k) : [...list, k]);
  const create = async () => {
    const params: Record<string, unknown> = { laps, verify, weather: weather[0] || "dry", also_weather: weather.slice(1).join(","), also_vehicles: more.join(",") };
    for (const k of Object.keys(SKILL_NAMES)) params[`skill_${k}`] = skills.includes(k);
    const name = `Driver test, ${vehicles.find((v) => v.id === vid)?.name ?? ""}`;
    try {
      const s = await api.post<Setup>("/entities/setups", { name, type: "vehicle.drivertest", vehicle: vid, track, preset: "standard", params });
      await runSetupAction(s.id);
      onCreated(s.id);
    } catch (e) { errorToast(e); }
  };
  const drives = skills.length * Math.max(weather.length, 1) * (1 + more.length);
  return (
    <div className="pv-new">
      <div className="props">
        <label>Vehicle</label>
        <select value={vid} onChange={(e) => setVid(e.target.value)}>{vehicles.map((v) => <option key={v.id} value={v.id}>{v.name}</option>)}</select>
        <label>Compare with</label>
        <div className="pv-checks">
          {vehicles.filter((v) => v.id !== vid).map((v) => (
            <label key={v.id} className="row"><input type="checkbox" checked={more.includes(v.id)} onChange={() => setMore(toggle(more, v.id))} />{v.name}</label>
          ))}
          {vehicles.length < 2 && <span className="hint">Other vehicles of this project appear here.</span>}
        </div>
        <label>Track</label>
        <select value={track} onChange={(e) => setTrack(e.target.value)}>
          <option value="handling">Veltr handling circuit</option><option value="nordschleife">Nordschleife (20.8 km)</option>
          <option value="oval">Oval</option><option value="skidpad">Skidpad</option>
          {tracks.map((t) => <option key={t.id} value={t.id}>{t.name}</option>)}
        </select>
        <label>Weather</label>
        <div className="pv-checks">
          {WEATHER.map(([k, l]) => <label key={k} className="row"><input type="checkbox" checked={weather.includes(k)} onChange={() => setWeather(toggle(weather, k))} />{l}</label>)}
        </div>
        <label>Drivers</label>
        <div className="pv-checks">
          {Object.entries(SKILL_NAMES).map(([k, l]) => <label key={k} className="row"><input type="checkbox" checked={skills.includes(k)} onChange={() => setSkills(toggle(skills, k))} />{l}</label>)}
        </div>
        <label>Laps per driver</label>
        <input type="number" min={2} max={40} value={laps} onChange={(e) => setLaps(Math.max(2, Math.min(40, +e.target.value)))} />
        <label>Check suggestions</label>
        <label className="row" title="Drive the top suggested changes to see whether they help"><input type="checkbox" checked={verify} onChange={(e) => setVerify(e.target.checked)} />Drive them</label>
      </div>
      <div className="row" style={{ marginTop: 10 }}>
        <button className="btn primary" disabled={!vid || !skills.length || !weather.length} onClick={create}><Icon name="play" size={13} />Run {drives} drive{drives === 1 ? "" : "s"}</button>
        <span className="hint">Every option, tracks and repeats are in the Simulation workspace.</span>
      </div>
    </div>
  );
}

// ------------------------------------------------------------------ results of one test case
function CaseView({ run, c }: { run: RunRecord; c: any }) {
  const ev = c.evaluation || {};
  const skills: string[] = Object.keys(c.drivers || {});
  const scores = ev.scores || {};
  const adapt = ev.adaptation || {};
  const rows: StatRow[] = [];
  for (const sk of skills) {
    const a = adapt[sk] || {};
    rows.push([`${SKILL_NAMES[sk]}: best lap`, "", c.drivers[sk].best_lap, "s"]);
    if (a.time_to_adapt_s != null) rows.push([`${SKILL_NAMES[sk]}: time to get used to the car`, "", a.time_to_adapt_s, "s"]);
  }
  for (const k of SCORE_ORDER) if (scores[k]) rows.push([`Score: ${SCORE_LABEL[k]}`, "", scores[k].value, "/100"]);
  const verification = ev.verification;
  return (
    <>
      <Section title="Drivers" right={<CopyStats title={`${run.label || run.setup_name}: ${c.label}`} rows={() => rows} />}>
        <div className="pv-scroll">
          <table className="data">
            <thead>
              <tr>
                <th>Driver</th><th className="num">Best lap</th><th className="num">Of the limit</th><th className="num">Laps to get used to the car</th>
                <th className="num">Driving time</th><th className="num">Distance</th><th className="num">Gained</th><th className="num">Incidents</th><th>Status</th>
              </tr>
            </thead>
            <tbody>
              {skills.map((sk) => {
                const d = c.drivers[sk], a = adapt[sk] || {};
                const inc = d.repeats.reduce((n: number, r: any) => n + r.laps.reduce((m: number, l: any) => m + l.incidents, 0), 0);
                return (
                  <tr key={sk}>
                    <td>{SKILL_NAMES[sk]}{d.repeats.length > 1 ? <span className="hint"> ×{d.repeats.length}</span> : null}</td>
                    <td className="num">{lapTime(d.best_lap)}</td>
                    <td className="num" title="Quasi-steady lap on the same line over the best lap: the share of the car's calculated limit the driver used">{c.qss_lap && d.best_lap ? `${((100 * c.qss_lap) / d.best_lap).toFixed(1)} %` : "–"}</td>
                    <td className="num">{a.settled_lap != null ? fmt(a.settled_lap, 0) : "–"}</td>
                    <td className="num">{a.time_to_adapt_s != null ? `${(a.time_to_adapt_s / 60).toFixed(1)} min` : "–"}</td>
                    <td className="num">{a.distance_to_adapt_m != null ? `${(a.distance_to_adapt_m / 1000).toFixed(1)} km` : "–"}</td>
                    <td className="num">{a.improvement_pct != null ? `${a.improvement_pct.toFixed(1)} %` : "–"}</td>
                    <td className="num">{inc}</td>
                    <td className="hint">{a.status}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="hint pv-note">
          “Laps to get used to the car” is the lap after which a driver's lap times stop improving beyond their own lap-to-lap scatter; time and
          distance are the driving up to the end of that lap. They are <b>calculated</b> from the simulated laps; the way the drivers learn is a
          model of a driver, an <b>approximation</b>. The optimal driver knows the car from the start. Quasi-steady limit on this line: {lapTime(c.qss_lap)}.
        </p>
      </Section>

      <Section title="Scores" right={<Basis basis="judgement: scores combine calculated measures by stated rules" />}>
        <div className="pv-scores">
          {SCORE_ORDER.filter((k) => scores[k]).map((k) => (
            <div key={k} className="pv-score" title={ev.rules?.[k]}>
              <span className="n">{SCORE_LABEL[k]}</span>
              <span className="bar"><i style={{ width: `${Math.max(0, Math.min(100, scores[k].value))}%` }} /></span>
              <span className="v mono-num">{Math.round(scores[k].value)}</span>
            </div>
          ))}
        </div>
        <p className="hint pv-note">Hover a score for its rule. Difficulty is high when the car is hard to drive (100 = very hard); the other scores are better when higher.</p>
      </Section>

      <Section title={`Findings (${(ev.findings || []).length})`}>
        {(ev.findings || []).length === 0 && <p className="hint pad">No handling, tyre, brake or gearing problems over the thresholds.</p>}
        {(ev.findings || []).map((f: any, i: number) => (
          <div key={i} className="insight">
            <div className="head">
              <span className="title">{f.title}</span>
              <Basis basis={f.basis} />
            </div>
            <div className="summary">{f.text}</div>
          </div>
        ))}
      </Section>

      <Section title="Suggested changes">
        {(ev.suggestions || []).length === 0 && <p className="hint pad">No changes suggested.</p>}
        {(ev.suggestions || []).map((s: any, i: number) => {
          const v = s.verified;
          const good = v && (v.verdict === "faster" || v.verdict.startsWith("same pace,"));
          const bad = v && (v.verdict === "slower" || v.verdict.startsWith("worse"));
          return (
            <div key={i} className="suggestion pv-sugg">
              <div className="row">
                <span className="what">{s.title}</span>
                <span className="spacer" />
                {v ? <span className={`badge ${good ? "good" : bad ? "serious" : ""}`} title={verification?.driver}>
                  {v.verdict}{v.delta_s != null ? ` ${deltaText(v.delta_s)} s` : ""}
                </span> : <span className="badge" title="Not driven: only the top suggestions are checked">Not checked</span>}
              </div>
              <div className="why">For: {(s.addresses || []).join("; ")}</div>
              {v && <div className="tradeoffs">Checked by driving: {v.lap_times?.map((t: number) => lapTime(t)).join(", ")} ({v.incidents} incident{v.incidents === 1 ? "" : "s"}).</div>}
            </div>
          );
        })}
        {verification && <p className="hint pv-note">Checks: {verification.driver} Base car: mean of the last laps {lapTime(verification.base?.mean_last)}. A check drives the car once more; it shows the direction of a change on this track, not a guaranteed gain.</p>}
      </Section>

      {ev.corner_times && Object.keys(ev.corner_times).length > 0 && (
        <Section title="Corners" open={false}>
          <div className="pv-scroll">
            <table className="data">
              <thead><tr><th>Corner</th><th>Direction</th><th className="num">Radius</th>{Object.keys(ev.corner_times).map((k) => <th key={k} className="num">{SKILL_NAMES[k]}</th>)}</tr></thead>
              <tbody>
                {(c.corners || []).map((cn: any, i: number) => (
                  <tr key={i}>
                    <td>{cn.id}{cn.name ? <span className="hint"> {cn.name}</span> : null}</td><td>{cn.direction}</td><td className="num">{Math.round(cn.radius)} m</td>
                    {Object.keys(ev.corner_times).map((k) => <td key={k} className="num">{fmt(ev.corner_times[k][i], 2, " s")}</td>)}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="hint pv-note">Best clean time through each corner zone (braking, corner and exit).</p>
        </Section>
      )}

      {(ev.incidents || []).length > 0 && (
        <Section title="Where the incidents happened" open={false}>
          <div className="pv-scroll">
            <table className="data">
              <thead><tr><th>Corner</th><th className="num">Spins and offs</th><th>Drivers</th><th>Main cause (from the telemetry before each)</th></tr></thead>
              <tbody>
                {ev.incidents.map((x: any, i: number) => (
                  <tr key={i}>
                    <td>{x.corner ?? "between corners"}{x.corner && c.corners?.[x.corner - 1]?.name ? <span className="hint"> {c.corners[x.corner - 1].name}</span> : null}</td>
                    <td className="num">{x.count}</td>
                    <td>{Object.entries(x.by_skill || {}).map(([k, n]) => `${SKILL_NAMES[k] || k} ${n}`).join(", ")}</td>
                    <td className="hint" style={{ whiteSpace: "normal" }}>{x.main_cause}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Section>
      )}
    </>
  );
}

// ------------------------------------------------------------------ the view
export function TestsView() {
  const project = useStore((s) => s.project);
  const jobs = useStore((s) => s.jobs);
  const runs = useMemo(() => Object.values((project?.runs || {}) as Record<string, RunSummary>)
    .filter((r) => r.type === "vehicle.drivertest").sort((a, b) => (b.created || "").localeCompare(a.created || "")), [project?.runs]);
  const [sel, setSel] = useState<string | null>(null);
  const [run, setRun] = useState<RunRecord | null>(null);
  const [ci, setCi] = useState(0);
  const [showNew, setShowNew] = useState(false);
  const selected = sel || runs.find((r) => r.status === "done" || r.status === "partial")?.id || null;
  const selRun = runs.find((r) => r.id === selected);
  useEffect(() => {
    if (!selected || !selRun || (selRun.status !== "done" && selRun.status !== "partial")) { setRun(null); return; }
    let live = true;
    api.get<RunRecord>(`/runs/${selected}`).then((r) => { if (live) { setRun(r); setCi(0); } }).catch(errorToast);
    return () => { live = false; };
  }, [selected, selRun?.status]); // eslint-disable-line react-hooks/exhaustive-deps
  const active = Object.values(jobs).filter((j) => (j.status === "running" || j.status === "queued") && runs.some((r) => r.id === j.meta?.run));
  const cases: any[] = run?.summary?.cases || [];
  const c = cases[ci];
  const charts = run?.charts || {};

  return (
    <div className="pv">
      <aside className="pv-list">
        <div className="row pv-list-head">
          <span className="dv-h">Automated driver tests</span><span className="spacer" />
          <button className="btn small" onClick={() => setShowNew((x) => !x)}><Icon name="plus" size={12} />New</button>
        </div>
        {showNew && <NewTest onCreated={() => { setShowNew(false); setSel(null); }} />}
        {active.map((j) => (
          <div key={j.id} className="pv-job">
            <div className="row"><span>{j.title}</span><span className="spacer" /><span className="hint mono-num">{Math.round(100 * j.progress)} %</span></div>
            <div className="progress"><i style={{ width: `${100 * j.progress}%` }} /></div>
            <div className="hint">{j.message}</div>
            {j.live?.drivertest?.drives && (
              <div className="hint">{Object.entries(j.live.drivertest.drives as Record<string, any[]>).map(([sk, ds]) =>
                `${SKILL_NAMES[sk]}: ${ds.map((d) => lapTime(Math.min(...d.laps))).join(", ")}`).join(" · ")}</div>
            )}
          </div>
        ))}
        <div className="list">
          {runs.map((r) => (
            <button key={r.id} className="list-row" aria-current={r.id === selected} onClick={() => setSel(r.id)}>
              <span className="n">{r.label || r.setup_name}</span>
              <span className="d">{new Date(r.created).toLocaleString()} · {r.status}</span>
              <span className="side-txt mono-num">{r.metrics?.best_lap_optimal ? lapTime(r.metrics.best_lap_optimal.value) : ""}</span>
            </button>
          ))}
          {!runs.length && !showNew && <p className="hint pad">No automated tests yet. Start one with New: the drivers drive your car lap after lap, and the results appear here.</p>}
        </div>
      </aside>
      <div className="pv-main">
        {!run && <div className="pv-empty hint">{selRun ? `This test is ${selRun.status}.` : "Choose a test, or start a new one."}</div>}
        {run && c && (
          <div className="pv-inner">
            <div className="row pv-title">
              <h2>{run.label || run.setup_name}</h2>
              <SimStatus status={run.sim_status} title={run.validation} />
              <span className="spacer" />
              {cases.length > 1 && (
                <select value={ci} onChange={(e) => setCi(+e.target.value)} style={{ width: "auto" }}>
                  {cases.map((x: any, i: number) => <option key={i} value={i}>{x.label}</option>)}
                </select>
              )}
            </div>
            <p className="hint">{c.vehicle_name} · {c.track_name} ({(c.track_length_m / 1000).toFixed(2)} km) · {c.weather_name} · {run.summary.laps} laps per driver
              {run.summary.repeats > 1 ? `, ${run.summary.repeats} repeats` : ""} · {run.summary.drives} drives in {Math.round(run.summary.wall_s)} s</p>
            {run.summary.partial && <div className="callout warning">The test was stopped early: {run.summary.drives} of {run.summary.drives_requested} drives finished.</div>}
            <CaseView run={run} c={c} />
            <Section title="Charts">
              <div className="pv-charts">
                {Object.entries(charts).map(([k, spec]) => <div key={k} className="pv-chart"><Chart spec={spec} height={200} /></div>)}
              </div>
              {cases.length > 1 && <p className="hint pv-note">The charts show the first test case; the table above follows the case you choose.</p>}
            </Section>
            <Section title="Assumptions and limits" open={false}>
              <ul className="pv-assume">{run.assumptions.map((a, i) => <li key={i}>{a}</li>)}</ul>
            </Section>
          </div>
        )}
      </div>
    </div>
  );
}
