import { useEffect, useMemo, useState } from "react";
import { api, type ChartSpec, type RunSummary } from "../api";
import { Chart } from "../components/Chart";
import { Icon } from "../components/Icon";
import { DeleteButton, Section } from "../components/ui";
import { errorToast, useStore } from "../store";
import { deltaText, interp, lapTime } from "./math";

interface SavedLap {
  id: string; driver: string; time: number; valid: boolean; invalid_reason?: string; vehicle: string; vehicle_name: string; track: string;
  track_name: string; weather: string; created: number; mode: string; input?: string | null; gearbox?: string;
  measures?: Record<string, number | number[]>;
}
interface LoadedLap {
  key: string; label: string; time: number; valid: boolean; s: number[]; ch: Record<string, number[]>; meta: string;
  measures?: Record<string, number | number[]>;
}
const MAX = 4;

function thin(n: number, max = 1500) { return Math.max(1, Math.ceil(n / max)); }

export function LapsView() {
  const project = useStore((s) => s.project);
  const [laps, setLaps] = useState<SavedLap[]>([]);
  const [track, setTrack] = useState<string>("");
  const [loaded, setLoaded] = useState<LoadedLap[]>([]);
  const [runSel, setRunSel] = useState("");
  const refresh = () => api.get<SavedLap[]>("/drive/laps").then(setLaps).catch(errorToast);
  useEffect(() => { refresh(); }, []);
  const tracks = useMemo(() => Array.from(new Map(laps.map((l) => [l.track, l.track_name])).entries()), [laps]);
  useEffect(() => { if (!track && tracks.length) setTrack(tracks[0][0]); }, [tracks, track]);
  const shown = laps.filter((l) => !track || l.track === track);
  const runs = Object.values((project?.runs || {}) as Record<string, RunSummary>)
    .filter((r) => r.type === "vehicle.drivertest" && (r.status === "done" || r.status === "partial"));

  const toggle = async (l: SavedLap) => {
    if (loaded.some((x) => x.key === l.id)) return setLoaded(loaded.filter((x) => x.key !== l.id));
    if (loaded.length >= MAX) return;
    try {
      const full = await api.get<SavedLap & { telemetry: { s: number[]; channels: Record<string, number[]> } }>(`/drive/laps/${l.id}`);
      setLoaded((cur) => [...cur, { key: l.id, label: `${l.driver}, ${lapTime(l.time)}`, time: l.time, valid: l.valid, s: full.telemetry.s, ch: full.telemetry.channels,
        meta: `${l.vehicle_name} · ${l.track_name} · ${l.weather}`, measures: l.measures }]);
    } catch (e) { errorToast(e); }
  };
  const addRunLap = async (v: string) => {
    setRunSel("");
    if (!v || loaded.length >= MAX) return;
    const [rid, skill] = v.split(":");
    try {
      const r = await api.get<{ label: string; time: number; valid: boolean; s: number[]; channels: Record<string, number[]>; vehicle_name: string; track_name: string; weather: string }>(
        `/runs/${rid}/driver-lap?skill=${skill}`);
      const key = `${rid}:${skill}`;
      if (loaded.some((x) => x.key === key)) return;
      setLoaded((cur) => [...cur, { key, label: `${r.label}, ${lapTime(r.time)}`, time: r.time, valid: r.valid, s: r.s, ch: r.channels, meta: `${r.vehicle_name} · ${r.track_name} · ${r.weather}` }]);
    } catch (e) { errorToast(e); }
  };

  const charts = useMemo(() => {
    if (!loaded.length) return [] as ChartSpec[];
    const ref = loaded.reduce((b, l) => (l.time < b.time ? l : b), loaded[0]);
    const t0 = (l: LoadedLap) => (l.ch.t?.[0] ?? 0);
    const series = (_key: string, f: (l: LoadedLap, i: number) => number) => loaded.map((l) => {
      const k = thin(l.s.length), x: number[] = [], y: number[] = [];
      for (let i = 0; i < l.s.length; i += k) { x.push(l.s[i]); y.push(f(l, i)); }
      return { name: l.label, x, y };
    });
    const out: ChartSpec[] = [
      { title: "Speed", x_label: "Distance (m)", y_label: "Speed (km/h)", series: series("v", (l, i) => l.ch.v[i] * 3.6) },
    ];
    if (loaded.length > 1) {
      out.push({ title: `Time against ${ref.label}`, x_label: "Distance (m)", y_label: "Delta (s, + behind)",
        series: loaded.filter((l) => l !== ref).map((l) => {
          const k = thin(l.s.length), x: number[] = [], y: number[] = [];
          for (let i = 0; i < l.s.length; i += k) {
            x.push(l.s[i]);
            y.push((l.ch.t[i] - t0(l)) - (interp(ref.s, ref.ch.t, l.s[i]) - t0(ref)));
          }
          return { name: l.label, x, y };
        }) });
    }
    out.push(
      { title: "Throttle", x_label: "Distance (m)", y_label: "Pedal travel", series: series("throttle", (l, i) => l.ch.throttle[i]) },
      { title: "Brake", x_label: "Distance (m)", y_label: "Pedal travel", series: series("brake", (l, i) => l.ch.brake[i]) },
      { title: "Steering-wheel angle", x_label: "Distance (m)", y_label: "Angle (deg, + left)", series: series("swa", (l, i) => l.ch.swa[i]) },
      { title: "Lateral acceleration", x_label: "Distance (m)", y_label: "Lateral (g)", series: series("ay", (l, i) => l.ch.ay[i] / 9.81) },
      { title: "Sideslip", x_label: "Distance (m)", y_label: "Sideslip (deg)", series: series("beta", (l, i) => l.ch.beta[i]) },
      { title: "Gear", x_label: "Distance (m)", y_label: "Gear", step: true, series: series("gear", (l, i) => l.ch.gear[i]) },
    );
    return out;
  }, [loaded]);

  const fastest = loaded.length ? Math.min(...loaded.map((l) => l.time)) : null;
  const m = (l: LoadedLap, k: string, scale = 1, d = 2) => {
    const v = l.measures?.[k];
    return typeof v === "number" && isFinite(v) ? (v * scale).toFixed(d) : "–";
  };

  return (
    <div className="pv">
      <aside className="pv-list">
        <div className="row pv-list-head">
          <span className="dv-h">Saved laps</span><span className="spacer" />
          <button className="btn small ghost" onClick={refresh} title="Refresh"><Icon name="refresh" size={12} /></button>
        </div>
        {tracks.length > 1 && (
          <div className="pad" style={{ paddingTop: 0 }}>
            <select value={track} onChange={(e) => setTrack(e.target.value)}>{tracks.map(([k, n]) => <option key={k} value={k}>{n}</option>)}</select>
          </div>
        )}
        <div className="list">
          {shown.map((l) => {
            const on = loaded.some((x) => x.key === l.id);
            return (
              <div key={l.id} className="list-row pv-lap" aria-current={on}>
                <label className="row n">
                  <input type="checkbox" checked={on} disabled={!on && loaded.length >= MAX} onChange={() => toggle(l)} />
                  <span>{l.driver}</span><span className="mono-num">{lapTime(l.time)}</span>{!l.valid && <span className="badge" title={l.invalid_reason}>not counted</span>}
                </label>
                <span className="d">{l.vehicle_name} · {l.weather} · {new Date(l.created * 1000).toLocaleString()}</span>
                <span className="side-txt"><DeleteButton what="lap" name={`${l.driver} ${lapTime(l.time)}`} onConfirm={() => api.del(`/drive/laps/${l.id}`).then(() => {
                  setLoaded((c) => c.filter((x) => x.key !== l.id)); refresh();
                }).catch(errorToast)} label="" /></span>
              </div>
            );
          })}
          {!shown.length && <p className="hint pad">Laps you drive, and the automated driver's laps in the driving view, are saved here with full telemetry.</p>}
        </div>
        {runs.length > 0 && (
          <div className="pad">
            <div className="dv-h">Add an automated driver's best lap</div>
            <select value={runSel} onChange={(e) => addRunLap(e.target.value)} disabled={loaded.length >= MAX}>
              <option value="">Choose a test and driver</option>
              {runs.flatMap((r) => ["optimal", "professional", "advanced", "intermediate", "beginner"].map((sk) => (
                <option key={`${r.id}:${sk}`} value={`${r.id}:${sk}`}>{r.label || r.setup_name} · {sk}</option>)))}
            </select>
          </div>
        )}
      </aside>
      <div className="pv-main">
        {!loaded.length && <div className="pv-empty hint">Choose up to {MAX} laps to compare them: speed, time gained and lost, pedals, steering and balance along the lap.</div>}
        {loaded.length > 0 && (
          <div className="pv-inner">
            <Section title="Laps">
              <div className="pv-scroll">
                <table className="data">
                  <thead><tr><th>Lap</th><th className="num">Time</th><th className="num">To fastest</th><th className="num">Top speed</th><th className="num">Peak lateral</th>
                    <th className="num">Peak braking</th><th className="num">Rear sliding</th><th className="num">Front locking</th><th className="num">Wheelspin</th><th>Conditions</th><th /></tr></thead>
                  <tbody>
                    {loaded.map((l) => (
                      <tr key={l.key}>
                        <td>{l.label.split(",")[0]}{!l.valid && <span className="hint"> (not counted)</span>}</td>
                        <td className="num">{lapTime(l.time)}</td>
                        <td className="num">{fastest != null ? deltaText(l.time - fastest) : "–"}</td>
                        <td className="num">{m(l, "v_max_kmh", 1, 0)} km/h</td>
                        <td className="num">{m(l, "max_lat_g")} g</td>
                        <td className="num">{m(l, "max_decel_g")} g</td>
                        <td className="num">{m(l, "rear_slide_s", 1, 1)} s</td>
                        <td className="num">{m(l, "lock_front_share", 100, 1)} %</td>
                        <td className="num">{m(l, "wheelspin_share", 100, 1)} %</td>
                        <td className="hint">{l.meta}</td>
                        <td><button className="btn small ghost" onClick={() => setLoaded(loaded.filter((x) => x !== l))} title="Remove from the comparison"><Icon name="x" size={12} /></button></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="hint pv-note">All values are calculated from the recorded laps of the vehicle model. Shares are of the lap's driving time.</p>
            </Section>
            <div className="pv-charts">
              {charts.map((c, i) => <div key={i} className="pv-chart"><Chart spec={c} height={190} /></div>)}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
