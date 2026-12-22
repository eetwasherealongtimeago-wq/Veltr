import { useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import { api, type RunSummary } from "../api";
import { Icon } from "../components/Icon";
import { engineRange } from "../sound/SoundPanel";
import { resolveLoops, sound, type EngineSound, type SoundConfig } from "../sound/engine";
import { useSoundDesign } from "../sound/SynthPanel";
import { synthPlayer } from "../sound/synth/player";
import { errorToast, useStore } from "../store";
import { deltaText, lapTime, tyreWindow, sectionAt } from "./math";
import { CAMERAS, DriveScene, loadCarModel, type CameraMode, type Frame } from "./scene";
import { DriveClient, InputCapture, type Ready, type StartConfig } from "./session";

const WEATHER: [string, string][] = [["dry", "Dry"], ["hot", "Dry, hot"], ["cold", "Dry, cold"], ["damp", "Damp"], ["wet", "Wet"],
  ["standing_water", "Standing water"], ["snow", "Packed snow"], ["ice", "Ice"]];
const SKILLS: [string, string][] = [["beginner", "Beginner"], ["intermediate", "Intermediate"], ["advanced", "Advanced"], ["professional", "Professional"], ["optimal", "Optimal"]];
const CFG_KEY = "veltr.drive.cfg";

interface SavedLap { id: string; driver: string; time: number; valid: boolean; vehicle: string; vehicle_name: string; track: string; track_name: string; weather: string; created: number }

function loadCfg(): StartConfig {
  const d: StartConfig = { vehicle: "", track: "handling", weather: "dry", mode: "human", skill: "professional", input: "keyboard", gearbox: "sequential",
    auto_clutch: true, abs: true, tc: false, tyres: "warm", time_scale: 1, reference: null };
  try { return { ...d, ...JSON.parse(localStorage.getItem(CFG_KEY) || "{}") }; } catch { return d; }
}

function useClient(client: DriveClient) {
  return useSyncExternalStore((f) => client.subscribe(f), () => client.status + "|" + client.error + "|" + client.laps.length + "|" + client.running + "|" + (client.ready ? 1 : 0) + "|" + client.incidents.length);
}

// ------------------------------------------------------------------ setup panel
function Setup({ cfg, set, laps, running, onStart, onStop, status }: {
  cfg: StartConfig; set: (p: Partial<StartConfig>) => void; laps: SavedLap[]; running: boolean; onStart: () => void; onStop: () => void; status: string;
}) {
  const project = useStore((s) => s.project);
  const [builtin, setBuiltin] = useState<Record<string, { name: string; length_m: number }>>({});
  useEffect(() => { api.get<Record<string, { name: string; length_m: number }>>("/tracks/builtin").then(setBuiltin).catch(() => {}); }, []);
  const vehicles = Object.values((project?.vehicles || {}) as Record<string, { id: string; name: string }>);
  const tracks = Object.values((project?.tracks || {}) as Record<string, { id: string; name: string }>);
  const runs = Object.values((project?.runs || {}) as Record<string, RunSummary>)
    .filter((r) => r.type === "vehicle.drivertest" && (r.status === "done" || r.status === "partial"))
    .sort((a, b) => (b.created || "").localeCompare(a.created || ""));
  const ref = cfg.reference;
  const refValue = !ref ? "" : ref.lap ? `lap:${ref.lap}` : `run:${ref.run}:${ref.skill}`;
  const setRef = (v: string) => {
    if (!v) return set({ reference: null });
    const [k, a, b] = v.split(":");
    set({ reference: k === "lap" ? { lap: a } : { run: a, case: 0, skill: b } });
  };
  const human = cfg.mode === "human";
  const lapsHere = laps.filter((l) => l.track === cfg.track);
  return (
    <div className="dv-setup">
      <div className="props">
        <label>Vehicle</label>
        <select value={cfg.vehicle} onChange={(e) => set({ vehicle: e.target.value })} disabled={running}>
          {!vehicles.length && <option value="">No vehicles in this project</option>}
          {vehicles.map((v) => <option key={v.id} value={v.id}>{v.name}</option>)}
        </select>
        <label>Track</label>
        <select value={cfg.track} onChange={(e) => set({ track: e.target.value, reference: null })} disabled={running}>
          {Object.entries(builtin).map(([k, t]) => <option key={k} value={k}>{t.name} ({(t.length_m / 1000).toFixed(2)} km)</option>)}
          {tracks.map((t) => <option key={t.id} value={t.id}>{t.name}</option>)}
        </select>
        <label>Weather</label>
        <select value={cfg.weather} onChange={(e) => set({ weather: e.target.value })} disabled={running}>
          {WEATHER.map(([k, l]) => <option key={k} value={k}>{l}</option>)}
        </select>
        <label>Wind</label>
        <div className="with-unit"><input type="number" min={0} max={40} step={1} value={cfg.wind_speed ?? 0} disabled={running}
          onChange={(e) => set({ wind_speed: +e.target.value })} /><span className="unit">m/s</span></div>
        <label>Driver</label>
        <div className="seg">
          <button aria-pressed={human} disabled={running} onClick={() => set({ mode: "human" })}>You</button>
          <button aria-pressed={!human} disabled={running} onClick={() => set({ mode: "ai" })}>Automated</button>
        </div>
        {!human && <>
          <label>Skill</label>
          <select value={cfg.skill} onChange={(e) => set({ skill: e.target.value })} disabled={running}>
            {SKILLS.map(([k, l]) => <option key={k} value={k}>{l}</option>)}
          </select>
          <label>Playback</label>
          <select value={cfg.time_scale ?? 1} onChange={(e) => set({ time_scale: +e.target.value })} disabled={running}>
            {[1, 2, 4, 8].map((x) => <option key={x} value={x}>{x === 1 ? "Real time" : `${x}× real time`}</option>)}
          </select>
        </>}
        {human && <>
          <label>Input</label>
          <select value={cfg.input} onChange={(e) => set({ input: e.target.value })} disabled={running}>
            <option value="keyboard">Keyboard</option>
            <option value="gamepad">Controller (browser)</option>
            <option value="device">Wheel, pedals or controller</option>
          </select>
          <label>Gearbox</label>
          <select value={cfg.gearbox} onChange={(e) => set({ gearbox: e.target.value })} disabled={running}>
            <option value="automatic">Automatic</option>
            <option value="sequential">Sequential (paddles)</option>
            <option value="h_pattern">H-pattern</option>
          </select>
          <label>Clutch</label>
          <select value={cfg.auto_clutch ? "auto" : "manual"} onChange={(e) => set({ auto_clutch: e.target.value === "auto" })} disabled={running || cfg.gearbox === "automatic"}>
            <option value="auto">Automatic</option>
            <option value="manual">Pedal</option>
          </select>
        </>}
        <label>Aids</label>
        <div className="row">
          <label className="row"><input type="checkbox" checked={cfg.abs} disabled={running} onChange={(e) => set({ abs: e.target.checked })} />ABS</label>
          <label className="row"><input type="checkbox" checked={cfg.tc} disabled={running} onChange={(e) => set({ tc: e.target.checked })} />Traction control</label>
        </div>
        <label>Tyres</label>
        <select value={cfg.tyres} onChange={(e) => set({ tyres: e.target.value })} disabled={running}>
          <option value="warm">Warm</option>
          <option value="cold">Cold</option>
        </select>
        <label>Compare with</label>
        <select value={refValue} onChange={(e) => setRef(e.target.value)} disabled={running}>
          <option value="">Your best lap of this session</option>
          {runs.length > 0 && <optgroup label="Automated driver test">
            {runs.flatMap((r) => ["optimal", "professional"].map((sk) => (
              <option key={`${r.id}:${sk}`} value={`run:${r.id}:${sk}`}>{r.label || r.setup_name} · {sk === "optimal" ? "optimal" : "professional"} driver</option>)))}
          </optgroup>}
          {lapsHere.length > 0 && <optgroup label="Saved laps on this track">
            {lapsHere.filter((l) => l.valid).slice(0, 30).map((l) => <option key={l.id} value={`lap:${l.id}`}>{l.driver}, {l.vehicle_name} · {lapTime(l.time)}</option>)}
          </optgroup>}
        </select>
      </div>
      <div className="row" style={{ marginTop: 12 }}>
        {!running ? (
          <button className="btn primary" disabled={!cfg.vehicle || !!status} onClick={onStart}><Icon name="play" size={13} />{human ? "Drive" : "Start automated driver"}</button>
        ) : (
          <button className="btn" onClick={onStop}><Icon name="stop" size={13} />Stop</button>
        )}
        <span className="spacer" />
      </div>
      {human && cfg.input !== "device" && (
        <dl className="dv-keys">
          {cfg.input === "keyboard" ? <>
            <dt>W ↑</dt><dd>Throttle</dd><dt>S ↓</dt><dd>Brake</dd><dt>A D ← →</dt><dd>Steer</dd>
          </> : <>
            <dt>Left stick</dt><dd>Steer</dd><dt>Triggers</dt><dd>Throttle, brake</dd><dt>Bumpers</dt><dd>Shift</dd><dt>Y</dt><dd>Back on track</dd>
          </>}
          <dt>E Q</dt><dd>Shift up, down{cfg.gearbox === "h_pattern" ? " (1–7, 9 reverse, 0 neutral)" : ""}</dd>
          <dt>C</dt><dd>Clutch</dd><dt>Space</dt><dd>Handbrake</dd><dt>R</dt><dd>Back on track</dd><dt>P Esc</dt><dd>Pause</dd><dt>V</dt><dd>Camera</dd><dt>M</dt><dd>Sound</dd>
        </dl>
      )}
    </div>
  );
}

// ------------------------------------------------------------------ HUD (updated imperatively every frame)
class Hud {
  el: Record<string, HTMLElement | null> = {};
  map: HTMLCanvasElement | null = null;
  gg: HTMLCanvasElement | null = null;
  private mapBase: HTMLCanvasElement | null = null;
  private mapT = { cx: 0, cy: 0, k: 1 };
  ready: Ready | null = null;

  setReady(r: Ready) {
    this.ready = r;
    // the track outline drawn once
    const c = document.createElement("canvas"), W = 168;
    c.width = c.height = W * 2;
    const t = r.track, xs = t.x, ys = t.y;
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    const k = (W * 2 - 24) / Math.max(x1 - x0, y1 - y0, 1);
    this.mapT = { cx: (x0 + x1) / 2, cy: (y0 + y1) / 2, k };
    const g = c.getContext("2d")!;
    g.lineWidth = 6; g.strokeStyle = "rgba(228,231,234,0.55)"; g.lineJoin = "round";
    g.beginPath();
    for (let i = 0; i < xs.length; i++) {
      const [px, py] = this.toMap(xs[i], ys[i]);
      if (i) g.lineTo(px, py); else g.moveTo(px, py);
    }
    if (t.closed) g.closePath();
    g.stroke();
    const [sx, sy] = this.toMap(xs[0], ys[0]);
    g.fillStyle = "#e4e7ea"; g.fillRect(sx - 5, sy - 5, 10, 10);
    this.mapBase = c;
  }

  private toMap(x: number, y: number): [number, number] {
    const W = 168 * 2;
    return [W / 2 + (x - this.mapT.cx) * this.mapT.k, W / 2 - (y - this.mapT.cy) * this.mapT.k];
  }

  private text(k: string, v: string) { const e = this.el[k]; if (e && e.textContent !== v) e.textContent = v; }
  private show(k: string, on: boolean) { const e = this.el[k]; if (e) e.style.display = on ? "" : "none"; }

  update(f: Frame, ghost: { x: number; y: number } | null) {
    const r = this.ready;
    if (!r) return;
    const v = r.vehicle;
    this.text("speed", Math.round(f.speed * 3.6).toString());
    this.text("gear", f.gear === 0 ? "N" : f.gear < 0 ? "R" : String(f.gear));
    this.text("rpm", Math.round(f.rpm).toString());
    const frac = Math.max(0, Math.min(1, f.rpm / Math.max(v.redline, 1)));
    const bar = this.el.rpmbar;
    if (bar) {
      bar.style.width = `${(frac * 100).toFixed(1)}%`;
      bar.dataset.zone = f.limiter ? "limit" : frac > 0.92 ? "shift" : "";
    }
    const pedal = (k: string, x: number) => { const e = this.el[k]; if (e) e.style.height = `${Math.round(Math.max(0, Math.min(1, x)) * 100)}%`; };
    pedal("thr", f.throttle); pedal("brk", f.brake); pedal("clu", f.clutch);
    const st = this.el.steer;
    if (st) st.style.transform = `rotate(${(-f.swa).toFixed(1)}deg)`;
    this.text("swa", `${Math.round(f.swa)}°`);
    const ffb = this.el.ffb;
    if (ffb) {
      ffb.style.width = `${Math.abs(f.ffb) * 50}%`;
      ffb.style.left = f.ffb >= 0 ? "50%" : `${50 - Math.abs(f.ffb) * 50}%`;
      ffb.dataset.clip = f.ffb_clip > 0.05 ? "1" : "";
    }
    // timing
    const sec = this.ready ? sectionAt(this.ready.track, f.s) : "";
    this.text("lapno", sec ? `Lap ${f.lap} · ${sec}` : `Lap ${f.lap}`);
    this.text("cur", f.lap_time == null ? "Out lap" : lapTime(f.lap_time));
    this.text("last", lapTime(f.last));
    this.text("best", lapTime(f.best));
    const d = this.el.delta;
    if (d) {
      const txt = deltaText(f.delta);
      if (d.textContent !== txt) d.textContent = txt;
      d.dataset.sign = f.delta == null ? "" : f.delta > 0.005 ? "slower" : f.delta < -0.005 ? "faster" : "";
    }
    this.show("invalid", !f.lap_valid && f.lap_time != null);
    this.text("invalid", f.invalid_reason ? `Lap not counted: ${f.invalid_reason}` : "Lap not counted");
    // state flags
    this.show("f_abs", f.abs); this.show("f_tc", f.tc); this.show("f_lim", f.limiter); this.show("f_stall", f.stalled);
    this.show("f_grind", f.grind); this.show("f_inc", !!f.incident); this.show("paused", f.paused);
    this.text("f_inc", f.mistake ? `Incident (${f.mistake.replace(/_/g, " ")})` : "Incident");
    this.show("f_lag", f.rt < 0.9 && r.mode === "human");
    // tyres: colour by place in the working window
    const tw = r.vehicle.tyre_window;
    ["fl", "fr", "rl", "rr"].forEach((w, i) => {
      const e = this.el[`ty_${w}`];
      if (!e) return;
      const [topt, twin] = i < 2 ? tw.front : tw.rear;
      const x = tyreWindow(f.tyre_c[i], topt, twin);
      e.dataset.t = x < -1 ? "cold" : x > 1 ? "hot" : x < -0.5 ? "cool" : x > 0.5 ? "warm" : "ok";
      e.textContent = Math.round(f.tyre_c[i]).toString();
    });
    // map
    if (this.map && this.mapBase) {
      const g = this.map.getContext("2d")!;
      g.clearRect(0, 0, this.map.width, this.map.height);
      g.drawImage(this.mapBase, 0, 0);
      const dot = (x: number, y: number, col: string, rad: number) => {
        const [px, py] = this.toMap(x, y);
        g.beginPath(); g.arc(px, py, rad, 0, 2 * Math.PI); g.fillStyle = col; g.fill();
        g.lineWidth = 3; g.strokeStyle = "#1d2126"; g.stroke();
      };
      if (ghost) dot(ghost.x, ghost.y, "rgba(201,180,143,0.85)", 7);
      dot(f.x, f.y, "#e4e7ea", 9);
    }
    // g-g
    if (this.gg) {
      const g = this.gg.getContext("2d")!, W = this.gg.width, c = W / 2, R = W / 2 - 6, gmax = 1.6;
      g.clearRect(0, 0, W, W);
      g.strokeStyle = "rgba(155,164,174,0.45)"; g.lineWidth = 2;
      for (const rr of [0.5, 1.0, 1.5]) { g.beginPath(); g.arc(c, c, (R * rr) / gmax, 0, 2 * Math.PI); g.stroke(); }
      g.beginPath(); g.moveTo(c - R, c); g.lineTo(c + R, c); g.moveTo(c, c - R); g.lineTo(c, c + R); g.stroke();
      const px = c - (f.ay / 9.81 / gmax) * R, py = c - (f.ax / 9.81 / gmax) * R;
      g.beginPath(); g.arc(px, py, 7, 0, 2 * Math.PI); g.fillStyle = "#c9b48f"; g.fill();
    }
    this.text("gtxt", `${Math.hypot(f.ax, f.ay) / 9.81 < 10 ? (Math.hypot(f.ax, f.ay) / 9.81).toFixed(2) : "–"} g`);
    if (r.mode === "ai") this.text("target", `${Math.round(f.target_v * 3.6)}`);
  }
}

// ------------------------------------------------------------------ engine sound following the session
function useLiveSound(vid: string | undefined, active: boolean, on: boolean) {
  const [st] = useSoundDesign(active ? vid : undefined);
  const project = useStore((s) => s.project);
  const eng = useRef<EngineSound | null>(null);
  const mode = useRef<"physical" | "loops" | null>(null);
  useEffect(() => {
    if (!active || !on || !st || !vid || st.mode === "off") return;
    const owner = `drive:${vid}`;
    let stopped = false;
    (async () => {
      try {
        if (st.mode === "physical") {
          await synthPlayer.start(owner, st.design, st.info, st.volume);
          mode.current = "physical";
        } else {
          const v = (project?.vehicles as Record<string, { sound?: SoundConfig }>)?.[vid];
          const cfg = v?.sound;
          if (!cfg?.loops?.length || cfg.enabled === false) return;
          const { idle, max } = engineRange(v);
          const e = await sound.start(owner, resolveLoops(cfg, idle, max));
          if (stopped) { sound.stop(); return; }
          eng.current = e;
          mode.current = "loops";
        }
      } catch { /* sound is optional */ }
    })();
    return () => {
      stopped = true;
      if (sound.owner === owner) sound.stop();
      eng.current = null;
      mode.current = null;
    };
  }, [active, on, st, vid]); // eslint-disable-line react-hooks/exhaustive-deps
  return (f: Frame) => {
    if (mode.current === "physical") synthPlayer.controls({ rpm: f.rpm, throttle: f.throttle, gear: Math.max(f.gear, 0), speed: f.speed });
    else if (mode.current === "loops" && eng.current) eng.current.set(f.rpm, f.throttle, st?.volume ?? 0.7);
  };
}

// ------------------------------------------------------------------ the view
export function DriveView() {
  const project = useStore((s) => s.project);
  const quality = useStore((s) => s.quality);
  const [cfg, setCfgState] = useState<StartConfig>(loadCfg);
  const set = (p: Partial<StartConfig>) => setCfgState((c) => { const n = { ...c, ...p }; localStorage.setItem(CFG_KEY, JSON.stringify(n)); return n; });
  const client = useMemo(() => new DriveClient(), []);
  useClient(client);
  const [laps, setLaps] = useState<SavedLap[]>([]);
  const [camera, setCamera] = useState<CameraMode>("chase");
  const [soundOn, setSoundOn] = useState(true);
  const [carNote, setCarNote] = useState("");
  const canvas = useRef<HTMLCanvasElement>(null);
  const host = useRef<HTMLDivElement>(null);
  const scene = useRef<DriveScene | null>(null);
  const hud = useMemo(() => new Hud(), []);
  const ready = client.ready;
  const running = client.running;
  const soundFrame = useLiveSound(ready?.vehicle.id, running, soundOn);
  const soundRef = useRef(soundFrame);
  soundRef.current = soundFrame;

  // a vehicle to start with
  useEffect(() => {
    const ids = Object.keys(project?.vehicles || {});
    if (ids.length && !ids.includes(cfg.vehicle)) set({ vehicle: ids[0] });
  }, [project?.vehicles]); // eslint-disable-line react-hooks/exhaustive-deps
  const refreshLaps = () => api.get<SavedLap[]>("/drive/laps").then(setLaps).catch(() => {});
  useEffect(() => { refreshLaps(); }, [client.laps.length]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => () => client.close(), [client]);

  // keyboard and gamepad
  const input = useMemo(() => new InputCapture(client, (a) => {
    if (a === "camera") setCamera((c) => CAMERAS[(CAMERAS.findIndex((x) => x.id === c) + 1) % CAMERAS.length].id);
    if (a === "sound") setSoundOn((s) => !s);
  }, () => cfg.input === "gamepad"), [client, cfg.input]);
  useEffect(() => { input.attach(); return () => input.detach(); }, [input]);
  useEffect(() => { scene.current?.setCamera(camera); }, [camera]);

  // scene: built when the session is ready
  useEffect(() => {
    if (!ready || !canvas.current || !host.current) return;
    const sc = new DriveScene(canvas.current, quality);
    scene.current = sc;
    sc.setTrack(ready.track, ready.weather.kind);
    sc.addBoards(ready.corners);
    sc.setCar(ready.vehicle, null, null);
    sc.setCamera(camera);
    hud.setReady(ready);
    setCarNote("");
    const mid = ready.vehicle.source_model;
    if (mid) {
      loadCarModel(api.get, mid).then(({ parts, centres, note }) => {
        if (scene.current === sc) { sc.setCar(ready.vehicle, parts, centres); setCarNote(note); }
      }).catch(() => setCarNote("The vehicle's model could not be loaded: showing a stand-in body."));
    } else setCarNote("This vehicle has no imported model: showing a stand-in body of its dimensions.");
    const ro = new ResizeObserver(() => { const r = host.current!.getBoundingClientRect(); sc.resize(r.width, r.height); });
    ro.observe(host.current);
    let raf = 0, last = performance.now();
    const loop = (now: number) => {
      const dt = Math.min(0.1, (now - last) / 1000);
      last = now;
      input.pollGamepad();
      const f = client.frame;
      if (f) {
        const ghost = ready.reference;
        sc.update(f, dt, ghost);
        hud.update(f, sc.ghost.visible ? { x: sc.ghost.position.x, y: sc.ghost.position.y } : null);
        soundRef.current(f);
      }
      sc.render();
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => { cancelAnimationFrame(raf); ro.disconnect(); sc.dispose(); if (scene.current === sc) scene.current = null; };
  }, [ready, quality]); // eslint-disable-line react-hooks/exhaustive-deps

  const start = () => {
    if (!cfg.vehicle) return;
    client.start(cfg).catch(errorToast);
  };
  const reg = (k: string) => (e: HTMLElement | null) => { hud.el[k] = e; };
  const human = ready?.mode === "human";
  const best = client.laps.filter((l) => l.valid).reduce((b, l) => (b == null || l.time < b ? l.time : b), null as number | null);

  return (
    <div className="dv">
      <aside className="dv-side">
        <Setup cfg={cfg} set={set} laps={laps} running={running} onStart={start} onStop={() => client.stop()} status={client.status} />
        {client.error && <div className="callout critical" style={{ margin: "10px 0" }}>{client.error}</div>}
        {client.laps.length > 0 && (
          <div className="dv-laps">
            <div className="dv-h">Laps this session</div>
            <table className="data">
              <thead><tr><th>Lap</th><th className="num">Time</th><th className="num">To best</th><th>{ready?.mode === "ai" ? "Learning" : ""}</th></tr></thead>
              <tbody>
                {client.laps.map((l) => (
                  <tr key={l.lap}>
                    <td>{l.lap}</td>
                    <td className="num">{lapTime(l.time)}</td>
                    <td className="num">{l.valid && best != null ? deltaText(l.time - best) : <span className="hint" title={l.invalid_reason}>not counted</span>}</td>
                    <td className="hint">{l.adaptation ? (l.adaptation.status === "adapted" ? `settled at lap ${l.adaptation.settled_lap}` : l.adaptation.status) : l.incidents ? `${l.incidents} incident${l.incidents > 1 ? "s" : ""}` : ""}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            {ready?.mode === "ai" && (() => {
              const a = client.laps[client.laps.length - 1].adaptation;
              return a?.status === "adapted" ? (
                <p className="hint" style={{ marginTop: 6 }}>Got used to the car after {a.settled_lap} laps, {a.time_to_adapt != null ? `${(a.time_to_adapt / 60).toFixed(1)} min` : ""} of driving{a.distance_to_adapt != null ? `, ${(a.distance_to_adapt / 1000).toFixed(1)} km` : ""} (calculated from the simulated lap times).</p>
              ) : null;
            })()}
          </div>
        )}
        {ready && (
          <details className="dv-notes">
            <summary>About this session</summary>
            <ul>{[...ready.notes, ...(carNote ? [carNote] : [])].map((n, i) => <li key={i}>{n}</li>)}</ul>
            <div className="dv-h">Model limits</div>
            <ul>{ready.limitations.map((n, i) => <li key={i}>{n}</li>)}</ul>
          </details>
        )}
      </aside>
      <div className="dv-view" ref={host}>
        <canvas ref={canvas} className="vp-canvas" tabIndex={0} />
        {!ready && (
          <div className="vp-overlay vp-empty">
            <div>
              <h2>{client.status ? client.status : "Driving simulator"}</h2>
              <p className="hint">{client.status ? "The first session compiles the vehicle model (about ten seconds, once)." :
                "Drive your vehicle on the same physics as the automated tests: tyres, suspension, drivetrain, aerodynamics and mass properties from the vehicle model."}</p>
            </div>
          </div>
        )}
        {ready && (
          <>
            <div className="vp-overlay dv-tl">
              <canvas ref={(e) => { hud.map = e; }} width={336} height={336} className="dv-map" />
              <div className="dv-tyres" title="Tyre temperatures (°C), coloured by their place in the tyre's working window">
                {["fl", "fr", "rl", "rr"].map((w) => <span key={w} ref={reg(`ty_${w}`)} />)}
              </div>
            </div>
            <div className="vp-overlay dv-tr">
              <div className="dv-lap"><span ref={reg("lapno")} /><span className="dv-cur mono-num" ref={reg("cur")} /></div>
              <div className="dv-delta mono-num" ref={reg("delta")} title={ready.reference ? `Against ${ready.reference.label}` : "Against your best lap of this session"} />
              <div className="dv-times mono-num"><span>Last</span><b ref={reg("last")} /><span>Best</span><b ref={reg("best")} /></div>
              {ready.reference && <div className="dv-ref">Against {ready.reference.label}</div>}
              <div className="dv-invalid" ref={reg("invalid")} style={{ display: "none" }} />
            </div>
            <div className="vp-overlay dv-flags">
              <span className="badge" ref={reg("f_abs")} style={{ display: "none" }}>ABS</span>
              <span className="badge" ref={reg("f_tc")} style={{ display: "none" }}>TC</span>
              <span className="badge warning" ref={reg("f_lim")} style={{ display: "none" }}>Limiter</span>
              <span className="badge warning" ref={reg("f_grind")} style={{ display: "none" }}>Gear not engaged</span>
              <span className="badge critical" ref={reg("f_stall")} style={{ display: "none" }}>Stalled</span>
              <span className="badge critical" ref={reg("f_inc")} style={{ display: "none" }}>Incident</span>
              <span className="badge warning" ref={reg("f_lag")} style={{ display: "none" }} title="The computer is not keeping up with real time">Slower than real time</span>
            </div>
            <div className="vp-overlay dv-bottom">
              <div className="dv-inputs">
                <div className="dv-pedals" title="Clutch, brake, throttle">
                  <i><b ref={reg("clu")} className="clu" /></i><i><b ref={reg("brk")} className="brk" /></i><i><b ref={reg("thr")} className="thr" /></i>
                </div>
                <div className="dv-wheel" title="Steering-wheel angle">
                  <svg viewBox="-20 -20 40 40" ref={reg("steer") as unknown as React.Ref<SVGSVGElement>}>
                    <circle r="16" fill="none" stroke="currentColor" strokeWidth="3" />
                    <path d="M-16 0 H16 M0 0 V16" stroke="currentColor" strokeWidth="3" />
                    <rect x="-1.5" y="-19" width="3" height="5" fill="#c9b48f" />
                  </svg>
                  <span className="mono-num" ref={reg("swa")} />
                </div>
                {human && ready.input === "device" && (
                  <div className="dv-ffb" title="Force feedback level (marked when it clips: lower the gain)"><i ref={reg("ffb")} /></div>
                )}
              </div>
              <div className="dv-cluster">
                <div className="dv-speed"><span className="mono-num" ref={reg("speed")} /><small>km/h</small></div>
                <div className="dv-gear" ref={reg("gear")} />
                <div className="dv-rpm"><i ref={reg("rpmbar")} /><span className="mono-num" ref={reg("rpm")} /></div>
                {ready.mode === "ai" && <div className="dv-target hint">Planned <span className="mono-num" ref={reg("target")} /> km/h</div>}
              </div>
              <div className="dv-g">
                <canvas ref={(e) => { hud.gg = e; }} width={140} height={140} />
                <span className="mono-num" ref={reg("gtxt")} />
              </div>
            </div>
            <div className="vp-overlay dv-paused" ref={reg("paused")} style={{ display: "none" }}>
              <div>Paused<small>P or Esc to continue</small></div>
            </div>
            <div className="vp-overlay dv-tools">
              <div className="seg">
                {CAMERAS.map((c) => <button key={c.id} aria-pressed={camera === c.id} onClick={() => setCamera(c.id)}>{c.label}</button>)}
              </div>
              <button className="btn small ghost" onClick={() => setSoundOn((s) => !s)} title="Engine sound (M)"><Icon name={soundOn ? "volume" : "mute"} size={13} /></button>
              <button className="btn small ghost" onClick={() => client.send({ type: "press", key: "pause" })} title="Pause (P)"><Icon name="pause" size={13} /></button>
              <button className="btn small ghost" onClick={() => client.send({ type: "cmd", cmd: "restart" })} title="Back to the start">Restart</button>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
