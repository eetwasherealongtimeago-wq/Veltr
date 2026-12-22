import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import { api, type RunRecord } from "../api";
import { errorToast, useStore } from "../store";
import { Icon } from "../components/Icon";
import { fmt } from "../viz/format";
import { resolveLoops, sound, type EngineSound, type SoundConfig, type SoundLoop, type Throttle } from "./engine";
import { useSoundDesign } from "./SynthPanel";
import { synthPlayer } from "./synth/player";

const usePlaying = () => useSyncExternalStore((f) => sound.subscribe(f), () => sound.owner);

export function engineRange(v: any): { idle: number; max: number } {
  const u = v?.powertrain?.unit || {};
  return u.kind === "ev" ? { idle: 0, max: u.max_rpm || 16000 } : { idle: u.idle_rpm || 900, max: u.redline_rpm || 7000 };
}

/** Work out the engine speed of loops that have no analysis yet (runs in the browser, one at a time). */
async function detectMissing(vid: string, loops: SoundLoop[], onStep?: (i: number, n: number) => void) {
  const todo = loops.filter((l) => !l.detected);
  for (let i = 0; i < todo.length; i++) {
    onStep?.(i + 1, todo.length);
    try {
      const d = await sound.detect(todo[i]);
      await api.patch(`/vehicles/${vid}/sounds/${todo[i].id}`, { detected: d });
    } catch (e) {
      errorToast(new Error(`${todo[i].name}: ${e instanceof Error ? e.message : String(e)}`));
    }
  }
}

function RpmCell({ vid, loop, rpm }: { vid: string; loop: SoundLoop; rpm: number | null }) {
  const [t, setT] = useState(rpm == null ? "" : String(Math.round(rpm)));
  useEffect(() => setT(rpm == null ? "" : String(Math.round(rpm))), [rpm]);
  const commit = () => {
    if (!t.trim()) {
      if (loop.rpm_source === "entered") api.patch(`/vehicles/${vid}/sounds/${loop.id}`, { rpm: null, rpm_source: null }).catch(errorToast);
      return;
    }
    const x = Math.round(parseFloat(t));
    if (!Number.isFinite(x) || x < 50 || x > 30000) return setT(rpm == null ? "" : String(Math.round(rpm)));
    if (x !== Math.round(rpm ?? -1)) api.patch(`/vehicles/${vid}/sounds/${loop.id}`, { rpm: x, rpm_source: "entered" }).catch(errorToast);
  };
  return (
    <input type="number" step={50} min={50} max={30000} value={t} aria-label={`Engine speed of ${loop.name}`} style={{ width: 64 }}
      placeholder="rpm" onChange={(e) => setT(e.target.value)} onBlur={commit} onKeyDown={(e) => e.key === "Enter" && commit()} />
  );
}

/** Engine sound of a vehicle: loops, their engine speeds, and a test bench with speed and throttle. */
export function EngineSoundPanel({ vid }: { vid: string }) {
  const project = useStore((s) => s.project)!;
  const v = (project.vehicles as Record<string, any>)[vid];
  const cfg: SoundConfig = v?.sound || {};
  const loops = cfg.loops || [];
  const { idle, max } = engineRange(v);
  const resolved = resolveLoops(cfg, idle, max);
  const playing = usePlaying();
  const [busy, setBusy] = useState<string | null>(null);
  const [rpm, setRpm] = useState(Math.round(idle + 0.35 * (max - idle)));
  const [thr, setThr] = useState(100);
  const [drag, setDrag] = useState(false);
  const engine = useRef<EngineSound | null>(null);
  const anim = useRef<number | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const vol = cfg.volume ?? 0.7;
  const mine = playing === `bench:${vid}`;

  useEffect(() => () => { if (anim.current) cancelAnimationFrame(anim.current); if (sound.owner === `bench:${vid}`) sound.stop(); }, [vid]);
  useEffect(() => { if (mine && engine.current) engine.current.set(rpm, thr / 100, vol); }, [rpm, thr, vol, mine]);
  // analyse new loops as soon as they arrive (also loops added in another window)
  const pending = loops.filter((l) => !l.detected).map((l) => l.id).join(",");
  useEffect(() => {
    if (!pending || busy) return;
    setBusy("Working out engine speeds");
    detectMissing(vid, loops, (i, n) => setBusy(`Working out engine speeds ${i} of ${n}`)).finally(() => setBusy(null));
  }, [pending]); // eslint-disable-line react-hooks/exhaustive-deps

  if (!v) return null;
  const patchSound = (p: Partial<SoundConfig>) => api.patch(`/entities/vehicles/${vid}`, { sound: p }).catch(errorToast);
  const upload = (files: FileList | File[]) => {
    const list = Array.from(files);
    if (!list.length) return;
    const fd = new FormData();
    for (const f of list) fd.append("files", f, f.name);
    setBusy(`Adding ${list.length} loop${list.length > 1 ? "s" : ""}`);
    api.form(`/vehicles/${vid}/sounds`, fd)
      .then(() => useStore.getState().toast(`Added ${list.length} loop${list.length > 1 ? "s" : ""}`))
      .catch(errorToast).finally(() => setBusy(null));
  };
  const start = async () => {
    try {
      engine.current = await sound.start(`bench:${vid}`, resolved);
      engine.current.set(rpm, thr / 100, vol);
    } catch (e) { errorToast(e); }
  };
  const stop = () => { if (anim.current) cancelAnimationFrame(anim.current); anim.current = null; sound.stop(); engine.current = null; };
  const rev = async () => {
    if (!mine) await start();
    if (!engine.current) return;
    if (anim.current) cancelAnimationFrame(anim.current);
    const t0 = performance.now();
    const up = 2.2, hold = 0.35, down = 2.6;
    const step = () => {
      const t = (performance.now() - t0) / 1000;
      let r: number, th: number;
      if (t < up) { r = idle + (max - idle) * Math.pow(t / up, 1.3); th = 1; }
      else if (t < up + hold) { r = max * (0.985 + 0.015 * Math.sin(t * 60)); th = 1; }
      else if (t < up + hold + down) { const x = (t - up - hold) / down; r = idle + (max - idle) * Math.pow(1 - x, 2.2); th = 0; }
      else { setRpm(Math.round(idle)); setThr(0); anim.current = null; return; }
      setRpm(Math.round(r));
      setThr(Math.round(th * 100));
      anim.current = requestAnimationFrame(step);
    };
    anim.current = requestAnimationFrame(step);
  };
  const usable = resolved.filter((r) => r.loop.enabled && r.rpm).length;
  return (
    <div className="stack" style={{ gap: 8 }}
      onDragOver={(e) => { e.preventDefault(); setDrag(true); }} onDragLeave={() => setDrag(false)}
      onDrop={(e) => { e.preventDefault(); setDrag(false); upload(e.dataTransfer.files); }}>
      <div className="props">
        <label htmlFor="snd-on">Engine sound</label>
        <input id="snd-on" type="checkbox" checked={cfg.enabled !== false && loops.length > 0} disabled={!loops.length}
          onChange={(e) => patchSound({ enabled: e.target.checked })} />
        <label htmlFor="snd-cyl">Cylinders</label>
        <input id="snd-cyl" type="number" min={1} max={16} step={1} defaultValue={cfg.cylinders ?? 4} key={cfg.cylinders ?? 4}
          onBlur={(e) => { const n = Math.round(+e.target.value); if (n >= 1 && n <= 16 && n !== cfg.cylinders) patchSound({ cylinders: n }); }} />
        <div className="help">Used to turn a loop's pitch into engine speed (firing frequency = rpm / 60 × cylinders / 2).</div>
        <label htmlFor="snd-vol">Volume</label>
        <input id="snd-vol" type="range" min={0} max={1} step={0.01} value={vol} onChange={(e) => patchSound({ volume: +e.target.value })} />
      </div>
      <div className={`drop${drag ? " over" : ""}`} style={{ border: "1px dashed var(--line)", padding: 8, borderRadius: 3, background: drag ? "var(--raised)" : undefined }}>
        <div className="row wrap" style={{ gap: 6 }}>
          <button className="btn small" onClick={() => fileRef.current?.click()} disabled={!!busy}><Icon name="upload" size={12} />Add loops</button>
          <span className="hint">or drop audio files here (WAV, MP3, OGG, FLAC, M4A). Any number.</span>
          <input ref={fileRef} type="file" multiple accept="audio/*,.wav,.mp3,.ogg,.flac,.m4a,.aac,.opus,.webm" hidden
            onChange={(e) => { if (e.target.files) upload(e.target.files); e.target.value = ""; }} />
        </div>
        {busy && <div className="hint" style={{ marginTop: 4 }}>{busy}</div>}
      </div>
      {loops.length > 0 && (
        <div className="loop-list" role="list" aria-label="Engine sound loops">
          {[...resolved].sort((a, b) => (a.rpm ?? 1e9) - (b.rpm ?? 1e9)).map(({ loop, rpm: r, source }) => (
            <div key={loop.id} className="loop-item" role="listitem" style={{ opacity: loop.enabled ? 1 : 0.5 }}>
              <div className="loop-name" title={loop.name}>{loop.name}</div>
              <div className="loop-ctl">
                <button className="icon-btn" title="Listen to this loop as recorded" aria-label={`Play ${loop.name}`}
                  onClick={() => (playing === `preview:${loop.id}` ? sound.stop() : sound.preview(loop, vol).catch(errorToast))}>
                  <Icon name={playing === `preview:${loop.id}` ? "stop" : "play"} size={12} />
                </button>
                <button className="icon-btn" title={loop.enabled ? "Leave out" : "Use"} aria-label={`${loop.enabled ? "Leave out" : "Use"} ${loop.name}`}
                  onClick={() => api.patch(`/vehicles/${vid}/sounds/${loop.id}`, { enabled: !loop.enabled }).catch(errorToast)}>
                  <Icon name={loop.enabled ? "eye" : "eyeOff"} size={12} />
                </button>
                <button className="icon-btn" title="Remove" aria-label={`Remove ${loop.name}`}
                  onClick={() => api.del(`/vehicles/${vid}/sounds/${loop.id}`).then(() => sound.forget(loop.file)).catch(errorToast)}>
                  <Icon name="trash" size={12} />
                </button>
              </div>
              <div className="loop-src">{source}</div>
              <div className="loop-ctl">
                <RpmCell vid={vid} loop={loop} rpm={r} />
                <span className="muted">rpm</span>
                <select aria-label={`Load of ${loop.name}`} value={loop.throttle} onChange={(e) => api.patch(`/vehicles/${vid}/sounds/${loop.id}`, { throttle: e.target.value as Throttle }).catch(errorToast)}>
                  <option value="on">On load</option><option value="off">Off load</option><option value="both">Both</option>
                </select>
              </div>
            </div>
          ))}
        </div>
      )}
      {loops.length > 0 && (
        <>
          <div className="props">
            <label htmlFor="snd-rpm">Engine speed</label>
            <div className="row" style={{ gap: 6 }}>
              <input id="snd-rpm" type="range" min={Math.round(idle)} max={Math.round(max)} step={10} value={rpm} onChange={(e) => setRpm(+e.target.value)} style={{ flex: 1 }} />
              <span className="num" style={{ width: 64, textAlign: "right" }}>{fmt(rpm, 4)} rpm</span>
            </div>
            <label htmlFor="snd-thr">Throttle</label>
            <div className="row" style={{ gap: 6 }}>
              <input id="snd-thr" type="range" min={0} max={100} step={1} value={thr} onChange={(e) => setThr(+e.target.value)} style={{ flex: 1 }} />
              <span className="num" style={{ width: 64, textAlign: "right" }}>{thr}%</span>
            </div>
          </div>
          <div className="row wrap" style={{ gap: 6 }}>
            <button className="btn small primary" disabled={!usable} onClick={mine ? stop : start}>
              <Icon name={mine ? "stop" : "play"} size={12} />{mine ? "Stop" : "Play"}
            </button>
            <button className="btn small" disabled={!usable} onClick={rev}>Rev to the limiter</button>
            <button className="btn small" disabled={!!busy} title="Analyse every loop's pitch again"
              onClick={() => { setBusy("Working out engine speeds"); Promise.all(loops.map((l) => api.patch(`/vehicles/${vid}/sounds/${l.id}`, { detected: null })))
                .then((r: any[]) => detectMissing(vid, (r[r.length - 1]?.sound?.loops || loops) as SoundLoop[], (i, n) => setBusy(`Working out engine speeds ${i} of ${n}`)))
                .catch(errorToast).finally(() => setBusy(null)); }}>
              <Icon name="refresh" size={12} />Detect again
            </button>
          </div>
        </>
      )}
      <div className="hint">
        Loops are short recordings of the engine at steady speeds. They play on repeat, pitched to the engine speed and blended with their
        neighbours; on and off throttle loops are blended by the throttle. Speeds come from the file name (such as "on_3000.wav") or from the
        recording's pitch; type a value to override. Results of lap and straight-line runs can be played back with this sound in Analytics.
      </div>
    </div>
  );
}

/** Play a lap or acceleration run back with the vehicle's engine sound, in real time. */
export function EngineSoundButton({ run }: { run: RunRecord }) {
  const project = useStore((s) => s.project)!;
  const vid = run.setup_snapshot?.vehicle as string | undefined;
  const v = vid ? (project.vehicles as Record<string, any>)[vid] : undefined;
  const playing = usePlaying();
  const [pos, setPos] = useState<number | null>(null);
  const raf = useRef<number | null>(null);
  const mine = playing === `run:${run.id}`;
  const [st] = useSoundDesign(v ? vid : undefined);
  useEffect(() => () => { if (raf.current) cancelAnimationFrame(raf.current); if (sound.owner === `run:${run.id}`) sound.stop(); }, [run.id]);
  useEffect(() => { if (!mine && raf.current) { cancelAnimationFrame(raf.current); raf.current = null; setPos(null); } }, [mine]);
  useEffect(() => {
    if (!mine || st?.mode !== "physical") return;
    return synthPlayer.subscribe((l) => { setPos(l.t); if (l.done && sound.owner === `run:${run.id}`) sound.stop(); });
  }, [mine, st?.mode, run.id]);
  const cfg: SoundConfig | undefined = v?.sound;
  const physical = st?.mode === "physical";
  if (!v || !st || st.mode === "off" || (!physical && (!cfg?.loops?.length || cfg.enabled === false))) return null;
  const { idle, max } = engineRange(v);
  const play = async () => {
    if (mine) { sound.stop(); return; }
    try {
      const s = await api.get<Record<string, number[]>>(`/runs/${run.id}/series`);
      if (!s.t || !s.rpm) throw new Error("this run has no engine-speed trace: run it again to record one");
      if (physical) {
        // a lap has no throttle trace: take it from the longitudinal acceleration (driving or not)
        const throttle = s.throttle || (s.ax ? s.ax.map((a) => (a > 0.05 ? Math.min(1, 0.25 + a / 5) : 0)) : undefined);
        await synthPlayer.start(`run:${run.id}`, st.design, st.info, st.volume);
        synthPlayer.series({ t: s.t, v: s.v, gear: s.gear, throttle, rpm: s.rpm });
        setPos(0);
        return;
      }
      if (!cfg) return;
      const eng = await sound.start(`run:${run.id}`, resolveLoops(cfg, idle, max));
      const T = s.t, R = s.rpm, TH = s.throttle || T.map(() => 1);
      const t0 = performance.now(), tEnd = T[T.length - 1];
      let i = 0;
      const step = () => {
        const t = (performance.now() - t0) / 1000;
        if (t >= tEnd || sound.owner !== `run:${run.id}`) { sound.stop(); setPos(null); raf.current = null; return; }
        while (i < T.length - 2 && T[i + 1] < t) i++;
        const a = Math.max(0, Math.min(1, (t - T[i]) / Math.max(T[i + 1] - T[i], 1e-6)));
        eng.set(R[i] + a * (R[i + 1] - R[i]), TH[i] + a * (TH[i + 1] - TH[i]), cfg?.volume ?? 0.7);
        setPos(t);
        raf.current = requestAnimationFrame(step);
      };
      raf.current = requestAnimationFrame(step);
    } catch (e) { errorToast(e); }
  };
  return (
    <button className="btn small" onClick={play} title={`${physical ? "Physical sound model" : "Engine sound loops"} of ${v.name}, following the engine speed, throttle, gear and speed of this run in real time`}>
      <Icon name={mine ? "stop" : "play"} size={12} />{mine ? `Stop (${fmt(pos ?? 0, 3)} s)` : "Play with engine sound"}
    </button>
  );
}
