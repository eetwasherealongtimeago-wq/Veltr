/**
 * The physical sound model of a vehicle: its design settings, a test bench, live readouts, a spectrum of what is
 * heard, and the exhaust and intake frequency response with the engine's firing harmonics over it.
 */
import { useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import { api, type CompSetting } from "../api";
import { errorToast, useStore } from "../store";
import { Icon } from "../components/Icon";
import { fmt } from "../viz/format";
import { SettingsForm } from "../workspaces/Components";
import { sound } from "./engine";
import { BENCH_MODES, type BenchMode } from "./synth/bench";
import { firingOrder, layoutById } from "./synth/layouts";
import { systemResponse } from "./synth/response";
import { synthPlayer, renderWav, type Live } from "./synth/player";
import { GROUPS, type Group, type SoundDesign, type VehicleInfo } from "./synth/types";

export interface SoundDesignState {
  design: SoundDesign; defaults: SoundDesign; changed: string[]; info: VehicleInfo; mode: "physical" | "loops" | "off"; volume: number;
  spec: { sections: { title: string; settings: CompSetting[] }[]; modes: string[] };
}

/** The vehicle's sound design from the server, refreshed when the vehicle changes. */
export function useSoundDesign(vid: string | undefined) {
  const modified = useStore((s) => (vid ? (s.project?.vehicles as Record<string, any> | undefined)?.[vid]?.modified : undefined));
  const [st, setSt] = useState<SoundDesignState | null>(null);
  useEffect(() => {
    if (!vid) return;
    let live = true;
    api.get<SoundDesignState>(`/vehicles/${vid}/sound-design`).then((r) => live && setSt(r)).catch(errorToast);
    return () => { live = false; };
  }, [vid, modified]);
  const patch = (body: Record<string, unknown>) => vid && api.patch<SoundDesignState>(`/vehicles/${vid}/sound-design`, body).then(setSt).catch(errorToast);
  return [st, patch] as const;
}

const useOwner = () => useSyncExternalStore((f) => sound.subscribe(f), () => sound.owner);
const GROUP_LABEL: Record<Group, string> = { exhaust: "Exhaust", intake: "Intake", engine: "Engine", gearbox: "Gearbox", turbo: "Turbo", tyres: "Tyres", wind: "Wind" };

function useLive() {
  const [live, setLive] = useState<Live | null>(synthPlayer.last);
  useEffect(() => synthPlayer.subscribe((l) => setLive(l.tel ? l : null)), []);
  return live;
}

// ------------------------------------------------------------------ charts
const LOG_TICKS = [20, 50, 100, 200, 500, 1000, 2000, 5000, 10000];
const css = (name: string) => getComputedStyle(document.documentElement).getPropertyValue(name).trim() || "#888";

interface Line { label: string; color: string; f: number[]; db: number[] }
/** A frequency plot on a log axis with markers at the firing harmonics. */
function FreqChart({ lines, markers, fmax = 10000, height = 128, unit, title, live }: {
  lines: Line[]; markers: { f: number; label?: string }[]; fmax?: number; height?: number; unit: string; title: string; live?: boolean;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const [hover, setHover] = useState<number | null>(null);
  const fmin = 20;
  // the axis follows the data: from the loudest point down far enough to show most of it (60-100 dB)
  const [top, span] = useMemo(() => {
    const v: number[] = [];
    for (const l of lines) for (let i = 0; i < l.f.length; i++) if (l.f[i] >= fmin && l.f[i] <= fmax && Number.isFinite(l.db[i])) v.push(l.db[i]);
    if (!v.length) return [0, 60];
    v.sort((a, b) => a - b);
    const t = Math.ceil(v[v.length - 1] / 10) * 10;
    const low = v[Math.floor(0.03 * (v.length - 1))];
    return [t, live ? 60 : Math.min(100, Math.max(60, Math.ceil((t - low) / 20) * 20))];
  }, [lines, fmax, live]);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const dpr = window.devicePixelRatio || 1;
    const W = c.clientWidth, H = height;
    c.width = W * dpr; c.height = H * dpr;
    const g = c.getContext("2d")!;
    g.scale(dpr, dpr);
    g.clearRect(0, 0, W, H);
    const L = 30, R = 6, T = 6, B = 16;
    const x = (f: number) => L + ((Math.log10(f) - Math.log10(fmin)) / (Math.log10(fmax) - Math.log10(fmin))) * (W - L - R);
    const y = (d: number) => T + ((top - d) / span) * (H - T - B);
    g.font = `10px ${css("--f-label")}`;
    g.strokeStyle = css("--line-soft"); g.fillStyle = css("--ink-3"); g.lineWidth = 1;
    for (const f of LOG_TICKS.filter((f) => f <= fmax)) {
      g.beginPath(); g.moveTo(x(f) + 0.5, T); g.lineTo(x(f) + 0.5, H - B); g.stroke();
      g.textAlign = "center"; g.fillText(f >= 1000 ? `${f / 1000}k` : String(f), x(f), H - 4);
    }
    for (let d = top; d >= top - span; d -= 20) {
      g.beginPath(); g.moveTo(L, y(d) + 0.5); g.lineTo(W - R, y(d) + 0.5); g.stroke();
      g.textAlign = "right"; g.fillText(String(d), L - 4, y(d) + 3);
    }
    // firing harmonics
    g.setLineDash([2, 3]); g.strokeStyle = css("--ink-3");
    for (const m of markers) {
      if (m.f < fmin || m.f > fmax) continue;
      g.beginPath(); g.moveTo(x(m.f) + 0.5, T); g.lineTo(x(m.f) + 0.5, H - B); g.stroke();
      if (m.label) { g.textAlign = "left"; g.fillStyle = css("--ink-2"); g.fillText(m.label, x(m.f) + 3, T + 9); }
    }
    g.setLineDash([]);
    g.save(); g.beginPath(); g.rect(L, T, W - L - R, H - T - B); g.clip();
    for (const l of lines) {
      g.strokeStyle = l.color; g.lineWidth = 2; g.lineJoin = "round"; g.beginPath();
      let started = false;
      for (let i = 0; i < l.f.length; i++) {
        if (l.f[i] < fmin || l.f[i] > fmax) continue;
        const px = x(l.f[i]), py = y(l.db[i]);
        if (!started) { g.moveTo(px, py); started = true; } else g.lineTo(px, py);
      }
      g.stroke();
    }
    g.restore();
    if (hover != null) {
      g.strokeStyle = css("--ink-2"); g.lineWidth = 1;
      g.beginPath(); g.moveTo(x(hover) + 0.5, T); g.lineTo(x(hover) + 0.5, H - B); g.stroke();
    }
  }, [lines, markers, top, height, fmax, hover]);
  const at = (l: Line, f: number) => {
    let k = 0;
    while (k + 1 < l.f.length && l.f[k + 1] < f) k++;
    return l.db[k];
  };
  const onMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const r = e.currentTarget.getBoundingClientRect(), px = e.clientX - r.left;
    const u = (px - 30) / (r.width - 36);
    setHover(u < 0 || u > 1 ? null : 10 ** (Math.log10(fmin) + u * (Math.log10(fmax) - Math.log10(fmin))));
  };
  return (
    <figure className="freq-chart" aria-label={title} style={{ margin: 0 }}>
      <div className="row" style={{ gap: 10, minHeight: 16 }}>
        <span className="chart-title">{title}</span>
        <span className="spacer" />
        {lines.length > 1 && lines.map((l) => (
          <span key={l.label} className="legend-item"><span className="swatch" style={{ background: l.color }} />{l.label}</span>
        ))}
      </div>
      <canvas ref={ref} style={{ width: "100%", height, display: "block" }} onMouseMove={onMove} onMouseLeave={() => setHover(null)}
        role="img" aria-label={`${title}, ${unit}, against frequency`} />
      <div className="hint mono-num" style={{ minHeight: 16, fontSize: "var(--t-xs)" }}>
        {hover != null ? `${fmt(hover, 3)} Hz: ${lines.map((l) => `${l.label.toLowerCase()} ${fmt(at(l, hover), 3)}`).join(", ")} ${unit}`
          : live ? "Live, at the listener" : `${unit}; dashed: firing frequency and its harmonics now`}
      </div>
    </figure>
  );
}

/** What the listener hears, from the analyser (dB relative to full scale). */
function LiveSpectrum({ markers }: { markers: { f: number; label?: string }[] }) {
  const [line, setLine] = useState<Line | null>(null);
  useEffect(() => {
    let raf = 0, last = 0;
    const tick = (t: number) => {
      raf = requestAnimationFrame(tick);
      const an = synthPlayer.analyser;
      if (!an || t - last < 80) return;
      last = t;
      const n = an.frequencyBinCount, buf = new Float32Array(n);
      an.getFloatFrequencyData(buf);
      const fs = an.context.sampleRate;
      const f: number[] = [], db: number[] = [];
      // about 240 log-spaced points: the peak of the bins in each, or (low down, where the bins are wider than
      // the points) the spectrum interpolated between the two nearest bins
      let k = 1;
      for (let x = Math.log10(20); x <= Math.log10(12000); x += 0.0125) {
        const fc = 10 ** x, hi = Math.min(n - 1, Math.round(((10 ** (x + 0.0125)) * 2 * n) / fs));
        let m = -Infinity;
        for (; k <= hi; k++) m = Math.max(m, buf[k]);
        if (!Number.isFinite(m)) {
          const b = (fc * 2 * n) / fs, b0 = Math.min(Math.floor(b), n - 2), u = b - b0;
          m = (1 - u) * buf[b0] + u * buf[b0 + 1];
        }
        f.push(fc); db.push(Number.isFinite(m) ? m : -200);
      }
      setLine({ label: "Heard", color: css("--s1"), f, db });
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, []);
  if (!line) return null;
  return <FreqChart title="Spectrum heard" lines={[line]} markers={markers} unit="dBFS" live />;
}

// ------------------------------------------------------------------ panel
export function PhysicalSoundPanel({ vid, st, patch }: { vid: string; st: SoundDesignState; patch: (b: Record<string, unknown>) => void }) {
  const owner = useOwner();
  const mine = owner === `synth:${vid}`;
  const live = useLive();
  const d = st.design, info = st.info, ev = info.ev;
  const [mode, setMode] = useState<BenchMode | "manual">("rev");
  const [rpm, setRpm] = useState(Math.round(ev ? 3000 : info.idle_rpm * 2.5));
  const [thr, setThr] = useState(60);
  const [gear, setGear] = useState(0);
  const [muted, setMuted] = useState<Group[]>([]);
  const [busy, setBusy] = useState<string | null>(null);
  const changed = useMemo(() => new Set(st.changed), [st.changed]);

  // keep the running model in step with the design and the controls
  useEffect(() => { if (mine) synthPlayer.update(d, info); }, [mine, JSON.stringify(d), JSON.stringify(info)]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { if (mine) synthPlayer.volume(st.volume); }, [mine, st.volume]);
  useEffect(() => { if (mine) synthPlayer.mute(muted); }, [mine, muted]);
  useEffect(() => {
    if (!mine || mode !== "manual") return;
    const speed = gear ? (rpm / 60) * 2 * Math.PI * info.tyre_radius / ((info.gear_ratios[gear - 1] || 1) * info.final_drive) : 0;
    synthPlayer.controls({ rpm, throttle: thr / 100, gear, speed });
  }, [mine, mode, rpm, thr, gear]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => () => { if (sound.owner === `synth:${vid}`) sound.stop(); }, [vid]);

  const play = async () => {
    if (mine) { synthPlayer.bench(null); sound.stop(); return; }
    try {
      await synthPlayer.start(`synth:${vid}`, d, info, st.volume);
      synthPlayer.mute(muted);
      if (mode === "manual") synthPlayer.controls({ rpm, throttle: thr / 100, gear, speed: 0 });
      else synthPlayer.bench(mode);
    } catch (e) { errorToast(e); }
  };
  const pickMode = (m: BenchMode | "manual") => {
    setMode(m);
    if (mine) m === "manual" ? synthPlayer.controls({ rpm, throttle: thr / 100, gear, speed: 0 }) : synthPlayer.bench(m);
  };
  const exportWav = async () => {
    const m: BenchMode = mode === "manual" ? "rev" : mode;
    setBusy("Rendering 0%");
    try {
      const blob = await renderWav(d, info, m, m === "pull" ? 40 : 14, (f) => setBusy(`Rendering ${Math.round(f * 100)}%`));
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `${(useStore.getState().project?.vehicles as any)?.[vid]?.name || "vehicle"} - ${BENCH_MODES.find((b) => b.id === m)?.label}.wav`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 4000);
    } catch (e) { errorToast(e); } finally { setBusy(null); }
  };

  // firing frequency and harmonics at the speed heard now
  const nowRpm = mine && live ? live.tel.rpm : mode === "manual" ? rpm : (info.idle_rpm || 1000) * 3;
  const layout = layoutById(d.layout);
  const ff = ev ? 0 : (nowRpm / 60) * firingOrder(layout);
  const markers = ev ? [] : [1, 2, 3, 4, 6, 8].map((k) => ({ f: ff * k, label: k === 1 ? `${fmt(ff, 3)} Hz` : undefined }));
  const resp = useMemo(() => (ev ? null : systemResponse(d, info)), [JSON.stringify(d), JSON.stringify(info)]); // eslint-disable-line react-hooks/exhaustive-deps
  const respLines = useMemo<Line[]>(() => (resp ? [
    { label: "Exhaust", color: css("--s1"), f: resp.f, db: resp.exhaust },
    { label: "Intake", color: css("--s2"), f: resp.f, db: resp.intake },
  ] : []), [resp]);

  const sections = st.spec.sections.filter((s) => (ev ? ["Drivetrain", "Electric drive", "Listener"] : st.spec.sections.map((x) => x.title).filter((t) => t !== "Electric drive")).includes(s.title));
  const t = live?.tel;
  return (
    <div className="stack" style={{ gap: 8 }}>
      <div className="props">
        <label htmlFor="ps-bench">Drive</label>
        <select id="ps-bench" value={mode} onChange={(e) => pickMode(e.target.value as BenchMode | "manual")}>
          {BENCH_MODES.filter((b) => !(ev && b.id === "idle")).map((b) => <option key={b.id} value={b.id}>{b.label}</option>)}
          <option value="manual">Set speed and throttle</option>
        </select>
        <label htmlFor="ps-vol">Volume</label>
        <input id="ps-vol" type="range" min={0} max={1.5} step={0.01} value={st.volume} onChange={(e) => patch({ volume: +e.target.value })} />
      </div>
      {mode === "manual" && (
        <div className="props">
          <label htmlFor="ps-rpm">{ev ? "Motor speed" : "Engine speed"}</label>
          <div className="row" style={{ gap: 6 }}>
            <input id="ps-rpm" type="range" min={Math.round(info.idle_rpm)} max={Math.round(info.redline_rpm)} step={10} value={rpm} onChange={(e) => setRpm(+e.target.value)} style={{ flex: 1 }} />
            <span className="num mono-num" style={{ width: 68, textAlign: "right" }}>{fmt(rpm, 4)} rpm</span>
          </div>
          <label htmlFor="ps-thr">Throttle</label>
          <div className="row" style={{ gap: 6 }}>
            <input id="ps-thr" type="range" min={0} max={100} step={1} value={thr} onChange={(e) => setThr(+e.target.value)} style={{ flex: 1 }} />
            <span className="num mono-num" style={{ width: 68, textAlign: "right" }}>{thr}%</span>
          </div>
          <label htmlFor="ps-gear">Gear</label>
          <select id="ps-gear" value={gear} onChange={(e) => setGear(+e.target.value)}>
            <option value={0}>Neutral</option>
            {info.gear_ratios.map((r, i) => <option key={i} value={i + 1}>{i + 1} ({fmt(r, 3)}:1)</option>)}
          </select>
        </div>
      )}
      <div className="row wrap" style={{ gap: 6 }}>
        <button className="btn small primary" onClick={play}><Icon name={mine ? "stop" : "play"} size={12} />{mine ? "Stop" : "Play"}</button>
        <button className="btn small" onClick={exportWav} disabled={!!busy} title="Render this drive to a WAV file (not in real time)">
          <Icon name="download" size={12} />{busy || "Save as WAV"}
        </button>
        {mine && live?.note && <span className="hint">{live.note}</span>}
      </div>
      {mine && t && (
        <div className="synth-readout mono-num" aria-live="off">
          <span><b>{fmt(t.rpm, 4)}</b> rpm</span>
          {live!.gear > 0 && <span>gear <b>{live!.gear}</b></span>}
          {live!.speed > 0.5 && <span><b>{fmt(live!.speed * 3.6, 3)}</b> km/h</span>}
          {!ev && <span>manifold <b>{fmt(t.map_bar, 2)}</b> bar</span>}
          {t.boost_bar > 0.02 && <span>boost <b>{fmt(t.boost_bar, 2)}</b> bar</span>}
          {t.turbo_krpm > 1 && <span>turbo <b>{fmt(t.turbo_krpm, 3)}</b> krpm</span>}
          {!ev && <span>peak cyl. <b>{fmt(t.peak_bar, 3)}</b> bar</span>}
          {!ev && <span>exhaust gas <b>{fmt(t.egt_c, 3)}</b> °C</span>}
          {!ev && <span>firing <b>{fmt(t.firing_hz, 3)}</b> Hz</span>}
          {t.mesh_hz.length > 0 && <span>gear mesh <b>{t.mesh_hz.map((f) => fmt(f, 3)).join(", ")}</b> Hz</span>}
          {t.valve_open > 0.05 && <span>exhaust valve <b>{Math.round(t.valve_open * 100)}</b>% open</span>}
          <span><b>{fmt(t.level_dba, 3)}</b> dB(A) at the listener (estimate)</span>
        </div>
      )}
      <div className="group-chips" role="group" aria-label="Sources (click to mute)">
        {GROUPS.filter((g) => !(ev && ["exhaust", "intake", "turbo"].includes(g))).map((g) => {
          const off = muted.includes(g);
          const lvl = t?.groups_db?.[g];
          return (
            <button key={g} className="chip" aria-pressed={!off} title={off ? `Hear the ${g} again` : `Mute the ${g}`}
              onClick={() => setMuted((m) => (off ? m.filter((x) => x !== g) : [...m, g]))}>
              {GROUP_LABEL[g]}{mine && lvl != null && lvl > 0 && <span className="mono-num"> {Math.round(lvl)}</span>}
            </button>
          );
        })}
      </div>
      {mine && <LiveSpectrum markers={markers} />}
      {resp && <FreqChart title="Exhaust and intake response" lines={respLines} markers={markers} fmax={5000} unit="dB re 1 Pa per m³/s" />}
      {sections.map((s) => (
        <details key={s.title} className="sub-section" open={s.title === "Exhaust" || (ev && s.title === "Electric drive")}>
          <summary>{s.title}{s.settings.some((x) => changed.has(x.key)) && <span className="changed-dot" aria-label="has changes" />}</summary>
          <SettingsForm kind={s} values={d} idPrefix={`sd-${s.title}`} marked={changed}
            onCommit={(p) => patch({ design: p })} />
        </details>
      ))}
      <div className="row wrap" style={{ gap: 6 }}>
        {st.changed.length > 0 && <button className="btn small" onClick={() => patch({ reset: true })}>Back to the vehicle's values</button>}
      </div>
      <div className="hint">
        Generated from the hardware, not from recordings: each cylinder's pressure is worked out every sample, its exhaust and intake pulses
        travel through the pipes as waves (they reflect and resonate where the pipes change), and gear whine, turbo and tyre noise come from
        the shaft speeds, teeth and blades. The level is a model estimate, not a measurement or a noise-test result. Method and checks:
        docs/SOUND_MODEL.md.
      </div>
    </div>
  );
}

/** Engine sound section of a vehicle: the physical model, recorded loops, or nothing. */
export function SoundSourceSelect({ st, patch }: { st: SoundDesignState; patch: (b: Record<string, unknown>) => void }) {
  return (
    <div className="props">
      <label htmlFor="snd-mode">Sound from</label>
      <select id="snd-mode" value={st.mode} onChange={(e) => { sound.stop(); patch({ mode: e.target.value }); }}>
        <option value="physical">The physical model</option>
        <option value="loops">Recorded loops</option>
        <option value="off">No sound</option>
      </select>
    </div>
  );
}
