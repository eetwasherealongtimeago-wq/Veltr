/**
 * Engine sound from recorded loops, the way driving games do it.
 *
 * Each loop is a short recording of the engine held at one speed (on load, off load, or either). All loops play
 * on repeat at the same time; for the current engine speed the two loops either side of it are heard, pitched to
 * that speed (playback rate = rpm / loop rpm) and cross-faded with equal power. Throttle blends the on-load set
 * with the off-load set; without off-load loops the on-load ones are played quieter and through a low-pass
 * filter on a lifted throttle.
 *
 * A loop's engine speed comes from (in order): the value the user typed, the file name, "idle"/"limiter" in the
 * name, or the recording's pitch. The pitch estimate finds the fundamental of the harmonic series (subharmonic
 * summation on the averaged spectrum), then decides which harmonic is the firing frequency. For a four-stroke
 * engine the firing frequency is rpm / 60 x cylinders / 2. When some loops have their speed in the name, the
 * others are scaled to them (this also absorbs a wrong cylinder count).
 */
import { apiUrl } from "../api";

export type Throttle = "on" | "off" | "both";
export interface SoundLoop {
  id: string; file: string; name: string; bytes?: number; throttle: Throttle; rpm: number | null;
  rpm_source: "entered" | "name" | "detected" | null; rpm_hint?: string; idle?: boolean; limiter?: boolean;
  gain: number; enabled: boolean; detected: Detection | null;
}
export interface SoundConfig { enabled?: boolean; volume?: number; cylinders?: number; loops?: SoundLoop[] }
export interface Detection { f0: number; harm: number[]; confidence: number; duration_s: number }
export interface Resolved { loop: SoundLoop; rpm: number | null; source: string }

// ------------------------------------------------------------------ analysis
function fft(re: Float64Array, im: Float64Array) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const a = i + k, b = a + len / 2;
        const tr = re[b] * cr - im[b] * ci, ti = re[b] * ci + im[b] * cr;
        re[b] = re[a] - tr; im[b] = im[a] - ti;
        re[a] += tr; im[a] += ti;
        const nr = cr * wr - ci * wi;
        ci = cr * wi + ci * wr;
        cr = nr;
      }
    }
  }
}

/** RBJ low-pass biquad, applied in place. */
function lowpass(x: Float64Array, fs: number, fc: number) {
  const w = (2 * Math.PI * fc) / fs, q = Math.SQRT1_2;
  const alpha = Math.sin(w) / (2 * q), c = Math.cos(w);
  const a0 = 1 + alpha;
  const b0 = (1 - c) / 2 / a0, b1 = (1 - c) / a0, b2 = b0, a1 = (-2 * c) / a0, a2 = (1 - alpha) / a0;
  let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
  for (let i = 0; i < x.length; i++) {
    const y = b0 * x[i] + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
    x2 = x1; x1 = x[i]; y2 = y1; y1 = y;
    x[i] = y;
  }
}

const H = 5; // harmonics summed per candidate
const F_MIN = 6, F_MAX = 1100;

/** Fundamental of the loop's harmonic series and the strength of its first 24 harmonics (log magnitude over the noise floor). */
export function analyse(channels: Float32Array[], sampleRate: number): Detection {
  const len = channels[0].length;
  const dur = len / sampleRate;
  if (dur < 0.1) throw new Error("the loop is too short to work out its engine speed (under 0.1 s)");
  // middle part, at most 4 s, mono
  const take = Math.min(len, Math.floor(4 * sampleRate));
  const start = Math.floor((len - take) / 2);
  const k = Math.max(1, Math.floor(sampleRate / 11025));
  const fs = sampleRate / k;
  const mono = new Float64Array(take);
  for (const ch of channels) for (let i = 0; i < take; i++) mono[i] += ch[start + i] / channels.length;
  if (k > 1) {
    lowpass(mono, sampleRate, 0.42 * fs);
    lowpass(mono, sampleRate, 0.42 * fs);
  }
  const n = Math.floor(take / k);
  const y = new Float64Array(n);
  let mean = 0;
  for (let i = 0; i < n; i++) { y[i] = mono[i * k]; mean += y[i]; }
  mean /= Math.max(n, 1);
  for (let i = 0; i < n; i++) y[i] -= mean;
  // averaged power spectrum (Welch, Hann, 50% overlap)
  // segments of up to 1.5 s, Hann-windowed over their real length and zero-padded (short loops still resolve)
  const N = 16384;
  const seg = Math.min(N, n);
  const P = new Float64Array(N / 2);
  const hop = Math.max(1, Math.floor(seg / 2));
  let segs = 0;
  for (let s0 = 0; s0 + seg <= n; s0 += hop) {
    const re = new Float64Array(N), im = new Float64Array(N);
    for (let i = 0; i < seg; i++) re[i] = y[s0 + i] * (0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (seg - 1)));
    fft(re, im);
    for (let i = 0; i < N / 2; i++) P[i] += re[i] * re[i] + im[i] * im[i];
    segs++;
  }
  const df = fs / N;
  // compressed magnitude relative to the median: robust to level and broadband noise
  const mag = Array.from(P, (p) => Math.sqrt(p / segs));
  const lo = Math.floor(F_MIN / df), hi = Math.min(mag.length - 1, Math.floor((fs / 2) * 0.95 / df));
  const sorted = mag.slice(lo, hi).sort((a, b) => a - b);
  const med = sorted[Math.floor(sorted.length / 2)] || 1e-12;
  // floor at 60 dB below the strongest peak, so window leakage of a noise-free (synthesised) loop is not taken for lines
  let peak = 0;
  for (let i = lo; i < hi; i++) peak = Math.max(peak, mag[i]);
  const ref = Math.max(med, peak * 1e-3);
  const S = mag.map((m) => Math.log1p(m / ref));
  const at = (f: number) => {
    const x = f / df, i = Math.floor(x);
    if (i < 1 || i + 1 >= S.length) return 0;
    // peak within ±1 bin, so a slightly mistuned harmonic still counts
    return Math.max(S[i - 1], S[i], S[i + 1], S[i + 2] ?? 0);
  };
  const fmax = Math.min(F_MAX, (fs / 2) * 0.95 / H);
  const steps = 160 * Math.log2(fmax / F_MIN);
  let best = 0, bestF = F_MIN;
  const scores: number[] = [];
  for (let j = 0; j <= steps; j++) {
    const f = F_MIN * Math.pow(2, j / 160);
    let sc = 0;
    for (let h = 1; h <= H; h++) sc += Math.pow(0.84, h - 1) * at(h * f);
    scores.push(sc);
    if (sc > best) { best = sc; bestF = f; }
  }
  // refine on a fine linear grid around the peak (spectral peak of the first harmonics)
  const refine = (fc: number) => {
    let f1 = fc, bestR = -1;
    for (let f = fc * 0.985; f <= fc * 1.015; f += fc * 0.0005) {
      let sc = 0;
      for (let h = 1; h <= H; h++) {
        const i = Math.round((h * f) / df);
        sc += Math.pow(0.84, h - 1) * (S[i] ?? 0);
      }
      if (sc > bestR) { bestR = sc; f1 = f; }
    }
    return f1;
  };
  let f0 = refine(bestF);
  // harmonic summation can lock on a multiple of the true fundamental when the lowest harmonics are weak:
  // take the lowest sub-multiple whose in-between harmonics are real spectral lines too
  // a line: clearly above the noise floor (log1p(magnitude / median)) and within 30 dB of the strongest peak
  let Smax = 0;
  for (let i = lo; i < hi; i++) Smax = Math.max(Smax, S[i]);
  const LINE = Math.max(1.6, Math.log1p(Math.expm1(Smax) * 0.03));
  const atW = (f: number) => {
    const c = Math.round(f / df), w = Math.max(1, Math.round((0.003 * f) / df));
    let m = 0;
    for (let i = c - w; i <= c + w; i++) if (i >= 1 && i < S.length) m = Math.max(m, S[i]);
    return m;
  };
  for (const m of [6, 5, 4, 3, 2]) {
    const fs0 = f0 / m;
    if (fs0 < F_MIN) continue;
    const between: number[] = [];
    for (let j = 1; j < 3 * m && j * fs0 < fs / 2 * 0.95; j++) if (j % m) between.push(atW(j * fs0));
    between.sort((a, b) => a - b);
    // most of them (not every one: a resonance can cancel a line) must stand out
    if (between.length >= m - 1 && between[Math.floor(between.length * 0.25)] > LINE) { f0 = refine(fs0); break; }
  }
  const sortedScores = [...scores].sort((a, b) => a - b);
  const mid = sortedScores[Math.floor(sortedScores.length / 2)] || 0;
  const confidence = Math.max(0, Math.min(1, (best - mid) / Math.max(best, 1e-9)));
  const harm: number[] = [];
  for (let h = 1; h <= 24; h++) harm.push(h * f0 < fs / 2 * 0.95 ? +atW(h * f0).toFixed(3) : 0);
  return { f0: +f0.toFixed(4), harm, confidence: +confidence.toFixed(3), duration_s: +dur.toFixed(3) };
}

/** How much the harmonics at multiples of ``h`` stand out from the others (log-magnitude units). */
function combContrast(harm: number[], h: number): number {
  const on: number[] = [], off: number[] = [];
  harm.forEach((a, i) => { if (a > 0) ((i + 1) % h === 0 ? on : off).push(a); });
  if (!on.length || !off.length) return 0;
  return on.reduce((x, y) => x + y, 0) / on.length - off.reduce((x, y) => x + y, 0) / off.length;
}

/**
 * Which harmonic of the detected series is the firing frequency, for an engine with ``cyl`` cylinders.
 *
 * The fundamental is the firing frequency (1) when the cylinders sound alike, the crank rotation (cyl / 2)
 * or the whole four-stroke cycle (cyl) when they differ; the firing frequency and its multiples then stand
 * out from the half orders between them. ``range`` (rpm) breaks ties towards plausible engine speeds.
 */
export function firingHarmonic(d: Detection, cyl: number, range?: [number, number]): number {
  const cands = [cyl / 2, cyl].filter((h, i, a) => Number.isInteger(h) && h >= 2 && h <= 12 && a.indexOf(h) === i);
  const rpmOf = (h: number) => rpmFromFiring(d.f0 * h, cyl);
  const plausible = (h: number) => !range || (rpmOf(h) >= 0.5 * range[0] && rpmOf(h) <= 1.25 * range[1]);
  let best = 1, bestC = 0.45; // needed contrast
  for (const h of cands) {
    const c = combContrast(d.harm, h);
    if (c > bestC && plausible(h)) { best = h; bestC = c; }
  }
  if (!plausible(best)) {
    const ok = [1, ...cands].filter(plausible);
    if (ok.length) best = ok[0];
  }
  return best;
}

export const firingFrequency = (d: Detection, cyl: number, range?: [number, number]) => d.f0 * firingHarmonic(d, cyl, range);
export const rpmFromFiring = (f: number, cyl: number) => (120 * f) / Math.max(cyl, 1);

/** Engine speed of every loop, with where it came from. */
export function resolveLoops(cfg: SoundConfig, idleRpm: number, maxRpm: number): Resolved[] {
  const cyl = Math.max(1, Math.round(cfg.cylinders || 4));
  const loops = cfg.loops || [];
  const range: [number, number] = [Math.max(idleRpm, 300), Math.max(maxRpm, idleRpm + 500)];
  const fromPitch = (d: Detection) => rpmFromFiring(firingFrequency(d, cyl, range), cyl);
  // Loops whose speed is known tell how far the pitch estimate is off (a wrong cylinder count, or a harmonic
  // misjudged the same way in every loop). Use the correction most of them agree on; one odd loop cannot move
  // the rest, and with no agreement the pitch estimate stands.
  const known = loops.filter((l) => l.enabled && l.rpm && (l.rpm_source === "entered" || l.rpm_source === "name") && l.detected && l.detected.confidence > 0.2);
  const q = known.map((l) => l.rpm! / fromPitch(l.detected!));
  let k = 1, support = 0;
  for (const c of q) {
    const near = q.filter((x) => Math.abs(x / c - 1) < 0.05);
    const mean = near.reduce((x, y) => x + y, 0) / near.length;
    if (near.length > support || (near.length === support && Math.abs(Math.log(mean)) < Math.abs(Math.log(k)))) { k = mean; support = near.length; }
  }
  const scaled = Math.abs(k - 1) > 0.03 && (support >= 2 || (support === 1 && known.length === 1));
  if (!scaled) k = 1;
  return loops.map((l) => {
    if (l.rpm && l.rpm_source === "entered") return { loop: l, rpm: l.rpm, source: "typed" };
    if (l.rpm && l.rpm_source === "name") return { loop: l, rpm: l.rpm, source: `from the name (${l.rpm_hint || l.rpm})` };
    if (l.idle) return { loop: l, rpm: idleRpm, source: "idle (from the name)" };
    if (l.limiter) return { loop: l, rpm: maxRpm, source: "rev limit (from the name)" };
    if (l.detected) {
      let sure = l.detected.confidence >= 0.35 ? "" : ", unsure";
      let r = k * fromPitch(l.detected);
      const inside = (x: number) => x >= 0.5 * range[0] && x <= 1.25 * range[1];
      if (!inside(r)) {
        // far outside the engine's range: most likely the pitch was taken an octave (or a third) off
        const f = [0.5, 2, 1 / 3, 3, 0.25, 4].find((x) => inside(r * x));
        if (f) { r *= f; sure = ", moved into the engine's range: check it"; }
      }
      return { loop: l, rpm: Math.round(r), source: scaled ? `from the pitch, scaled to the named loops${sure}` : `from the pitch (${cyl} cylinders${sure})` };
    }
    return { loop: l, rpm: null, source: "not worked out yet" };
  });
}

// ------------------------------------------------------------------ playback
interface Voice { id: string; rpm: number; throttle: Throttle; gain: number; src: AudioBufferSourceNode; g: GainNode }

/** Equal-power cross-fade weights of the loops either side of ``rpm`` (the squares sum to 1). */
export function weights<T extends { rpm: number }>(list: T[], rpm: number): Map<T, number> {
  const w = new Map<T, number>();
  if (!list.length) return w;
  const s = [...list].sort((a, b) => a.rpm - b.rpm);
  if (rpm <= s[0].rpm) { w.set(s[0], 1); return w; }
  if (rpm >= s[s.length - 1].rpm) { w.set(s[s.length - 1], 1); return w; }
  for (let i = 0; i < s.length - 1; i++) {
    if (rpm >= s[i].rpm && rpm <= s[i + 1].rpm) {
      const span = s[i + 1].rpm - s[i].rpm;
      const t = span > 0 ? (rpm - s[i].rpm) / span : 0;
      w.set(s[i], Math.cos((t * Math.PI) / 2));
      w.set(s[i + 1], (w.get(s[i + 1]) || 0) + Math.sin((t * Math.PI) / 2));
      return w;
    }
  }
  return w;
}

export class EngineSound {
  private voices: Voice[] = [];
  private out: GainNode;
  private lp: BiquadFilterNode;
  private hasOff: boolean;
  private stopped = false;
  constructor(private ctx: AudioContext, loops: { id: string; buffer: AudioBuffer; rpm: number; throttle: Throttle; gain: number }[]) {
    this.out = ctx.createGain();
    this.out.gain.value = 0;
    this.lp = ctx.createBiquadFilter();
    this.lp.type = "lowpass";
    this.lp.frequency.value = 18000;
    const comp = ctx.createDynamicsCompressor();
    comp.threshold.value = -12;
    comp.ratio.value = 4;
    this.lp.connect(this.out).connect(comp).connect(ctx.destination);
    for (const l of loops) {
      const src = ctx.createBufferSource();
      src.buffer = l.buffer;
      src.loop = true;
      const g = ctx.createGain();
      g.gain.value = 0;
      src.connect(g).connect(this.lp);
      src.start(ctx.currentTime + 0.01, Math.random() * l.buffer.duration * 0.9); // random phase: no comb filtering between loops
      this.voices.push({ id: l.id, rpm: l.rpm, throttle: l.throttle, gain: l.gain, src, g });
    }
    this.hasOff = this.voices.some((v) => v.throttle === "off");
  }

  /** Engine speed, throttle 0..1 and volume 0..1; changes glide over ~30 ms so updates at frame rate sound smooth. */
  set(rpm: number, throttle: number, volume: number) {
    if (this.stopped) return;
    const t = this.ctx.currentTime, tau = 0.025;
    const thr = Math.max(0, Math.min(1, throttle));
    const onSet = this.voices.filter((v) => v.throttle !== "off");
    const offSet = this.hasOff ? this.voices.filter((v) => v.throttle !== "on") : [];
    const wOn = weights(onSet, rpm), wOff = weights(offSet, rpm);
    for (const v of this.voices) {
      let w: number;
      if (this.hasOff) w = thr * (wOn.get(v) || 0) + (1 - thr) * (wOff.get(v) || 0);
      else w = (wOn.get(v) || 0) * (0.45 + 0.55 * thr);
      v.g.gain.setTargetAtTime(w * v.gain, t, tau);
      v.src.playbackRate.setTargetAtTime(Math.max(0.25, Math.min(4, rpm / Math.max(v.rpm, 1))), t, tau);
    }
    this.lp.frequency.setTargetAtTime(this.hasOff ? 18000 : 1200 + 16800 * thr * thr, t, tau);
    this.out.gain.setTargetAtTime(Math.max(0, Math.min(1, volume)), t, 0.04);
  }

  stop() {
    if (this.stopped) return;
    this.stopped = true;
    const t = this.ctx.currentTime;
    this.out.gain.setTargetAtTime(0, t, 0.05);
    for (const v of this.voices) v.src.stop(t + 0.3);
    setTimeout(() => this.out.disconnect(), 400);
  }
}

// ------------------------------------------------------------------ loading and one player at a time
class SoundManager {
  private ctx: AudioContext | null = null;
  private buffers = new Map<string, Promise<AudioBuffer>>();
  private current: EngineSound | null = null;
  private listeners = new Set<() => void>();
  owner: string | null = null;

  context(): AudioContext {
    if (!this.ctx) this.ctx = new AudioContext({ latencyHint: "interactive" });
    if (this.ctx.state === "suspended") void this.ctx.resume();
    return this.ctx;
  }

  /** Decoded audio of a loop file (cached). Decoding needs no user gesture, so analysis can run on upload. */
  buffer(file: string): Promise<AudioBuffer> {
    let p = this.buffers.get(file);
    if (!p) {
      p = fetch(apiUrl(`/sounds/${encodeURIComponent(file)}`))
        .then((r) => { if (!r.ok) throw new Error(`could not load ${file} (${r.status})`); return r.arrayBuffer(); })
        .then((b) => new OfflineAudioContext(1, 1, 44100).decodeAudioData(b));
      p.catch(() => this.buffers.delete(file));
      this.buffers.set(file, p);
    }
    return p;
  }

  async detect(loop: SoundLoop): Promise<Detection> {
    const b = await this.buffer(loop.file);
    const ch = Array.from({ length: b.numberOfChannels }, (_, i) => b.getChannelData(i));
    return analyse(ch, b.sampleRate);
  }

  /** Start the engine sound of ``owner`` from its resolved loops (any other sound stops). */
  async start(owner: string, resolved: Resolved[]): Promise<EngineSound> {
    const ctx = this.context();
    const use = resolved.filter((r) => r.loop.enabled && r.rpm);
    if (!use.length) throw new Error("no loop has an engine speed yet");
    const bufs = await Promise.all(use.map((r) => this.buffer(r.loop.file)));
    this.stop();
    this.current = new EngineSound(ctx, use.map((r, i) => ({ id: r.loop.id, buffer: bufs[i], rpm: r.rpm!, throttle: r.loop.throttle, gain: r.loop.gain })));
    this.owner = owner;
    this.emit();
    return this.current;
  }

  /** Play one loop as recorded (no pitching), to check it. */
  async preview(loop: SoundLoop, volume: number) {
    const ctx = this.context();
    const b = await this.buffer(loop.file);
    this.stop();
    const e = new EngineSound(ctx, [{ id: loop.id, buffer: b, rpm: 1000, throttle: "both", gain: loop.gain }]);
    e.set(1000, 1, volume);
    this.current = e;
    this.owner = `preview:${loop.id}`;
    this.emit();
  }

  stop() {
    this.current?.stop();
    this.current = null;
    const ext = this.extStop;
    this.extStop = null;
    ext?.();
    this.owner = null;
    this.emit();
  }

  /** Another player (the physical sound model) takes the output: whatever plays now stops. */
  claim(owner: string, stop: () => void) {
    this.stop();
    this.owner = owner;
    this.extStop = stop;
    this.emit();
  }
  private extStop: (() => void) | null = null;

  get playing() { return this.current; }
  subscribe(f: () => void) { this.listeners.add(f); return () => { this.listeners.delete(f); }; }
  private emit() { for (const f of this.listeners) f(); }
  forget(file: string) { this.buffers.delete(file); }
}

export const sound = new SoundManager();
