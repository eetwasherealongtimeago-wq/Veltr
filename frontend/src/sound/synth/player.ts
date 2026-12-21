/**
 * Plays the physical sound model in the browser: one AudioWorklet node on the shared audio context, an analyser for
 * the live spectrum, and messages to steer it. Also renders a drive offline to a WAV file.
 */
import workletUrl from "./worklet.ts?worker&url";
import { sound } from "../engine";
import { Bench, type BenchMode } from "./bench";
import { VehicleSynth } from "./synth";
import type { Controls, Group, SoundDesign, Telemetry, VehicleInfo } from "./types";

export interface Live { tel: Telemetry; note: string; t: number; done: boolean; speed: number; gear: number; throttle: number }
type Series = { t: number[]; v?: number[]; gear?: number[]; throttle?: number[]; rpm?: number[] };

const loaded = new WeakMap<BaseAudioContext, Promise<void>>();

class SynthPlayer {
  private node: AudioWorkletNode | null = null;
  analyser: AnalyserNode | null = null;
  private listeners = new Set<(l: Live) => void>();
  private errors = new Set<(e: string) => void>();
  owner: string | null = null;
  last: Live | null = null;

  /** Start (or re-target) the model for ``owner`` with this design. */
  async start(owner: string, design: SoundDesign, vehicle: VehicleInfo, volume = 0.7) {
    const ctx = sound.context();
    let p = loaded.get(ctx);
    if (!p) { p = ctx.audioWorklet.addModule(workletUrl); loaded.set(ctx, p); p.catch(() => loaded.delete(ctx)); }
    await p;
    if (!this.node || this.owner !== owner) {
      sound.claim(owner, () => this.teardown());
      const node = new AudioWorkletNode(ctx, "veltr-vehicle-sound", { numberOfInputs: 0, numberOfOutputs: 1, outputChannelCount: [2] });
      const an = ctx.createAnalyser();
      an.fftSize = 8192;
      an.smoothingTimeConstant = 0.6;
      node.connect(an);
      an.connect(ctx.destination);
      node.port.onmessage = (e) => {
        const m = e.data;
        if (m.type === "telemetry") { this.last = m; for (const f of this.listeners) f(m); }
        else if (m.type === "error") for (const f of this.errors) f(m.message);
      };
      this.node = node; this.analyser = an; this.owner = owner;
    }
    this.post({ type: "volume", volume });
    this.post({ type: "init", design, vehicle });
  }
  update(design: SoundDesign, vehicle: VehicleInfo) { this.post({ type: "init", design, vehicle }); }
  controls(c: Partial<Controls> & { ratio?: number }) { this.post({ type: "controls", c }); }
  bench(mode: BenchMode | null) { this.post({ type: "bench", mode }); }
  series(series: Series | null, speed = 1) { this.post({ type: "series", series, speed }); }
  mute(groups: Group[]) { this.post({ type: "mute", groups }); }
  volume(v: number) { this.post({ type: "volume", volume: v }); }
  get playing() { return !!this.node; }
  stop() { if (this.node) sound.stop(); }
  private teardown() {
    if (this.node) {
      // end the processor: a disconnected node whose process() still returns true keeps running (and posting)
      this.node.port.postMessage({ type: "stop" });
      this.node.port.onmessage = null;
      this.node.disconnect();
    }
    this.analyser?.disconnect();
    this.node = null; this.analyser = null; this.owner = null; this.last = null;
    for (const f of this.listeners) f({ tel: null as unknown as Telemetry, note: "", t: 0, done: true, speed: 0, gear: 0, throttle: 0 });
  }
  private post(m: unknown) { this.node?.port.postMessage(m); }
  subscribe(f: (l: Live) => void) { this.listeners.add(f); return () => { this.listeners.delete(f); }; }
  onError(f: (e: string) => void) { this.errors.add(f); return () => { this.errors.delete(f); }; }
}

export const synthPlayer = new SynthPlayer();

/** Render a bench drive (or a recorded run) to a 16-bit stereo WAV, yielding to the page between chunks. */
export async function renderWav(design: SoundDesign, vehicle: VehicleInfo, mode: BenchMode, maxSeconds = 30,
  onProgress?: (f: number) => void): Promise<Blob> {
  const fs = 44100;
  const synth = new VehicleSynth(design, vehicle, fs);
  const bench = new Bench(vehicle, design, mode);
  synth.startPass();
  synth.rpm = bench.rpm;
  const blk = 128, total = Math.round(maxSeconds * fs);
  const L = new Float32Array(total), R = new Float32Array(total);
  let n = 0, tail = -1;
  while (n < total) {
    const chunkEnd = Math.min(total, n + fs / 4);
    while (n < chunkEnd) {
      const b = bench.step(blk / fs);
      synth.setControls(b);
      synth.process(L.subarray(n, n + blk), R.subarray(n, n + blk), Math.min(blk, total - n));
      n += blk;
      if (b.done && tail < 0) tail = n + fs; // a second after the drive ends
      if (tail > 0 && n >= tail) break;
    }
    onProgress?.(n / total);
    if (tail > 0 && n >= tail) break;
    await new Promise((r) => setTimeout(r, 0));
  }
  const len = Math.min(n, total);
  const buf = new ArrayBuffer(44 + len * 4), v = new DataView(buf);
  const w = (o: number, s: string) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  w(0, "RIFF"); v.setUint32(4, 36 + len * 4, true); w(8, "WAVE"); w(12, "fmt "); v.setUint32(16, 16, true);
  v.setUint16(20, 1, true); v.setUint16(22, 2, true); v.setUint32(24, fs, true); v.setUint32(28, fs * 4, true);
  v.setUint16(32, 4, true); v.setUint16(34, 16, true); w(36, "data"); v.setUint32(40, len * 4, true);
  for (let i = 0, o = 44; i < len; i++, o += 4) {
    v.setInt16(o, Math.max(-1, Math.min(1, L[i])) * 32767, true);
    v.setInt16(o + 2, Math.max(-1, Math.min(1, R[i])) * 32767, true);
  }
  return new Blob([buf], { type: "audio/wav" });
}
