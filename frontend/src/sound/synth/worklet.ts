/**
 * The sound model in an AudioWorklet: it renders on the audio thread, 128 samples at a time, so the interface never
 * stalls it. Messages in: the design (rebuilds the model), controls, a bench drive, a recorded run to play, mutes and
 * volume. Messages out, about 20 times a second: telemetry and where the drive is.
 */
import { VehicleSynth } from "./synth";
import { Bench, seriesControls, type BenchMode } from "./bench";
import type { Controls, Group, SoundDesign, VehicleInfo } from "./types";

declare const sampleRate: number;
declare function registerProcessor(name: string, ctor: unknown): void;
declare class AudioWorkletProcessor { readonly port: MessagePort; constructor(); }

type Series = { t: number[]; v?: number[]; gear?: number[]; throttle?: number[]; rpm?: number[] };
type Msg =
  | { type: "init"; design: SoundDesign; vehicle: VehicleInfo }
  | { type: "controls"; c: Partial<Controls> & { ratio?: number } }
  | { type: "bench"; mode: BenchMode | null }
  | { type: "series"; series: Series | null; speed?: number }
  | { type: "stop" }
  | { type: "mute"; groups: Group[] }
  | { type: "volume"; volume: number };

class SynthProcessor extends AudioWorkletProcessor {
  private synth: VehicleSynth | null = null;
  private design: SoundDesign | null = null; private vehicle: VehicleInfo | null = null;
  private bench: Bench | null = null;
  private series: Series | null = null; private seriesT = 0; private seriesRate = 1;
  private muted: Group[] = []; private volume = 1;
  private count = 0; private note = ""; private t = 0; private ended = false;
  constructor() {
    super();
    this.port.onmessage = (e: MessageEvent<Msg>) => this.onMessage(e.data);
  }
  private onMessage(m: Msg) {
    switch (m.type) {
      case "init": {
        const prev = this.synth;
        this.design = m.design; this.vehicle = m.vehicle;
        try {
          this.synth = new VehicleSynth(m.design, m.vehicle, sampleRate);
        } catch (err) {
          this.port.postMessage({ type: "error", message: String((err as Error)?.message || err) });
          return;
        }
        this.synth.volume = this.volume;
        this.synth.muted = new Set(this.muted);
        if (prev) this.synth.setControls({ rpm: prev.rpm, throttle: prev.thr, gear: prev.gear, speed: prev.speed });
        if (this.bench && m.vehicle) this.bench = new Bench(m.vehicle, m.design, this.bench.mode);
        break;
      }
      case "controls": this.bench = null; this.series = null; this.synth?.setControls(m.c); break;
      case "bench":
        this.series = null;
        this.bench = m.mode && this.vehicle && this.design ? new Bench(this.vehicle, this.design, m.mode) : null;
        if (this.bench && this.synth) { this.synth.startPass(); this.synth.rpm = this.bench.rpm; }
        break;
      case "series": this.bench = null; this.series = m.series; this.seriesT = 0; this.seriesRate = m.speed ?? 1; if (this.synth) this.synth.startPass(); break;
      case "mute": this.muted = m.groups; if (this.synth) this.synth.muted = new Set(m.groups); break;
      case "volume": this.volume = m.volume; if (this.synth) this.synth.volume = m.volume; break;
      case "stop": this.ended = true; this.synth = null; this.bench = null; this.series = null; break;
    }
  }
  process(_in: Float32Array[][], outputs: Float32Array[][]): boolean {
    const out = outputs[0];
    const L = out[0], R = out[1] ?? out[0];
    const n = L.length, dt = n / sampleRate;
    if (this.ended) return false; // let the browser collect the node
    if (!this.synth) { L.fill(0); R.fill(0); return true; }
    let done = false, t = 0;
    if (this.bench) {
      const b = this.bench.step(dt);
      this.synth.setControls(b);
      this.note = b.note; t = b.t; done = b.done;
    } else if (this.series) {
      this.seriesT += dt * this.seriesRate;
      const s = this.series;
      this.synth.setControls(seriesControls(s, this.seriesT));
      t = this.seriesT;
      done = this.seriesT >= s.t[s.t.length - 1];
      this.note = "";
    }
    this.synth.process(L, R, n);
    if (R !== L && out.length < 2) R.set(L);
    this.t += dt;
    if (done) { this.bench = null; this.series = null; this.synth.setControls({ throttle: 0, gear: 0, speed: 0, rpm: this.vehicle?.ev ? 0 : this.vehicle?.idle_rpm ?? 800 }); }
    if (++this.count % 18 === 0 || done) this.port.postMessage({ type: "telemetry", tel: this.synth.telemetry(), note: this.note, t, done,
      speed: this.synth.speed, gear: this.synth.gear, throttle: this.synth.thr });
    return true;
  }
}

registerProcessor("veltr-vehicle-sound", SynthProcessor);
