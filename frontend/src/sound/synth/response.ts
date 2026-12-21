/**
 * Frequency response of the exhaust and the intake: the sound pressure 1 m from the outlets per unit of volume
 * velocity at a valve (Pa per m³/s), from an impulse through the same pipe network the sound model runs. Its peaks
 * are the system's resonances, its dips what the resonator and muffler take out; with the engine's firing
 * harmonics drawn over it, it shows which notes a change of part will bring up or put down.
 */
import { buildPlant } from "./plant";
import { layoutById } from "./layouts";
import type { SoundDesign, VehicleInfo } from "./types";
import { P0 } from "./types";

export interface Response { f: number[]; exhaust: number[]; intake: number[] }

function fft(re: Float64Array, im: Float64Array) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const a = (-2 * Math.PI) / len, wr = Math.cos(a), wi = Math.sin(a);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const p = i + k, q = p + len / 2;
        const vr = re[q] * cr - im[q] * ci, vi = re[q] * ci + im[q] * cr;
        re[q] = re[p] - vr; im[q] = im[p] - vi; re[p] += vr; im[p] += vi;
        const t = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = t;
      }
    }
  }
}

/**
 * ``state``: exhaust port temperature (K) and mean exhaust flow (kg/s), which set the sound speed in the pipes and
 * the flow losses; defaults are a hard-working engine.
 */
export function systemResponse(d: SoundDesign, v: VehicleInfo, state: { tPort?: number; flow?: number; throttle?: number } = {}): Response {
  const fs = 24000, N = 1 << 14;
  const layout = layoutById(d.layout);
  const plant = buildPlant(d, layout, fs, { wheelbase: v.wheelbase || 2.6, engineX: v.engine_x });
  const net = plant.net;
  net.temps.exhaustPort = state.tPort ?? 1050;
  net.temps.exhaustCool = 3.5;
  net.temps.pExhaust = P0 * 1.05;
  net.flowExhaust = state.flow ?? 0.05;
  net.flowIntake = (state.flow ?? 0.05) / 1.07;
  const plate = state.throttle ?? 1;
  for (const t of plant.throttle) net.setArea(t.pipe, t.area * Math.max(plate, 0.004));
  for (const b of plant.bypass) net.setArea(b.pipe, b.area * (d.valve === "open" ? 1 : 1e-4));
  net.update(0, true);
  const ex = new Float64Array(N), inn = new Float64Array(N);
  const exR = plant.radiators.filter((r) => r.group === "exhaust").map((r) => r.j);
  const inR = plant.radiators.filter((r) => r.group === "intake").map((r) => r.j);
  // a short smooth pulse at cylinder 1's exhaust valve and inlet valve together (the two systems are separate)
  const pulse = (i: number) => (i < 6 ? Math.sin((Math.PI * (i + 0.5)) / 6) ** 2 : 0);
  let area = 0;
  for (let i = 0; i < 6; i++) area += pulse(i) / fs;
  for (let i = 0; i < N; i++) {
    net.q[plant.exPort[0]] = pulse(i) / area;
    net.q[plant.inPort[0]] = pulse(i) / area;
    net.step();
    let e = 0, a = 0;
    for (const j of exR) e += net.rad[j];
    for (const j of inR) a += net.rad[j];
    ex[i] = e / fs; inn[i] = a / fs;
  }
  const spec = (x: Float64Array) => { const re = Float64Array.from(x), im = new Float64Array(N); fft(re, im); return { re, im }; };
  const E = spec(ex), I = spec(inn);
  const f: number[] = [], eo: number[] = [], io: number[] = [];
  // log-spaced points, each the power average of a sixth-octave band around it
  for (let x = Math.log10(20); x <= Math.log10(6000); x += 0.01) {
    const fc = 10 ** x, lo = fc / 2 ** (1 / 12), hi = fc * 2 ** (1 / 12);
    let pe = 0, pi = 0, n = 0;
    for (let k = Math.max(1, Math.floor((lo * N) / fs)); k <= Math.ceil((hi * N) / fs); k++) {
      pe += E.re[k] ** 2 + E.im[k] ** 2; pi += I.re[k] ** 2 + I.im[k] ** 2; n++;
    }
    f.push(fc);
    eo.push(10 * Math.log10(pe / n + 1e-30));
    io.push(10 * Math.log10(pi / n + 1e-30));
  }
  return { f, exhaust: eo, intake: io };
}
