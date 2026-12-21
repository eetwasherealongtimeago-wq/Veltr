/**
 * Digital waveguide network: one-dimensional (plane-wave) acoustics of a system of pipes.
 *
 * Each pipe carries two travelling pressure waves, one each way, as delay lines of length L / c (fractional,
 * linearly interpolated; c follows the gas temperature, so a hot exhaust is acoustically shorter). Losses on the
 * walls (viscous and thermal boundary layers, Kirchhoff's sqrt(f) law) and in absorptive packing are a gain and a
 * one-pole low-pass per pass, fitted at 200 Hz and 3 kHz. Pipes meet at junctions where pressure is continuous and
 * volume velocity is conserved: the junction pressure is p_J = (2 sum Y_i p_i_in + q) / sum Y_i with the
 * admittance Y_i = A_i / (rho c)_i and q a volume velocity injected there (a cylinder's valve flow); each pipe
 * gets p_J - p_i_in back (J. O. Smith, Physical Audio Signal Processing, "lossless scattering"). A change of
 * cross-section (a muffler chamber, a collector) is a two-pipe junction; a side branch (a resonator) is a
 * three-pipe junction. An open end reflects with -R(ka) (unflanged pipe: |R| ~ 1 - (ka)^2 / 2, Levine and
 * Schwinger) and radiates as a monopole: p(r) = rho0 / (4 pi r) dU/dt.
 */
import { C0, P0, RHO0 } from "./types";

export const JK = { Scatter: 0, Open: 1, Anechoic: 2 } as const;
export type JK = (typeof JK)[keyof typeof JK];
export const Zone = { Exhaust: 0, IntakeDown: 1, IntakeUp: 2, Ambient: 3 } as const;
export type Zone = (typeof Zone)[keyof typeof Zone];

export interface PipeOpts {
  zone: Zone;
  x?: number; // distance from the valve along the path (m), for the temperature profile
  absorb?: number; // extra absorption at 1 kHz (Np/m), packing
  gain?: number; // extra broadband transmission per pass (a monolith, a turbine)
  area?: number; // m², instead of the diameter (chambers)
  minDelay?: boolean; // allow a sub-sample pipe (clamped to one sample)
  share?: number; // fraction of the zone's mean mass flow passing through this pipe (flow losses)
}

export interface Temps {
  exhaustPort: number; // K at the valve
  exhaustCool: number; // m: e-folding length of the cooling along the exhaust
  intakeDown: number; // K downstream of the throttle
  intakeUp: number; // K upstream (after a compressor: hot)
  pExhaust: number; // mean pressures, Pa
  pIntakeDown: number;
  pIntakeUp: number;
}

const GAMMA_EXH = 1.33;
const R = 287.05;

export class Net {
  readonly fs: number;
  // pipes (build lists, then typed arrays)
  private bLen: number[] = []; private bD: number[] = []; private bOpts: PipeOpts[] = [];
  private bJ: { kind: JK; att: [number, number][] }[] = [];
  np = 0; nj = 0;
  len!: Float64Array; area!: Float64Array; x!: Float64Array; zone!: Int8Array; absorb!: Float64Array; xgain!: Float64Array;
  off!: Int32Array; mask!: Int32Array; delay!: Float64Array; dstep!: Float64Array; g!: Float64Array; b!: Float64Array;
  sA!: Float64Array; sB!: Float64Array; arrA!: Float64Array; arrB!: Float64Array; Y!: Float64Array; endCorr!: Float64Array;
  buf!: Float32Array;
  jKind!: Int8Array; jStart!: Int32Array; jCount!: Int32Array; attPipe!: Int32Array; attEnd!: Int8Array;
  q!: Float64Array; pJ!: Float64Array; radA!: Float64Array; radS!: Float64Array; uPrev!: Float64Array; rad!: Float64Array;
  zJ!: Float64Array; // 1 / sum of admittances at each junction: the junction's source impedance
  t = 1 << 20;
  temps: Temps = { exhaustPort: 900, exhaustCool: 4, intakeDown: 300, intakeUp: 300, pExhaust: P0, pIntakeDown: P0, pIntakeUp: P0 };
  lossScale = 2.0; // Kirchhoff losses times this: rough walls, bends, slip joints
  /** Mean mass flow through the exhaust and the intake (kg/s): flow past area changes sheds vortices and takes
   * acoustic energy out, roughly in proportion to the Mach number of the mean flow. */
  flowExhaust = 0; flowIntake = 0;
  flowLoss = 0.5; // amplitude loss per pass ~ flowLoss * M * (1 - A_small / A_large)², summed over both ends
  mach!: Float64Array;
  share!: Float64Array;
  disc!: Float64Array; // how abrupt the area changes at the pipe's ends are: (1 - A_small / A_large)² summed
  radG!: Float64Array; // open-end reflection magnitude with outflow, (1 - M) / (1 + M)

  constructor(fs: number) { this.fs = fs; }

  // ---------------------------------------------------------------- building
  pipe(len: number, d: number, opts: PipeOpts): number {
    this.bLen.push(Math.max(len, 0.001));
    this.bD.push(d);
    this.bOpts.push(opts);
    return this.bLen.length - 1;
  }
  junction(kind: JK = JK.Scatter): number {
    this.bJ.push({ kind, att: [] });
    return this.bJ.length - 1;
  }
  /** Connect end A (0) or B (1) of a pipe to a junction. */
  connect(pipe: number, end: 0 | 1, j: number) { this.bJ[j].att.push([pipe, end]); }
  /** A pipe from junction a to junction b. */
  link(a: number, b: number, len: number, d: number, opts: PipeOpts): number {
    const p = this.pipe(len, d, opts);
    this.connect(p, 0, a);
    this.connect(p, 1, b);
    return p;
  }
  pipeLength(p: number) { return this.bLen[p]; }

  finalize() {
    const np = (this.np = this.bLen.length), nj = (this.nj = this.bJ.length);
    this.len = Float64Array.from(this.bLen);
    this.area = Float64Array.from(this.bLen, (_, i) => this.bOpts[i].area ?? (Math.PI / 4) * this.bD[i] ** 2);
    this.x = Float64Array.from(this.bOpts, (o) => o.x ?? 0);
    this.zone = Int8Array.from(this.bOpts, (o) => o.zone);
    this.absorb = Float64Array.from(this.bOpts, (o) => o.absorb ?? 0);
    this.xgain = Float64Array.from(this.bOpts, (o) => o.gain ?? 1);
    this.share = Float64Array.from(this.bOpts, (o) => o.share ?? 0);
    this.disc = new Float64Array(np);
    this.mach = new Float64Array(np);
    this.endCorr = new Float64Array(np);
    this.off = new Int32Array(np); this.mask = new Int32Array(np);
    let tot = 0;
    for (let p = 0; p < np; p++) {
      const maxDelay = ((this.len[p] + 0.1) / 320) * this.fs + 8;
      let n = 8;
      while (n < maxDelay) n <<= 1;
      this.off[p] = tot; this.mask[p] = n - 1;
      tot += 2 * n;
    }
    this.buf = new Float32Array(tot);
    this.delay = new Float64Array(np); this.dstep = new Float64Array(np);
    this.g = new Float64Array(np).fill(1); this.b = new Float64Array(np).fill(1);
    this.sA = new Float64Array(np); this.sB = new Float64Array(np); this.arrA = new Float64Array(np); this.arrB = new Float64Array(np);
    this.Y = new Float64Array(np);
    this.jKind = Int8Array.from(this.bJ, (j) => j.kind);
    this.jStart = new Int32Array(nj); this.jCount = new Int32Array(nj);
    const ap: number[] = [], ae: number[] = [];
    this.bJ.forEach((j, i) => {
      this.jStart[i] = ap.length; this.jCount[i] = j.att.length;
      for (const [p, e] of j.att) { ap.push(p); ae.push(e); }
      if (j.kind === JK.Open && j.att.length !== 1) throw new Error("an open end has one pipe");
    });
    this.attPipe = Int32Array.from(ap); this.attEnd = Int8Array.from(ae);
    this.q = new Float64Array(nj); this.pJ = new Float64Array(nj); this.radA = new Float64Array(nj); this.radS = new Float64Array(nj);
    this.uPrev = new Float64Array(nj); this.rad = new Float64Array(nj); this.zJ = new Float64Array(nj);
    this.radG = new Float64Array(nj).fill(1);
    for (let j = 0; j < nj; j++) {
      const s = this.jStart[j], c = this.jCount[j];
      if (this.jKind[j] !== JK.Scatter || c < 2) continue;
      for (let k = s; k < s + c; k++) {
        const p = this.attPipe[k];
        let worst = 0;
        for (let m = s; m < s + c; m++) {
          if (m === k) continue;
          const a = this.area[p], b = this.area[this.attPipe[m]];
          worst = Math.max(worst, (1 - Math.min(a, b) / Math.max(a, b)) ** 2);
        }
        this.disc[p] += worst;
      }
    }
    // open ends: end correction 0.6133 a (unflanged) on their pipe
    for (let j = 0; j < nj; j++) if (this.jKind[j] === JK.Open) {
      const p = this.attPipe[this.jStart[j]];
      this.endCorr[p] += 0.6133 * Math.sqrt(this.area[p] / Math.PI);
    }
    this.update(0, true);
  }

  // ---------------------------------------------------------------- state per block
  temperature(p: number): number {
    const T = this.temps;
    switch (this.zone[p]) {
      case Zone.Exhaust: return 293 + (T.exhaustPort - 293) * Math.exp(-this.x[p] / Math.max(T.exhaustCool, 0.1));
      case Zone.IntakeDown: return T.intakeDown;
      case Zone.IntakeUp: return T.intakeUp;
      default: return 293.15;
    }
  }
  private meanPressure(p: number): number {
    const T = this.temps;
    switch (this.zone[p]) {
      case Zone.Exhaust: return T.pExhaust;
      case Zone.IntakeDown: return T.pIntakeDown;
      case Zone.IntakeUp: return T.pIntakeUp;
      default: return P0;
    }
  }
  soundSpeed(p: number): number {
    const g = this.zone[p] === Zone.Exhaust ? GAMMA_EXH : 1.4;
    return Math.sqrt(g * R * this.temperature(p));
  }

  /** Recompute delays, admittances, losses and radiation filters; delays glide to their new values over ``n`` samples. */
  update(n: number, now = false) {
    const fs = this.fs;
    for (let p = 0; p < this.np; p++) {
      const T = this.temperature(p);
      const gam = this.zone[p] === Zone.Exhaust ? GAMMA_EXH : 1.4;
      const c = Math.sqrt(gam * R * T);
      const pm = this.meanPressure(p);
      const target = Math.max(1, ((this.len[p] + this.endCorr[p]) / c) * fs);
      if (now || n <= 0) { this.delay[p] = target; this.dstep[p] = 0; } else this.dstep[p] = (target - this.delay[p]) / n;
      this.Y[p] = this.area[p] / ((gam * pm) / c); // rho c = gamma p / c
      // wall losses (Kirchhoff): alpha = sqrt(pi f nu) (1 + (gamma-1)/sqrt(Pr)) / (a c)
      const a = Math.sqrt(this.area[p] / Math.PI);
      const rho = pm / (R * T);
      const nu = (1.81e-5 * Math.pow(T / 293, 0.7)) / rho;
      const k = (this.lossScale * (1 + (gam - 1) / Math.sqrt(0.7))) / (a * c);
      const alpha = (f: number) => k * Math.sqrt(Math.PI * f * nu) + this.absorb[p] * Math.sqrt(f / 1000);
      const L = this.len[p];
      const a1 = alpha(200) * L, a2 = alpha(3000) * L;
      const z = this.zone[p];
      const md = z === Zone.Exhaust ? this.flowExhaust : z === Zone.Ambient && this.share[p] === 0 ? 0 : this.flowIntake;
      const mach = (this.share[p] * md) / (rho * this.area[p] * c);
      this.g[p] = Math.exp(-a1 - this.flowLoss * this.disc[p] * Math.min(mach, 0.3)) * this.xgain[p];
      this.mach[p] = mach;
      const r = Math.exp(-(a2 - a1));
      const w = (2 * Math.PI * 3000) / fs;
      let beta = 0;
      if (r < 0.9999) {
        const cw = Math.cos(w), A = 1 - r * r, Bq = 1 - r * r * cw;
        beta = (Bq - Math.sqrt(Math.max(Bq * Bq - A * A, 0))) / A;
      }
      this.b[p] = 1 - Math.min(Math.max(beta, 0), 0.95);
    }
    for (let j = 0; j < this.nj; j++) {
      let sumY = 0;
      for (let k = this.jStart[j]; k < this.jStart[j] + this.jCount[j]; k++) sumY += this.Y[this.attPipe[k]];
      this.zJ[j] = 1 / Math.max(sumY, 1e-30);
    }
    for (let j = 0; j < this.nj; j++) if (this.jKind[j] === JK.Open) {
      const p = this.attPipe[this.jStart[j]];
      const a = Math.sqrt(this.area[p] / Math.PI);
      const fc = this.soundSpeed(p) / (2 * Math.PI * a); // |R| ~ 1 - (ka)^2/2
      this.radA[j] = 1 - Math.exp((-2 * Math.PI * Math.min(fc, 0.45 * fs)) / fs);
      const M = Math.min(this.mach[p], 0.4);
      this.radG[j] = (1 - M) / (1 + M);
    }
  }

  setArea(p: number, A: number) { this.area[p] = Math.max(A, 1e-7); }

  // ---------------------------------------------------------------- one sample
  /** Advance one sample: read the waves arriving at the pipe ends, then scatter them at the junctions. */
  step() { this.read(); this.scatter(); }

  /** First half of a step: the waves arriving at both ends of every pipe. */
  read() {
    const t = this.t, buf = this.buf, np = this.np;
    const off = this.off, mask = this.mask, delay = this.delay, dstep = this.dstep, g = this.g, b = this.b;
    const sA = this.sA, sB = this.sB, arrA = this.arrA, arrB = this.arrB;
    for (let p = 0; p < np; p++) {
      const d = (delay[p] += dstep[p]);
      const pos = t - d;
      const i0 = Math.floor(pos), f = pos - i0;
      const m = mask[p], o0 = off[p], o1 = o0 + m + 1;
      const i0m = i0 & m, i1m = (i0 + 1) & m;
      const xB = buf[o0 + i0m] + (buf[o0 + i1m] - buf[o0 + i0m]) * f; // A->B wave arriving at B
      const xA = buf[o1 + i0m] + (buf[o1 + i1m] - buf[o1 + i0m]) * f; // B->A wave arriving at A
      const gp = g[p], bp = b[p];
      sB[p] += bp * (gp * xB - sB[p]);
      sA[p] += bp * (gp * xA - sA[p]);
      arrB[p] = sB[p];
      arrA[p] = sA[p];
    }
  }

  /**
   * Pressure a scattering junction would have from the arriving waves alone (no injected flow); with ``zJ`` it is
   * the Thevenin equivalent a valve sees, so a flow that depends on the pressure can be solved in the same sample.
   */
  openPressure(j: number): number {
    const s = this.jStart[j], c = this.jCount[j], Y = this.Y, arrA = this.arrA, arrB = this.arrB;
    let acc = 0;
    for (let k = s; k < s + c; k++) { const p = this.attPipe[k]; acc += Y[p] * (this.attEnd[k] === 0 ? arrA[p] : arrB[p]); }
    return 2 * acc * this.zJ[j];
  }

  /** Second half of a step: junction pressures (with the injected flows ``q``) and the waves sent back out. */
  scatter() {
    const t = this.t, buf = this.buf, off = this.off, mask = this.mask, arrA = this.arrA, arrB = this.arrB;
    const Y = this.Y, q = this.q, pJ = this.pJ, attPipe = this.attPipe, attEnd = this.attEnd;
    const fsK = (this.fs * RHO0) / (4 * Math.PI);
    for (let j = 0, nj = this.nj; j < nj; j++) {
      const s = this.jStart[j], c = this.jCount[j], kind = this.jKind[j];
      if (kind === JK.Scatter) {
        let sumY = 0, acc = 0;
        for (let k = s; k < s + c; k++) {
          const p = attPipe[k];
          const x = attEnd[k] === 0 ? arrA[p] : arrB[p];
          sumY += Y[p]; acc += Y[p] * x;
        }
        const pj = (2 * acc + q[j]) / sumY;
        pJ[j] = pj;
        for (let k = s; k < s + c; k++) {
          const p = attPipe[k], m = mask[p];
          if (attEnd[k] === 0) buf[off[p] + (t & m)] = pj - arrA[p];
          else buf[off[p] + m + 1 + (t & m)] = pj - arrB[p];
        }
      } else if (kind === JK.Open) {
        const p = attPipe[s], m = mask[p];
        const x = attEnd[s] === 0 ? arrA[p] : arrB[p];
        const st = (this.radS[j] += this.radA[j] * (x - this.radS[j]));
        const out = -st * this.radG[j];
        const u = Y[p] * (x - out); // volume velocity leaving the pipe
        this.rad[j] = (u - this.uPrev[j]) * fsK; // pressure at 1 m (monopole)
        this.uPrev[j] = u;
        pJ[j] = x + out;
        if (attEnd[s] === 0) buf[off[p] + (t & m)] = out; else buf[off[p] + m + 1 + (t & m)] = out;
      } else {
        // anechoic end; q here is an incident pressure wave sent into the pipe (for measurements)
        const p = attPipe[s], m = mask[p];
        pJ[j] = attEnd[s] === 0 ? arrA[p] : arrB[p];
        if (attEnd[s] === 0) buf[off[p] + (t & m)] = q[j]; else buf[off[p] + m + 1 + (t & m)] = q[j];
      }
      q[j] = 0;
    }
    this.t = t + 1;
  }
}

export { C0, P0 };
