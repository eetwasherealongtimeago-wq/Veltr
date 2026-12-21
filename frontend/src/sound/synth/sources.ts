/**
 * Sources that are not pipe acoustics: the engine structure, the gear meshes, the turbocharger and supercharger,
 * the electric drive, the tyres and the wind. Each is driven by the state of the machine it belongs to (shaft
 * speeds, load, boost, road speed) and works out its frequencies from the hardware (teeth, blades, lobes, poles),
 * so a change of gear ratio or of a part moves the sound where the physics moves it.
 *
 * Levels are pressures at 1 m from the source, in Pa, set from typical published levels for each mechanism (they are
 * model parameters, not measurements of this vehicle; see docs/SOUND_MODEL.md).
 */
import { Biquad, Modes, OnePole, clamp } from "./dsp";
import type { SoundDesign, VehicleInfo } from "./types";
import { Rand } from "./types";

const TAU = 2 * Math.PI;

/** A sine whose frequency can change every sample without clicks. */
class Phase {
  ph = 0;
  step(f: number, fs: number) { this.ph += f / fs; this.ph -= Math.floor(this.ph); return this.ph; }
}

// ------------------------------------------------------------------------------------------------ engine structure
/**
 * Combustion and mechanical noise radiated by the block: the rate of change of cylinder pressure (its second
 * difference, which weights high frequencies the way the block's structural attenuation passes them) through the
 * block's first bending and panel modes, whose frequencies fall with engine size. Valve seating adds clicks through
 * a stiffer, higher mode set. A diesel's fast premixed burn excites these modes far harder: its clatter.
 */
export class EngineBlock {
  private modes: Modes; private valve: Modes; private hp: Biquad; private lp: Biquad;
  private gain: number;
  constructor(fs: number, d: SoundDesign) {
    const f1 = 620 * Math.cbrt(2 / Math.max(d.displacement_l, 0.1));
    this.modes = new Modes(fs, [1, 1.55, 2.2, 2.95, 3.9, 5.2].map((k) => f1 * k), 9, [0.7, 1, 0.9, 0.8, 0.55, 0.35]);
    this.valve = new Modes(fs, [3100, 4700, 6900], 14, [0.6, 1, 0.5]);
    this.hp = Biquad.highpass(fs, 250, 0.7);
    this.lp = Biquad.lowpass(fs, 7000, 0.7);
    this.gain = 2.2e-4 * Math.pow(Math.max(d.displacement_l, 0.1) / 2, 0.5);
  }
  /** ``exc`` the summed second difference of cylinder pressure, ``clicks`` valve events this sample. */
  run(exc: number, clicks: number, rpm: number) {
    const s = this.modes.run(this.hp.run(exc)) * this.gain;
    const v = this.valve.run(clicks) * (0.004 + 0.012 * clamp(rpm / 7000, 0, 1.4));
    return this.lp.run(s + v);
  }
}

// ------------------------------------------------------------------------------------------------ gears
export interface Mesh { name: string; teeth: number; shaft: "input" | "lay" | "output" | "inter" | "motor"; ratio: number }

/** Tooth counts worked out from the ratios: what meshes carry the load in each gear. */
export function gearMeshes(d: SoundDesign, v: VehicleInfo, gear: number, cvtRatio?: number): Mesh[] {
  const out: Mesh[] = [];
  const ratios = v.gear_ratios.length ? v.gear_ratios : [1];
  const S = d.gear_teeth_sum || 58;
  const g = clamp(Math.round(gear), 0, ratios.length);
  const pinion = Math.max(6, Math.round(d.pinion_teeth || 11));
  if (v.ev) {
    const total = ratios[0] * v.final_drive;
    const r1 = Math.sqrt(total) * 0.9;
    const z1 = 21, z2 = Math.round(z1 * r1);
    out.push({ name: "Reduction, first stage", teeth: z1, shaft: "motor", ratio: 1 });
    out.push({ name: "Reduction, second stage", teeth: pinion, shaft: "inter", ratio: z2 / z1 });
    return out;
  }
  if (g === 0) return out;
  const r = cvtRatio ?? ratios[g - 1];
  const longitudinal = v.driven_axle === "rear";
  if (d.gearbox === "cvt") {
    out.push({ name: "Chain on the primary pulley", teeth: 0, shaft: "input", ratio: r });
  } else if (d.gearbox === "automatic") {
    if (Math.abs(r - 1) > 0.03) out.push({ name: "Planetary set", teeth: 31, shaft: "input", ratio: r });
  } else if (longitudinal) {
    // layshaft box: constant-mesh headset 25/38, then the selected pair; direct drive locks input to output
    if (Math.abs(r - 1) > 0.03) {
      const h = 38 / 25, rr = r / h;
      const zl = Math.max(10, Math.round(S / (1 + rr)));
      out.push({ name: "Headset (constant mesh)", teeth: 25, shaft: "input", ratio: r });
      out.push({ name: `Gear ${g} pair`, teeth: zl, shaft: "lay", ratio: r });
    }
  } else {
    const zi = Math.max(10, Math.round(S / (1 + r)));
    out.push({ name: `Gear ${g} pair`, teeth: zi, shaft: "input", ratio: r });
  }
  out.push({ name: "Final drive pinion", teeth: pinion, shaft: "output", ratio: r });
  return out;
}

/** Frequency of a mesh at a given input (engine or motor) speed in rev/s. */
export function meshHz(m: Mesh, rps: number, finalDrive: number): number {
  switch (m.shaft) {
    case "input": if (m.teeth === 0) { // chain pins: v_chain / pitch on the primary pulley
      const rp = 0.11 / (1 + m.ratio); return (rps * TAU * rp) / 0.0093;
    } return m.name === "Planetary set" ? rps * m.teeth * Math.abs(1 - 1 / m.ratio) : rps * m.teeth;
    case "lay": return (rps * 25 / 38) * m.teeth;
    case "output": return (rps / m.ratio) * m.teeth;
    case "motor": return rps * m.teeth;
    case "inter": return (rps / m.ratio) * m.teeth;
  }
  void finalDrive;
  return 0;
}

/**
 * Gear whine: transmission error at the mesh frequency and its harmonics, with sidebands at the shaft speeds (run-
 * out), heard through the housing's modes (so it swells where a mesh harmonic crosses one). Straight-cut gears have a
 * lower contact ratio and a larger transmission error: about 20 dB more whine than helical, with stronger harmonics.
 * A shift gives a clunk: lash taken up through the driveline, and the dog rings of a sequential box.
 */
export class GearWhine {
  private ph: Phase[] = []; private shaft = new Phase();
  private housing: Modes; private clunk: Modes; private thump: Biquad;
  private clunkE = 0; private rnd = new Rand(77);
  private amp: number; private h2: number; private h3: number;
  meshes: Mesh[] = [];
  freqs: number[] = [];
  constructor(private fs: number, private d: SoundDesign, private v: VehicleInfo) {
    const straight = d.gearbox === "sequential";
    this.amp = straight ? 0.55 : d.gearbox === "automatic" ? 0.035 : d.gearbox === "cvt" ? 0.05 : 0.06;
    if (v.ev) this.amp = 0.05;
    this.h2 = straight ? 0.6 : 0.3;
    this.h3 = straight ? 0.35 : 0.1;
    this.housing = new Modes(fs, [880, 1650, 2600, 3900], 6, [1, 0.8, 0.7, 0.45]);
    this.clunk = new Modes(fs, [420, 1150, 2300, 3700], 18, [0.6, 1, 0.7, 0.4]);
    this.thump = Biquad.bandpass(fs, 45, 2.5);
    for (let i = 0; i < 4; i++) this.ph.push(new Phase(), new Phase(), new Phase());
  }
  setGear(gear: number, cvtRatio?: number) { this.meshes = gearMeshes(this.d, this.v, gear, cvtRatio); }
  shift(hard: number) { this.clunkE = Math.max(this.clunkE, (this.d.gearbox === "sequential" ? 1 : 0.35) * hard); }
  /** One block. ``rps`` input shaft speed (rev/s) at the start and end of the block, ``load`` torque fraction (-1..1). */
  block(out: Float32Array, n: number, rps0: number, rps1: number, load: number) {
    const fs = this.fs, ny = 0.45 * fs;
    const la = (load >= 0 ? 0.25 + 0.75 * load : 0.15 + 0.45 * -load) * this.amp;
    this.freqs = this.meshes.map((m) => meshHz(m, rps1, this.v.final_drive));
    const f0s = this.meshes.map((m) => meshHz(m, rps0, this.v.final_drive));
    for (let i = 0; i < n; i++) {
      const u = i / n;
      const rps = rps0 + (rps1 - rps0) * u;
      const sh = this.shaft.step(rps, fs);
      const mod = 1 + 0.18 * Math.sin(TAU * sh);
      let x = 0;
      for (let k = 0; k < this.meshes.length; k++) {
        const f = f0s[k] + (this.freqs[k] - f0s[k]) * u;
        const p1 = this.ph[3 * k].step(f, fs), p2 = this.ph[3 * k + 1].step(2 * f, fs), p3 = this.ph[3 * k + 2].step(3 * f, fs);
        // the final drive pinion carries more torque: louder; the chain of a CVT has a broad, rough spectrum
        const w = this.meshes[k].shaft === "output" ? 0.8 : 1;
        if (f < ny && f > 20) x += w * Math.sin(TAU * p1);
        if (2 * f < ny) x += w * this.h2 * Math.sin(TAU * p2);
        if (3 * f < ny) x += w * this.h3 * Math.sin(TAU * p3);
      }
      let y = this.housing.run(x * mod) * 2.2 * la + x * mod * 0.25 * la;
      if (this.clunkE > 1e-4) {
        const e = this.clunkE * this.rnd.next();
        y += this.clunk.run(e) * 1.6 + this.thump.run(e) * 6;
        this.clunkE *= 0.9985;
      }
      out[i] += y;
    }
  }
}

// ------------------------------------------------------------------------------------------------ turbocharger
export const TURBO = {
  small: { d2: 0.045, tauUp: 0.35, s0: 0.18, s1: 0.4 },
  medium: { d2: 0.058, tauUp: 0.7, s0: 0.28, s1: 0.55 },
  large: { d2: 0.072, tauUp: 1.25, s0: 0.38, s1: 0.7 },
};

/**
 * The turbocharger: the shaft speed follows from the pressure ratio through the compressor's work (U2 =
 * sqrt(cp T1 (PR^((g-1)/g) - 1) / psi), N = U2 / (pi D2)), lags the throttle through the rotor's inertia and the
 * exhaust energy available (spool), and sets the boost. Sounds: compressor blade-pass and shaft-order tones
 * (imbalance whistle, and buzz-saw tones once the blade tips go supersonic) injected into the intake duct, where the
 * intake system filters them; broadband flow noise rising with flow; on a throttle lift the blow-off valve vents
 * (to the air, or quietly back into the intake), or without one the compressor surges: flow reverses at a few tens of
 * hertz, the flutter.
 */
export class Turbo {
  N = 0; // shaft speed, rev/s
  pr = 1; // compressor pressure ratio
  private spec: (typeof TURBO)["small"];
  private ph = [new Phase(), new Phase(), new Phase(), new Phase()];
  private rnd = new Rand(99);
  private whoosh: Biquad; private whoosh2: Biquad; private bovRes: Biquad; private bovBand: Biquad; private surgeLp: OnePole;
  bov = 0; // vent energy (0..1)
  surge = 0;
  private surgePh = new Phase();
  private prevThrottle = 0;
  constructor(private fs: number, private d: SoundDesign) {
    this.spec = TURBO[d.turbo_size] || TURBO.medium;
    this.whoosh = Biquad.bandpass(fs, 2400, 0.7);
    this.whoosh2 = Biquad.highpass(fs, 900, 0.7);
    this.bovRes = Biquad.bandpass(fs, 1700, 2.5);
    this.bovBand = Biquad.bandpass(fs, 4200, 0.8);
    this.surgeLp = new OnePole(fs, 1500);
  }
  get boost() { return (this.pr - 1) * 1.0132; }
  get d2() { return this.spec.d2; }
  static nFromPr(pr: number, d2: number, T1 = 293) {
    const u2 = Math.sqrt((1005 * T1 * Math.max(Math.pow(pr, 0.2857) - 1, 0)) / 0.65);
    return u2 / (Math.PI * d2);
  }
  static prFromN(N: number, d2: number, T1 = 293) {
    const u2 = Math.PI * d2 * N;
    return Math.pow(1 + (0.65 * u2 * u2) / (1005 * T1), 3.5);
  }
  /** Advance by ``dt``; returns the boost target reached. ``flow`` engine air volume flow at the inlet (m³/s). */
  update(dt: number, rpm: number, redline: number, throttle: number, flowFrac: number) {
    const s = this.spec;
    const spool = clamp((rpm / redline - s.s0) / (s.s1 - s.s0), 0, 1);
    const prTarget = 1 + (this.d.boost_bar / 1.0132) * throttle * Math.pow(spool, 1.3);
    let nTarget = Math.max(Turbo.nFromPr(prTarget, s.d2), 0.12 * Turbo.nFromPr(1 + this.d.boost_bar, s.d2) * Math.sqrt(flowFrac));
    // throttle lift: the blow-off valve opens, or the compressor surges
    const lift = this.prevThrottle - throttle > 0.25 * Math.min(1, dt * 60) && throttle < 0.3;
    if (lift && this.pr > 1.2) {
      if (this.d.bov !== "none") this.bov = Math.min(1, (this.pr - 1) / Math.max(this.d.boost_bar, 0.3));
      else this.surge = Math.min(1, (this.pr - 1) / Math.max(this.d.boost_bar, 0.3));
    }
    this.prevThrottle = throttle;
    if (throttle < 0.3 && this.surge > 0) nTarget *= 0.5;
    const tau = nTarget > this.N ? s.tauUp : s.tauUp * 2.2;
    this.N += (nTarget - this.N) * Math.min(1, dt / tau);
    // boost is what the shaft delivers, capped by the wastegate
    const prN = Turbo.prFromN(this.N, s.d2);
    this.pr = Math.min(prN, 1 + this.d.boost_bar / 1.0132);
    if (throttle < 0.3) this.pr = 1 + (this.pr - 1) * Math.exp(-dt / 0.06); // vented or surging away
  }
  /**
   * One block. Writes the volume velocity injected at the compressor (``qIn``, m³/s) and the sound radiated by the
   * housing and the blow-off valve (``housing``, ``vent``: Pa at 1 m).
   */
  block(qIn: Float32Array, housing: Float32Array, vent: Float32Array, n: number, N0: number, flow: number) {
    const fs = this.fs, ny = 0.45 * fs;
    const blades = Math.max(6, this.d.compressor_blades || 12);
    const u2 = Math.PI * this.spec.d2 * this.N;
    const mach = u2 / 343;
    const whooshA = 0.004 * flow * (0.3 + mach * mach * 3);
    const toneA = 0.0012 * flow * (0.2 + 2 * mach * mach);
    const mpt = mach > 0.85 ? (mach - 0.85) * 2 : 0;
    const whistle = 0.012 * Math.pow(this.N / 2000, 2);
    for (let i = 0; i < n; i++) {
      const N = N0 + (this.N - N0) * (i / n);
      const p1 = this.ph[0].step(N, fs), p2 = this.ph[1].step(2 * N, fs);
      const pb = this.ph[2].step(N * blades, fs), pb2 = this.ph[3].step(N * blades / 2, fs);
      let q = 0;
      if (N * blades < ny) q += toneA * Math.sin(TAU * pb);
      if ((N * blades) / 2 < ny) q += 0.4 * toneA * Math.sin(TAU * pb2); // full blades only (splitters between)
      if (mpt > 0) q += toneA * mpt * (Math.sin(TAU * p1 * 3) + 0.7 * Math.sin(TAU * p1 * 5) + 0.5 * Math.sin(TAU * p1 * 7));
      q += whooshA * this.whoosh.run(this.rnd.next());
      let h = 0;
      if (N < ny) h += whistle * Math.sin(TAU * p1);
      if (2 * N < ny) h += 0.6 * whistle * Math.sin(TAU * p2);
      let vv = 0;
      if (this.bov > 1e-3) {
        const w = this.rnd.next();
        if (this.d.bov === "atmospheric") vv += this.bov * (0.9 * this.bovRes.run(w) + 0.6 * this.bovBand.run(w) + 0.3 * this.whoosh2.run(w));
        else q += this.bov * 0.012 * this.whoosh2.run(w);
        this.bov *= 1 - 3.2 / fs;
      }
      if (this.surge > 1e-3) {
        // flow reversals at the surge frequency, each a burst of blade noise
        const sp = this.surgePh.step(11 + 7 * this.surge, fs);
        const gate = Math.pow(Math.max(0, Math.sin(TAU * sp)), 6);
        const w = this.surgeLp.run(this.rnd.next());
        q += this.surge * gate * (0.02 * w + 0.004 * Math.sin(TAU * pb2));
        h += this.surge * gate * 0.05 * w;
        this.surge *= 1 - 1.4 / fs;
      }
      qIn[i] += q;
      housing[i] += h;
      vent[i] += vv;
    }
  }
}

// ------------------------------------------------------------------------------------------------ supercharger
/**
 * A belt-driven supercharger. A Roots blower carries air in pockets between its lobes and dumps them into the
 * plenum against the boost pressure: a pulsation at 2 x lobes x rotor speed with sharp harmonics, the whine. A twin-
 * screw compresses internally: smoother, at lobes x rotor speed. A centrifugal unit sounds like a turbo compressor
 * at a speed tied to the crank, with its step-up gears whining.
 */
export class Supercharger {
  pr = 1;
  private ph = new Phase(); private ph2 = new Phase(); private gear = new Phase();
  private rnd = new Rand(5);
  private hiss: Biquad;
  constructor(private fs: number, private d: SoundDesign) { this.hiss = Biquad.bandpass(fs, 3000, 0.8); }
  rotorRps(rps: number) { return rps * (this.d.sc_ratio || (this.d.sc_type === "centrifugal" ? 10 : 2)); }
  pocketHz(rps: number) {
    const r = this.rotorRps(rps);
    return this.d.sc_type === "roots" ? 2 * 3 * r : this.d.sc_type === "twin_screw" ? 4 * r : r * 12;
  }
  update(rpm: number, redline: number, throttle: number) {
    const x = rpm / redline;
    const shape = this.d.sc_type === "centrifugal" ? x * x : Math.min(1, x / 0.35);
    this.pr = 1 + (this.d.boost_bar / 1.0132) * shape * throttle;
  }
  block(qIn: Float32Array, housing: Float32Array, n: number, rps0: number, rps1: number, flow: number) {
    const fs = this.fs, ny = 0.45 * fs;
    const roots = this.d.sc_type === "roots", screw = this.d.sc_type === "twin_screw";
    const load = this.pr - 1;
    const a = (roots ? 0.05 : screw ? 0.02 : 0.006) * flow * (0.25 + 2 * load);
    const h = (roots ? 0.05 : screw ? 0.025 : 0.03) * (0.3 + load);
    for (let i = 0; i < n; i++) {
      const rps = rps0 + (rps1 - rps0) * (i / n);
      const f = this.pocketHz(rps);
      const p = this.ph.step(f, fs);
      let q = 0;
      if (roots) { // backflow pulses: a sawtooth-like wave, band-limited
        for (let k = 1; k <= 6; k++) if (k * f < ny) q += Math.sin(TAU * p * k) / k;
      } else if (screw) {
        if (f < ny) q += Math.sin(TAU * p);
        if (2 * f < ny) q += 0.3 * Math.sin(TAU * p * 2);
      } else if (f < ny) q += Math.sin(TAU * p);
      const w = this.hiss.run(this.rnd.next());
      qIn[i] += a * (q + 0.3 * w);
      let hh = 0;
      const pr = this.ph2.step(f, fs);
      if (f < ny) hh += Math.sin(TAU * pr);
      if (this.d.sc_type === "centrifugal") { // step-up gear mesh
        const fg = this.rotorRps(rps) / 3.6 * 23;
        if (fg < ny) hh += 0.8 * Math.sin(TAU * this.gear.step(fg, fs));
      }
      housing[i] += h * hh;
    }
  }
}

// ------------------------------------------------------------------------------------------------ electric drive
/**
 * A permanent-magnet motor and its inverter. Magnetic forces on the stator teeth vibrate the housing at the
 * electrical frequency's sixth harmonics (6 x pole pairs x speed, and 12 x) and at the slot-passing order, rising
 * with torque (current); the inverter's switching puts tones at the carrier frequency plus and minus twice the
 * electrical frequency: the high whine of an electric car pulling away.
 */
export class EvDrive {
  private ph = [new Phase(), new Phase(), new Phase(), new Phase(), new Phase(), new Phase()];
  private housing: Modes;
  constructor(private fs: number, private d: SoundDesign) { this.housing = new Modes(fs, [1100, 2300, 3600, 5200], 5, [1, 0.8, 0.6, 0.4]); }
  orders() { const p = this.d.pole_pairs || 4; return [6 * p, 12 * p, this.d.slots || 48]; }
  block(out: Float32Array, n: number, rps0: number, rps1: number, load: number) {
    const fs = this.fs, ny = 0.45 * fs;
    const [o1, o2, o3] = this.orders();
    const p = this.d.pole_pairs || 4;
    const fc = (this.d.pwm_khz || 10) * 1000;
    const em = 0.03 * (0.15 + Math.abs(load));
    const pwm = 0.012 * (0.2 + Math.abs(load));
    for (let i = 0; i < n; i++) {
      const rps = rps0 + (rps1 - rps0) * (i / n);
      const fe = p * rps;
      let x = 0;
      const f = [o1 * rps, o2 * rps, o3 * rps, fc - 2 * fe, fc + 2 * fe, 2 * fc - fe];
      const a = [em, em * 0.5, em * 0.35, pwm, pwm, pwm * 0.5];
      for (let k = 0; k < 6; k++) {
        const ph = this.ph[k].step(Math.max(f[k], 0), fs);
        if (f[k] < ny && f[k] > 20) x += a[k] * Math.sin(TAU * ph);
      }
      out[i] += this.housing.run(x) * 1.5 + x * 0.4;
    }
  }
}

// ------------------------------------------------------------------------------------------------ tyres and wind
/**
 * Tyre-road noise: air pumped out of the tread (broadband around 1 kHz), tread blocks hitting the road (a smeared
 * tone at speed / pitch, the pitch sequence varied as real tyres do) and the air cavity inside the tyre, whose first
 * mode is c / (pi D): a lower tone for a bigger tyre. Level rises about 35 dB per decade of speed.
 */
export class Tyres {
  private pump: Biquad; private pump2: Biquad; private cavity: Biquad; private tread = new Phase(); private rnd: Rand;
  private pitchMod = new OnePole(48000, 3);
  constructor(private fs: number, v: VehicleInfo, seed: number) {
    this.rnd = new Rand(seed);
    this.pump = Biquad.bandpass(fs, 950, 0.9);
    this.pump2 = Biquad.bandpass(fs, 2200, 1.2);
    const fCav = 343 / (Math.PI * Math.max(2 * v.tyre_radius - 0.12, 0.3));
    this.cavity = Biquad.bandpass(fs, fCav, 18);
    this.pitchMod = new OnePole(fs, 6);
  }
  block(out: Float32Array, n: number, speed: number) {
    if (speed < 0.3) return;
    const a = 0.42 * Math.pow(speed / 22.2, 1.75);
    const pitch = 0.028;
    for (let i = 0; i < n; i++) {
      const w = this.rnd.next();
      const jitter = 1 + 0.25 * this.pitchMod.run(this.rnd.next() * 6);
      const ph = this.tread.step((speed / pitch) * jitter, this.fs);
      const t = Math.sin(TAU * ph) * 0.25;
      out[i] += a * (1.9 * this.pump.run(w) + 0.6 * this.pump2.run(w) + 2.4 * this.cavity.run(w) + 0.5 * this.pump.run(t));
    }
  }
}

/** Wind noise: turbulent flow round the mirrors and pillars, dipole sources whose pressure rises with U³. */
export class Wind {
  private f1: Biquad; private f2: Biquad; private lp: OnePole; private rnd = new Rand(31);
  private gust = new OnePole(48000, 0.7);
  constructor(fs: number, private v: VehicleInfo) {
    this.f1 = Biquad.bandpass(fs, 380, 0.6);
    this.f2 = Biquad.bandpass(fs, 1300, 0.8);
    this.lp = new OnePole(fs, 5000);
    this.gust = new OnePole(fs, 0.7);
  }
  block(out: Float32Array, n: number, speed: number) {
    if (speed < 3) return;
    const a = 0.03 * Math.pow(speed / 27.8, 3) * Math.sqrt(Math.max(this.v.cd_a, 0.3) / 0.7);
    for (let i = 0; i < n; i++) {
      const w = this.rnd.next();
      const g = 1 + 0.6 * this.gust.run(this.rnd.next() * 4);
      out[i] += a * g * this.lp.run(2.2 * this.f1.run(w) + 1.2 * this.f2.run(w));
    }
  }
}

// ------------------------------------------------------------------------------------------------ afterfire
/**
 * Afterfire: unburnt mixture lighting in the hot collector. A fast pressure rise and a ragged decay, injected as
 * volume velocity where the bank's pipes meet; what is heard depends on the pipes and the muffler downstream.
 */
export class Pops {
  private live: { j: number; e: number; t: number; dur: number; a: number }[] = [];
  private rnd = new Rand(2024);
  constructor(private fs: number) {}
  add(j: number, a: number) { if (this.live.length < 6) this.live.push({ j, e: 0, t: 0, dur: (0.003 + 0.005 * this.rnd.next() ** 2) * this.fs, a }); }
  /** Volume velocity of active pops at this sample, added to ``q`` by junction. */
  step(q: Float64Array, scale: number) {
    for (let k = this.live.length - 1; k >= 0; k--) {
      const p = this.live[k];
      const u = p.t / p.dur;
      const env = u < 0.15 ? u / 0.15 : Math.exp(-(u - 0.15) * 2.5);
      q[p.j] += scale * p.a * env * (0.7 + 0.6 * this.rnd.next());
      p.t++;
      if (u > 3) this.live.splice(k, 1);
    }
  }
}

// ------------------------------------------------------------------------------------------------ flow noise
/**
 * Broadband noise of the turbulent jet and the flow past edges at an outlet: its spectrum centres on a Strouhal
 * number of about 0.5 (f = 0.5 U / D) and its pressure rises roughly as U^3.5 (between dipole and quadrupole).
 * Quiet at idle, the rasp of a free-flowing exhaust at full power.
 */
export class FlowNoise {
  private bp: Biquad; private rnd: Rand; private fs: number; private f = 0;
  constructor(fs: number, seed: number) { this.fs = fs; this.rnd = new Rand(seed); this.bp = Biquad.bandpass(fs, 1000, 0.6); }
  block(out: Float32Array, n: number, u: number, d: number) {
    if (u < 3) return;
    const f = clamp((0.5 * u) / d, 150, 9000);
    if (Math.abs(f - this.f) > 20) { this.bp.setBandpass(this.fs, f, 0.6); this.f = f; }
    const a = 0.05 * Math.pow(u / 100, 3.5);
    for (let i = 0; i < n; i++) out[i] += a * 2.2 * this.bp.run(this.rnd.next());
  }
}
