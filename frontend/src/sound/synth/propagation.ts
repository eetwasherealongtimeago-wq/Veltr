/**
 * Sound propagation from each source to the listener.
 *
 * Every source has a position on the car (x rearward from the nose, y to the right, z up). For each path the model
 * computes the direct distance and the distance via the ground (an image source below the road): a delay of r / c
 * (moving sources change it continuously, which is the Doppler shift of a pass-by), spherical spreading 1 / r, a
 * ground reflection (hard asphalt reflects nearly all; grass reflects low frequencies and absorbs high ones), and
 * air absorption growing with distance at high frequencies. The two ears get equal-power pan gains from the side the
 * sound comes from. Inside the cabin each path goes through the panels between it and the driver: mass-law
 * transmission loss (rising 6 dB per octave above a panel-dependent corner), and the cabin's first standing wave
 * makes the low-frequency boom.
 */
import { Biquad, Delay, OnePole } from "./dsp";
import type { Group } from "./types";

export type Vec3 = [number, number, number];
export type ListenerKind = "cabin" | "behind" | "passby" | "engine_bay";

const C = 343;

/** Transmission into the cabin per source group: broadband loss (dB) and corner frequency of the mass law (Hz). */
const CABIN: Record<Group, { db: number; fc: number }> = {
  exhaust: { db: -14, fc: 110 },
  intake: { db: -16, fc: 130 },
  engine: { db: -16, fc: 140 },
  turbo: { db: -18, fc: 200 },
  gearbox: { db: -9, fc: 320 },
  tyres: { db: -12, fc: 220 },
  wind: { db: -5, fc: 900 },
};

export interface ListenerGeometry {
  kind: ListenerKind;
  distance: number;
  length: number;
  frontAxle: number;
  wheelbase: number;
  engineX: number;
}

/** Where the listener is, in the car's frame, given where the car is (pass-by) and which way the right ear points. */
export function listenerPose(g: ListenerGeometry, carX: number): { pos: Vec3; right: Vec3 } {
  switch (g.kind) {
    case "cabin": return { pos: [g.frontAxle + 0.55 * g.wheelbase, -0.37, 1.1], right: [0, 1, 0] };
    case "behind": return { pos: [g.length + g.distance, 0, 1.4], right: [0, 1, 0] };
    case "engine_bay": return { pos: [g.engineX, 1.05, 1.35], right: [-1, 0, 0] };
    case "passby": default:
      // the listener stands at the side of the road; the car moves forward (towards -x) past them
      return { pos: [-carX + g.length / 2, g.distance, 1.2], right: [-1, 0, 0] };
  }
}

export class Path {
  readonly group: Group;
  pos: Vec3;
  input: Float32Array;
  private line: Delay;
  private d1 = 0; private d2 = 0; private g1 = 0; private g2 = 0; private pl = 0.7; private pr = 0.7;
  private air: OnePole; private groundLp: OnePole;
  private cab1: OnePole | null = null; private cab2: OnePole | null = null; private cabG = 1; private leak: Biquad | null = null;
  private shield: OnePole | null = null; private shieldG = 1;
  private first = true;
  constructor(private fs: number, group: Group, pos: Vec3, block: number, private ground: "asphalt" | "grass") {
    this.group = group;
    this.pos = pos;
    this.input = new Float32Array(block);
    this.line = new Delay(Math.ceil(0.45 * fs));
    this.air = new OnePole(fs, 18000);
    this.groundLp = new OnePole(fs, ground === "grass" ? 450 : 12000);
  }
  /** Set up the inside-the-car filters (or none). ``open`` sources are not shadowed by the body (an open bonnet). */
  setRoom(cabin: boolean, open = false) {
    this.open = open;
    if (cabin) {
      const c = CABIN[this.group];
      this.cab1 = new OnePole(this.fs, c.fc); this.cab2 = new OnePole(this.fs, c.fc * 2.5);
      this.cabG = Math.pow(10, c.db / 20);
      this.leak = Biquad.highpass(this.fs, 1500, 0.7); // door seals and gaps let a little high frequency through
    } else { this.cab1 = this.cab2 = null; this.leak = null; }
    this.shield = cabin ? null : new OnePole(this.fs, 20000);
  }
  private open = false;
  body = { x0: 0.3, x1: 4.2, y: 0.85, z0: 0.15, z1: 1.25 }; // the car's body as a box, in the car's frame
  /** Length of the straight line from the source to the listener that runs through the car's body (m). */
  private inBody(l: Vec3): number {
    const b = this.body, s = this.pos;
    let inside = 0;
    const N = 24;
    for (let k = 0; k < N; k++) {
      const u = (k + 0.5) / N;
      const x = s[0] + (l[0] - s[0]) * u, y = s[1] + (l[1] - s[1]) * u, z = s[2] + (l[2] - s[2]) * u;
      if (x > b.x0 && x < b.x1 && Math.abs(y) < b.y && z > b.z0 && z < b.z1) inside++;
    }
    return (inside / N) * Math.hypot(l[0] - s[0], l[1] - s[1], l[2] - s[2]);
  }
  /** Geometry for the block: listener pose in the car frame. Returns false when the source is too far to matter. */
  setPose(lpos: Vec3, right: Vec3, n: number) {
    const dx = this.pos[0] - lpos[0], dy = this.pos[1] - lpos[1];
    const dz = this.pos[2] - lpos[2], dzi = -this.pos[2] - lpos[2];
    const r1 = Math.max(0.25, Math.hypot(dx, dy, dz)), r2 = Math.max(0.3, Math.hypot(dx, dy, dzi));
    const d1 = (r1 / C) * this.fs, d2 = (r2 / C) * this.fs;
    const lat = (dx * right[0] + dy * right[1] + dz * right[2]) / r1; // -1 left .. 1 right
    const ang = ((lat + 1) * Math.PI) / 4;
    const pl = Math.cos(ang) * 0.85 + 0.15, pr = Math.sin(ang) * 0.85 + 0.15;
    const g1 = 1 / r1, g2 = (this.ground === "grass" ? 0.7 : 0.95) / r2;
    // air absorption: about 0.1 dB/m at 8 kHz; one pole whose corner falls with distance
    this.air.set(this.fs, Math.min(20000, 9000 * Math.sqrt(60 / Math.max(r1, 1))));
    // the body in the way: sound diffracts round it, losing high frequencies first
    if (this.shield) {
      const occ = this.open ? 0 : Math.min(1, Math.max(0, (this.inBody(lpos) - 0.25) / 1.2));
      this.shield.set(this.fs, 20000 * Math.pow(600 / 20000, occ));
      this.shieldG = 1 - 0.55 * occ;
    }
    if (this.first) { this.d1 = d1; this.d2 = d2; this.g1 = g1; this.g2 = g2; this.pl = pl; this.pr = pr; this.first = false; }
    this.t = { d1, d2, g1, g2, pl, pr, n };
    return true;
  }
  private t = { d1: 0, d2: 0, g1: 0, g2: 0, pl: 0, pr: 0, n: 1 };
  /** Run the block: add this path's contribution to the ears, and the pressure at the listener to ``tap``. */
  run(L: Float32Array, R: Float32Array, n: number, tap: Float32Array): void {
    const t = this.t, inv = 1 / n;
    const sd1 = (t.d1 - this.d1) * inv, sd2 = (t.d2 - this.d2) * inv, sg1 = (t.g1 - this.g1) * inv, sg2 = (t.g2 - this.g2) * inv;
    const spl = (t.pl - this.pl) * inv, spr = (t.pr - this.pr) * inv;
    const x = this.input;
    for (let i = 0; i < n; i++) {
      this.line.write(x[i]);
      this.d1 += sd1; this.d2 += sd2; this.g1 += sg1; this.g2 += sg2; this.pl += spl; this.pr += spr;
      let y = this.g1 * this.line.read(this.d1) + this.g2 * this.groundLp.run(this.line.read(this.d2));
      y = this.air.run(y);
      if (this.shield) y = this.shieldG * this.shield.run(y);
      if (this.cab1) y = this.cabG * (this.cab2!.run(this.cab1.run(y)) + 0.012 * this.leak!.run(y));
      L[i] += y * this.pl;
      R[i] += y * this.pr;
      tap[i] += y;
      x[i] = 0;
    }
  }
}

/** The cabin's standing waves: a boom at c / 2L and its second mode, then a little early reflection. */
export class CabinRoom {
  private m1: Biquad; private m2: Biquad; private refl: Delay; private lp: OnePole;
  constructor(private fs: number, cabinLength: number) {
    const f1 = C / (2 * Math.max(cabinLength, 1.4));
    this.m1 = Biquad.peak(fs, f1, 3.5, 8);
    this.m2 = Biquad.peak(fs, 2 * f1, 3, 4);
    this.refl = new Delay(Math.ceil(0.01 * fs));
    this.lp = new OnePole(fs, 3500);
  }
  run(x: number) {
    let y = this.m2.run(this.m1.run(x));
    this.refl.write(y);
    y += 0.35 * this.lp.run(this.refl.read(0.0042 * this.fs));
    return y;
  }
}
