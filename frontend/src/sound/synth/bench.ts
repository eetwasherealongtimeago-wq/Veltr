/**
 * Test-bench drives for the sound model: what the engine and car do, second by second.
 *
 * "pull" accelerates at full throttle through the gears with the vehicle's torque curve, gear ratios, mass and drag
 * (rolling resistance 0.012, driveline efficiency 0.92, rotating parts as 8 % extra mass), shifting near the rev
 * limit with a shift time that depends on the gearbox; a CVT holds the engine near peak power and moves the ratio
 * instead. "rev" blips the engine in neutral up to the limiter and lets it fall back (crank inertia from the torque
 * curve); "liftoff" pulls hard then closes the throttle (overrun, blow-off, pops); "cruise" holds 100 km/h in the
 * top gear on part throttle; "passby" accelerates past a roadside listener the way a noise test does.
 */
import type { Controls, SoundDesign, VehicleInfo } from "./types";
import { interp } from "./types";

export type BenchMode = "idle" | "rev" | "pull" | "liftoff" | "cruise" | "passby";
export const BENCH_MODES: { id: BenchMode; label: string }[] = [
  { id: "idle", label: "Idle" },
  { id: "rev", label: "Rev to the limiter" },
  { id: "pull", label: "Full throttle through the gears" },
  { id: "liftoff", label: "Pull, then lift off" },
  { id: "cruise", label: "Cruise at 100 km/h" },
  { id: "passby", label: "Pass-by, accelerating" },
];

const SHIFT_S: Record<string, number> = { manual: 0.45, sequential: 0.12, dct: 0.08, automatic: 0.35, cvt: 0 };

export interface BenchOut extends Controls { ratio?: number; t: number; done: boolean; note: string }

export class Bench {
  t = 0;
  v = 0; // road speed, m/s
  rpm: number;
  gear = 0;
  private shiftLeft = 0;
  private nextGear = 0;
  private thr = 0;
  private phase = 0;
  private liftAt = 0;
  private ratio = 0;
  private readonly ratios: number[];
  constructor(private veh: VehicleInfo, private d: SoundDesign, readonly mode: BenchMode) {
    this.rpm = veh.ev ? 0 : veh.idle_rpm;
    this.ratios = veh.gear_ratios.length ? veh.gear_ratios : [1];
    if (mode === "cruise") {
      this.v = 100 / 3.6;
      this.gear = this.ratios.length;
      // the highest gear that keeps the engine above 1.6 x idle
      while (this.gear > 1 && this.engineRpm(this.v, this.gear) < (veh.ev ? 0 : 1.6 * veh.idle_rpm)) this.gear--;
    }
    if (mode === "passby") { this.v = 50 / 3.6; this.gear = Math.min(3, this.ratios.length); }
    if (mode === "pull" || mode === "liftoff") this.gear = 1;
    if (this.gear) this.rpm = Math.max(this.engineRpm(this.v, this.gear), veh.ev ? 0 : veh.idle_rpm);
  }
  get redline() { return this.veh.redline_rpm; }
  private overall(g: number) { return (this.d.gearbox === "cvt" && this.ratio ? this.ratio : this.ratios[g - 1]) * this.veh.final_drive; }
  engineRpm(v: number, g: number) { return g ? (v / this.veh.tyre_radius) * this.overall(g) * (60 / (2 * Math.PI)) : 0; }
  /** Full-load torque at an engine speed (N·m). */
  torque(rpm: number) {
    const v = this.veh;
    if (v.ev) { const w = (Math.max(rpm, 1) * 2 * Math.PI) / 60; return Math.min(v.peak_torque_nm, ((v as VehicleInfo & { peak_power_w?: number }).peak_power_w ?? 150e3) / w); }
    if (v.torque_curve) return interp(rpm, v.torque_curve.rpm, v.torque_curve.torque);
    return v.peak_torque_nm * (0.7 + 0.3 * Math.sin(Math.PI * Math.min(rpm / v.redline_rpm, 1)));
  }
  private roadLoad(v: number) { return 0.5 * 1.2 * this.veh.cd_a * v * v + this.veh.mass * 9.81 * 0.012; }

  step(dt: number): BenchOut {
    this.t += dt;
    const v = this.veh, red = v.redline_rpm, idle = v.idle_rpm;
    let note = "";
    switch (this.mode) {
      case "idle": {
        this.thr = 0; this.gear = 0; this.v = 0;
        this.rpm = idle * (1 + 0.006 * Math.sin(this.t * 2.1) + 0.004 * Math.sin(this.t * 5.3));
        note = "Idle";
        break;
      }
      case "rev": {
        // blip at 1.5 s, hold the limiter, release, then idle
        const T = this.t % 7;
        const want = T > 1 && T < 3.2 ? 1 : 0;
        this.thr += (want - this.thr) * Math.min(1, dt / 0.05);
        const inertia = v.ev ? 0.05 : 0.18;
        const drive = this.torque(this.rpm) * this.thr - (25 + 0.004 * this.rpm) * (1 - this.thr * 0.5);
        this.rpm += (drive / inertia) * dt * (60 / (2 * Math.PI)) * 0.25;
        if (this.rpm >= red) { this.rpm = red - 60 * Math.random(); note = "On the limiter"; }
        this.rpm = Math.max(this.rpm, idle);
        this.gear = 0;
        note ||= want ? "Revving" : "Falling back to idle";
        break;
      }
      case "cruise": {
        const F = this.roadLoad(this.v);
        const need = (F * v.tyre_radius) / (this.overall(this.gear) * 0.92);
        this.rpm = this.engineRpm(this.v, this.gear);
        this.thr = Math.min(1, Math.max(0.05, need / Math.max(this.torque(this.rpm), 1) + 0.04));
        note = `Gear ${this.gear}, ${(this.v * 3.6).toFixed(0)} km/h`;
        break;
      }
      default: { // pull, liftoff, passby
        const lift = this.mode === "liftoff" && (this.phase === 1 || (this.gear >= Math.min(3, this.ratios.length) && this.rpm > 0.88 * red));
        if (lift && this.phase === 0) { this.phase = 1; this.liftAt = this.t; }
        if (this.mode === "passby" && this.t > 6 && this.phase === 0) { this.phase = 1; this.liftAt = this.t; }
        const want = this.phase === 1 ? 0 : 1;
        if (this.shiftLeft > 0) {
          // shifting: torque cut, the engine falls towards the next gear's speed
          this.shiftLeft -= dt;
          this.thr = this.d.gearbox === "automatic" ? 0.45 : this.d.gearbox === "dct" ? 0 : 0;
          const target = Math.max(this.engineRpm(this.v, this.nextGear), idle);
          this.rpm += (target - this.rpm) * Math.min(1, dt / (SHIFT_S[this.d.gearbox] * 0.45 || 0.05));
          if (this.shiftLeft <= 0) { this.gear = this.nextGear; note = `Gear ${this.gear}`; }
          this.v -= (this.roadLoad(this.v) / (v.mass * 1.08)) * dt;
          note ||= "Shifting";
          break;
        }
        this.thr += (want - this.thr) * Math.min(1, dt / 0.06);
        if (this.d.gearbox === "cvt" && !v.ev) {
          // hold the engine near peak power; the ratio follows the road speed
          const hold = 0.85 * red;
          const lo = Math.min(...this.ratios), hi = Math.max(...this.ratios);
          this.ratio = Math.min(hi, Math.max(lo, (hold * 2 * Math.PI * v.tyre_radius) / (60 * Math.max(this.v, 0.5) * v.final_drive)));
        }
        let rpm = this.engineRpm(this.v, this.gear);
        const launch = !v.ev && rpm < 0.45 * red && this.gear === 1 && this.thr > 0.5;
        if (launch) rpm = Math.max(rpm, 0.45 * red * Math.min(1, this.t / 0.4)); // clutch slipping off the line
        this.rpm = Math.max(rpm, idle);
        const tq = this.thr > 0.05 ? this.torque(this.rpm) * this.thr : -(25 + 0.004 * this.rpm);
        const F = (tq * this.overall(this.gear) * 0.92) / v.tyre_radius - this.roadLoad(this.v);
        this.v = Math.max(0, this.v + (F / (v.mass * 1.08)) * dt);
        if (this.rpm >= 0.97 * red && this.gear < this.ratios.length && this.d.gearbox !== "cvt" && want) {
          this.nextGear = this.gear + 1;
          this.shiftLeft = SHIFT_S[this.d.gearbox] ?? 0.3;
        }
        if (this.rpm >= red) this.rpm = red - 40 * Math.random();
        note = this.phase === 1 ? "Lifted off" : `Gear ${this.gear}, ${(this.v * 3.6).toFixed(0)} km/h`;
      }
    }
    const end = this.mode === "pull" ? (this.gear === this.ratios.length && this.rpm > 0.95 * red) || this.t > 40
      : this.mode === "liftoff" ? (this.phase === 1 && this.t - this.liftAt > 5) || this.t > 30
        : this.mode === "passby" ? this.t > 10 : false;
    return {
      rpm: this.rpm, throttle: this.thr, gear: this.gear, speed: this.v, t: this.t, done: end, note,
      ratio: this.d.gearbox === "cvt" && this.ratio ? this.ratio : undefined,
    };
  }
}

/** Play back a recorded run: interpolate its series at time ``t``. */
export function seriesControls(s: { t: number[]; v?: number[]; gear?: number[]; throttle?: number[]; rpm?: number[] }, t: number): Controls {
  const at = (ys?: number[]) => (ys && ys.length ? interp(t, s.t, ys) : 0);
  let i = 0;
  while (i + 1 < s.t.length && s.t[i + 1] <= t) i++;
  return { rpm: at(s.rpm), throttle: s.throttle ? at(s.throttle) : 1, gear: s.gear ? s.gear[i] : 0, speed: at(s.v) };
}
