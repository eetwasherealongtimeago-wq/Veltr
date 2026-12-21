/** Inputs and outputs of the vehicle sound model. Lengths in the design are in mm (as entered), everything else SI. */

export type Choice<T extends string> = T;

export interface SoundDesign {
  // engine
  layout: string;
  displacement_l: number;
  bore_stroke: number;
  compression: number;
  fuel: Choice<"petrol" | "diesel">;
  cam: Choice<"stock" | "sport" | "race">;
  valves: number;
  // induction
  induction: Choice<"na" | "turbo" | "twin_turbo" | "supercharger">;
  turbo_size: Choice<"small" | "medium" | "large">;
  boost_bar: number;
  bov: Choice<"none" | "recirculating" | "atmospheric">;
  compressor_blades: number;
  sc_type: Choice<"roots" | "twin_screw" | "centrifugal">;
  sc_ratio: number;
  // intake
  intake: Choice<"airbox" | "cone" | "itb">;
  runner_mm: number;
  runner_d_mm: number;
  plenum_l: number;
  throttle_d_mm: number;
  airbox_l: number;
  // exhaust
  headers: Choice<"manifold" | "equal" | "tri_y" | "unequal">;
  primary_mm: number;
  primary_d_mm: number;
  unequal_pct: number;
  downpipe_mm: number;
  pipe_d_mm: number;
  crossover: Choice<"none" | "h" | "x" | "y">;
  cat: boolean;
  resonator: Choice<"none" | "inline" | "quarter_wave" | "helmholtz">;
  resonator_hz: number;
  resonator_l: number;
  muffler: Choice<"none" | "straight" | "chambered" | "turbo">;
  muffler_mm: number;
  muffler_d_mm: number;
  packing: Choice<"light" | "heavy">;
  valve: Choice<"none" | "closed" | "open" | "auto">;
  tailpipe_mm: number;
  tailpipe_d_mm: number;
  outlets: number;
  afterfire: Choice<"off" | "mild" | "strong">;
  // drivetrain
  gearbox: Choice<"manual" | "sequential" | "dct" | "automatic" | "cvt">;
  pinion_teeth: number;
  gear_teeth_sum: number;
  // electric drive
  pole_pairs: number;
  slots: number;
  pwm_khz: number;
  // listener
  listener: Choice<"cabin" | "behind" | "passby" | "engine_bay">;
  distance_m: number;
  ground: Choice<"asphalt" | "grass">;
  tyre_noise: boolean;
  wind_noise: boolean;
}

/** What the sound model needs from the vehicle definition. */
export interface VehicleInfo {
  ev: boolean;
  idle_rpm: number;
  redline_rpm: number;
  peak_torque_nm: number;
  torque_curve?: { rpm: number[]; torque: number[] };
  gear_ratios: number[];
  final_drive: number;
  tyre_radius: number;
  driven_axle: "front" | "rear" | "awd";
  wheelbase: number;
  mass: number;
  cd_a: number;
  engine_x?: number; // engine position from the nose (m), if known
}

export interface Controls {
  rpm: number;
  throttle: number; // 0..1 (accelerator)
  gear: number; // 0 = neutral
  speed: number; // m/s
}

export type Group = "exhaust" | "intake" | "engine" | "gearbox" | "turbo" | "tyres" | "wind";
export const GROUPS: Group[] = ["exhaust", "intake", "engine", "gearbox", "turbo", "tyres", "wind"];

export interface Telemetry {
  rpm: number;
  map_bar: number; // manifold absolute pressure
  boost_bar: number;
  egt_c: number; // exhaust gas temperature at the port
  peak_bar: number; // peak cylinder pressure of the last cycle
  firing_hz: number;
  turbo_krpm: number;
  mesh_hz: number[]; // gear mesh frequencies heard now
  level_dba: number; // A-weighted level at the listener (model estimate)
  groups_db: Record<string, number>; // level of each group at the listener, dB
  valve_open: number;
}

/** Linear lookup in a monotonic table. */
export function interp(x: number, xs: number[], ys: number[]): number {
  if (!xs.length) return 0;
  if (x <= xs[0]) return ys[0];
  for (let i = 1; i < xs.length; i++) if (x <= xs[i]) return ys[i - 1] + ((ys[i] - ys[i - 1]) * (x - xs[i - 1])) / (xs[i] - xs[i - 1]);
  return ys[ys.length - 1];
}

/** Deterministic noise (xorshift32), uniform in [-1, 1). */
export class Rand {
  private s: number;
  constructor(seed = 12345) { this.s = seed >>> 0 || 1; }
  next(): number {
    let x = this.s;
    x ^= x << 13; x >>>= 0;
    x ^= x >>> 17;
    x ^= x << 5; x >>>= 0;
    this.s = x;
    return x / 2147483648 - 1;
  }
  gauss(): number { return (this.next() + this.next() + this.next() + this.next()) * 0.866; } // approx. unit variance
}

// physical constants
export const P0 = 101325; // Pa
export const T0 = 293.15; // K
export const R_AIR = 287.05;
export const RHO0 = P0 / (R_AIR * T0);
export const C0 = Math.sqrt(1.4 * R_AIR * T0);

/** A plain naturally aspirated four-cylinder with a stock exhaust; the server fills in the vehicle's own values. */
export const DEFAULT_DESIGN: SoundDesign = {
  layout: "i4", displacement_l: 2.0, bore_stroke: 1.0, compression: 10.5, fuel: "petrol", cam: "stock", valves: 4,
  induction: "na", turbo_size: "medium", boost_bar: 1.0, bov: "recirculating", compressor_blades: 12, sc_type: "roots", sc_ratio: 2,
  intake: "airbox", runner_mm: 300, runner_d_mm: 40, plenum_l: 3, throttle_d_mm: 60, airbox_l: 8,
  headers: "manifold", primary_mm: 450, primary_d_mm: 38, unequal_pct: 20, downpipe_mm: 600, pipe_d_mm: 55, crossover: "none",
  cat: true, resonator: "inline", resonator_hz: 120, resonator_l: 4, muffler: "chambered", muffler_mm: 450, muffler_d_mm: 220,
  packing: "light", valve: "none", tailpipe_mm: 300, tailpipe_d_mm: 50, outlets: 1, afterfire: "off",
  gearbox: "manual", pinion_teeth: 11, gear_teeth_sum: 58, pole_pairs: 4, slots: 48, pwm_khz: 10,
  listener: "behind", distance_m: 3, ground: "asphalt", tyre_noise: true, wind_noise: true,
};
