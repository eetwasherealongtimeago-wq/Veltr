// Pure maths for the driving view (no Three.js, so scripts/check-proving.mjs can test it under Node).

export interface TrackGeo {
  name: string; length_m: number; closed: boolean; width: number; half_width: number; kerb_width: number; kerb_height: number;
  s: number[]; x: number[]; y: number[]; z: number[]; heading: number[]; bank: number[]; grade: number[]; curvature: number[];
  kerb: number[]; line_n: number[];
  /** Distances from the centreline to the left and right road edges at every station (m); without them the road is
   *  half_width either side. */
  edge_left?: number[]; edge_right?: number[];
  /** Kerb widths beyond the left and right edges (m, 0 where there is none); ``kerb_map`` when they were surveyed. */
  kerb_left?: number[]; kerb_right?: number[]; kerb_map?: boolean;
  /** Named parts of a real track (from its map data), in lap order. */
  sections?: { name: string; s_start: number; s_end: number }[];
  /** Ground around a real track for the view (display only): a grid with heights in decimetres. */
  terrain?: { x0: number; y0: number; dx: number; nx: number; ny: number; z_dm: number[] };
}

/** The named section at distance s, if the track has them. */
export function sectionAt(t: Pick<TrackGeo, "sections">, s: number): string {
  const sc = t.sections;
  if (!sc || !sc.length) return "";
  let lo = 0, hi = sc.length - 1, k = -1;
  while (lo <= hi) {
    const m = (lo + hi) >> 1;
    if (sc[m].s_start <= s) { k = m; lo = m + 1; } else hi = m - 1;
  }
  return k < 0 ? sc[sc.length - 1].name : sc[k].name;
}

/** A point at lateral offset n (+ left of the direction of travel) from station i, on the banked road surface.
 *  Positive bank lowers the left side (the vehicle model's convention: gravity then pulls to the left). */
export function offsetPoint(t: TrackGeo, i: number, n: number, dz = 0): [number, number, number] {
  const h = t.heading[i];
  return [t.x[i] - n * Math.sin(h), t.y[i] + n * Math.cos(h), t.z[i] - n * Math.tan(t.bank[i] || 0) + dz];
}

/** Signed offset of the road edge on one side (+1 left, -1 right) at station i. */
export function edgeAt(t: TrackGeo, i: number, side: 1 | -1): number {
  const e = side > 0 ? t.edge_left : t.edge_right;
  return side * (e ? e[i] : t.half_width);
}

/** Width of the kerb beyond the edge on one side at station i (0 where there is none). */
export function kerbAt(t: TrackGeo, i: number, side: 1 | -1): number {
  const k = side > 0 ? t.kerb_left : t.kerb_right;
  if (k) return k[i];
  return t.kerb[i] > 0.5 ? t.kerb_width || 1.2 : 0;
}

export type Offset = number | ((i: number) => number);

export interface Ribbon { positions: Float32Array; uv: Float32Array; indices: Uint32Array }

/** A strip between lateral offsets n0 and n1 (metres, or per station) along the whole track (wrapping on closed
 *  tracks). ``mask`` keeps only stations where it is true (kerbs), ``dz`` lifts each side. UV: u across (0..1),
 *  v = distance / vScale. */
export function ribbon(t: TrackGeo, n0: Offset, n1: Offset, opts: { dz0?: number; dz1?: number; mask?: (i: number) => boolean; vScale?: number } = {}): Ribbon {
  const f0 = typeof n0 === "number" ? () => n0 : n0, f1 = typeof n1 === "number" ? () => n1 : n1;
  const N = t.x.length, vS = opts.vScale ?? 10;
  const pos: number[] = [], uv: number[] = [], idx: number[] = [];
  const last = t.closed ? N : N - 1;
  let prevKept = false;
  const vert = (i: number, sv: number) => {
    const a = offsetPoint(t, i, f0(i), opts.dz0 || 0), b = offsetPoint(t, i, f1(i), opts.dz1 || 0);
    pos.push(...a, ...b);
    uv.push(0, sv / vS, 1, sv / vS);
  };
  for (let k = 0; k < last; k++) {
    const i = k, j = (k + 1) % N;
    const keep = !opts.mask || (opts.mask(i) && opts.mask(j));
    if (!keep) { prevKept = false; continue; }
    const sj = j === 0 ? t.length_m : t.s[j];
    if (!prevKept) vert(i, t.s[i]);
    vert(j, sj);
    const base = pos.length / 3 - 4;
    idx.push(base, base + 2, base + 1, base + 1, base + 2, base + 3);
    prevKept = true;
  }
  return { positions: new Float32Array(pos), uv: new Float32Array(uv), indices: new Uint32Array(idx) };
}

/** Index of the last element of a sorted array not greater than x (binary search). */
export function bisect(a: ArrayLike<number>, x: number): number {
  let lo = 0, hi = a.length - 1;
  if (x <= a[0]) return 0;
  if (x >= a[hi]) return hi;
  while (hi - lo > 1) {
    const m = (lo + hi) >> 1;
    if (a[m] <= x) lo = m; else hi = m;
  }
  return lo;
}

export function interp(xs: ArrayLike<number>, ys: ArrayLike<number>, x: number): number {
  const i = bisect(xs, x);
  if (i >= xs.length - 1) return ys[xs.length - 1];
  const a = (x - xs[i]) / Math.max(xs[i + 1] - xs[i], 1e-9);
  return ys[i] + Math.max(0, Math.min(1, a)) * (ys[i + 1] - ys[i]);
}

/** Where a reference lap was ``elapsed`` seconds into the lap: position and heading (for the ghost car). */
export function ghostAt(ref: { t: number[]; x: number[]; y: number[] }, elapsed: number): { x: number; y: number; heading: number } | null {
  if (!ref.t.length || elapsed < 0 || elapsed > ref.t[ref.t.length - 1]) return null;
  const i = Math.min(bisect(ref.t, elapsed), ref.t.length - 2);
  const a = Math.max(0, Math.min(1, (elapsed - ref.t[i]) / Math.max(ref.t[i + 1] - ref.t[i], 1e-9)));
  const x = ref.x[i] + a * (ref.x[i + 1] - ref.x[i]), y = ref.y[i] + a * (ref.y[i + 1] - ref.y[i]);
  return { x, y, heading: Math.atan2(ref.y[i + 1] - ref.y[i], ref.x[i + 1] - ref.x[i]) };
}

/** Lap time as m:ss.sss (or s.sss under a minute). */
export function lapTime(t: number | null | undefined): string {
  if (t == null || !isFinite(t)) return "–";
  const m = Math.floor(t / 60), s = t - 60 * m;
  return m ? `${m}:${s.toFixed(3).padStart(6, "0")}` : s.toFixed(3);
}

export function deltaText(d: number | null | undefined): string {
  if (d == null || !isFinite(d)) return "–";
  return (d >= 0 ? "+" : "−") + Math.abs(d).toFixed(2);
}

// ------------------------------------------------------------------ inputs
export const KEYMAP: Record<string, string> = {
  ArrowUp: "up", KeyW: "up", ArrowDown: "down", KeyS: "down", ArrowLeft: "left", KeyA: "left", ArrowRight: "right", KeyD: "right",
  KeyC: "clutch", Space: "handbrake",
};
export const PRESSMAP: Record<string, string> = { KeyE: "gear_up", ShiftLeft: "gear_up", ShiftRight: "gear_up", KeyQ: "gear_down", ControlLeft: "gear_down", ControlRight: "gear_down", KeyR: "reset", KeyP: "pause" };
export const HKEYS: Record<string, string | null> = { Digit1: "g1", Digit2: "g2", Digit3: "g3", Digit4: "g4", Digit5: "g5", Digit6: "g6", Digit7: "g7", Digit9: "gR", Digit0: null };

/** A browser gamepad in the standard mapping: left stick steers (left positive, like the vehicle model), triggers are
 *  the pedals, bumpers shift. Returns analog values and the pressed state of the buttons used for presses. */
export function gamepadControls(axes: readonly number[], buttons: readonly { value: number; pressed: boolean }[]) {
  const b = (i: number) => buttons[i] || { value: 0, pressed: false };
  return {
    analog: { steer: -(axes[0] || 0), throttle: b(7).value, brake: b(6).value, clutch: b(1).value, handbrake: b(0).value },
    pressed: { gear_up: b(5).pressed, gear_down: b(4).pressed, reset: b(3).pressed, pause: b(9).pressed, camera: b(2).pressed },
  };
}

/** Tyre temperature as a share of the way through its working window: -1 cold edge, 0 optimum, +1 hot edge. */
export function tyreWindow(tc: number, topt: number, twin: number): number {
  return (tc - topt) / Math.max(twin / 2, 1);
}
