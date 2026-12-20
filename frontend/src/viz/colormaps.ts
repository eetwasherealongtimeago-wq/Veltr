// Colour maps for result fields.
// Sequential: one hue (blue), dark -> light on the dark viewport, so larger values stand out.
// Diverging: blue and red arms around a neutral grey midpoint at the field's centre value.
// Status: discrete bands in the reserved status colours (critical / serious / warning / good).
// No rainbow maps: hue jumps invent boundaries that are not in the data.

export type MapKind = "sequential" | "diverging" | "status";

const SEQ = ["#0e3d7e", "#0f4a96", "#1757ac", "#1b64be", "#2370cd", "#257de0", "#338ced", "#519ced", "#6aabf1", "#84b9f3", "#9dc8f7", "#b6d5f8", "#cce3fd"];
// midpoint is a mid grey, not near-white: on a lit 3D surface a pale midpoint reads as white and hides the shading
const DIV = ["#123e7c", "#1b5cb3", "#2f7fd9", "#5e9de6", "#8fb2da", "#a9adb1", "#d8a297", "#e9806f", "#e05a50", "#c23234", "#8c1f22"];
export const STATUS = { critical: "#dc3c3d", serious: "#f18a59", warning: "#fbb315", good: "#0aac23" };

function hex(h: string): [number, number, number] {
  const n = parseInt(h.slice(1), 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}
const SEQ_RGB = SEQ.map(hex);
const DIV_RGB = DIV.map(hex);

function ramp(stops: [number, number, number][], t: number, out: number[], o: number) {
  if (!(t >= 0)) t = 0;
  if (t > 1) t = 1;
  const x = t * (stops.length - 1);
  const i = Math.min(Math.floor(x), stops.length - 2);
  const f = x - i;
  const a = stops[i], b = stops[i + 1];
  out[o] = a[0] + (b[0] - a[0]) * f;
  out[o + 1] = a[1] + (b[1] - a[1]) * f;
  out[o + 2] = a[2] + (b[2] - a[2]) * f;
}

export interface MapSpec {
  kind: MapKind;
  min: number;
  max: number;
  center?: number;
  thresholds?: number[]; // status: [critical|serious, serious|warning, warning|good]
}

const NAN_RGB = hex("#5a6068");

/** Fill `out` (rgb triples, 0..1) for the values. */
export function colorize(values: ArrayLike<number>, spec: MapSpec, out: Float32Array | number[], stride = 3) {
  const { kind, min, max } = spec;
  const tmp: number[] = [0, 0, 0];
  const n = values.length;
  const th = spec.thresholds || [1, 1.5, 3];
  const st = [STATUS.critical, STATUS.serious, STATUS.warning, STATUS.good].map(hex);
  for (let i = 0; i < n; i++) {
    const v = values[i];
    const o = i * stride;
    if (!Number.isFinite(v)) {
      out[o] = NAN_RGB[0]; out[o + 1] = NAN_RGB[1]; out[o + 2] = NAN_RGB[2];
      continue;
    }
    if (kind === "status") {
      const k = v < th[0] ? 0 : v < th[1] ? 1 : v < th[2] ? 2 : 3;
      out[o] = st[k][0]; out[o + 1] = st[k][1]; out[o + 2] = st[k][2];
      continue;
    }
    if (kind === "diverging") {
      const c = spec.center ?? 0;
      const half = Math.max(Math.abs(max - c), Math.abs(c - min), 1e-30);
      ramp(DIV_RGB, 0.5 + (v - c) / (2 * half), tmp, 0);
    } else {
      ramp(SEQ_RGB, (v - min) / (max - min || 1), tmp, 0);
    }
    out[o] = tmp[0]; out[o + 1] = tmp[1]; out[o + 2] = tmp[2];
  }
}

/** CSS gradient / canvas painter for legends. */
export function paintLegend(canvas: HTMLCanvasElement, spec: MapSpec) {
  const w = canvas.width, h = canvas.height;
  const ctx = canvas.getContext("2d")!;
  const img = ctx.createImageData(w, h);
  const vals = new Float32Array(w);
  for (let x = 0; x < w; x++) vals[x] = spec.min + ((x + 0.5) / w) * (spec.max - spec.min);
  const rgb = new Float32Array(w * 3);
  colorize(vals, spec, rgb);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const o = (y * w + x) * 4;
      img.data[o] = rgb[x * 3] * 255;
      img.data[o + 1] = rgb[x * 3 + 1] * 255;
      img.data[o + 2] = rgb[x * 3 + 2] * 255;
      img.data[o + 3] = 255;
    }
  ctx.putImageData(img, 0, 0);
}

export function mapFor(info: { colormap?: string; center?: number; thresholds?: number[] } | undefined, range: number[] | null | undefined): MapSpec {
  const kind = (info?.colormap === "diverging" || info?.colormap === "status" ? info.colormap : "sequential") as MapKind;
  let min = range ? range[0] : 0;
  let max = range ? range[1] : 1;
  if (kind === "status") {
    const th = info?.thresholds || [1, 1.5, 3];
    min = 0;
    max = th[2] * 1.5;
  }
  if (!(max > min)) max = min + 1;
  return { kind, min, max, center: info?.center, thresholds: info?.thresholds };
}

export const CATEGORICAL = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"];
