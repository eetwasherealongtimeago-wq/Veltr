// Number formatting and display units.

export function fmt(v: number | null | undefined, digits = 4): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "–";
  if (v === 0) return "0";
  const a = Math.abs(v);
  if (a >= 1e6 || a < 1e-3) return v.toExponential(Math.max(digits - 2, 1)).replace("e+", "e");
  const decimals = Math.max(0, digits - 1 - Math.floor(Math.log10(a)));
  return v.toLocaleString("en-GB", { maximumFractionDigits: Math.min(decimals, 6), minimumFractionDigits: 0 });
}

/** Choose a readable unit for SI values (Pa -> MPa, m -> mm). Returns factor to multiply by. */
export function displayUnit(unit: string | undefined, absMax: number): { unit: string; k: number } {
  const u = unit || "";
  const a = Math.abs(absMax) || 1;
  if (u === "Pa") {
    if (a >= 1e9) return { unit: "GPa", k: 1e-9 };
    if (a >= 1e6) return { unit: "MPa", k: 1e-6 };
    if (a >= 1e3) return { unit: "kPa", k: 1e-3 };
    return { unit: "Pa", k: 1 };
  }
  if (u === "m") {
    if (a < 1e-3) return { unit: "µm", k: 1e6 };
    if (a < 1) return { unit: "mm", k: 1e3 };
    return { unit: "m", k: 1 };
  }
  if (u === "N" && a >= 1e4) return { unit: "kN", k: 1e-3 };
  return { unit: u, k: 1 };
}

/** "Nice" ticks for an axis. */
export function niceTicks(lo: number, hi: number, count = 5): number[] {
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return [];
  if (hi === lo) return [lo];
  const span = hi - lo;
  const raw = span / Math.max(count - 1, 1);
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const norm = raw / mag;
  const step = (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * mag;
  const start = Math.ceil(lo / step - 1e-9) * step;
  const out: number[] = [];
  for (let v = start; v <= hi + step * 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  return out;
}

export function fmtTick(v: number, step: number): string {
  const a = Math.abs(v);
  if (a !== 0 && (a >= 1e6 || a < 1e-4)) return v.toExponential(1).replace("e+", "e");
  const decimals = Math.max(0, -Math.floor(Math.log10(Math.abs(step) || 1) + 1e-9));
  return v.toLocaleString("en-GB", { maximumFractionDigits: decimals, minimumFractionDigits: decimals });
}

export function duration(s: number | null | undefined): string {
  if (s === null || s === undefined || !Number.isFinite(s)) return "–";
  if (s < 1) return `${(s * 1000).toFixed(0)} ms`;
  if (s < 60) return `${s.toFixed(s < 10 ? 1 : 0)} s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m} min ${Math.round(s - m * 60)} s`;
  const h = Math.floor(m / 60);
  return `${h} h ${m - h * 60} min`;
}

export function when(iso: string | undefined): string {
  if (!iso) return "";
  const d = new Date(iso);
  const now = new Date();
  const sameDay = d.toDateString() === now.toDateString();
  return sameDay
    ? d.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" })
    : d.toLocaleDateString("en-GB", { day: "numeric", month: "short" }) + " " + d.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" });
}

export function bytes(n: number | undefined): string {
  if (!n && n !== 0) return "–";
  if (n < 1024 ** 2) return `${(n / 1024).toFixed(0)} KB`;
  if (n < 1024 ** 3) return `${(n / 1024 ** 2).toFixed(0)} MB`;
  return `${(n / 1024 ** 3).toFixed(1)} GB`;
}
