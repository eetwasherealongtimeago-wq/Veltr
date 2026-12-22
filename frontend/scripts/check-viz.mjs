// Checks of the flow-display maths: contour levels and isolines (exact for linear fields).
import { readFileSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, dirname } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { createRequire } from "node:module";

const here = dirname(fileURLToPath(import.meta.url));
const ts = createRequire(import.meta.url)("typescript");
const dir = mkdtempSync(join(tmpdir(), "veltr-viz-"));
const js = ts.transpileModule(readFileSync(join(here, "../src/viz/contours.ts"), "utf8"), { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ESNext } }).outputText;
writeFileSync(join(dir, "contours.mjs"), js);
const { contourLevels, meshIsolines, gridIsolines } = await import(pathToFileURL(join(dir, "contours.mjs")).href);

let failed = 0;
const ok = (c, msg) => { console.log(`${c ? "ok  " : "FAIL"} ${msg}`); if (!c) failed++; };

{
  const L = contourLevels(-1.77, 1.73, 12);
  const step = L[1] - L[0];
  ok(L.length >= 8 && L.length <= 18 && L.every((v) => v > -1.77 && v < 1.73) && L.every((v, i) => !i || Math.abs(v - L[i - 1] - step) < 1e-9) && L.includes(0),
    `levels for Cp -1.77..1.73: ${L.length} round values every ${step}, including 0`);
}
{
  // f = 2x + y on a grid of 30 x 20 cells (u = x, v = y): every isoline point satisfies f = level exactly
  const n0 = 31, n1 = 21, vals = new Float32Array(n0 * n1);
  for (let i = 0; i < n0; i++) for (let j = 0; j < n1; j++) vals[i * n1 + j] = 2 * i + j;
  const levels = [10.5, 33.25, 60];
  const seg = gridIsolines(vals, n0, n1, levels);
  let worst = 0, n = 0;
  for (let k = 0; k < seg.length; k += 4) {
    const f1 = 2 * seg[k] + seg[k + 1], f2 = 2 * seg[k + 2] + seg[k + 3];
    const L = levels.reduce((b, l) => (Math.abs(l - f1) < Math.abs(b - f1) ? l : b), levels[0]);
    worst = Math.max(worst, Math.abs(f1 - L), Math.abs(f2 - L)); n++;
  }
  ok(n > 30 && worst < 1e-4, `grid isolines of a linear field lie on their level: ${n} segments, worst error ${worst.toExponential(1)}`);
  // the line f = 33.25 runs across the whole grid: its length is that of the straight line 2x + y = 33.25 inside it
  let len = 0;
  for (let k = 0; k < seg.length; k += 4) if (Math.abs(2 * seg[k] + seg[k + 1] - 33.25) < 1e-3) len += Math.hypot(seg[k + 2] - seg[k], seg[k + 3] - seg[k + 1]);
  const exact = Math.hypot(16.625 - 6.625, 0 - 20);
  ok(Math.abs(len - exact) < 1e-3, `isoline length ${len.toFixed(4)} = straight line ${exact.toFixed(4)}`);
}
{
  // a NaN corner (inside a body) leaves its cell out rather than drawing a wrong line
  const vals = new Float32Array([0, 1, 2, 1, NaN, 3, 2, 3, 4]);
  const seg = gridIsolines(vals, 3, 3, [1.5]);
  ok(seg.length === 0, "cells touching a NaN (solid) value are skipped");
}
{
  // triangle mesh: a unit square of two triangles carrying f = x + 2y + 3z on the plane z = 0.5
  const pos = [0, 0, 0.5, 1, 0, 0.5, 1, 1, 0.5, 0, 1, 0.5];
  const idx = [0, 1, 2, 0, 2, 3];
  const f = (x, y, z) => x + 2 * y + 3 * z;
  const vals = [0, 1, 2, 3].map((i) => f(pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]));
  const nrm = [0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1];
  const seg = meshIsolines(pos, idx, vals, [2.25, 3.1], nrm, 0.01);
  let worst = 0, off = 0;
  for (let k = 0; k < seg.length; k += 3) {
    const v = f(seg[k], seg[k + 1], 0.5);
    worst = Math.max(worst, Math.min(Math.abs(v - 2.25), Math.abs(v - 3.1)));
    off = Math.max(off, Math.abs(seg[k + 2] - 0.51));
  }
  ok(seg.length >= 12 && worst < 1e-6 && off < 1e-6, `mesh isolines on their level (worst ${worst.toExponential(1)}), 0.01 off the surface along the normal`);
}
if (failed) { console.log(`\n${failed} flow-display check(s) failed`); process.exit(1); }
console.log("\nall flow-display checks passed");
