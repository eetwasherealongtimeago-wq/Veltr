// Checks of the driving view's maths: road strips on a banked track, the ghost car, lap timing and gamepad mapping.
import { readFileSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, dirname } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { createRequire } from "node:module";

const here = dirname(fileURLToPath(import.meta.url));
const ts = createRequire(import.meta.url)("typescript");
const dir = mkdtempSync(join(tmpdir(), "veltr-proving-"));
const js = ts.transpileModule(readFileSync(join(here, "../src/proving/math.ts"), "utf8"), { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ESNext } }).outputText;
writeFileSync(join(dir, "math.mjs"), js);
const M = await import(pathToFileURL(join(dir, "math.mjs")).href);

let failed = 0;
const ok = (c, msg) => { console.log(`${c ? "ok  " : "FAIL"} ${msg}`); if (!c) failed++; };
const close = (a, b, tol = 1e-9) => Math.abs(a - b) <= tol;

// a circle of radius 100 m driven anticlockwise (left turn), banked 10 degrees, 1 m stations
const R = 100, N = Math.round(2 * Math.PI * R), bank = (10 * Math.PI) / 180;
const t = { name: "c", length_m: N, closed: true, width: 12, half_width: 6, kerb_width: 1.2, kerb_height: 0.025, s: [], x: [], y: [], z: [], heading: [], bank: [], grade: [], curvature: [], kerb: [], line_n: [] };
for (let i = 0; i < N; i++) {
  const a = (2 * Math.PI * i) / N;
  t.s.push(i); t.x.push(R * Math.sin(a)); t.y.push(R - R * Math.cos(a)); t.z.push(5); t.heading.push(a); t.bank.push(bank);
  t.grade.push(0); t.curvature.push(1 / R); t.kerb.push(i % 100 < 30 ? 1 : 0); t.line_n.push(0);
}
{
  // left of travel on an anticlockwise circle is towards the centre (0, R); positive bank lowers that side
  const [x, y, z] = M.offsetPoint(t, 0, 6);
  ok(close(x, 0) && close(y, 6) && close(z, 5 - 6 * Math.tan(bank)), `offset 6 m left at the start: (${x.toFixed(3)}, ${y.toFixed(3)}, ${z.toFixed(3)}), the inside lower on a positive bank`);
  const p = M.offsetPoint(t, Math.round(N / 4), -6);
  ok(close(Math.hypot(p[0], p[1] - R), R + 6, 1e-6), "offset 6 m right a quarter round is 106 m from the centre");
}
{
  const r = M.ribbon(t, -6, 6);
  const nv = r.positions.length / 3, nt = r.indices.length / 3;
  ok(nt === 2 * N && nv === 2 * (N + 1), `closed road strip: ${nt} triangles for ${N} stations (it wraps), ${nv} vertices`);
  ok(r.indices.every((i) => i < nv), "every index inside the vertex array");
  // the strip is 12 m wide everywhere
  let worst = 0;
  for (let k = 0; k < nv; k += 2) {
    const a = r.positions.subarray(3 * k, 3 * k + 3), b = r.positions.subarray(3 * k + 3, 3 * k + 6);
    worst = Math.max(worst, Math.abs(Math.hypot(a[0] - b[0], a[1] - b[1]) - 12));
  }
  ok(worst < 1e-3, `width of the strip in plan within ${worst.toExponential(1)} m of 12 m (bank tilts it, plan width stays)`);
  const kerbs = M.ribbon(t, 6, 7.2, { mask: (i) => t.kerb[i] > 0.5 });
  const pieces = (kerbs.indices.length / 3) / 2;
  const want = t.kerb.reduce((n, k, i) => n + (k > 0.5 && t.kerb[(i + 1) % N] > 0.5 ? 1 : 0), 0);
  ok(pieces === want, `kerb strip only where kerbs are: ${pieces} pieces for ${want} kerb steps`);
  ok(Math.abs(kerbs.uv[1] * 10 - 0) < 1e-9, "uv v follows the distance along the track");
  // without surveyed edges and kerbs: half_width either side, rule kerbs kerb_width wide
  ok(M.edgeAt(t, 3, 1) === 6 && M.edgeAt(t, 3, -1) === -6, "edges default to half_width either side");
  ok(M.kerbAt(t, 10, 1) === 1.2 && M.kerbAt(t, 50, -1) === 0, "rule kerbs: kerb_width where the track has a kerb, else none");
}
{
  // surveyed edges and kerbs: a road 4 m to the left and 5 m to the right, a 1 m kerb on the left only
  const ts = { ...t, edge_left: t.s.map(() => 4), edge_right: t.s.map(() => 5), kerb_left: t.s.map((s) => (s < 20 ? 1 : 0)),
    kerb_right: t.s.map(() => 0), kerb_map: true };
  ok(M.edgeAt(ts, 7, 1) === 4 && M.edgeAt(ts, 7, -1) === -5, "surveyed edges per station");
  ok(M.kerbAt(ts, 5, 1) === 1 && M.kerbAt(ts, 5, -1) === 0 && M.kerbAt(ts, 30, 1) === 0, "surveyed kerbs per side");
  const r = M.ribbon(ts, (i) => M.edgeAt(ts, i, -1), (i) => M.edgeAt(ts, i, 1));
  let worst = 0;
  for (let k = 0; k < 20; k++) {
    const p = r.positions.slice(6 * k, 6 * k + 6);
    worst = Math.max(worst, Math.abs(Math.hypot(p[3] - p[0], p[4] - p[1]) - 9));
  }
  ok(worst < 1e-3, `a strip between per-station offsets is 9 m wide in plan (within ${worst.toExponential(1)} m)`);
}
{
  const ref = { t: [0, 1, 2, 3], x: [0, 10, 20, 30], y: [0, 0, 10, 10] };
  const g = M.ghostAt(ref, 1.5);
  ok(close(g.x, 15) && close(g.y, 5) && close(g.heading, Math.PI / 4), "ghost half-way between samples, heading along the path");
  ok(M.ghostAt(ref, 3.5) === null && M.ghostAt(ref, -0.1) === null, "no ghost outside the reference lap");
  ok(close(M.interp([0, 2, 4], [0, 10, 30], 3), 20) && close(M.interp([0, 2, 4], [0, 10, 30], 9), 30), "interpolation, held at the end");
}
{
  ok(M.lapTime(83.4567) === "1:23.457" && M.lapTime(59.9) === "59.900" && M.lapTime(null) === "–", `lap times: ${M.lapTime(83.4567)}, ${M.lapTime(59.9)}`);
  ok(M.deltaText(0.234) === "+0.23" && M.deltaText(-1.5) === "−1.50", "deltas signed, behind is +");
}
{
  const btn = (v) => ({ value: v, pressed: v > 0.5 });
  const buttons = Array.from({ length: 16 }, () => btn(0));
  buttons[7] = btn(0.8); buttons[6] = btn(0.1); buttons[5] = btn(1);
  const c = M.gamepadControls([-0.5, 0], buttons);
  ok(close(c.analog.steer, 0.5) && close(c.analog.throttle, 0.8) && close(c.analog.brake, 0.1) && c.pressed.gear_up && !c.pressed.gear_down,
    "gamepad: stick left steers left (+), right trigger throttle, left trigger brake, right bumper shifts up");
}
{
  ok(close(M.tyreWindow(95, 90, 20), 0.5) && M.tyreWindow(60, 90, 20) < -1, "tyre window position: 95 °C is half-way to the hot edge of 90 ± 10 °C");
}
if (failed) { console.error(`${failed} check(s) failed`); process.exit(1); }
console.log("all proving checks passed");
