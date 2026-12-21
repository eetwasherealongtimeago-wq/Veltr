// Checks of the engine-sound analysis (src/sound/engine.ts) on synthetic engines: `npm test`.
//
// The synthetic engine is a damped-resonance burst per firing event with cylinder-to-cylinder variation (which
// puts energy at the half orders), timing jitter and broadband noise. It is a test signal, not a recording:
// real loops add intake and mechanical noise, speed wander and room acoustics, so their hit rate is lower.
import { createRequire } from "node:module";
import { readFileSync, mkdtempSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, dirname } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const ts = createRequire(import.meta.url)("typescript");
let src = readFileSync(join(here, "../src/sound/engine.ts"), "utf8");
src = src.replace(/import \{ apiUrl \} from "\.\.\/api";/, "const apiUrl = (p: string) => p;");
const js = ts.transpileModule(src, { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ESNext } }).outputText;
const dir = mkdtempSync(join(tmpdir(), "veltr-sound-"));
writeFileSync(join(dir, "engine.mjs"), js);
const E = await import(pathToFileURL(join(dir, "engine.mjs")).href);
rmSync(dir, { recursive: true, force: true });

function rng(seed) { let s = seed >>> 0; return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296); }
function engine(rpm, cyl, { fs = 44100, dur = 3, seed = 1, varPct = 12, noise = 0.08 } = {}) {
  const r = rng(seed * 7919 + Math.round(rpm) * 13 + cyl);
  const n = Math.floor(fs * dur), x = new Float32Array(n);
  const ff = (rpm / 60) * cyl / 2;
  const amp = Array.from({ length: cyl }, () => 1 + (varPct / 100) * (2 * r() - 1));
  const L = Math.floor(0.08 * fs), resp = new Float32Array(L);
  for (const [f, tau, a] of [[160, 0.012, 1], [430, 0.006, 0.7], [1100, 0.003, 0.35]])
    for (let i = 0; i < L; i++) resp[i] += a * Math.exp(-i / fs / tau) * Math.sin(2 * Math.PI * f * i / fs);
  for (let k = 0, t = 0; t < dur; k++, t = k / ff) {
    const i0 = Math.max(0, Math.floor((t + (0.01 / ff) * (2 * r() - 1)) * fs));
    for (let i = 0; i < L && i0 + i < n; i++) x[i0 + i] += amp[k % cyl] * resp[i];
  }
  let pk = 0; for (const v of x) pk = Math.max(pk, Math.abs(v));
  let lp = 0;
  for (let i = 0; i < n; i++) { lp = 0.7 * lp + 0.3 * (2 * r() - 1); x[i] = 0.7 * x[i] / pk + noise * lp * 2; }
  return x;
}

let failed = 0;
const check = (ok, what) => { console.log(`${ok ? "ok  " : "FAIL"} ${what}`); if (!ok) failed++; };
const range = [900, 7500];
const est = (d, cyl) => E.rpmFromFiring(E.firingFrequency(d, cyl, range), cyl);

// 1. engine speed from pitch alone, 2 to 12 cylinders, 850 to 8500 rpm
let hit = 0, n = 0;
for (const cyl of [2, 3, 4, 5, 6, 8, 10, 12]) for (const rpm of [850, 1500, 2500, 4000, 5500, 7000, 8500]) for (const v of [5, 12, 25]) {
  const d = E.analyse([engine(rpm, cyl, { varPct: v, seed: cyl + rpm })], 44100);
  n++; if (Math.abs(est(d, cyl) / rpm - 1) < 0.03) hit++;
}
check(hit / n >= 0.9, `pitch alone: ${hit}/${n} synthetic loops within 3 % of their engine speed (needs 90 %)`);

// 2. a pure tone is found to a fraction of a hertz, at 48 kHz stereo
{
  const fs = 48000, f = 123.4, x = new Float32Array(fs * 2).map((_, i) => Math.sin(2 * Math.PI * f * i / fs) + 0.5 * Math.sin(4 * Math.PI * f * i / fs));
  const d = E.analyse([x, x], fs);
  check(Math.abs(d.f0 - f) < 0.3, `tone of ${f} Hz found at ${d.f0} Hz`);
}

// 3. short loops (0.4 s) still resolve
{
  let ok = 0, m = 0;
  for (const cyl of [4, 6]) for (const rpm of [1000, 3000, 6000]) { m++; if (Math.abs(est(E.analyse([engine(rpm, cyl, { dur: 0.4 })], 44100), cyl) / rpm - 1) < 0.03) ok++; }
  check(ok >= m - 1, `0.4 s loops: ${ok}/${m} within 3 %`);
}

// 4. order of sources: typed value, then the name, then idle/limiter, then the pitch
const det = (rpm, cyl, seed = 1) => E.analyse([engine(rpm, cyl, { seed })], 44100);
const L = (o) => ({ id: o.id, file: "", name: o.id, throttle: "on", rpm: null, rpm_source: null, gain: 1, enabled: true, detected: null, ...o });
{
  const r = E.resolveLoops({ cylinders: 4, loops: [
    L({ id: "typed", rpm: 2222, rpm_source: "entered", detected: det(3000, 4) }),
    L({ id: "named", rpm: 4000, rpm_source: "name", rpm_hint: "4000" }),
    L({ id: "idle", idle: true }), L({ id: "lim", limiter: true }), L({ id: "none" })] }, 850, 7000);
  check(r[0].rpm === 2222 && r[1].rpm === 4000 && r[2].rpm === 850 && r[3].rpm === 7000 && r[4].rpm === null, "typed value, name, idle and limiter take priority; a loop without data has no speed");
}

// 5. named loops correct a wrong cylinder count, and one odd named loop cannot move the others
{
  const rpms = [900, 1500, 2200, 3000, 4000, 5000, 6000, 7200];
  const pack = (named, cyl) => rpms.map((rpm, i) => L({ id: "l" + i, detected: det(rpm, 4, i), ...(named.includes(i) ? { rpm, rpm_source: "name" } : {}) }));
  const err = (res) => Math.max(...res.map((x, i) => Math.abs(x.rpm / rpms[i] - 1)));
  const r1 = E.resolveLoops({ cylinders: 8, loops: pack([1, 5], 8) }, 900, 7500);
  const good = r1.filter((x, i) => ![1, 5].includes(i) && Math.abs(x.rpm / rpms[i] - 1) < 0.03).length;
  check(good >= 5, `4-cylinder loops with 8 cylinders entered and two named loops: ${good}/6 of the others within 3 %`);
  const loops = pack([1, 3, 5], 4);
  loops[3].rpm = 6000; // a wrongly named loop
  const r2 = E.resolveLoops({ cylinders: 4, loops }, 900, 7500);
  const others = r2.filter((_, i) => ![1, 3, 5].includes(i));
  check(others.every((x) => Math.abs(x.rpm / rpms[r2.indexOf(x)] - 1) < 0.03), "one wrongly named loop does not move the others");
}

// 6. cross-fade keeps the power constant
{
  const vs = [{ rpm: 1000 }, { rpm: 3000 }, { rpm: 5000 }];
  let worst = 0;
  for (let rpm = 500; rpm <= 6000; rpm += 125) { let p = 0; for (const w of E.weights(vs, rpm).values()) p += w * w; worst = Math.max(worst, Math.abs(p - 1)); }
  check(worst < 1e-9, "equal-power cross-fade (squared weights sum to 1)");
}

if (failed) { console.error(`${failed} check(s) failed`); process.exit(1); }
console.log("all engine-sound checks passed");
