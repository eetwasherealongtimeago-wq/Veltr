// Checks of the physical vehicle sound model (src/sound/synth): `npm test`.
//
// 1. The pipe acoustics against closed-form results: resonances of a closed-open pipe, the transmission loss of an
//    expansion chamber and of a quarter-wave side branch (plane-wave theory).
// 2. The engine against known magnitudes: firing intervals, cylinder and manifold pressures, turbo shaft speed.
// 3. That changing a part changes the sound the way the physics says it should, measured on the rendered audio.
// 4. Doppler shift of a pass-by, real-time speed, and stability over random designs.
import { loadSynth } from "./load-synth.mjs";

const S = await loadSynth();
const { Net, JK, Zone, VehicleSynth, DEFAULT_DESIGN, layoutById, bankIntervals, gearMeshes, meshHz } = S;
const fs = 48000;
let failed = 0;
const ok = (cond, msg) => { console.log(`${cond ? "ok  " : "FAIL"} ${msg}`); if (!cond) failed++; };
const db = (x) => 20 * Math.log10(Math.max(x, 1e-12));

// ---------------------------------------------------------------------------------------------- FFT helpers
function fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const a = (-2 * Math.PI) / len, wr = Math.cos(a), wi = Math.sin(a);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const p = i + k, q = p + len / 2;
        const vr = re[q] * cr - im[q] * ci, vi = re[q] * ci + im[q] * cr;
        re[q] = re[p] - vr; im[q] = im[p] - vi; re[p] += vr; im[p] += vi;
        const t = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = t;
      }
    }
  }
}
/** Power spectrum of x (Hann window, averaged over segments of n). */
function spectrum(x, n = 16384) {
  const P = new Float64Array(n / 2);
  let segs = 0;
  for (let o = 0; o + n <= x.length; o += n / 2) {
    const re = new Float64Array(n), im = new Float64Array(n);
    for (let i = 0; i < n; i++) re[i] = x[o + i] * (0.5 - 0.5 * Math.cos((2 * Math.PI * i) / n));
    fft(re, im);
    for (let k = 0; k < n / 2; k++) P[k] += re[k] * re[k] + im[k] * im[k];
    segs++;
  }
  for (let k = 0; k < P.length; k++) P[k] /= segs || 1;
  return { P, df: fs / n };
}
/** Energy in a band f +- w (Hz). */
const band = (sp, f, w) => { let e = 0; for (let k = Math.max(1, Math.floor((f - w) / sp.df)); k <= Math.ceil((f + w) / sp.df) && k < sp.P.length; k++) e += sp.P[k]; return e; };
/** Frequency of the strongest bin in [a, b] Hz, refined by parabolic interpolation. */
function peakIn(sp, a, b) {
  let best = -1, kb = 0;
  for (let k = Math.ceil(a / sp.df); k <= Math.floor(b / sp.df); k++) if (sp.P[k] > best) { best = sp.P[k]; kb = k; }
  const y0 = Math.log(sp.P[kb - 1] + 1e-30), y1 = Math.log(sp.P[kb] + 1e-30), y2 = Math.log(sp.P[kb + 1] + 1e-30);
  const d = (0.5 * (y0 - y2)) / (y0 - 2 * y1 + y2 || 1);
  return (kb + d) * sp.df;
}

// ---------------------------------------------------------------------------------------------- 1. pipe acoustics
const C = Math.sqrt(1.4 * 287.05 * 293.15);
{
  const net = new Net(fs);
  net.lossScale = 0.2;
  const L = 1.0, d = 0.05;
  const j0 = net.junction(), j1 = net.junction(JK.Open);
  net.link(j0, j1, L, d, { zone: Zone.Ambient });
  net.finalize();
  const N = 1 << 16, out = new Float64Array(N);
  for (let i = 0; i < N; i++) { if (i < 6) net.q[j0] = 1e-4 * Math.sin((Math.PI * (i + 0.5)) / 6) ** 2; net.step(); out[i] = net.rad[j1]; }
  const sp = spectrum(out, N);
  const Leff = L + 0.6133 * d / 2;
  const errs = [1, 2, 3].map((m) => { const f = ((2 * m - 1) * C) / (4 * Leff); return Math.abs(peakIn(sp, f * 0.85, f * 1.15) / f - 1); });
  ok(Math.max(...errs) < 0.015, `closed-open pipe resonances within 1.5% of (2n-1)c/4(L+0.61a): errors ${errs.map((e) => (e * 100).toFixed(2) + "%").join(", ")}`);
}
/** Transmission loss of a network between two anechoic ends, from an impulse. */
function transmissionLoss(build) {
  const net = new Net(fs);
  net.lossScale = 0;
  const a = net.junction(JK.Anechoic), b = net.junction(JK.Anechoic);
  build(net, a, b);
  net.finalize();
  const N = 1 << 15, inp = new Float64Array(N), out = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    const x = i < 8 ? Math.sin((Math.PI * (i + 0.5)) / 8) ** 2 : 0;
    inp[i] = x; net.q[a] = x; net.step(); out[i] = net.pJ[b];
  }
  const ri = Float64Array.from(inp), ii = new Float64Array(N), ro = Float64Array.from(out), io = new Float64Array(N);
  fft(ri, ii); fft(ro, io);
  return (f) => { const k = Math.round((f * N) / fs); return -10 * Math.log10((ro[k] ** 2 + io[k] ** 2) / (ri[k] ** 2 + ii[k] ** 2)); };
}
{
  const Lc = 0.3, m = 16, d = 0.05;
  const tl = transmissionLoss((net, a, b) => {
    const j1 = net.junction(), j2 = net.junction();
    net.link(a, j1, 0.5, d, { zone: Zone.Ambient });
    net.link(j1, j2, Lc, d * 4, { zone: Zone.Ambient });
    net.link(j2, b, 0.5, d, { zone: Zone.Ambient });
  });
  const analytic = (f) => { const k = (2 * Math.PI * f) / C; return 10 * Math.log10(1 + 0.25 * (m - 1 / m) ** 2 * Math.sin(k * Lc) ** 2); };
  const fsTest = [100, 200, 286, 400, 500];
  const errs = fsTest.map((f) => Math.abs(tl(f) - analytic(f)));
  ok(Math.max(...errs) < 1.0, `expansion chamber TL matches 10 log(1 + (m - 1/m)² sin²kL / 4) within 1 dB: ${fsTest.map((f, i) => `${f} Hz ${tl(f).toFixed(1)}/${analytic(f).toFixed(1)}`).join(", ")}`);
}
{
  const Lb = 0.3;
  const tl = transmissionLoss((net, a, b) => {
    const j = net.junction(), e = net.junction();
    net.link(a, j, 0.5, 0.05, { zone: Zone.Ambient });
    net.link(j, b, 0.5, 0.05, { zone: Zone.Ambient });
    net.link(j, e, Lb, 0.05, { zone: Zone.Ambient });
  });
  let fBest = 0, best = -1;
  for (let f = 150; f < 500; f += 0.5) { const v = tl(f); if (v > best) { best = v; fBest = f; } }
  const f0 = C / (4 * Lb);
  ok(Math.abs(fBest / f0 - 1) < 0.02 && best > 20, `quarter-wave side branch notch at ${fBest.toFixed(1)} Hz (c/4L = ${f0.toFixed(1)} Hz), ${best.toFixed(0)} dB deep`);
}

// ---------------------------------------------------------------------------------------------- 2. engine
const V = { ev: false, idle_rpm: 850, redline_rpm: 6800, peak_torque_nm: 200, gear_ratios: [3.5, 2.1, 1.4, 1.0, 0.8], final_drive: 3.9,
  tyre_radius: 0.31, driven_axle: "rear", wheelbase: 2.6, mass: 1300, cd_a: 0.65 };
const quiet = { tyre_noise: false, wind_noise: false };
/** Render ``sec`` seconds after ``settle`` seconds of settling; returns the left channel and the telemetry. */
function render(design, controls, { sec = 1, settle = 0.8, vehicle = V, mute = [], setup } = {}) {
  const s = new VehicleSynth({ ...DEFAULT_DESIGN, ...quiet, ...design }, vehicle, fs);
  for (const g of mute) s.muted.add(g);
  s.setControls(controls);
  s.rpm = controls.rpm;
  if (setup) setup(s);
  const pre = Math.round(settle * fs), n = Math.round(sec * fs);
  const L = new Float32Array(pre + n), R = new Float32Array(pre + n);
  s.process(L, R, pre + n);
  return { x: L.subarray(pre), r: R.subarray(pre), tel: s.telemetry(), s };
}
const others = (keep) => ["exhaust", "intake", "engine", "gearbox", "turbo", "tyres", "wind"].filter((g) => !keep.includes(g));

{
  const iv = (id) => bankIntervals(layoutById(id)).map((b) => b.slice().sort((x, y) => x - y).join("/"));
  ok(iv("v8cross")[0] === "90/180/180/270" && iv("v8cross")[1] === "90/180/180/270", `cross-plane V8 fires each bank at 90/180/270/180° (${iv("v8cross").join(" | ")})`);
  ok(iv("v8flat").every((b) => b === "180/180/180/180"), `flat-plane V8 fires each bank every 180° (${iv("v8flat").join(" | ")})`);
  ok(iv("i4")[0] === "180/180/180/180" && iv("i6")[0] === "120/120/120/120/120/120", "inline 4 and 6 fire evenly");
}
{
  const wot = render({}, { rpm: 4000, throttle: 1, gear: 0, speed: 0 }).tel;
  const idle = render({}, { rpm: 850, throttle: 0, gear: 0, speed: 0 }).tel;
  const dsl = render({ fuel: "diesel", compression: 17, induction: "turbo", boost_bar: 1.2 }, { rpm: 2500, throttle: 1, gear: 0, speed: 0 },
    { settle: 2.5, vehicle: { ...V, idle_rpm: 750, redline_rpm: 4500 } }).tel;
  ok(wot.peak_bar > 40 && wot.peak_bar < 95, `petrol full load, 4000 rpm: peak cylinder pressure ${wot.peak_bar.toFixed(0)} bar (40-95)`);
  ok(wot.map_bar > 0.9 && wot.map_bar < 1.05, `petrol full load: manifold ${wot.map_bar.toFixed(2)} bar`);
  ok(idle.map_bar > 0.2 && idle.map_bar < 0.5, `petrol idle: manifold ${idle.map_bar.toFixed(2)} bar (0.2-0.5)`);
  ok(wot.egt_c > 650 && wot.egt_c < 1000 && idle.egt_c < wot.egt_c, `exhaust gas ${idle.egt_c.toFixed(0)} °C at idle, ${wot.egt_c.toFixed(0)} °C at full load`);
  ok(dsl.peak_bar > 80 && dsl.peak_bar < 200, `turbodiesel full load, 2500 rpm: peak cylinder pressure ${dsl.peak_bar.toFixed(0)} bar (80-200)`);
}
{
  const t = render({ induction: "turbo", boost_bar: 1.0, turbo_size: "medium" }, { rpm: 5000, throttle: 1, gear: 0, speed: 0 }, { settle: 3 });
  const tel = t.tel;
  ok(tel.boost_bar > 0.8 && tel.boost_bar < 1.05, `turbo boost ${tel.boost_bar.toFixed(2)} bar of 1.0 asked`);
  ok(tel.turbo_krpm > 80 && tel.turbo_krpm < 160, `turbo shaft ${tel.turbo_krpm.toFixed(0)} krpm at 1 bar (compressor work: U2 = sqrt(cp T (PR^0.286 - 1) / psi))`);
  const whistle = (tel.turbo_krpm * 1000) / 60;
  ok(whistle > 1200 && whistle < 4500, `turbo whistle (1x shaft) ${whistle.toFixed(0)} Hz, in the 1.2-4.5 kHz range reported for turbochargers`);
  const small = render({ induction: "turbo", boost_bar: 1.0, turbo_size: "small" }, { rpm: 5000, throttle: 1, gear: 0, speed: 0 }, { settle: 3 }).tel;
  const large = render({ induction: "turbo", boost_bar: 1.0, turbo_size: "large" }, { rpm: 5000, throttle: 1, gear: 0, speed: 0 }, { settle: 3 }).tel;
  ok(small.turbo_krpm > tel.turbo_krpm && tel.turbo_krpm > large.turbo_krpm, `a smaller compressor wheel spins faster for the same boost: ${small.turbo_krpm.toFixed(0)} > ${tel.turbo_krpm.toFixed(0)} > ${large.turbo_krpm.toFixed(0)} krpm`);
}

// ---------------------------------------------------------------------------------------------- 3. parts change the sound
{
  const c = { rpm: 4000, throttle: 1, gear: 0, speed: 0 };
  const stock = render({}, c).tel.groups_db.exhaust, open = render({ muffler: "none", cat: false, resonator: "none" }, c).tel.groups_db.exhaust;
  const straight = render({ muffler: "straight" }, c).tel.groups_db.exhaust;
  ok(open - stock > 10 && straight > stock, `muffler: ${stock.toFixed(0)} dB(A) chambered, ${straight.toFixed(0)} straight-through, ${open.toFixed(0)} with no muffler, cat or resonator`);
}
{
  // a quarter-wave resonator tuned to the firing frequency at 3000 rpm (i4: 100 Hz) takes that harmonic out
  const c = { rpm: 3000, throttle: 1, gear: 0, speed: 0 };
  const m = others(["exhaust"]);
  const a = spectrum(render({ resonator: "none" }, c, { sec: 1.4, mute: m }).x);
  const b = spectrum(render({ resonator: "quarter_wave", resonator_hz: 100 }, c, { sec: 1.4, mute: m }).x);
  const at100 = 10 * Math.log10(band(a, 100, 4) / band(b, 100, 4)), at200 = 10 * Math.log10(band(a, 200, 4) / band(b, 200, 4));
  ok(at100 > 6 && at100 > at200 + 3, `quarter-wave resonator at 100 Hz: firing harmonic down ${at100.toFixed(1)} dB, second harmonic ${at200.toFixed(1)} dB`);
}
{
  // cross-plane V8 with each bank on its own pipe: uneven pulses per bank put energy at the odd engine orders
  const c = { rpm: 3000, throttle: 1, gear: 0, speed: 0 };
  const des = { displacement_l: 5.0, headers: "equal", crossover: "none", outlets: 2, muffler: "straight", cat: false, resonator: "none" };
  const m = others(["exhaust"]);
  const odd = (layout) => {
    const sp = spectrum(render({ ...des, layout }, c, { sec: 1.4, mute: m }).x);
    const o = 3000 / 60;
    return 10 * Math.log10((band(sp, o, 3) + band(sp, 3 * o, 3) + band(sp, 0.5 * o, 2) + band(sp, 1.5 * o, 3)) / band(sp, 4 * o, 4));
  };
  const cross = odd("v8cross"), flat = odd("v8flat");
  ok(cross - flat > 10, `V8 with true duals: odd/half engine orders vs firing order ${cross.toFixed(1)} dB cross-plane, ${flat.toFixed(1)} dB flat-plane`);
}
{
  const m = others(["exhaust"]);
  const hi = render({}, { rpm: 3000, throttle: 1, gear: 0, speed: 0 }, { mute: m }), lo = render({}, { rpm: 3000, throttle: 0.12, gear: 0, speed: 0 }, { mute: m });
  ok(hi.tel.groups_db.exhaust - lo.tel.groups_db.exhaust > 6 && lo.tel.map_bar < 0.8,
    `throttle: exhaust ${lo.tel.groups_db.exhaust.toFixed(0)} dB(A) at ${lo.tel.map_bar.toFixed(2)} bar manifold, ${hi.tel.groups_db.exhaust.toFixed(0)} at full load`);
}
{
  const p = render({}, { rpm: 850, throttle: 0, gear: 0, speed: 0 }, { setup: (s) => 0 }).tel.groups_db.engine;
  const dsl = render({ fuel: "diesel", compression: 17 }, { rpm: 850, throttle: 0, gear: 0, speed: 0 }).tel.groups_db.engine;
  ok(dsl - p > 5, `combustion noise through the block at idle: diesel ${dsl.toFixed(0)} dB(A), petrol ${p.toFixed(0)} dB(A)`);
}
{
  const c = { rpm: 4000, throttle: 1, gear: 0, speed: 0 };
  // the same source (the exhaust) heard behind the car and from the driver's seat: the body passes the low
  // firing orders and stops the high ones (mass law), so less of the energy is above 500 Hz inside
  const m = others(["exhaust"]);
  const out = render({ listener: "behind" }, c, { sec: 1.4, mute: m }), cab = render({ listener: "cabin" }, c, { sec: 1.4, mute: m });
  const hf = (sp) => 10 * Math.log10(band(sp, 3000, 2500) / band(sp, 260, 240));
  const ho = hf(spectrum(out.x)), hc = hf(spectrum(cab.x));
  ok(cab.tel.level_dba < out.tel.level_dba - 8 && hc < ho - 12,
    `exhaust in the cabin: ${cab.tel.level_dba.toFixed(0)} dB(A), 0.5-5.5 kHz ${hc.toFixed(0)} dB re 20-500 Hz; behind the car: ${out.tel.level_dba.toFixed(0)} dB(A), ${ho.toFixed(0)} dB`);
}
{
  const c = { rpm: 3000, throttle: 1, gear: 2, speed: 15 };
  const m = others(["gearbox"]);
  const hel = render({ gearbox: "manual" }, c, { sec: 1.4, mute: m }), str = render({ gearbox: "sequential" }, c, { sec: 1.4, mute: m });
  ok(str.tel.groups_db.gearbox - hel.tel.groups_db.gearbox > 12, `gear whine: straight-cut ${str.tel.groups_db.gearbox.toFixed(0)} dB(A), helical ${hel.tel.groups_db.gearbox.toFixed(0)} dB(A)`);
  const mesh = gearMeshes({ ...DEFAULT_DESIGN, gearbox: "sequential" }, V, 2);
  const pair = mesh.find((x) => x.shaft === "lay");
  const f = meshHz(pair, 50, V.final_drive);
  const sp = spectrum(str.x);
  const fp = peakIn(sp, f * 0.9, f * 1.1);
  ok(Math.abs(fp / f - 1) < 0.01, `2nd-gear pair (${pair.teeth} teeth on the layshaft) whines at ${fp.toFixed(1)} Hz, predicted ${f.toFixed(1)} Hz`);
  const direct = gearMeshes({ ...DEFAULT_DESIGN }, V, 4);
  ok(!direct.some((x) => x.shaft === "lay" || x.name.startsWith("Headset")), "direct-drive 4th (ratio 1.0) loads no layshaft gears");
}
{
  // Doppler: an electric car at constant motor speed passing a listener 7.5 m from its path at 25 m/s
  const EV = { ...V, ev: true, gear_ratios: [1], final_drive: 9, idle_rpm: 0, redline_rpm: 15000 };
  const v = 25;
  const t = render({ listener: "passby", distance_m: 7.5 }, { rpm: 6000, throttle: 0.6, gear: 1, speed: v },
    { vehicle: EV, settle: 0, sec: 3.2, mute: others(["engine"]), setup: (s) => { s.carX = 40; s.speed = v; } });
  const f0 = 100 * 24; // 6 x pole pairs x rev/s
  const win = (a) => spectrum(t.x.subarray(Math.round(a * fs), Math.round((a + 0.35) * fs)), 8192);
  const fa = peakIn(win(0.1), f0 * 0.9, f0 * 1.25), fr = peakIn(win(2.75), f0 * 0.8, f0 * 1.1);
  const cosA = 34 / Math.hypot(34, 7.5), cosR = 32 / Math.hypot(32, 7.5);
  const pred = (C + v * cosR) / (C - v * cosA); // (f approaching / f receding) for a source moving past a still listener
  ok(Math.abs(fa / fr / pred - 1) < 0.02, `pass-by Doppler: ${fa.toFixed(0)} Hz approaching, ${fr.toFixed(0)} Hz receding, ratio ${(fa / fr).toFixed(3)} (predicted ${pred.toFixed(3)})`);
  const sp = spectrum(t.x.subarray(Math.round(1.3 * fs), Math.round(1.9 * fs)), 8192);
  ok(band(sp, 10000, 300) > 0, "electric drive: inverter switching tones near the carrier frequency");
}

// ---------------------------------------------------------------------------------------------- 4. speed and stability
for (const [name, des] of [["inline 4", {}], ["V12 twin turbo", { layout: "v12", displacement_l: 6.0, induction: "twin_turbo", crossover: "x", outlets: 4 }]]) {
  const s = new VehicleSynth({ ...DEFAULT_DESIGN, ...des }, V, fs);
  s.setControls({ rpm: 5000, throttle: 1, gear: 3, speed: 30 });
  const n = fs * 3, L = new Float32Array(n), R = new Float32Array(n);
  const t0 = performance.now();
  s.process(L, R, n);
  const x = 3000 / (performance.now() - t0);
  ok(x > 1.5, `${name}: renders at ${x.toFixed(1)}x real time on this machine`);
}
{
  const rnd = (() => { let s = 7; return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296); })();
  const pick = (a) => a[Math.floor(rnd() * a.length)];
  let bad = 0;
  const layouts = ["i1", "twin270", "vtwin45", "i3", "i4", "flat4", "i5", "i6", "v6", "flat6", "v8cross", "v8flat", "v10", "v12", "rotary2"];
  for (let k = 0; k < 24; k++) {
    const des = {
      ...DEFAULT_DESIGN, layout: pick(layouts), displacement_l: 0.6 + rnd() * 6, fuel: pick(["petrol", "petrol", "diesel"]), cam: pick(["stock", "sport", "race"]),
      induction: pick(["na", "turbo", "twin_turbo", "supercharger"]), sc_type: pick(["roots", "twin_screw", "centrifugal"]), intake: pick(["airbox", "cone", "itb"]),
      headers: pick(["manifold", "equal", "tri_y", "unequal"]), crossover: pick(["none", "h", "x", "y"]), cat: rnd() < 0.5,
      resonator: pick(["none", "inline", "quarter_wave", "helmholtz"]), muffler: pick(["none", "straight", "chambered", "turbo"]),
      valve: pick(["none", "closed", "open", "auto"]), outlets: pick([1, 2, 4]), afterfire: pick(["off", "mild", "strong"]),
      gearbox: pick(["manual", "sequential", "dct", "automatic", "cvt"]), listener: pick(["cabin", "behind", "passby", "engine_bay"]),
    };
    const s = new VehicleSynth(des, { ...V, driven_axle: pick(["rear", "front", "awd"]) }, fs);
    const n = 2048, L = new Float32Array(n), R = new Float32Array(n);
    let worst = 0;
    for (let b = 0; b < 14; b++) {
      s.setControls({ rpm: 900 + rnd() * 6000, throttle: rnd() < 0.3 ? 0 : rnd(), gear: Math.floor(rnd() * 6), speed: rnd() * 50 });
      s.process(L, R, n);
      for (let i = 0; i < n; i++) { const a = Math.abs(L[i]) + Math.abs(R[i]); if (!(a < 2.01)) worst = Infinity; else worst = Math.max(worst, a); }
    }
    if (!Number.isFinite(worst)) { bad++; console.log("  unstable:", JSON.stringify(des)); }
  }
  ok(bad === 0, `24 random designs with random controls stay finite and within full scale (${bad} failed)`);
}

if (failed) { console.log(`\n${failed} sound-model check(s) failed`); process.exit(1); }
console.log("\nall sound-model checks passed");
