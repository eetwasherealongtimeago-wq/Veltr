/**
 * The exhaust and intake systems as waveguide networks, built from the sound design.
 *
 * Exhaust: one primary pipe per cylinder (a cast manifold, equal-length 4-1 headers, 4-2-1 "tri-Y" pairs, or
 * unequal lengths), a collector per bank, a turbine (a lossy restriction) when turbocharged, the downpipe and
 * catalyst, then the banks joined (Y), cross-linked (H or X pipe) or kept apart (true dual), a resonator (straight
 * absorptive, quarter-wave side branch or Helmholtz side branch, tuned at a design gas temperature, so it drifts
 * with the real one), the muffler (absorptive straight-through, two chambers, or a reversing "turbo" type) with an
 * optional bypass valve, and the tailpipes, each an open, radiating end.
 *
 * Intake: a runner per cylinder into the plenum, the throttle (a pipe whose area follows the throttle), the duct,
 * the compressor when turbocharged, the airbox (a chamber) or an open cone filter, and the snorkel. Individual
 * throttle bodies give each runner its own throttle and trumpet open to the air.
 */
import { JK, Net, Zone } from "./net";
import type { Layout } from "./layouts";
import type { SoundDesign } from "./types";

export type Vec3 = [number, number, number];
export interface Radiator { j: number; pos: Vec3; group: "exhaust" | "intake" }

export interface Plant {
  net: Net;
  exPort: Int32Array;
  inPort: Int32Array;
  collector: number[]; // junction per bank (afterfire pops enter here)
  compressorJ: number;
  scJ: number;
  throttle: { pipe: number; area: number }[];
  bypass: { pipe: number; area: number }[];
  radiators: Radiator[];
  streams: number;
  resonatorHz: number; // tuned frequency at the design temperature (side branches)
  geometry: { length: number; frontAxle: number; rearAxle: number; engineX: number };
}

const mm = (x: number) => x / 1000;
const DESIGN_EGT = 1050; // K at the port: resonators are tuned for the gas temperatures of a hard-working engine

export function buildPlant(d: SoundDesign, layout: Layout, fs: number, geo: { wheelbase: number; engineX?: number }): Plant {
  const net = new Net(fs);
  const n = layout.cylinders;
  const frontAxle = 0.85, rearAxle = frontAxle + geo.wheelbase, length = rearAxle + 0.95;
  const engineX = geo.engineX ?? 0.9;
  const pipeD = mm(d.pipe_d_mm), primD = mm(d.primary_d_mm);
  const exPort = new Int32Array(n), inPort = new Int32Array(n);
  const radiators: Radiator[] = [];
  let share = 1; // fraction of the exhaust (or intake) flow through the pipes being built
  const ex = (x: number, extra: Partial<Parameters<Net["pipe"]>[2]> = {}) => ({ zone: Zone.Exhaust, x, share, ...extra });
  const tempAt = (x: number) => 293 + (DESIGN_EGT - 293) * Math.exp(-x / 3.5); // the same profile as the network
  const cAt = (x: number) => Math.sqrt(1.33 * 287.05 * tempAt(x));
  let resonatorHz = 0;
  const packing = d.packing === "heavy" ? 3.5 : 1.8; // Np/m at 1 kHz in the packed section

  // ---------------------------------------------------------------- exhaust: headers to collectors
  const banks = layout.banks;
  const collector: number[] = [];
  const bankEnds: { j: number; x: number }[] = [];
  for (let b = 0; b < banks; b++) {
    const cyls = layout.cyl.map((c, i) => ({ ...c, i })).filter((c) => c.bank === b);
    const jc = net.junction();
    collector.push(jc);
    let xc = 0;
    share = 1 / n;
    if (d.headers === "tri_y" && cyls.length >= 3) {
      // pair cylinders that fire furthest apart (the 4-2-1 idea): sort by firing angle, pair i with i + n/2
      const sorted = [...cyls].sort((a, c) => a.fire - c.fire);
      const half = Math.ceil(sorted.length / 2);
      const groups: (typeof sorted)[] = [];
      for (let k = 0; k < half; k++) groups.push([sorted[k], sorted[k + half]].filter(Boolean));
      const L1 = mm(d.primary_mm) * 0.5;
      for (const g of groups) {
        const js = net.junction();
        share = 1 / n;
        for (const c of g) { exPort[c.i] = net.junction(); net.link(exPort[c.i], js, L1, primD, ex(L1 / 2)); }
        share = g.length / n;
        net.link(js, jc, L1, primD * 1.25, ex(L1 * 1.5));
      }
      xc = 2 * L1;
    } else {
      cyls.forEach((c, k) => {
        let L = d.headers === "manifold" ? 0.14 + 0.03 * k : mm(d.primary_mm);
        if (d.headers === "unequal" && cyls.length > 1) L *= 1 + (d.unequal_pct / 100) * ((2 * k) / (cyls.length - 1) - 1);
        exPort[c.i] = net.junction();
        net.link(exPort[c.i], jc, L, d.headers === "manifold" ? primD * 1.1 : primD, ex(L / 2));
        xc = Math.max(xc, L);
      });
    }
    let j = jc, x = xc;
    share = 1 / banks;
    if (d.headers === "manifold") { // the log of a cast manifold: a short wide volume
      const j2 = net.junction();
      net.link(j, j2, 0.22, pipeD * 1.45, ex(x + 0.11));
      j = j2; x += 0.22;
    }
    bankEnds.push({ j, x });
  }
  // single turbo with two banks: merge the banks first
  let streamsIn: { j: number; x: number }[] = bankEnds;
  if (d.induction === "turbo" && bankEnds.length === 2) {
    const jm = net.junction();
    for (const e of bankEnds) net.link(e.j, jm, 0.35, pipeD, ex(e.x + 0.18));
    streamsIn = [{ j: jm, x: bankEnds[0].x + 0.35 }];
  }
  const turbo = d.induction === "turbo" || d.induction === "twin_turbo";
  share = 1 / streamsIn.length;
  const down: { j: number; x: number }[] = streamsIn.map((s) => {
    let { j, x } = s;
    if (turbo) {
      const j2 = net.junction();
      net.link(j, j2, 0.07, pipeD * 0.6, ex(x + 0.035, { gain: 0.62, absorb: 1.5 }));
      j = j2; x += 0.07;
    }
    const j3 = net.junction();
    const L = mm(d.downpipe_mm);
    net.link(j, j3, L, pipeD, ex(x + L / 2));
    j = j3; x += L;
    if (d.cat) {
      const j4 = net.junction(), j5 = net.junction();
      net.link(j, j4, 0.25, pipeD * 1.9, ex(x + 0.12, { gain: 0.93, absorb: 0.8 }));
      net.link(j4, j5, 0.15, pipeD, ex(x + 0.32));
      j = j5; x += 0.4;
    }
    return { j, x };
  });
  // ---------------------------------------------------------------- crossover
  let streams: { j: number; x: number }[] = down;
  if (down.length === 2) {
    const [a, b] = down;
    const x = Math.max(a.x, b.x);
    if (d.crossover === "y") {
      const jm = net.junction();
      share = 0.5;
      net.link(a.j, jm, 0.3, pipeD, ex(x + 0.15));
      net.link(b.j, jm, 0.3, pipeD, ex(x + 0.15));
      streams = [{ j: jm, x: x + 0.3 }];
    } else if (d.crossover === "h") {
      net.link(a.j, b.j, 0.22, pipeD * 0.9, ex(x, { share: 0.05 }));
    } else if (d.crossover === "x") {
      const jx = net.junction(), ja = net.junction(), jb = net.junction();
      net.link(a.j, jx, 0.12, pipeD, ex(x + 0.06));
      net.link(b.j, jx, 0.12, pipeD, ex(x + 0.06));
      net.link(jx, ja, 0.12, pipeD, ex(x + 0.18));
      net.link(jx, jb, 0.12, pipeD, ex(x + 0.18));
      streams = [{ j: ja, x: x + 0.24 }, { j: jb, x: x + 0.24 }];
    }
  }
  // ---------------------------------------------------------------- per stream: resonator, muffler, tailpipes
  const bypass: { pipe: number; area: number }[] = [];
  const nStreams = streams.length;
  const outletsPer = Math.max(1, Math.round(d.outlets / nStreams));
  streams.forEach((s, si) => {
    let { j, x } = s;
    share = 1 / nStreams;
    const j1 = net.junction();
    net.link(j, j1, 0.6, pipeD, ex(x + 0.3));
    j = j1; x += 0.6;
    if (d.resonator === "inline") {
      const j2 = net.junction();
      net.link(j, j2, 0.35, pipeD, ex(x + 0.17, { absorb: packing * 0.7 }));
      j = j2; x += 0.35;
    } else if (d.resonator === "quarter_wave") {
      // closed side branch a quarter wavelength long at the design temperature (end correction 0.3 d at the joint)
      const L = Math.max(0.02, cAt(x) / (4 * d.resonator_hz) - 0.3 * pipeD);
      const jEnd = net.junction();
      net.link(j, jEnd, L, pipeD, ex(x, { share: 0 })); // jEnd has one pipe: a closed end
      resonatorHz = d.resonator_hz;
      const j2 = net.junction();
      net.link(j, j2, 0.1, pipeD, ex(x + 0.05));
      j = j2; x += 0.1;
    } else if (d.resonator === "helmholtz") {
      // neck and cavity: f = c / (2 pi) sqrt(A_neck / (V L_neck,eff))
      const V = d.resonator_l / 1000;
      const dn = pipeD * 0.7, An = (Math.PI / 4) * dn * dn;
      const c = cAt(x);
      const Leff = (An * c * c) / (4 * Math.PI * Math.PI * d.resonator_hz * d.resonator_hz * V);
      const Ln = Math.max(0.01, Leff - 1.7 * (dn / 2));
      const Lc = Math.min(0.25, Math.cbrt(V) * 1.2), Ac = V / Lc;
      const jn = net.junction(), jEnd = net.junction();
      net.link(j, jn, Ln, dn, ex(x, { share: 0 }));
      net.link(jn, jEnd, Lc, 0, ex(x, { area: Ac, share: 0 }));
      resonatorHz = d.resonator_hz;
      const j2 = net.junction();
      net.link(j, j2, 0.1, pipeD, ex(x + 0.05));
      j = j2; x += 0.1;
    }
    const j3 = net.junction();
    net.link(j, j3, 0.5, pipeD, ex(x + 0.25));
    j = j3; x += 0.5;
    // muffler
    const Lm = mm(d.muffler_mm), Am = (Math.PI / 4) * mm(d.muffler_d_mm) ** 2;
    const jIn = j;
    if (d.muffler === "none") {
      const j2 = net.junction();
      net.link(j, j2, Lm, pipeD, ex(x + Lm / 2));
      j = j2;
    } else if (d.muffler === "straight") {
      const j2 = net.junction();
      net.link(j, j2, Lm, pipeD, ex(x + Lm / 2, { absorb: packing }));
      j = j2;
    } else if (d.muffler === "chambered") {
      const a = net.junction(), b = net.junction(), c2 = net.junction(), e = net.junction();
      net.link(j, a, 0.45 * Lm, 0, ex(x + 0.22 * Lm, { area: Am }));
      net.link(a, b, 0.12, pipeD * 0.8, ex(x + 0.45 * Lm));
      net.link(b, c2, 0.45 * Lm, 0, ex(x + 0.7 * Lm, { area: Am }));
      net.link(c2, e, 0.05, pipeD, ex(x + 0.95 * Lm));
      j = e;
    } else { // "turbo": reversing flow through two chambers, one lined
      const a = net.junction(), b = net.junction(), c2 = net.junction(), e = net.junction();
      net.link(j, a, 0.5 * Lm, 0, ex(x + 0.25 * Lm, { area: Am, absorb: packing * 0.4 }));
      net.link(a, b, 0.18, pipeD * 0.8, ex(x + 0.5 * Lm));
      net.link(b, c2, 0.4 * Lm, 0, ex(x + 0.75 * Lm, { area: Am * 0.8 }));
      net.link(c2, e, 0.06, pipeD, ex(x + 0.95 * Lm));
      j = e;
    }
    if (d.valve !== "none" && d.muffler !== "none") {
      const Ab = (Math.PI / 4) * pipeD * pipeD;
      const p = net.link(jIn, j, Lm + 0.1, pipeD, ex(x + Lm / 2, { share: 0.5 / nStreams }));
      bypass.push({ pipe: p, area: Ab });
    }
    x += Lm;
    // tailpipes
    const Lt = mm(d.tailpipe_mm), dt = mm(d.tailpipe_d_mm);
    const jt = outletsPer > 1 ? net.junction() : j;
    if (outletsPer > 1) net.link(j, jt, 0.15, pipeD, ex(x + 0.07));
    share = 1 / (nStreams * outletsPer);
    for (let k = 0; k < outletsPer; k++) {
      const jo = net.junction(JK.Open);
      net.link(jt, jo, Lt, dt, ex(x + Lt / 2));
      let y: number;
      if (nStreams === 2) y = (si === 0 ? -0.5 : 0.5) + (k - (outletsPer - 1) / 2) * 0.12 * (si === 0 ? -1 : 1);
      else y = outletsPer === 1 ? 0.45 : outletsPer === 2 ? (k === 0 ? -0.5 : 0.5) : (k < outletsPer / 2 ? -0.5 : 0.5) + ((k % 2) - 0.5) * 0.12;
      radiators.push({ j: jo, pos: [length - 0.05, y, 0.33], group: "exhaust" });
    }
  });

  // ---------------------------------------------------------------- intake
  const runL = mm(d.runner_mm), runD = mm(d.runner_d_mm);
  const throttle: { pipe: number; area: number }[] = [];
  let compressorJ = -1, scJ = -1;
  const inZ = (zone: typeof Zone.IntakeDown | typeof Zone.IntakeUp | typeof Zone.Ambient, extra = {}) => ({ zone, share, ...extra });
  share = 1 / n;
  if (d.intake === "itb") {
    for (let i = 0; i < n; i++) {
      inPort[i] = net.junction();
      const jt = net.junction(), jo = net.junction(JK.Open);
      net.link(inPort[i], jt, runL, runD, inZ(Zone.IntakeDown));
      const p = net.link(jt, jo, 0.09, runD * 1.15, inZ(Zone.IntakeUp));
      throttle.push({ pipe: p, area: (Math.PI / 4) * (runD * 1.15) ** 2 });
      radiators.push({ j: jo, pos: [engineX, 0, 0.8], group: "intake" });
    }
  } else {
    const jp = net.junction();
    for (let i = 0; i < n; i++) { inPort[i] = net.junction(); net.link(inPort[i], jp, runL, runD, inZ(Zone.IntakeDown)); }
    share = 1;
    scJ = jp;
    const plL = 0.25, plA = d.plenum_l / 1000 / plL;
    const jp2 = net.junction();
    net.link(jp, jp2, plL, 0, inZ(Zone.IntakeDown, { area: plA }));
    const tbD = mm(d.throttle_d_mm), jt = net.junction();
    const p = net.link(jp2, jt, 0.07, tbD, inZ(Zone.IntakeUp));
    throttle.push({ pipe: p, area: (Math.PI / 4) * tbD * tbD });
    let j = jt;
    const jd = net.junction();
    net.link(j, jd, 0.45, tbD, inZ(Zone.IntakeUp));
    j = jd;
    if (turbo || d.induction === "supercharger" && d.sc_type === "centrifugal") {
      const jc = net.junction();
      net.link(j, jc, 0.35, tbD, inZ(Zone.Ambient));
      compressorJ = jc;
      j = jc;
    }
    if (d.intake === "airbox") {
      const ja = net.junction(), jb = net.junction(), jo = net.junction(JK.Open);
      const La = 0.3, Aa = d.airbox_l / 1000 / La;
      net.link(j, ja, La, 0, inZ(Zone.Ambient, { area: Aa, absorb: 0.6 })); // the filter element damps a little
      net.link(ja, jb, 0.05, tbD, inZ(Zone.Ambient));
      net.link(jb, jo, 0.28, tbD * 0.9, inZ(Zone.Ambient));
      radiators.push({ j: jo, pos: [Math.max(0.3, engineX - 0.5), 0.45, 0.75], group: "intake" });
    } else {
      const jo = net.junction(JK.Open);
      net.link(j, jo, 0.12, tbD * 1.4, inZ(Zone.Ambient, { absorb: 0.3 }));
      radiators.push({ j: jo, pos: [engineX, 0.35, 0.7], group: "intake" });
    }
  }
  net.finalize();
  return {
    net, exPort, inPort, collector, compressorJ, scJ, throttle, bypass, radiators, streams: nStreams, resonatorHz,
    geometry: { length, frontAxle, rearAxle, engineX },
  };
}
