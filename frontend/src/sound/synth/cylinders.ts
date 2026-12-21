/**
 * The cylinders: a single-zone thermodynamic model of each cylinder, integrated every audio sample.
 *
 * Closed part of the cycle (inlet valve closed to exhaust valve open): dp = -gamma p dV / V + (gamma - 1) dQ / V,
 * with the slider-crank volume V(theta) and heat released along a Wiebe curve (one for a petrol engine; a fast
 * premixed and a slow diffusion part for a diesel, whose sharp pressure rise is the diesel clatter). The trapped
 * charge follows the manifold pressure (throttle, boost) and the intake pressure wave at the valve.
 *
 * Exhaust valve open: compressible flow through the valve curtain (choked or not) between the cylinder and the
 * exhaust port, whose pressure is the waveguide's; the cylinder blows down and the piston pushes the rest out. The
 * volume velocity into the port drives the exhaust network: the size and steepness of each pulse follow from the
 * load, the cam timing and the back pressure, so a change of throttle or cam changes the waveform, not only the
 * level. Inlet valve open: the piston draws charge out of the runner (and pushes some back after bottom dead centre).
 */
import type { Layout } from "./layouts";
import type { SoundDesign } from "./types";
import { P0, R_AIR, Rand } from "./types";

const GAM = 1.32;
const LHV_PETROL = 43e6, LHV_DIESEL = 42.7e6;
const ETA_COMB = 0.72; // heat release reaching the gas (walls take the rest)

interface Cam { evo: number; evc: number; ivo: number; ivc: number; cov: number }
export const CAMS: Record<string, Cam> = {
  stock: { evo: 130, evc: 370, ivo: 350, ivc: 590, cov: 0.02 },
  sport: { evo: 120, evc: 382, ivo: 338, ivc: 600, cov: 0.035 },
  race: { evo: 105, evc: 398, ivo: 322, ivc: 615, cov: 0.06 },
};

const RES = 4; // table resolution, entries per degree

export class Cylinders {
  readonly n: number;
  readonly cycle: number;
  readonly fire: Float64Array;
  readonly bank: Int8Array;
  readonly Vd: number; readonly Vc: number; readonly bore: number; readonly stroke: number;
  readonly cam: Cam;
  readonly diesel: boolean;
  readonly rotary: boolean;
  private Vtab: Float64Array; private AeTab: Float64Array; private AiTab: Float64Array;
  readonly AeMax: number; readonly AiMax: number;
  // state
  p: Float64Array; private p1: Float64Array; private p2: Float64Array; private ph: Float64Array; private Vprev: Float64Array;
  private xb: Float64Array; private Q: Float64Array; private m: Float64Array; private pEvo: Float64Array; private TEvo: Float64Array;
  private ths: Float64Array; private dth: Float64Array; private beta: Float64Array; private cut: Uint8Array;
  private pk: Float64Array;
  private trim: Float64Array;
  private pInAvg: Float64Array; // intake pressure at the valve, averaged over the last part of the inlet event // small differences between cylinders (fuel, spark): engine orders at half the firing frequency
  // outputs
  qExh: Float64Array; qInt: Float64Array;
  block = 0; // structure excitation (second difference of cylinder pressure)
  clicks = 0;
  peak = 0; // peak pressure of the last finished cycle (Pa)
  tExhaust = 800; // gas temperature leaving the port (K), smoothed
  pops: { bank: number; a: number }[] = [];
  private started = false;
  private rnd: Rand;
  private fs: number;

  constructor(d: SoundDesign, layout: Layout, fs: number, rnd: Rand) {
    this.fs = fs;
    this.rnd = rnd;
    this.n = layout.cylinders;
    this.cycle = layout.cycle;
    this.rotary = !!layout.rotary;
    this.fire = Float64Array.from(layout.cyl, (c) => c.fire);
    this.bank = Int8Array.from(layout.cyl, (c) => c.bank);
    this.diesel = d.fuel === "diesel";
    this.cam = { ...(CAMS[d.cam] || CAMS.stock) };
    if (this.rotary) Object.assign(this.cam, { evo: 115, evc: 395, ivo: 345, ivc: 610 });
    if (d.fuel === "diesel") Object.assign(this.cam, { evo: 135, ivc: 570 }); // inlet closes earlier: full compression
    const D = d.displacement_l / 1000;
    this.Vd = this.rotary ? (D * 3) / this.n : D / this.n;
    const ratio = d.bore_stroke || 1;
    this.bore = Math.cbrt((4 * this.Vd * ratio) / Math.PI);
    this.stroke = this.bore / ratio;
    this.Vc = this.Vd / Math.max(d.compression - 1, 1.5);
    const lam = 0.3;
    this.Vtab = new Float64Array(720 * RES + 2);
    for (let i = 0; i < this.Vtab.length; i++) {
      const a = (((i / RES) % 360) * Math.PI) / 180;
      const s = Math.sin(a);
      this.Vtab[i] = this.Vc + (this.Vd / 2) * (1 - Math.cos(a) + (1 - Math.sqrt(1 - lam * lam * s * s)) / lam);
    }
    // valve curtain areas
    const nEx = d.valves >= 4 ? 2 : 1, nIn = d.valves >= 3 ? 2 : 1;
    const dEx = this.bore * (nEx === 2 ? 0.3 : 0.38), dIn = this.bore * (nIn === 2 ? 0.36 : 0.45);
    this.AeMax = this.rotary ? 0.9 * Math.pow(this.Vd, 2 / 3) * 0.12 : nEx * (Math.PI / 4) * dEx * dEx * 0.9;
    this.AiMax = this.rotary ? this.AeMax * 1.1 : nIn * (Math.PI / 4) * dIn * dIn * 0.9;
    const win = (open: number, close: number, port: boolean) => {
      const t = new Float64Array(720 * RES + 2);
      const dur = (close - open + 720) % 720;
      for (let i = 0; i < t.length; i++) {
        const phi = i / RES;
        const u = (phi - open + 720) % 720;
        if (u >= dur) continue;
        if (port) { const r = 18; t[i] = Math.min(1, u / r, (dur - u) / r); t[i] = t[i] * t[i] * (3 - 2 * t[i]); }
        else t[i] = Math.sin((Math.PI * u) / dur) ** 2;
      }
      return t;
    };
    this.AeTab = win(this.cam.evo, this.cam.evc, this.rotary);
    this.AiTab = win(this.cam.ivo, this.cam.ivc, this.rotary);
    const n = this.n;
    this.p = new Float64Array(n).fill(P0); this.p1 = new Float64Array(n).fill(P0); this.p2 = new Float64Array(n).fill(P0);
    this.ph = new Float64Array(n); this.Vprev = new Float64Array(n); this.xb = new Float64Array(n); this.Q = new Float64Array(n);
    this.m = new Float64Array(n); this.pEvo = new Float64Array(n).fill(P0); this.TEvo = new Float64Array(n).fill(900);
    this.ths = new Float64Array(n).fill(-15); this.dth = new Float64Array(n).fill(50); this.beta = new Float64Array(n);
    this.cut = new Uint8Array(n); this.pk = new Float64Array(n);
    this.pInAvg = new Float64Array(n);
    this.trim = Float64Array.from({ length: n }, () => 1 + 0.025 * rnd.next());
    this.qExh = new Float64Array(n); this.qInt = new Float64Array(n);
  }

  private tab(t: Float64Array, phi: number) {
    const x = phi * RES, i = Math.floor(x), f = x - i;
    return t[i] + (t[i + 1] - t[i]) * f;
  }
  volume(phi: number) { return this.tab(this.Vtab, phi); }

  private wiebe(c: number, phi: number): number {
    const u = (phi - this.ths[c]) / this.dth[c];
    if (u <= 0) return 0;
    if (!this.diesel) return 1 - Math.exp(-5 * u * u * u);
    const b = this.beta[c];
    const up = (phi - this.ths[c]) / 7; // premixed: a few degrees
    const ud = (phi - this.ths[c] - 3) / this.dth[c];
    return b * (1 - Math.exp(-5 * up * up * up)) + (ud > 0 ? (1 - b) * (1 - Math.exp(-5 * Math.pow(ud, 2.5))) : 0);
  }

  /**
   * Advance all cylinders by one sample. ``theta`` is the crank angle in degrees of the cycle, ``rpm`` the speed,
   * ``map`` the manifold pressure (Pa). At each exhaust port the pipe network is a Thevenin source: ``pOpen`` the
   * acoustic pressure there with no flow and ``zPort`` its impedance (Pa per m³/s), so the valve flow and the port
   * pressure are solved together each sample (an orifice in series with the pipe's wave impedance; choked flow
   * caps it). ``pIn`` is the acoustic pressure at each inlet valve, ``pBack`` the mean exhaust pressure, ``load`` the
   * accelerator (0..1, a diesel's fuel quantity; for a petrol engine the charge follows ``map``).
   */
  step(theta: number, rpm: number, map: number, pOpen: Float64Array, zPort: Float64Array, pIn: Float64Array, pBack: number,
    load: number, fuelCut: boolean, limiter: boolean, afterfire: number, redline: number, tIntake: number) {
    const C = this.cycle, sc = 720 / C, fs = this.fs, cam = this.cam;
    let block = 0, clicks = 0;
    if (!this.started) { // start every cylinder at rest where the crank is: no step in volume or pressure
      this.started = true;
      for (let c = 0; c < this.n; c++) {
        let phi = (theta - this.fire[c]) % C;
        if (phi < 0) phi += C;
        this.ph[c] = phi * sc; this.Vprev[c] = this.volume(phi * sc);
        this.p[c] = this.p1[c] = this.p2[c] = map;
        this.m[c] = (map * this.Vprev[c]) / (R_AIR * tIntake);
      }
    }
    for (let c = 0; c < this.n; c++) {
      let phi = (theta - this.fire[c]) % C;
      if (phi < 0) phi += C;
      phi *= sc; // 0..720, 0 = firing top dead centre
      const prev = this.ph[c];
      this.ph[c] = phi;
      const V = this.volume(phi);
      const dV = V - this.Vprev[c];
      this.Vprev[c] = V;
      let p = this.p[c];
      // ---- new cycle at inlet valve closing
      if (crossed(prev, phi, cam.ivc)) {
        this.peak = Math.max(this.pk[c], 0);
        this.pk[c] = 0;
        // the charge trapped follows the manifold pressure and the pressure wave at the valve as it closes (ram)
        const pT = Math.max(map + this.pInAvg[c], 0.15 * map, 5000);
        // the step to the trapped pressure is bookkeeping, not a force on the structure: move the history too
        this.p1[c] += pT - p; this.p2[c] += pT - p;
        p = pT;
        const T = tIntake * 1.08; // residual gas warms the charge
        this.m[c] = (p * V) / (R_AIR * T);
        // residual gas: more of it at low manifold pressure, which dilutes and cools the burn
        const resid = Math.min(0.35, 0.05 + 0.08 * Math.max(0, P0 / Math.max(map, 1e4) - 1));
        const mAir = this.m[c] * (1 - resid);
        const cov = cam.cov * (1 + 3 * Math.max(0, 1 - map / P0) * (cam.cov > 0.03 ? 1.5 : 0.5));
        let mf: number;
        if (this.diesel) mf = (mAir / 22) * (0.06 + 0.94 * load) * (limiter ? Math.max(0, 1 - (rpm - redline + 150) / 150) : 1);
        else mf = (mAir / 14.7) * (load > 0.9 ? 1.12 : 1);
        mf *= this.trim[c];
        this.cut[c] = 0;
        if (fuelCut) { mf = 0; this.cut[c] = 1; }
        if (limiter && !this.diesel && this.rnd.next() < 0.4) {
          // the limiter cuts spark (unburnt mixture goes into the exhaust) or fuel
          mf = 0;
          this.cut[c] = afterfire > 0 ? 2 : 1;
        }
        // heat lost to the walls grows with the time per cycle
        this.Q[c] = ETA_COMB * (0.78 + 0.22 * Math.min(1, rpm / 3500)) * mf * (this.diesel ? LHV_DIESEL : LHV_PETROL) * Math.max(0.2, 1 + cov * this.rnd.gauss());
        const rr = rpm / Math.max(redline, 1000);
        if (this.diesel) {
          // injection advances with speed and load; at light load most fuel burns premixed (the knock)
          this.ths[c] = -(3 + 8 * rr + 4 * load);
          this.dth[c] = 28 + 22 * load;
          this.beta[c] = Math.max(0.08, 0.5 - 0.4 * load);
        } else {
          this.ths[c] = -(12 + 16 * (1 - load) + 8 * rr);
          this.dth[c] = 42 + 18 * rr + 12 * (1 - load);
        }
        this.xb[c] = 0;
      }
      const closed = phi >= cam.ivc || phi < cam.evo;
      if (closed) {
        const rel = phi >= 360 ? phi - 720 : phi;
        const xb = this.Q[c] > 0 ? this.wiebe(c, rel) : 0;
        const dQ = this.Q[c] * (xb - this.xb[c]);
        this.xb[c] = xb;
        p += (-GAM * p * dV + (GAM - 1) * dQ) / V;
        if (p < 2000) p = 2000;
        if (p > this.pk[c]) this.pk[c] = p;
      }
      // ---- exhaust valve
      let qe = 0;
      if (crossed(prev, phi, cam.evo)) {
        this.pEvo[c] = p;
        this.TEvo[c] = Math.min(Math.max((p * V) / (Math.max(this.m[c], 1e-9) * R_AIR), 400), 2600);
        if (this.cut[c] && afterfire > 0 && rpm > 2500) {
          const prob = (this.cut[c] === 2 ? 0.5 : 0.12) * afterfire;
          if (this.rnd.next() * 0.5 + 0.5 < prob) this.pops.push({ bank: this.bank[c], a: 0.4 + 0.6 * Math.abs(this.rnd.next()) });
        }
      }
      const ae = this.tab(this.AeTab, phi) * this.AeMax;
      if (ae > 0) {
        const pB = Math.max(pBack + pOpen[c], 20000);
        const Tc = Math.min(Math.max(this.TEvo[c] * Math.pow(Math.max(p, 1000) / this.pEvo[c], (GAM - 1) / GAM), 350), 2600);
        const Tp = this.tExhaust;
        const rhoPort = Math.max(pBack, 20000) / (R_AIR * Tp);
        const Zp = zPort[c] / rhoPort; // port pressure per unit mass flow
        const cdA = 0.7 * ae;
        const tau = V / (cdA * Math.sqrt(R_AIR * Tc) + 1e-12);
        const ns = Math.min(8, Math.max(1, Math.ceil(1 / (fs * 0.35 * tau))));
        const dt = 1 / (fs * ns), dVs = dV / ns;
        let mTot = 0;
        for (let s = 0; s < ns; s++) {
          const D0 = p - pB;
          let md: number;
          if (D0 >= 0) {
            const k2 = 2 * (p / (R_AIR * Tc)) * cdA * cdA;
            md = (-k2 * Zp + Math.sqrt(k2 * k2 * Zp * Zp + 4 * k2 * D0)) / 2;
            const mch = (cdA * p * PSI_MAX) / Math.sqrt(R_AIR * Tc);
            if (md > mch) md = mch;
          } else {
            const k2 = 2 * rhoPort * cdA * cdA;
            md = -(-k2 * Zp + Math.sqrt(k2 * k2 * Zp * Zp - 4 * k2 * D0)) / 2;
            const mch = (cdA * pB * PSI_MAX) / Math.sqrt(R_AIR * Tp);
            if (md < -mch) md = -mch;
          }
          const Tf = md >= 0 ? Tc : Tp;
          // the flow cannot carry the cylinder past the port pressure within a step; the piston then moves it
          let pf = p - (GAM * R_AIR * Tf * md * dt) / V;
          const pEq = pB + Zp * md;
          if (D0 >= 0 ? pf < pEq : pf > pEq) pf = pEq;
          p = Math.max(pf - (GAM * p * dVs) / V, 5000);
          mTot += md * dt;
        }
        qe = (mTot * fs) / rhoPort; // mean volume velocity into the port over the sample
      }
      this.qExh[c] = qe;
      // ---- inlet valve
      let qi = 0;
      const ai = this.tab(this.AiTab, phi);
      if (ai > 0) {
        const target = map + pIn[c];
        this.pInAvg[c] += (pIn[c] - this.pInAvg[c]) * Math.min(1, ((rpm * 6) / fs / 40) * ai);
        if (!(ae > 0)) p += (target - p) * Math.min(1, ai * 0.5);
        qi = -dV * fs * Math.min(1, ai * 1.6); // drawn from the runner (positive after bottom dead centre: push-back)
      } else if (!closed && !(ae > 0)) {
        p += (pBack - p) * 0.1;
      }
      if (crossed(prev, phi, cam.evc) || crossed(prev, phi, cam.ivc)) clicks += 1;
      this.qInt[c] = qi;
      // structure excitation: second difference of cylinder pressure (combustion and the blowdown slap)
      const e = p - 2 * this.p1[c] + this.p2[c];
      block += Math.max(-4e5, Math.min(4e5, e));
      this.p2[c] = this.p1[c];
      this.p1[c] = p;
      this.p[c] = p;
    }
    this.block = block;
    this.clicks = clicks;
  }

  /** Mean exhaust gas temperature at the port over recent cycles (K): blowdown expands the gas to the back pressure. */
  updateExhaustTemp(pBack: number, dt: number, flowFrac: number) {
    let s = 0;
    // blowdown: expansion to the back pressure; throttling across the valve gives some of the kinetic energy back
    for (let c = 0; c < this.n; c++) s += this.TEvo[c] * Math.pow(pBack / Math.max(this.pEvo[c], pBack), (GAM - 1) / GAM) * 1.08;
    // heat lost in the port and manifold: NTU = hA / (m cp) with h ~ m^0.8, so a slow flow cools more (idle)
    const f = Math.min(Math.max(flowFrac, 0.02), 1);
    const ntu = 0.2 * Math.pow(f, -0.2), tWall = 420 + 450 * Math.sqrt(f);
    const target = Math.max(380, tWall + (s / this.n - tWall) * Math.exp(-ntu));
    this.tExhaust += (target - this.tExhaust) * Math.min(1, dt / 0.8);
  }
}

/** Whether an angle ``e`` was passed going from ``prev`` to ``phi`` (degrees, wrapping at 720). */
function crossed(prev: number, phi: number, e: number): boolean {
  return prev <= phi ? prev < e && phi >= e : e > prev || e <= phi;
}

/** Choked mass-flow function of an orifice for gamma = 1.32: sqrt(2g/(g-1) (rc^(2/g) - rc^((g+1)/g))). */
const PSI_MAX = (() => {
  const rc = Math.pow(2 / (GAM + 1), GAM / (GAM - 1));
  return Math.sqrt(((2 * GAM) / (GAM - 1)) * (Math.pow(rc, 2 / GAM) - Math.pow(rc, (GAM + 1) / GAM)));
})();
