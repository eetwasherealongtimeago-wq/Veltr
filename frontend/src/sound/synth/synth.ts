/**
 * The vehicle sound model: ties the engine, its pipes, the mechanical sources and the propagation together and
 * renders stereo audio block by block (128 samples, the Web Audio render quantum).
 *
 * Per block it updates the slow state from the controls (engine speed, accelerator, gear, road speed): manifold
 * pressure from a filling-and-emptying balance between the throttle's compressible flow and the engine's intake,
 * turbo spool and boost, exhaust back pressure from the flow through the parts, gas temperatures (which set the
 * speed of sound in every pipe) and valve and throttle areas. Per sample it runs the crank angle, the cylinders and
 * the pipe network; the mechanical sources and the propagation run per block on buffers.
 */
import { layoutById, firingOrder, type Layout } from "./layouts";
import { Cylinders } from "./cylinders";
import { buildPlant, type Plant } from "./plant";
import { AWeight, Meter, clamp } from "./dsp";
import { CabinRoom, Path, listenerPose, type ListenerGeometry, type Vec3 } from "./propagation";
import { EngineBlock, EvDrive, FlowNoise, GearWhine, Pops, Supercharger, Tyres, Turbo, Wind } from "./sources";
import { GROUPS, P0, R_AIR, Rand, T0, type Controls, type Group, type SoundDesign, type Telemetry, type VehicleInfo } from "./types";

export const BLOCK = 128;
const OUT_FULL_SCALE_PA = 2; // 2 Pa (100 dB SPL) at the listener is full scale

export class VehicleSynth {
  readonly fs: number;
  readonly d: SoundDesign;
  readonly v: VehicleInfo;
  readonly layout: Layout;
  readonly cyl: Cylinders | null = null;
  readonly plant: Plant | null = null;
  readonly turbo: Turbo | null = null;
  readonly sc: Supercharger | null = null;
  readonly gears: GearWhine;
  private ev: EvDrive | null = null;
  private block: EngineBlock | null = null;
  private tyres: Tyres[] = [];
  private wind: Wind;
  private pops: Pops;
  private paths: Path[] = [];
  private exPaths: { path: Path; j: number; noise: FlowNoise }[] = [];
  private inPath: Path | null = null; private inJ: number[] = [];
  private enginePath: Path; private turboPath: Path; private gearPath: Path; private tyrePaths: Path[] = []; private windPath: Path;
  private groupTap = new Map<Group, Float32Array>();
  private groupMeter = new Map<Group, { aw: AWeight; m: Meter }>();
  private total: { aw: AWeight; m: Meter };
  private roomL: CabinRoom; private roomR: CabinRoom; private roomM: CabinRoom;
  private geo: ListenerGeometry;
  private L = new Float32Array(BLOCK); private R = new Float32Array(BLOCK); private tap = new Float32Array(BLOCK);
  private qComp = new Float32Array(BLOCK); private qSc = new Float32Array(BLOCK); private vent = new Float32Array(BLOCK);
  private exc = new Float32Array(BLOCK); private clk = new Float32Array(BLOCK);
  private pOpen: Float64Array; private zPort: Float64Array; private pIn: Float64Array;
  // state
  private target: Controls = { rpm: 800, throttle: 0, gear: 0, speed: 0 };
  private cvtRatio: number | undefined;
  rpm = 800; thr = 0; speed = 0; gear = 0;
  private theta = 0;
  map = P0; pBack = P0;
  private limiter = false;
  private valveOpen = 0;
  carX = 0;
  private env = 0; // limiter envelope
  private fadeIn = 0; // output ramps up over the first 60 ms
  private idleLeak = 0;
  private flowMax = 1;
  private kBack = 0;
  private lastFlow = 0;
  volume = 1;
  muted = new Set<Group>();

  constructor(design: SoundDesign, vehicle: VehicleInfo, fs = 48000) {
    this.fs = fs;
    this.d = design;
    this.v = vehicle;
    this.layout = layoutById(design.layout);
    const rnd = new Rand(1234);
    const wb = vehicle.wheelbase || 2.6;
    const engineX = vehicle.engine_x ?? (vehicle.ev ? (vehicle.driven_axle === "front" ? 0.85 : 0.85 + wb) : 0.9);
    if (!vehicle.ev) {
      this.cyl = new Cylinders(design, this.layout, fs, rnd);
      this.plant = buildPlant(design, this.layout, fs, { wheelbase: wb, engineX });
      if (design.induction === "turbo" || design.induction === "twin_turbo") this.turbo = new Turbo(fs, design);
      if (design.induction === "supercharger") this.sc = new Supercharger(fs, design);
      this.block = new EngineBlock(fs, design);
    } else this.ev = new EvDrive(fs, design);
    const n = this.layout.cylinders;
    this.pOpen = new Float64Array(n); this.zPort = new Float64Array(n); this.pIn = new Float64Array(n);
    this.gears = new GearWhine(fs, design, vehicle);
    this.wind = new Wind(fs, vehicle);
    this.pops = new Pops(fs);
    const length = this.plant?.geometry.length ?? 0.85 + wb + 0.95;
    this.geo = { kind: design.listener, distance: design.distance_m, length, frontAxle: 0.85, wheelbase: wb, engineX };
    const ground = design.ground;
    const mk = (g: Group, pos: Vec3) => { const p = new Path(fs, g, pos, BLOCK, ground); this.paths.push(p); return p; };
    if (this.plant) {
      for (const r of this.plant.radiators) {
        if (r.group === "exhaust") this.exPaths.push({ path: mk("exhaust", r.pos), j: r.j, noise: new FlowNoise(fs, 100 + r.j) });
        else { this.inPath ??= mk("intake", r.pos); this.inJ.push(r.j); }
      }
    }
    const longitudinal = vehicle.driven_axle === "rear" && !vehicle.ev;
    this.enginePath = mk("engine", [engineX, 0, 0.6]);
    this.turboPath = mk("turbo", [engineX + 0.2, 0.3, 0.55]);
    this.gearPath = mk("gearbox", vehicle.ev ? [engineX, 0, 0.4] : longitudinal ? [engineX + 0.75, 0, 0.42] : [engineX, -0.35, 0.45]);
    this.tyrePaths = [mk("tyres", [0.85, 0, 0.05]), mk("tyres", [0.85 + wb, 0, 0.05])];
    this.tyres = [new Tyres(fs, vehicle, 11), new Tyres(fs, vehicle, 12)];
    this.windPath = mk("wind", [0.85 + 0.9, -0.85, 1.05]);
    const cabin = design.listener === "cabin";
    for (const p of this.paths) {
      p.body = { x0: 0.3, x1: length - 0.15, y: 0.85, z0: 0.18, z1: 1.25 };
      const underBonnet = p.group === "engine" || p.group === "turbo" || p.group === "intake" || p.group === "gearbox";
      p.setRoom(cabin, underBonnet && design.listener === "engine_bay");
    }
    for (const g of GROUPS) {
      this.groupTap.set(g, new Float32Array(BLOCK));
      this.groupMeter.set(g, { aw: new AWeight(fs), m: new Meter(fs, 0.5) });
    }
    this.total = { aw: new AWeight(fs), m: new Meter(fs, 0.125) };
    const cabinLen = Math.max(1.6, wb * 0.8);
    this.roomL = new CabinRoom(fs, cabinLen); this.roomR = new CabinRoom(fs, cabinLen); this.roomM = new CabinRoom(fs, cabinLen);
    // throttle leak that holds about 0.33 bar at idle, and the back-pressure coefficient of the parts
    if (this.cyl) {
      const Vtot = (design.displacement_l / 1000) * (this.layout.rotary ? 3 : 1);
      const mIdle = 0.85 * (0.33 * P0) / (R_AIR * T0) * Vtot * (vehicle.idle_rpm / 60) / 2;
      this.idleLeak = mIdle / ((0.8 * P0 * 0.685) / Math.sqrt(R_AIR * T0));
      this.flowMax = 0.95 * Vtot * (vehicle.redline_rpm / 60) / 2 * (1 + (this.turbo || this.sc ? design.boost_bar : 0));
      const K = { none: 0.15, straight: 0.6, chambered: 4, turbo: 2.5 }[design.muffler] + (design.cat ? 1.5 : 0) +
        (design.resonator === "inline" ? 0.3 : 0) + (design.headers === "manifold" ? 0.8 : 0.3);
      this.kBack = K / (this.plant!.streams);
    }
    this.rpm = this.target.rpm = vehicle.ev ? 0 : vehicle.idle_rpm;
    this.gears.setGear(0);
  }

  /** Put the car back at the start of the roadside pass (pass-by listener). */
  startPass() { this.carX = Math.max(45, 5 * this.geo.distance); }

  /** New targets from the driver, a bench or a recorded run. */
  setControls(c: Partial<Controls> & { ratio?: number }) {
    Object.assign(this.target, c);
    if (c.ratio !== undefined) this.cvtRatio = c.ratio;
  }

  /** Render ``n`` samples of stereo into ``L`` and ``R`` (full scale = 2 Pa at the listener). */
  process(L: Float32Array, R: Float32Array, n: number = L.length) {
    for (let off = 0; off < n; off += BLOCK) this.blockRun(L, R, off, Math.min(BLOCK, n - off));
  }

  private blockRun(Lout: Float32Array, Rout: Float32Array, off: number, n: number) {
    const fs = this.fs, dt = n / fs, d = this.d, v = this.v;
    const redline = v.redline_rpm;
    // ---------------------------------------------------------------- controls
    const tg = this.target;
    const rps0 = this.rpm / 60;
    this.rpm += (clamp(tg.rpm, 0, redline * 1.08) - this.rpm) * Math.min(1, dt / 0.012);
    this.thr += (clamp(tg.throttle, 0, 1) - this.thr) * Math.min(1, dt / 0.04);
    this.speed += (Math.max(tg.speed, 0) - this.speed) * Math.min(1, dt / 0.1);
    const rps1 = this.rpm / 60;
    const g = Math.round(tg.gear);
    if (g !== this.gear) { this.gears.shift(this.gear > 0 && g > 0 ? 1 : 0.5); this.gear = g; this.gears.setGear(g, this.cvtRatio); }
    else if (d.gearbox === "cvt" && this.cvtRatio !== undefined) this.gears.setGear(g, this.cvtRatio);
    const thr = this.thr;
    let load = thr;
    // ---------------------------------------------------------------- engine state
    if (this.cyl && this.plant) {
      const net = this.plant.net, cyl = this.cyl;
      if (this.rpm >= redline - 20) this.limiter = true; else if (this.rpm < redline - 180) this.limiter = false;
      const fuelCut = thr < 0.03 && this.rpm > v.idle_rpm + 350;
      const prUp = this.turbo ? this.turbo.pr : this.sc ? this.sc.pr : 1;
      const pUp = P0 * prUp;
      const tUp = T0 + (this.turbo ? 22 : this.sc ? (d.sc_type === "roots" ? 45 : 30) : 0) * (prUp - 1) + 4;
      const Vtot = (d.displacement_l / 1000) * (this.layout.rotary ? 3 : 1);
      const eta = this.volEff(this.rpm);
      if (d.fuel === "diesel") this.map = pUp;
      else {
        // filling and emptying of the plenum and runners: dm/dt = throttle flow - engine flow
        const Vm = d.plenum_l / 1000 + this.layout.cylinders * (Math.PI / 4) * (d.runner_d_mm / 1000) ** 2 * (d.runner_mm / 1000);
        const plate = this.plate(thr);
        const At = Math.max(this.throttleArea() * plate, this.idleLeak * Math.pow(Math.max(this.rpm, 300) / v.idle_rpm, 0.7));
        const ns = 8, h = dt / ns, Tm = tUp;
        for (let s = 0; s < ns; s++) {
          const mt = (0.8 * At * pUp) / Math.sqrt(R_AIR * tUp) * psiAir(this.map / pUp);
          const me = eta * (this.map / (R_AIR * Tm)) * Vtot * (this.rpm / 60) / 2;
          this.map += ((R_AIR * Tm) / Math.max(Vm, 1e-4)) * (mt - me) * h;
          this.map = clamp(this.map, 3000, pUp);
        }
        load = clamp(this.map / P0, 0, 1);
      }
      if (d.fuel === "diesel") load = Math.max(thr, this.rpm < v.idle_rpm + 150 ? 0.12 : 0);
      // air and exhaust flows
      const mAir = eta * (this.map / (R_AIR * tUp)) * Vtot * (this.rpm / 60) / 2;
      const flowIn = mAir / (P0 / (R_AIR * T0)); // m³/s at the inlet
      this.lastFlow = flowIn;
      const tTail = Math.max(320, cyl.tExhaust * 0.6);
      const rhoT = P0 / (R_AIR * tTail);
      const Ap = (Math.PI / 4) * (d.pipe_d_mm / 1000) ** 2;
      const vel = (mAir * 1.07) / rhoT / Ap / this.plant.streams;
      const kb = this.kBack * (1 - 0.6 * this.valveOpen);
      this.pBack = P0 + 0.5 * rhoT * vel * vel * kb + (this.turbo ? 0.9 * (this.turbo.pr - 1) * P0 : 0);
      if (this.turbo) this.turbo.update(dt, this.rpm, redline, thr, clamp(flowIn / this.flowMax, 0, 1));
      if (this.sc) this.sc.update(this.rpm, redline, thr);
      cyl.updateExhaustTemp(this.pBack, dt, flowIn / this.flowMax);
      net.flowExhaust = mAir * 1.07;
      net.flowIntake = mAir;
      net.temps.exhaustPort = cyl.tExhaust;
      net.temps.exhaustCool = 3.5;
      net.temps.intakeDown = tUp;
      net.temps.intakeUp = tUp;
      net.temps.pExhaust = this.pBack;
      net.temps.pIntakeDown = this.map;
      net.temps.pIntakeUp = pUp;
      // throttle plates and the exhaust valve
      const plate = d.fuel === "diesel" ? 1 : Math.max(this.plate(thr), 0.004);
      for (const t of this.plant.throttle) net.setArea(t.pipe, t.area * plate);
      const want = d.valve === "open" ? 1 : d.valve === "auto" ? (thr > 0.55 && this.rpm > 0.45 * redline ? 1 : 0) : 0;
      this.valveOpen += (want - this.valveOpen) * Math.min(1, dt / 0.25);
      for (const b of this.plant.bypass) net.setArea(b.pipe, b.area * Math.max(this.valveOpen, 1e-4));
      net.update(n);
      // sources injected into the pipes
      this.qComp.fill(0, 0, n); this.qSc.fill(0, 0, n); this.vent.fill(0, 0, n);
      if (this.turbo) this.turbo.block(this.qComp, this.turboPath.input, this.vent, n, this.turbo.N, flowIn);
      if (this.sc) this.sc.block(this.qSc, this.enginePath.input, n, rps0, rps1, flowIn);
      const comp = this.plant.compressorJ, scJ = d.sc_type === "centrifugal" ? comp : this.plant.scJ;
      const afterfire = d.afterfire === "strong" ? 1 : d.afterfire === "mild" ? 0.45 : 0;
      const ex = this.plant.exPort, inp = this.plant.inPort, nc = this.layout.cylinders;
      const popScale = 0.06 * Math.sqrt(d.displacement_l / this.layout.cylinders / 0.5);
      // ---------------------------------------------------------------- per sample
      for (let i = 0; i < n; i++) {
        const rps = rps0 + (rps1 - rps0) * ((i + 1) / n);
        this.theta += (360 * rps) / fs;
        if (this.theta >= this.layout.cycle) this.theta -= this.layout.cycle;
        net.read();
        for (let c = 0; c < nc; c++) {
          this.pOpen[c] = net.openPressure(ex[c]);
          this.zPort[c] = net.zJ[ex[c]];
          this.pIn[c] = net.pJ[inp[c]];
        }
        cyl.step(this.theta, rps * 60, this.map, this.pOpen, this.zPort, this.pIn, this.pBack, load, fuelCut, this.limiter, afterfire, redline, tUp);
        for (let c = 0; c < nc; c++) { net.q[ex[c]] += cyl.qExh[c]; net.q[inp[c]] += cyl.qInt[c]; }
        if (comp >= 0) net.q[comp] += this.qComp[i];
        if (scJ >= 0) net.q[scJ] += this.qSc[i];
        if (cyl.pops.length) { for (const p of cyl.pops) this.pops.add(this.plant.collector[Math.min(p.bank, this.plant.collector.length - 1)], p.a); cyl.pops.length = 0; }
        this.pops.step(net.q, popScale);
        net.scatter();
        for (const e of this.exPaths) e.path.input[i] += net.rad[e.j];
        if (this.inPath) { let s = 0; for (const j of this.inJ) s += net.rad[j]; this.inPath.input[i] += s; }
        this.exc[i] = cyl.block; this.clk[i] = cyl.clicks;
      }
      // turbulent flow noise at the outlets: rises steeply with the gas velocity (Strouhal-scaled spectrum)
      const At = (Math.PI / 4) * (d.tailpipe_d_mm / 1000) ** 2;
      const uTail = (mAir * 1.07) / rhoT / At / Math.max(this.exPaths.length, 1);
      for (const e of this.exPaths) e.noise.block(e.path.input, n, uTail, d.tailpipe_d_mm / 1000);
      // the turbo's blow-off valve vents next to the engine
      for (let i = 0; i < n; i++) this.turboPath.input[i] += this.vent[i];
      const blk = this.block!;
      for (let i = 0; i < n; i++) this.enginePath.input[i] += blk.run(this.exc[i], this.clk[i], this.rpm);
      const torque = fuelCut ? -0.45 : clamp((load - 0.15) / 0.85, 0, 1) * (thr > 0.02 ? 1 : 0.3) * (this.turbo || this.sc ? 1 : 1);
      if (this.gear > 0) this.gears.block(this.gearPath.input, n, rps0, rps1, torque);
    } else if (this.ev) {
      const lo = thr > 0.02 ? thr : this.speed > 1 ? -0.3 : 0;
      this.ev.block(this.enginePath.input, n, rps0, rps1, lo);
      this.gears.block(this.gearPath.input, n, rps0, rps1, lo);
    }
    if (this.d.tyre_noise) { this.tyres[0].block(this.tyrePaths[0].input, n, this.speed); this.tyres[1].block(this.tyrePaths[1].input, n, this.speed); }
    if (this.d.wind_noise) this.wind.block(this.windPath.input, n, this.speed);
    // ---------------------------------------------------------------- propagation
    if (this.geo.kind === "passby") {
      const span = Math.max(45, 5 * this.geo.distance);
      if (this.speed > 1) { this.carX -= this.speed * dt; if (this.carX < -span) this.carX = span; } else this.carX = 0;
    }
    const pose = listenerPose(this.geo, this.carX);
    const L = this.L, R = this.R;
    L.fill(0, 0, n); R.fill(0, 0, n);
    for (const p of this.paths) {
      const tap = this.groupTap.get(p.group)!;
      if (this.muted.has(p.group)) { p.input.fill(0, 0, n); }
      p.setPose(pose.pos, pose.right, n);
      p.run(L, R, n, tap);
    }
    // meters (A-weighted at the listener) and the cabin
    const cabin = this.geo.kind === "cabin";
    const tot = this.tap;
    tot.fill(0, 0, n);
    for (const [g, tap] of this.groupTap) {
      const gm = this.groupMeter.get(g)!;
      for (let i = 0; i < n; i++) { gm.m.run(gm.aw.run(cabin ? tap[i] * 1.6 : tap[i])); tot[i] += tap[i]; tap[i] = 0; }
    }
    const gain = this.volume / OUT_FULL_SCALE_PA;
    for (let i = 0; i < n; i++) {
      let l = L[i], r = R[i], m = tot[i];
      if (cabin) { l = this.roomL.run(l); r = this.roomR.run(r); m = this.roomM.run(m); }
      this.total.m.run(this.total.aw.run(m));
      if (this.fadeIn < 1) { this.fadeIn = Math.min(1, this.fadeIn + 1 / (0.06 * fs)); l *= this.fadeIn; r *= this.fadeIn; }
      l *= gain; r *= gain;
      // peak limiter: instant attack, 150 ms release, then a soft ceiling
      const a = Math.max(Math.abs(l), Math.abs(r));
      this.env = a > this.env ? a : this.env * 0.99985;
      const gl = this.env > 0.9 ? 0.9 / this.env : 1;
      Lout[off + i] = Math.tanh(l * gl * 1.05) / 1.05;
      Rout[off + i] = Math.tanh(r * gl * 1.05) / 1.05;
    }
  }

  /** Volumetric efficiency: the cam sets where breathing peaks; wilder cams lose low down and gain high up. */
  volEff(rpm: number): number {
    const x = rpm / this.v.redline_rpm;
    const peak = { stock: 0.55, sport: 0.68, race: 0.8 }[this.d.cam] ?? 0.6;
    const width = { stock: 0.75, sport: 0.6, race: 0.48 }[this.d.cam] ?? 0.7;
    return clamp(0.93 - 0.35 * ((x - peak) / width) ** 2, 0.55, 0.98);
  }
  private throttleArea() { const t = this.d.throttle_d_mm / 1000; return (Math.PI / 4) * t * t * (this.d.intake === "itb" ? this.layout.cylinders * 0.6 : 1); }
  /** Pedal to effective throttle-plate area: a progressive pedal map, and a butterfly opens as 1 - cos(angle). */
  private plate(thr: number) { const ang = (Math.pow(thr, 0.7) * Math.PI) / 2; return 1 - Math.cos(ang) * 0.995; }

  telemetry(): Telemetry {
    const groups: Record<string, number> = {};
    for (const [g, m] of this.groupMeter) groups[g] = m.m.db;
    const ev = !!this.ev;
    const rps = this.rpm / 60;
    return {
      rpm: this.rpm,
      map_bar: this.map / 1e5,
      boost_bar: this.turbo ? this.turbo.boost : this.sc ? (this.sc.pr - 1) * 1.0132 : 0,
      egt_c: this.cyl ? this.cyl.tExhaust - 273.15 : 0,
      peak_bar: this.cyl ? this.cyl.peak / 1e5 : 0,
      firing_hz: ev ? 0 : rps * firingOrder(this.layout),
      turbo_krpm: this.turbo ? (this.turbo.N * 60) / 1000 : 0,
      mesh_hz: this.gears.freqs.slice(),
      level_dba: this.total.m.db,
      groups_db: groups,
      valve_open: this.valveOpen,
    };
  }

  /** Air flow into the engine (m³/s at ambient conditions), for checks. */
  get airFlow() { return this.lastFlow; }
}

/** Mass-flow function of an orifice for air (gamma 1.4), downstream / upstream pressure ratio ``r``. */
function psiAir(r: number): number {
  const x = Math.max(Math.min(r, 1), 0.5283);
  return Math.sqrt(7 * (Math.pow(x, 1.4286) - Math.pow(x, 1.7143)));
}
