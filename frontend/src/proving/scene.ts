// The driving view: the track, the car (its own imported geometry when its wheels are assigned) and cameras.
// World axes follow the vehicle model: x, y on the ground, z up; the car's own x axis points forward.
import * as THREE from "three";
import { f32, u32 } from "../api";
import { edgeAt, ghostAt, kerbAt, offsetPoint, ribbon, type TrackGeo } from "./math";

export type CameraMode = "chase" | "cockpit" | "bonnet" | "tv" | "top";
export const CAMERAS: { id: CameraMode; label: string }[] = [
  { id: "chase", label: "Chase" }, { id: "cockpit", label: "Cockpit" }, { id: "bonnet", label: "Bonnet" },
  { id: "tv", label: "Trackside" }, { id: "top", label: "Above" },
];

export interface VehicleGeo {
  name: string; wheelbase: number; track_front: number; track_rear: number; weight_front: number; cg_height: number;
  wheel_radius: number; tyre_width: number; max_steer_deg: number; steering_ratio: number; source_model?: string | null;
}

export interface Frame {
  t: number; x: number; y: number; z: number; psi: number; roll: number; pitch: number; heave: number; bank: number; grade: number;
  s: number; n: number; speed: number; rpm: number; gear: number; req_gear: number; steer: number; swa: number;
  throttle: number; brake: number; clutch: number; ax: number; ay: number; beta: number; r: number;
  wheel_angle: number[]; zu: number[]; tyre_c: number[]; surface: number[]; fz: number[]; slip: number[]; kappa: number[];
  abs: boolean; tc: boolean; limiter: boolean; grind: boolean; stalled: boolean; swtq: number; ffb: number; ffb_clip: number;
  lap: number; lap_time: number | null; lap_valid: boolean; invalid_reason: string; last: number | null; best: number | null;
  delta: number | null; target_v: number; paused: boolean; rt: number; lag: number; incident?: boolean; mistake?: string | null;
}

export interface ModelPart { positions: Float32Array; indices: Uint32Array; color?: string | null; role?: string | null; wheel?: string | null }
const WHEELS = ["fl", "fr", "rl", "rr"] as const;
const WHEEL_ROLES = new Set(["wheel", "tyre", "rim", "brake", "brake_caliper", "hub"]);

function stdMat(color: THREE.ColorRepresentation, rough = 0.8, metal = 0.0) {
  return new THREE.MeshStandardMaterial({ color, roughness: rough, metalness: metal });
}

/** A low-detail stand-in when the vehicle has no imported model with assigned wheels. */
function genericBody(v: VehicleGeo): THREE.Group {
  const g = new THREE.Group();
  const L = v.wheelbase, a = L * (1 - v.weight_front), b = L - a;
  const w = Math.max(v.track_front, v.track_rear) + 0.15, r = v.wheel_radius;
  const len = L + 1.6;
  const body = new THREE.Mesh(new THREE.BoxGeometry(len, w, 0.5), stdMat(0x9aa3ad, 0.45, 0.3));
  body.position.set((a - b) / 2 + 0.05, 0, r + 0.12);
  const cabin = new THREE.Mesh(new THREE.BoxGeometry(L * 0.62, w * 0.86, 0.42), stdMat(0x2a3138, 0.25, 0.1));
  cabin.position.set((a - b) / 2 - 0.25, 0, r + 0.12 + 0.46);
  body.castShadow = cabin.castShadow = true;
  g.add(body, cabin);
  return g;
}

/** The ground grid of a real track (display only), z in decimetres from the track's lowest point. */
function terrainMesh(tr: NonNullable<TrackGeo["terrain"]>, mat: THREE.Material): THREE.Mesh {
  const { x0, y0, dx, nx, ny, z_dm } = tr;
  const pos = new Float32Array(nx * ny * 3), uv = new Float32Array(nx * ny * 2);
  for (let j = 0; j < ny; j++) {
    for (let i = 0; i < nx; i++) {
      const k = j * nx + i;
      pos[3 * k] = x0 + i * dx; pos[3 * k + 1] = y0 + j * dx; pos[3 * k + 2] = z_dm[k] / 10;
      uv[2 * k] = i * dx / 30; uv[2 * k + 1] = j * dx / 30;
    }
  }
  const idx = new Uint32Array((nx - 1) * (ny - 1) * 6);
  let n = 0;
  for (let j = 0; j < ny - 1; j++) {
    for (let i = 0; i < nx - 1; i++) {
      const a = j * nx + i, b = a + 1, c = a + nx, d = c + 1;
      idx[n++] = a; idx[n++] = b; idx[n++] = d; idx[n++] = a; idx[n++] = d; idx[n++] = c;
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  g.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
  g.setIndex(new THREE.BufferAttribute(idx, 1));
  g.computeVertexNormals();
  const m = new THREE.Mesh(g, mat);
  m.receiveShadow = true;
  return m;
}

function tyreMesh(v: VehicleGeo): THREE.Object3D {
  const r = v.wheel_radius, w = v.tyre_width;
  const g = new THREE.Group();
  // the cylinders' axis is y: the axle (spokes in the rim show the wheel turning)
  const tyre = new THREE.Mesh(new THREE.CylinderGeometry(r, r, w, 28, 1), stdMat(0x1b1d1f, 0.95));
  const rim = new THREE.Mesh(new THREE.CylinderGeometry(r * 0.62, r * 0.62, w * 1.02, 5, 1), stdMat(0x8d949b, 0.35, 0.6));
  tyre.castShadow = true;
  g.add(tyre, rim);
  return g;
}

export class DriveScene {
  renderer: THREE.WebGLRenderer;
  scene = new THREE.Scene();
  camera = new THREE.PerspectiveCamera(60, 1, 0.1, 6000);
  mode: CameraMode = "chase";
  car = new THREE.Group(); // at the road surface under the centre of mass, yawed
  body = new THREE.Group(); // sprung mass: heave, roll and pitch about the centre of mass
  wheelPivots: THREE.Group[] = []; // per wheel: position and steer
  wheelSpin: THREE.Group[] = []; // per wheel: spin about the axle
  ghost = new THREE.Group();
  track: TrackGeo | null = null;
  vehicle: VehicleGeo | null = null;
  sun = new THREE.DirectionalLight(0xfff4e6, 2.4);
  private camPos = new THREE.Vector3();
  private camLook = new THREE.Vector3();
  private tvCams: THREE.Vector3[] = [];
  private trackGroup = new THREE.Group();
  private wet = false;

  constructor(canvas: HTMLCanvasElement, quality: "low" | "medium" | "high") {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: quality !== "low", powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, quality === "high" ? 2 : 1.25));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 0.95;
    this.renderer.shadowMap.enabled = quality !== "low";
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.camera.up.set(0, 0, 1);
    this.scene.background = new THREE.Color(0xb9c6cf);
    this.scene.fog = new THREE.Fog(0xb9c6cf, 250, 2200);
    this.scene.add(new THREE.HemisphereLight(0xdfe8ef, 0x47503a, 1.1));
    this.sun.position.set(-60, -40, 90);
    this.sun.castShadow = quality !== "low";
    this.sun.shadow.mapSize.set(quality === "high" ? 2048 : 1024, quality === "high" ? 2048 : 1024);
    const sc = this.sun.shadow.camera;
    sc.left = sc.bottom = -12; sc.right = sc.top = 12; sc.near = 1; sc.far = 300;
    this.scene.add(this.sun, this.sun.target);
    this.car.add(this.body);
    this.scene.add(this.trackGroup, this.car, this.ghost);
    this.ghost.visible = false;
  }

  // ---------------------------------------------------------------- track
  setTrack(t: TrackGeo, weather: string) {
    this.track = t;
    this.wet = ["damp", "wet", "standing_water"].includes(weather);
    const snow = weather === "snow" || weather === "ice";
    this.trackGroup.clear();
    const mesh = (r: ReturnType<typeof ribbon>, mat: THREE.Material, receive = true) => {
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(r.positions, 3));
      g.setAttribute("uv", new THREE.BufferAttribute(r.uv, 2));
      g.setIndex(new THREE.BufferAttribute(r.indices, 1));
      g.computeVertexNormals();
      const m = new THREE.Mesh(g, mat);
      m.receiveShadow = receive;
      this.trackGroup.add(m);
      return m;
    };
    const eL = (i: number) => edgeAt(t, i, 1), eR = (i: number) => edgeAt(t, i, -1);
    const off = (e: (i: number) => number, d: number) => (i: number) => e(i) + d;
    const asphalt = new THREE.MeshStandardMaterial({ color: this.wet ? 0x2c3034 : snow ? 0x7d8389 : 0x464b50, roughness: this.wet ? 0.28 : 0.92,
      metalness: this.wet ? 0.15 : 0, map: noiseTexture(256, this.wet ? 18 : 26) });
    asphalt.map!.wrapS = asphalt.map!.wrapT = THREE.RepeatWrapping;
    mesh(ribbon(t, eR, eL, { vScale: 12 }), asphalt);
    const grass = new THREE.MeshStandardMaterial({ color: snow ? 0xe4e8ec : 0x56683f, roughness: 1, map: noiseTexture(256, 40) });
    grass.map!.wrapS = grass.map!.wrapT = THREE.RepeatWrapping;
    // grass from the kerb line out, 2 cm below the road (as in the vehicle model); with a terrain grid the ground
    // beyond it is the terrain (held 0.35 m below the road within 16 m of the centreline)
    // (the terrain is held there to 16 m from the centreline, so with it the grass ends at 16 m)
    const gdz = t.terrain ? -0.33 : -0.3;
    const gOut = (side: 1 | -1) => (i: number) => t.terrain ? side * Math.max(16, Math.abs(edgeAt(t, i, side)) + 1) : edgeAt(t, i, side) + side * 60;
    mesh(ribbon(t, eL, gOut(1), { dz0: -0.02, dz1: gdz, vScale: 30 }), grass);
    mesh(ribbon(t, gOut(-1), eR, { dz0: gdz, dz1: -0.02, vScale: 30 }), grass);
    if (t.terrain) this.trackGroup.add(terrainMesh(t.terrain, grass));
    // white edge lines
    const line = new THREE.MeshStandardMaterial({ color: 0xe8e8e3, roughness: 0.7 });
    mesh(ribbon(t, off(eL, -0.3), off(eL, -0.15), { dz0: 0.004, dz1: 0.004 }), line);
    mesh(ribbon(t, off(eR, 0.15), off(eR, 0.3), { dz0: 0.004, dz1: 0.004 }), line);
    // kerbs where the track has them (surveyed: red and white blocks of 2 m; by rule: 1.5 m), raised at the outside
    // as in the model
    // the blocks come from a two-texel texture repeated along the distance (uv v in metres), sampled without
    // filtering so each block has a sharp end whatever the station spacing
    const block = t.kerb_map ? 2.0 : 1.5;
    const tex = new THREE.DataTexture(new Uint8Array([158, 26, 20, 255, 217, 217, 209, 255]), 1, 2);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.magFilter = tex.minFilter = THREE.NearestFilter;
    tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(1, 1 / (2 * block));
    tex.needsUpdate = true;
    const kerbMat = new THREE.MeshStandardMaterial({ map: tex, roughness: 0.6 });
    for (const side of [1, -1] as const) {
      const outer = (i: number) => edgeAt(t, i, side) + side * kerbAt(t, i, side);
      const r = ribbon(t, side > 0 ? eL : outer, side > 0 ? outer : eR,
        { dz0: side > 0 ? 0.003 : t.kerb_height, dz1: side > 0 ? t.kerb_height : 0.003, mask: (i) => kerbAt(t, i, side) > 0, vScale: 1 });
      mesh(r, kerbMat);
    }
    // start line
    const i0 = 0, h0 = t.heading[i0];
    const sl = new THREE.Mesh(new THREE.PlaneGeometry(0.6, eL(i0) - eR(i0)), new THREE.MeshStandardMaterial({ color: 0xf2f2ee, roughness: 0.6 }));
    const mid = offsetPoint(t, i0, 0.5 * (eL(i0) + eR(i0)), 0.006);
    sl.position.set(mid[0], mid[1], mid[2]);
    sl.rotation.z = h0;
    sl.receiveShadow = true;
    this.trackGroup.add(sl);
    // ground far away
    let zmin = t.z.reduce((m, v) => Math.min(m, v), Infinity);
    if (t.terrain) zmin = Math.min(zmin, t.terrain.z_dm.reduce((m, v) => Math.min(m, v), Infinity) / 10) - 1;
    const ground = new THREE.Mesh(new THREE.PlaneGeometry(12000, 12000), new THREE.MeshStandardMaterial({ color: snow ? 0xd9dee2 : 0x4d5c39, roughness: 1 }));
    ground.position.set(t.x[0], t.y[0], zmin - 0.6);
    this.trackGroup.add(ground);
    // trackside camera points: every ~220 m, 18 m outside the track, 5 m up
    this.tvCams = [];
    const step = Math.max(1, Math.round(220 / (t.length_m / t.x.length)));
    for (let i = 0; i < t.x.length; i += step) {
      const side = (t.curvature[i] || 0) > 0 ? -1 : 1; // outside of the bend
      const p = offsetPoint(t, i, edgeAt(t, i, side as 1 | -1) + side * 18, 5);
      this.tvCams.push(new THREE.Vector3(...p));
    }
  }

  addBoards(corners: { s_start: number; direction: string }[]) {
    const t = this.track;
    if (!t) return;
    const ds = t.length_m / t.x.length;
    const mat = new THREE.MeshStandardMaterial({ color: 0xeeeeea, roughness: 0.6 });
    const post = new THREE.MeshStandardMaterial({ color: 0x2b2f33, roughness: 0.8 });
    for (const c of corners) {
      for (const d of [150, 100, 50]) {
        let s = c.s_start - d;
        if (t.closed) s = (s + t.length_m) % t.length_m;
        if (s < 0) continue;
        const i = Math.min(t.x.length - 1, Math.round(s / ds));
        const side = c.direction === "left" ? -1 : 1; // outside of the coming bend
        const p = offsetPoint(t, i, edgeAt(t, i, side as 1 | -1) + side * (kerbAt(t, i, side as 1 | -1) + 2.5));
        const b = new THREE.Group();
        const board = new THREE.Mesh(new THREE.BoxGeometry(0.06, 0.7, 0.5 + d / 300), mat);
        board.position.z = 1.0;
        const pole = new THREE.Mesh(new THREE.BoxGeometry(0.06, 0.06, 1.0), post);
        pole.position.z = 0.5;
        b.add(board, pole);
        b.position.set(p[0], p[1], p[2]);
        b.rotation.z = t.heading[i];
        this.trackGroup.add(b);
      }
    }
  }

  // ---------------------------------------------------------------- car
  setCar(v: VehicleGeo, parts: ModelPart[] | null, wheelCentres: Record<string, number[]> | null) {
    this.vehicle = v;
    this.body.clear();
    this.wheelPivots.forEach((p) => this.car.remove(p));
    this.wheelPivots = [];
    this.wheelSpin = [];
    const L = v.wheelbase, a = L * (1 - v.weight_front), b = L - a, r = v.wheel_radius;
    // wheel centres in the car frame (x forward from the centre of mass, y left, z up from the ground)
    const pos: Record<string, THREE.Vector3> = {
      fl: new THREE.Vector3(a, v.track_front / 2, r), fr: new THREE.Vector3(a, -v.track_front / 2, r),
      rl: new THREE.Vector3(-b, v.track_rear / 2, r), rr: new THREE.Vector3(-b, -v.track_rear / 2, r),
    };
    // the imported model: nose at x = 0 pointing to -x, ground at z = 0 (Model workspace placement)
    let toCar: THREE.Matrix4 | null = null;
    if (parts && wheelCentres && wheelCentres.fl && wheelCentres.fr && wheelCentres.rl && wheelCentres.rr) {
      const fc = [(wheelCentres.fl[0] + wheelCentres.fr[0]) / 2, (wheelCentres.fl[1] + wheelCentres.fr[1]) / 2];
      const rc = [(wheelCentres.rl[0] + wheelCentres.rr[0]) / 2, (wheelCentres.rl[1] + wheelCentres.rr[1]) / 2];
      const yaw = Math.atan2(fc[1] - rc[1], fc[0] - rc[0]); // model direction of travel (rear axle to front axle)
      const Lm = Math.hypot(fc[0] - rc[0], fc[1] - rc[1]);
      const k = Lm > 0.5 ? L / Lm : 1; // a model drawn at another scale still fits the vehicle's wheelbase
      const m = new THREE.Matrix4().makeTranslation(a, 0, 0)
        .multiply(new THREE.Matrix4().makeScale(k, k, k))
        .multiply(new THREE.Matrix4().makeRotationZ(-yaw))
        .multiply(new THREE.Matrix4().makeTranslation(-fc[0], -fc[1], 0));
      toCar = m;
    }
    if (toCar && parts) {
      const wheelMeshes: Record<string, THREE.Mesh[]> = { fl: [], fr: [], rl: [], rr: [] };
      const anyAssigned = parts.some((p) => p.wheel && WHEEL_ROLES.has(p.role || ""));
      for (const p of parts) {
        const w = p.wheel && WHEEL_ROLES.has(p.role || "") && p.wheel in wheelMeshes ? p.wheel : null;
        const g = new THREE.BufferGeometry();
        g.setAttribute("position", new THREE.BufferAttribute(p.positions.slice(), 3));
        g.setIndex(new THREE.BufferAttribute(p.indices, 1));
        g.applyMatrix4(toCar);
        g.computeVertexNormals();
        const dark = p.role === "wheel" || p.role === "tyre";
        const mesh = new THREE.Mesh(g, stdMat(p.color || (dark ? 0x1e2124 : 0xa5adb5), 0.5, 0.2));
        mesh.castShadow = true;
        if (w) wheelMeshes[w].push(mesh);
        else this.body.add(mesh);
      }
      // wheel meshes turn about their own centre; without assigned wheels the model's wheels stay on the body
      for (const w of WHEELS) {
        const pivot = new THREE.Group(), spin = new THREE.Group();
        const c = new THREE.Vector3(...(wheelCentres![w] as [number, number, number])).applyMatrix4(toCar);
        pos[w].copy(c);
        pivot.position.copy(c);
        for (const m of wheelMeshes[w]) {
          m.geometry.translate(-c.x, -c.y, -c.z);
          spin.add(m);
        }
        if (!wheelMeshes[w].length && anyAssigned) spin.add(tyreMesh(v));
        pivot.add(spin);
        this.wheelPivots.push(pivot);
        this.wheelSpin.push(spin);
        this.car.add(pivot);
      }
      // the body sits on the sprung mass: move it so it turns about the centre of mass
      this.body.children.forEach((m) => (m as THREE.Mesh).geometry.translate(0, 0, -v.cg_height));
    } else {
      const gb = genericBody(v);
      gb.children.forEach((m) => (m as THREE.Mesh).geometry.translate(0, 0, -v.cg_height));
      this.body.add(gb);
      for (const w of WHEELS) {
        const pivot = new THREE.Group(), spin = new THREE.Group();
        pivot.position.copy(pos[w]);
        spin.add(tyreMesh(v));
        pivot.add(spin);
        this.wheelPivots.push(pivot);
        this.wheelSpin.push(spin);
        this.car.add(pivot);
      }
    }
    this.body.position.set(0, 0, v.cg_height);
    this.basePos = WHEELS.map((w) => pos[w].clone());
    // ghost: a translucent outline of the car's footprint
    this.ghost.clear();
    const gm = new THREE.Mesh(new THREE.BoxGeometry(L + 1.4, Math.max(v.track_front, v.track_rear) + 0.2, 1.2),
      new THREE.MeshBasicMaterial({ color: 0xc9b48f, transparent: true, opacity: 0.28, depthWrite: false }));
    gm.position.set((a - b) / 2, 0, 0.7);
    this.ghost.add(gm);
  }
  private basePos: THREE.Vector3[] = [];

  // ---------------------------------------------------------------- per frame
  update(f: Frame, dt: number, ghost?: { t: number[]; x: number[]; y: number[] } | null) {
    const v = this.vehicle, t = this.track;
    if (!v || !t) return;
    this.car.position.set(f.x, f.y, f.z - f.n * Math.tan(f.bank || 0)); // the banked surface under the car
    // road slope under the car (grade about the lateral axis, bank about the longitudinal) plus the body's own motion
    this.car.rotation.set(0, 0, 0);
    this.car.rotateZ(f.psi);
    this.car.rotateY(-(f.grade || 0));
    this.car.rotateX(-(f.bank || 0));
    this.body.position.set(0, 0, v.cg_height + f.heave);
    this.body.rotation.set(0, 0, 0);
    this.body.rotateY(f.pitch);
    this.body.rotateX(f.roll);
    for (let i = 0; i < 4; i++) {
      const p = this.wheelPivots[i], base = this.basePos[i];
      if (!p || !base) continue;
      p.position.set(base.x, base.y, base.z + (f.zu?.[i] || 0));
      p.rotation.set(0, 0, i < 2 ? f.steer : 0);
      this.wheelSpin[i].rotation.set(0, f.wheel_angle?.[i] || 0, 0);
    }
    // the sun's shadow box follows the car
    this.sun.position.set(f.x - 60, f.y - 40, f.z + 90);
    this.sun.target.position.set(f.x, f.y, f.z);
    // ghost
    if (ghost && f.lap_time != null) {
      const gp = ghostAt(ghost, f.lap_time);
      this.ghost.visible = !!gp;
      if (gp) {
        const i = Math.max(0, Math.min(t.x.length - 1, Math.round(f.s / (t.length_m / t.x.length))));
        this.ghost.position.set(gp.x, gp.y, t.z[i]);
        this.ghost.rotation.set(0, 0, gp.heading);
      }
    } else this.ghost.visible = false;
    this.placeCamera(f, dt);
  }

  private placeCamera(f: Frame, dt: number) {
    const v = this.vehicle!;
    const h = f.psi, c = Math.cos(h), s = Math.sin(h);
    const fwd = (d: number, l: number, z: number) => new THREE.Vector3(f.x + d * c - l * s, f.y + d * s + l * c, f.z + z);
    const L = v.wheelbase, a = L * (1 - v.weight_front);
    let pos: THREE.Vector3, look: THREE.Vector3, fov = 60, smooth = true;
    switch (this.mode) {
      case "cockpit":
        pos = fwd(a - 0.55 * L - 0.25, 0.37, v.cg_height + 0.62 + f.heave);
        look = fwd(a - 0.55 * L + 20, 0.37, v.cg_height + 0.5);
        fov = 68; smooth = false;
        break;
      case "bonnet":
        pos = fwd(a - 0.1, 0, v.cg_height + 0.72 + f.heave);
        look = fwd(a + 20, 0, v.cg_height + 0.3);
        fov = 66; smooth = false;
        break;
      case "tv": {
        let best = this.tvCams[0] || fwd(-30, 15, 6), bd = Infinity;
        for (const p of this.tvCams) {
          const d = (p.x - f.x) ** 2 + (p.y - f.y) ** 2;
          if (d < bd) { bd = d; best = p; }
        }
        pos = best.clone();
        look = new THREE.Vector3(f.x, f.y, f.z + 0.6);
        fov = Math.max(12, Math.min(55, 900 / Math.max(Math.sqrt(bd), 10)));
        smooth = false;
        break;
      }
      case "top":
        pos = fwd(-8, 0, 60);
        look = fwd(6, 0, 0);
        fov = 50;
        break;
      default: {
        // behind along the direction of travel (so a slide is visible), a little lag
        const course = h + (f.speed > 3 ? f.beta : 0) * 0.5;
        const cc = Math.cos(course), ss = Math.sin(course);
        const back = 6.2 + v.wheelbase * 0.6;
        pos = new THREE.Vector3(f.x - back * cc, f.y - back * ss, f.z + 2.3);
        look = new THREE.Vector3(f.x + 4 * Math.cos(h), f.y + 4 * Math.sin(h), f.z + 0.9);
      }
    }
    if (smooth && this.camPos.lengthSq() > 0) {
      const k = 1 - Math.exp(-dt * 9);
      this.camPos.lerp(pos, k);
      this.camLook.lerp(look, Math.min(1, k * 1.6));
    } else {
      this.camPos.copy(pos);
      this.camLook.copy(look);
    }
    this.camera.position.copy(this.camPos);
    this.camera.lookAt(this.camLook);
    if (Math.abs(this.camera.fov - fov) > 0.01) {
      this.camera.fov = fov;
      this.camera.updateProjectionMatrix();
    }
  }

  setCamera(m: CameraMode) {
    this.mode = m;
    this.camPos.set(0, 0, 0);
  }

  resize(w: number, h: number) {
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / Math.max(h, 1);
    this.camera.updateProjectionMatrix();
  }

  render() {
    this.renderer.render(this.scene, this.camera);
  }

  dispose() {
    this.scene.traverse((o) => {
      const m = o as THREE.Mesh;
      if (m.geometry) m.geometry.dispose();
      const mat = m.material as THREE.Material | THREE.Material[] | undefined;
      if (Array.isArray(mat)) mat.forEach((x) => x.dispose());
      else if (mat) {
        (mat as THREE.MeshStandardMaterial).map?.dispose();
        mat.dispose();
      }
    });
    this.renderer.dispose();
  }
}

/** A grey noise texture (asphalt and grass grain), so surfaces show speed and distance. */
function noiseTexture(size: number, amp: number): THREE.Texture {
  const c = document.createElement("canvas");
  c.width = c.height = size;
  const g = c.getContext("2d")!;
  const img = g.createImageData(size, size);
  let seed = 7;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  for (let i = 0; i < size * size; i++) {
    const v = 200 + (rnd() - 0.5) * amp * 2;
    img.data.set([v, v, v, 255], 4 * i);
  }
  g.putImageData(img, 0, 0);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 4;
  return t;
}

/** Model parts and wheel centres for the driving view, from the model's geometry and its wheel assignment (or,
 *  when no wheels are assigned, the wheels found by shape). */
export async function loadCarModel(get: <T>(p: string) => Promise<T>, mid: string): Promise<{ parts: ModelPart[]; centres: Record<string, number[]> | null; note: string }> {
  type Comp = { positions: string; indices: string; color?: string | null; role?: string | null; wheel?: string | null; visible?: boolean };
  const geo = await get<{ components: Comp[] }>(`/models/${mid}/geometry?max_faces=60000`);
  const parts: ModelPart[] = geo.components.filter((c) => c.visible !== false && c.role !== "ground")
    .map((c) => ({ positions: f32(c.positions), indices: u32(c.indices), color: c.color, role: c.role, wheel: c.wheel }));
  const centres: Record<string, number[]> = {};
  for (const w of WHEELS) {
    const ps = parts.filter((p) => p.wheel === w && (p.role === "wheel" || p.role === "tyre"));
    if (!ps.length) continue;
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (const p of ps) for (let k = 0; k < p.positions.length; k += 3) for (let d = 0; d < 3; d++) {
      lo[d] = Math.min(lo[d], p.positions[k + d]); hi[d] = Math.max(hi[d], p.positions[k + d]);
    }
    centres[w] = lo.map((x, d) => (x + hi[d]) / 2);
  }
  if (Object.keys(centres).length === 4) return { parts, centres, note: "" };
  try {
    const found = await get<{ found: boolean; wheels: { pos: string; center: number[] }[] }>(`/models/${mid}/wheels`);
    if (found.found) {
      for (const w of found.wheels) if (WHEELS.includes(w.pos as (typeof WHEELS)[number])) centres[w.pos] = w.center;
      if (Object.keys(centres).length === 4) {
        return { parts, centres, note: "Wheels found by shape; assign them in the Model workspace so they steer and turn." };
      }
    }
  } catch { /* no wheels found */ }
  return { parts, centres: null, note: "The model's wheels could not be located: showing a stand-in body. Assign the wheels in the Model workspace." };
}
