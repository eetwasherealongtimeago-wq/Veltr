// Imperative Three.js viewport. Vehicle frame: x rearward, y to the driver's right, z up (right-handed).
// Renders on demand; continuous rendering only while something animates.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { colorize, type MapSpec } from "../viz/colormaps";
import { gridIsolines, meshIsolines } from "../viz/contours";

export type Quality = "low" | "medium" | "high";
export type ViewPreset = "iso" | "front" | "rear" | "left" | "right" | "top" | "bottom";

export interface MeshData {
  id: string; // unique key (model:component or part index)
  name: string;
  positions: Float32Array;
  indices: Uint32Array;
  role?: string | null;
  color?: string | null;
  visible?: boolean;
  scalars?: Record<string, Float32Array>;
  vectors?: Record<string, Float32Array>;
  matrix?: THREE.Matrix4;
}

export interface PickHit {
  point: THREE.Vector3;
  meshId: string;
  meshName: string;
  value?: number;
  normal?: THREE.Vector3;
}

const CLAY = new THREE.Color("#c4b08c");
const ROLE_COLORS: Record<string, string> = { wheel: "#3e4247", tyre: "#3e4247", glass: "#6f8796", ground: "#555b62" };
const SELECT = new THREE.Color("#e9d6b0");

function srgbToLinear(c: number) {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

interface SurfaceEntry {
  mesh: THREE.Mesh;
  base: Float32Array;
  data: MeshData;
  edges?: THREE.LineSegments;
}

export class ViewportScene {
  renderer: THREE.WebGLRenderer;
  scene = new THREE.Scene();
  camera: THREE.PerspectiveCamera;
  controls: OrbitControls;
  private canvas: HTMLCanvasElement;
  /** Current display quality (read by overlays). */
  quality: Quality = "medium";
  private needsRender = true;
  private raf = 0;
  private disposed = false;
  private timer = new THREE.Timer();
  private envTex: THREE.Texture | null = null;

  private models = new THREE.Group();
  private results = new THREE.Group();
  private flow = new THREE.Group();
  private helpers = new THREE.Group();
  private markers = new THREE.Group();
  private pins = new THREE.Group(); // points that belong to the setup (fixed joints, remote-force points)
  private guides = new THREE.Group();
  private surfaces = new Map<string, SurfaceEntry>();
  private ground: THREE.Mesh;
  private grid: THREE.LineSegments | null = null;
  private key: THREE.DirectionalLight;
  private clipPlane = new THREE.Plane(new THREE.Vector3(1, 0, 0), 0);
  private clipping = false;
  private opacity = 1;
  private showEdges = true;
  private selected = new Set<string>();

  // animation state
  private particles: { points: THREE.Points; lines: Float32Array; offsets: Uint32Array; speed: Float32Array; t: Float32Array; line: Uint32Array; rate: number } | null = null;
  private deform: { vector: string; scale: number; animate: boolean; phase: number } | null = null;
  onCameraChange?: () => void;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true, alpha: false });
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.NoToneMapping; // keep colour-map colours exact
    this.renderer.localClippingEnabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    this.renderer.setClearColor(new THREE.Color("#1d2126"));

    THREE.Object3D.DEFAULT_UP.set(0, 0, 1);
    this.camera = new THREE.PerspectiveCamera(35, 1, 0.01, 1000);
    this.camera.up.set(0, 0, 1);
    this.camera.position.set(-6, -5, 3);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.12;
    this.controls.screenSpacePanning = true;
    this.controls.addEventListener("change", () => {
      this.needsRender = true;
      this.onCameraChange?.();
    });

    // lights: soft sky/ground fill, a key light with shadows, a cool rim. No tone mapping is applied, so the
    // total irradiance on a lit face is kept near 1 (direct lights act as intensity/pi on a diffuse surface):
    // a face turned to the key light then shows the legend's colour instead of a washed-out one. Measured: a
    // #a9adb1 surface facing the key light renders at about #a8a8a8.
    this.scene.add(new THREE.HemisphereLight("#e6ebf0", "#2a2723", 1.2));
    this.key = new THREE.DirectionalLight("#fff6ea", 1.9);
    this.key.castShadow = true;
    this.key.shadow.mapSize.set(2048, 2048);
    this.key.shadow.bias = -0.0004;
    this.key.shadow.normalBias = 0.02;
    this.scene.add(this.key, this.key.target);
    const rim = new THREE.DirectionalLight("#c9d8ea", 0.5);
    rim.position.set(6, 4, 3);
    this.scene.add(rim);

    this.ground = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.ShadowMaterial({ opacity: 0.32, color: "#000000" }));
    this.ground.receiveShadow = true;
    this.helpers.add(this.ground);
    this.scene.add(this.models, this.results, this.flow, this.helpers, this.markers, this.pins, this.guides);
    this.setQuality("medium");
    this.loop();
  }

  // ------------------------------------------------------------------ lifecycle
  resize(w: number, h: number) {
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / Math.max(h, 1);
    this.camera.updateProjectionMatrix();
    this.needsRender = true;
  }

  dispose() {
    this.disposed = true;
    cancelAnimationFrame(this.raf);
    this.controls.dispose();
    this.clearGroup(this.models);
    this.clearGroup(this.results);
    this.clearGroup(this.flow);
    this.clearGroup(this.markers);
    this.clearGroup(this.pins);
    this.clearGroup(this.guides);
    this.envTex?.dispose();
    this.renderer.dispose();
  }

  invalidate() {
    this.needsRender = true;
  }

  private loop = () => {
    if (this.disposed) return;
    this.raf = requestAnimationFrame(this.loop);
    this.timer.update();
    const dt = Math.min(this.timer.getDelta(), 0.1);
    const changed = this.controls.update();
    let animating = false;
    if (this.particles) {
      this.stepParticles(dt);
      animating = true;
    }
    if (this.deform?.animate) {
      this.deform.phase += dt * 2 * Math.PI * 0.8;
      this.applyDeformation();
      animating = true;
    }
    if (changed || animating || this.needsRender) {
      this.renderer.render(this.scene, this.camera);
      this.needsRender = false;
    }
  };

  setQuality(q: Quality) {
    this.quality = q;
    const dpr = window.devicePixelRatio || 1;
    this.renderer.setPixelRatio(q === "low" ? 1 : q === "medium" ? Math.min(dpr, 1.5) : Math.min(dpr, 2));
    this.renderer.shadowMap.enabled = q !== "low";
    this.key.shadow.mapSize.set(q === "high" ? 4096 : 2048, q === "high" ? 4096 : 2048);
    this.key.shadow.map?.dispose();
    (this.key.shadow as any).map = null;
    if (q !== "low" && !this.envTex) {
      const pmrem = new THREE.PMREMGenerator(this.renderer);
      this.envTex = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
      pmrem.dispose();
    }
    // The environment map goes on each material, not scene.environment: three.js ignores a material's
    // envMapIntensity for scene.environment, and the room map at full strength doubles every surface's brightness.
    this.scene.environment = null;
    this.scene.traverse((o) => {
      const m = (o as THREE.Mesh).material as THREE.Material | undefined;
      if (!m) return;
      if ((m as THREE.MeshStandardMaterial).isMeshStandardMaterial) (m as THREE.MeshStandardMaterial).envMap = q === "low" ? null : this.envTex;
      m.needsUpdate = true;
    });
    this.showEdges = q !== "low";
    for (const s of this.surfaces.values()) if (s.edges) s.edges.visible = this.showEdges && s.mesh.visible;
    const size = this.canvas.parentElement?.getBoundingClientRect();
    if (size) this.resize(size.width, size.height);
    this.needsRender = true;
  }

  // ------------------------------------------------------------------ geometry
  private clearGroup(g: THREE.Group) {
    for (const o of [...g.children]) {
      o.traverse((c) => {
        const m = c as THREE.Mesh;
        m.geometry?.dispose();
        const mat = m.material as THREE.Material | THREE.Material[] | undefined;
        if (Array.isArray(mat)) mat.forEach((x) => x.dispose());
        else mat?.dispose();
      });
      g.remove(o);
    }
  }

  private makeMaterial(color: THREE.Color, vertexColors: boolean) {
    const m = new THREE.MeshStandardMaterial({
      color: vertexColors ? new THREE.Color("#ffffff") : color,
      roughness: vertexColors ? 0.85 : 0.78,
      metalness: 0,
      envMap: this.quality === "low" ? null : this.envTex,
      envMapIntensity: vertexColors ? 0.09 : 0.15,
      vertexColors,
      side: THREE.DoubleSide,
      polygonOffset: true,
      polygonOffsetFactor: 1,
      polygonOffsetUnits: 1,
    });
    m.toneMapped = false;
    this.applyClip(m);
    return m;
  }

  private applyClip(m: THREE.Material) {
    m.clippingPlanes = this.clipping ? [this.clipPlane] : null;
    m.transparent = this.opacity < 1;
    m.opacity = this.opacity;
    m.depthWrite = this.opacity >= 1;
    m.needsUpdate = true;
  }

  /** Replace all displayed meshes in a layer ("models" = clay geometry, "results" = coloured result surfaces). */
  setMeshes(layer: "models" | "results", meshes: MeshData[]) {
    const group = layer === "models" ? this.models : this.results;
    this.clearGroup(group);
    for (const [k, s] of this.surfaces) if (s.mesh.parent === null || s.mesh.parent === group) this.surfaces.delete(k);
    for (const d of meshes) {
      const geo = new THREE.BufferGeometry();
      const pos = new Float32Array(d.positions);
      geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
      geo.setIndex(new THREE.BufferAttribute(d.indices, 1));
      geo.computeVertexNormals();
      const isResult = layer === "results";
      if (isResult) geo.setAttribute("color", new THREE.BufferAttribute(new Float32Array(pos.length).fill(0.75), 3));
      const color = new THREE.Color(d.color || ROLE_COLORS[d.role || ""] || CLAY);
      const mesh = new THREE.Mesh(geo, this.makeMaterial(color, isResult));
      mesh.name = d.name;
      mesh.userData = { id: d.id, baseColor: color };
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      mesh.visible = d.visible !== false;
      if (d.matrix) {
        mesh.matrixAutoUpdate = false;
        mesh.matrix.copy(d.matrix);
      }
      group.add(mesh);
      const entry: SurfaceEntry = { mesh, base: pos.slice(), data: d };
      if (d.indices.length / 3 < 400_000) {
        const edges = new THREE.LineSegments(
          new THREE.EdgesGeometry(geo, 35),
          new THREE.LineBasicMaterial({ color: "#1d2126", transparent: true, opacity: 0.45 }),
        );
        edges.visible = this.showEdges && mesh.visible;
        edges.raycast = () => {};
        mesh.add(edges);
        entry.edges = edges;
      }
      this.surfaces.set(d.id, entry);
    }
    this.updateGround();
    this.needsRender = true;
  }

  setVisible(id: string, visible: boolean) {
    const s = this.surfaces.get(id);
    if (!s) return;
    s.mesh.visible = visible;
    if (s.edges) s.edges.visible = visible && this.showEdges;
    this.needsRender = true;
  }

  setLayerVisible(layer: "models" | "results" | "flow", v: boolean) {
    ({ models: this.models, results: this.results, flow: this.flow })[layer].visible = v;
    this.needsRender = true;
  }

  setSelected(ids: string[]) {
    this.selected = new Set(ids);
    for (const [id, s] of this.surfaces) {
      const m = s.mesh.material as THREE.MeshStandardMaterial;
      if (m.vertexColors) continue;
      m.emissive = this.selected.has(id) ? SELECT.clone().multiplyScalar(0.22) : new THREE.Color(0);
    }
    this.needsRender = true;
  }

  /** Colour result surfaces by a scalar field (null = clay). */
  setField(name: string | null, spec: MapSpec | null) {
    for (const s of this.surfaces.values()) {
      if (s.mesh.parent !== this.results) continue;
      const geo = s.mesh.geometry;
      const col = geo.getAttribute("color") as THREE.BufferAttribute;
      const arr = col.array as Float32Array;
      const vals = name ? s.data.scalars?.[name] : undefined;
      if (!vals || !spec) {
        const c = CLAY;
        for (let i = 0; i < arr.length; i += 3) {
          arr[i] = srgbToLinear(c.r);
          arr[i + 1] = srgbToLinear(c.g);
          arr[i + 2] = srgbToLinear(c.b);
        }
        s.mesh.userData.values = undefined;
      } else {
        colorize(vals, spec, arr);
        for (let i = 0; i < arr.length; i++) arr[i] = srgbToLinear(arr[i]);
        s.mesh.userData.values = vals;
      }
      col.needsUpdate = true;
    }
    this.needsRender = true;
  }

  /** Deform result surfaces by a vector field (displacement or mode shape); scale in model units per unit vector. */
  setDeformation(vector: string | null, scale = 1, animate = false) {
    this.deform = vector ? { vector, scale, animate, phase: Math.PI / 2 } : null;
    this.applyDeformation();
  }

  private applyDeformation() {
    for (const s of this.surfaces.values()) {
      if (s.mesh.parent !== this.results) continue;
      const pos = s.mesh.geometry.getAttribute("position") as THREE.BufferAttribute;
      const arr = pos.array as Float32Array;
      const v = this.deform ? s.data.vectors?.[this.deform.vector] : undefined;
      if (!v || !this.deform) {
        arr.set(s.base);
      } else {
        const k = this.deform.scale * (this.deform.animate ? Math.sin(this.deform.phase) : 1);
        for (let i = 0; i < arr.length; i++) arr[i] = s.base[i] + k * v[i];
      }
      pos.needsUpdate = true;
      s.mesh.geometry.computeVertexNormals();
      s.mesh.geometry.computeBoundingSphere();
      s.mesh.geometry.computeBoundingBox();
    }
    this.needsRender = true;
  }

  setOpacity(a: number) {
    this.opacity = a;
    for (const s of this.surfaces.values()) this.applyClip(s.mesh.material as THREE.Material);
    this.needsRender = true;
  }

  /** Section cut: keep the side of the plane where (p - point) . normal <= 0. */
  setSection(axis: 0 | 1 | 2 | null, position = 0, flip = false) {
    this.clipping = axis !== null;
    if (axis !== null) {
      const n = new THREE.Vector3(axis === 0 ? 1 : 0, axis === 1 ? 1 : 0, axis === 2 ? 1 : 0).multiplyScalar(flip ? -1 : 1);
      this.clipPlane.set(n.clone().negate(), flip ? -position : position);
    }
    for (const s of this.surfaces.values()) this.applyClip(s.mesh.material as THREE.Material);
    this.needsRender = true;
  }

  // ------------------------------------------------------------------ flow visualisation
  clearFlow() {
    this.clearGroup(this.flow);
    this.particles = null;
    this.needsRender = true;
  }

  /** Coloured slice plane. corner: world position of node (0,0); du/dv: world step per cell; values (n0 x n1, row-major i0*n1+i1). */
  setSlice(corner: THREE.Vector3, du: THREE.Vector3, dv: THREE.Vector3, n0: number, n1: number, values: Float32Array, spec: MapSpec, matrix?: THREE.Matrix4) {
    this.clearFlowKind("slice");
    const rgb = new Float32Array(n0 * n1 * 3);
    colorize(values, spec, rgb);
    const tex = new Uint8Array(n0 * n1 * 4);
    for (let i0 = 0; i0 < n0; i0++)
      for (let i1 = 0; i1 < n1; i1++) {
        const src = i0 * n1 + i1;
        const dst = (i1 * n0 + i0) * 4;
        const ok = Number.isFinite(values[src]);
        tex[dst] = rgb[src * 3] * 255;
        tex[dst + 1] = rgb[src * 3 + 1] * 255;
        tex[dst + 2] = rgb[src * 3 + 2] * 255;
        tex[dst + 3] = ok ? 235 : 0;
      }
    const t = new THREE.DataTexture(tex, n0, n1, THREE.RGBAFormat);
    t.colorSpace = THREE.SRGBColorSpace;
    t.magFilter = THREE.LinearFilter;
    t.minFilter = THREE.LinearFilter;
    t.needsUpdate = true;
    const a = corner.clone();
    const b = corner.clone().addScaledVector(du, n0 - 1);
    const c = b.clone().addScaledVector(dv, n1 - 1);
    const d = corner.clone().addScaledVector(dv, n1 - 1);
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array([...a.toArray(), ...b.toArray(), ...c.toArray(), ...d.toArray()]), 3));
    const u0 = 0.5 / n0, u1 = 1 - 0.5 / n0, v0 = 0.5 / n1, v1 = 1 - 0.5 / n1;
    geo.setAttribute("uv", new THREE.BufferAttribute(new Float32Array([u0, v0, u1, v0, u1, v1, u0, v1]), 2));
    geo.setIndex([0, 1, 2, 0, 2, 3]);
    const mat = new THREE.MeshBasicMaterial({ map: t, transparent: true, side: THREE.DoubleSide, depthWrite: false });
    mat.toneMapped = false;
    const mesh = new THREE.Mesh(geo, mat);
    mesh.userData = { kind: "slice", values, n0, n1, corner, du, dv };
    if (matrix) {
      mesh.matrixAutoUpdate = false;
      mesh.matrix.copy(matrix);
    }
    mesh.renderOrder = 2;
    this.flow.add(mesh);
    this.needsRender = true;
  }

  /**
   * Contour lines (isolines) of a scalar field on the result surfaces, at ``levels``; null or no levels removes them.
   * The lines sit a hair off the surface along its normals so the coloured surface does not hide them.
   */
  setSurfaceContours(name: string | null, levels: number[]) {
    for (const s of this.surfaces.values()) {
      for (const c of [...s.mesh.children]) if (c.userData.kind === "contours") {
        (c as THREE.LineSegments).geometry.dispose();
        ((c as THREE.LineSegments).material as THREE.Material).dispose();
        s.mesh.remove(c);
      }
      const vals = name ? s.data.scalars?.[name] : undefined;
      if (s.mesh.parent !== this.results || !vals || !levels.length) continue;
      const geo = s.mesh.geometry;
      geo.computeBoundingSphere();
      const off = 0.0025 * (geo.boundingSphere?.radius || 1);
      const pos = (geo.getAttribute("position") as THREE.BufferAttribute).array as Float32Array;
      const nrm = (geo.getAttribute("normal") as THREE.BufferAttribute).array as Float32Array;
      const seg = meshIsolines(pos, s.data.indices, vals, levels, nrm, off);
      if (!seg.length) continue;
      const lg = new THREE.BufferGeometry();
      lg.setAttribute("position", new THREE.BufferAttribute(seg, 3));
      const lines = new THREE.LineSegments(lg, new THREE.LineBasicMaterial({ color: "#0e1114", transparent: true, opacity: 0.8 }));
      lines.userData.kind = "contours";
      lines.raycast = () => {};
      s.mesh.add(lines);
    }
    this.needsRender = true;
  }

  /** Contour lines of the slice's values at ``levels`` (drawn on the slice plane); no levels removes them. */
  setSliceContours(levels: number[]) {
    const sl = this.flow.children.find((o) => o.userData.kind === "slice") as THREE.Mesh | undefined;
    if (!sl) return;
    for (const c of [...sl.children]) {
      (c as THREE.LineSegments).geometry.dispose();
      ((c as THREE.LineSegments).material as THREE.Material).dispose();
      sl.remove(c);
    }
    const { values, n0, n1, corner, du, dv } = sl.userData as { values: Float32Array; n0: number; n1: number; corner: THREE.Vector3; du: THREE.Vector3; dv: THREE.Vector3 };
    if (levels.length) {
      const uv = gridIsolines(values, n0, n1, levels);
      const p = new Float32Array((uv.length / 2) * 3);
      for (let i = 0, k = 0; i < uv.length; i += 2, k += 3) {
        p[k] = corner.x + du.x * uv[i] + dv.x * uv[i + 1];
        p[k + 1] = corner.y + du.y * uv[i] + dv.y * uv[i + 1];
        p[k + 2] = corner.z + du.z * uv[i] + dv.z * uv[i + 1];
      }
      const lg = new THREE.BufferGeometry();
      lg.setAttribute("position", new THREE.BufferAttribute(p, 3));
      const lines = new THREE.LineSegments(lg, new THREE.LineBasicMaterial({ color: "#0e1114", transparent: true, opacity: 0.85, depthWrite: false }));
      lines.renderOrder = 4;
      lines.raycast = () => {};
      sl.add(lines);  // the slice's own matrix places it
    }
    this.needsRender = true;
  }

  /** Remove the flow objects of one kind ("slice", "lines", "particles", "arrows"). */
  clearFlowKind(kind: string) {
    for (const o of [...this.flow.children]) if (o.userData.kind === kind) {
      o.traverse((c) => {
        const m = c as THREE.Mesh;
        m.geometry?.dispose();
        const mat = m.material as THREE.MeshBasicMaterial | undefined;
        mat?.map?.dispose();
        mat?.dispose();
      });
      this.flow.remove(o);
    }
    if (kind === "particles") this.particles = null;
    this.needsRender = true;
  }

  /**
   * Velocity arrows (vector glyphs), one instanced mesh. Each arrow is centred on its point and points along the
   * local velocity; its length grows with the speed, reaching ``length`` at the top of the colour scale. The colour
   * is the speed on ``spec``, or a single neutral colour when ``spec`` is null (arrows over a speed slice).
   */
  setArrows(points: Float32Array, vectors: Float32Array, speed: Float32Array, spec: MapSpec | null, length: number, matrix?: THREE.Matrix4) {
    this.clearFlowKind("arrows");
    const n = speed.length;
    if (!n || !(length > 0)) return;
    const shaft = new THREE.CylinderGeometry(0.045, 0.045, 0.62, 6, 1, true).translate(0, 0.31 - 0.5, 0);
    const head = new THREE.ConeGeometry(0.14, 0.38, 8).translate(0, 0.62 + 0.19 - 0.5, 0);
    const geo = mergeGeometries([shaft.toNonIndexed(), head.toNonIndexed()])!;
    shaft.dispose(); head.dispose();
    const mat = new THREE.MeshBasicMaterial({ color: 0xffffff });
    mat.toneMapped = false;
    const mesh = new THREE.InstancedMesh(geo, mat, n);
    const top = spec ? Math.max(spec.max, 1e-6) : Math.max(...Array.from(speed), 1e-6);
    const rgb = new Float32Array(n * 3);
    if (spec) colorize(speed, spec, rgb);
    const up = new THREE.Vector3(0, 1, 0), dir = new THREE.Vector3(), q = new THREE.Quaternion(), p = new THREE.Vector3(), sc = new THREE.Vector3();
    const m4 = new THREE.Matrix4(), col = new THREE.Color();
    const neutral = new THREE.Color("#eef0f2");
    for (let i = 0; i < n; i++) {
      dir.set(vectors[i * 3], vectors[i * 3 + 1], vectors[i * 3 + 2]);
      const mag = dir.length();
      if (mag > 1e-9) dir.multiplyScalar(1 / mag); else dir.copy(up);
      q.setFromUnitVectors(up, dir);
      const r = Math.min(Math.max(mag / top, 0.12), 1.15);
      const L = length * r, W = length * (0.45 + 0.55 * Math.min(r, 1));
      sc.set(W, L, W);
      p.set(points[i * 3], points[i * 3 + 1], points[i * 3 + 2]);
      mesh.setMatrixAt(i, m4.compose(p, q, sc));
      if (spec) col.setRGB(srgbToLinear(rgb[i * 3]), srgbToLinear(rgb[i * 3 + 1]), srgbToLinear(rgb[i * 3 + 2]));
      else col.copy(neutral);
      mesh.setColorAt(i, col);
    }
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    mesh.userData.kind = "arrows";
    mesh.frustumCulled = false;
    if (matrix) {
      mesh.matrixAutoUpdate = false;
      mesh.matrix.copy(matrix);
    }
    mesh.renderOrder = 3;
    this.flow.add(mesh);
    this.needsRender = true;
  }

  /** Streamlines as coloured polylines, optionally with particles moving along them. */
  setStreamlines(points: Float32Array, speed: Float32Array, offsets: Uint32Array, spec: MapSpec, particles: boolean, matrix?: THREE.Matrix4,
    opts: { perLine?: number; rate?: number; size?: number } = {}) {
    for (const o of [...this.flow.children]) if (o.userData.kind === "lines" || o.userData.kind === "particles") {
      (o as THREE.LineSegments).geometry.dispose();
      ((o as THREE.LineSegments).material as THREE.Material).dispose();
      this.flow.remove(o);
    }
    this.particles = null;
    const nLines = offsets.length - 1;
    let nSeg = 0;
    for (let l = 0; l < nLines; l++) nSeg += Math.max(offsets[l + 1] - offsets[l] - 1, 0);
    const pos = new Float32Array(nSeg * 6);
    const col = new Float32Array(nSeg * 6);
    const rgb = new Float32Array(speed.length * 3);
    colorize(speed, spec, rgb);
    let k = 0;
    for (let l = 0; l < nLines; l++)
      for (let i = offsets[l]; i < offsets[l + 1] - 1; i++) {
        for (const j of [i, i + 1]) {
          pos.set(points.subarray(j * 3, j * 3 + 3), k * 3);
          col[k * 3] = srgbToLinear(rgb[j * 3]);
          col[k * 3 + 1] = srgbToLinear(rgb[j * 3 + 1]);
          col[k * 3 + 2] = srgbToLinear(rgb[j * 3 + 2]);
          k++;
        }
      }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    geo.setAttribute("color", new THREE.BufferAttribute(col, 3));
    const mat = new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: particles ? 0.45 : 0.9 });
    mat.toneMapped = false;
    const lines = new THREE.LineSegments(geo, mat);
    lines.userData.kind = "lines";
    if (matrix) {
      lines.matrixAutoUpdate = false;
      lines.matrix.copy(matrix);
    }
    this.flow.add(lines);

    if (particles && nLines > 0) {
      const per = Math.max(1, Math.round(opts.perLine ?? 6));
      const n = nLines * per;
      const ppos = new Float32Array(n * 3);
      const pcol = new Float32Array(n * 3).fill(0.95);
      const t = new Float32Array(n);
      const line = new Uint32Array(n);
      for (let l = 0; l < nLines; l++)
        for (let p = 0; p < per; p++) {
          t[l * per + p] = (p + Math.random() * 0.5) / per;
          line[l * per + p] = l;
        }
      const pg = new THREE.BufferGeometry();
      pg.setAttribute("position", new THREE.BufferAttribute(ppos, 3));
      pg.setAttribute("color", new THREE.BufferAttribute(pcol, 3));
      const pm = new THREE.PointsMaterial({ size: opts.size ?? 3, sizeAttenuation: false, vertexColors: true, transparent: true, opacity: 0.95 });
      pm.toneMapped = false;
      const pts = new THREE.Points(pg, pm);
      pts.userData.kind = "particles";
      if (matrix) {
        pts.matrixAutoUpdate = false;
        pts.matrix.copy(matrix);
      }
      this.flow.add(pts);
      // particles advance at the local speed (|u| / U along lines stepped evenly), so their motion is the flow's in slow motion
      this.particles = { points: pts, lines: points, offsets, speed: speed.slice(), t, line, rate: 0.12 * (opts.rate ?? 1) };
    }
    this.needsRender = true;
  }

  private stepParticles(dt: number) {
    const P = this.particles!;
    const pos = P.points.geometry.getAttribute("position") as THREE.BufferAttribute;
    const arr = pos.array as Float32Array;
    for (let i = 0; i < P.t.length; i++) {
      const l = P.line[i];
      const a = P.offsets[l], b = P.offsets[l + 1];
      const n = b - a;
      if (n < 2) continue;
      const fi = P.t[i] * (n - 1);
      const j = Math.min(Math.floor(fi), n - 2);
      const f = fi - j;
      const s0 = P.speed[a + j], s = Number.isFinite(s0) ? s0 : 0.2;
      P.t[i] += (dt * P.rate * Math.max(s, 0.05) * 40) / n;
      if (P.t[i] >= 1) P.t[i] -= 1;
      const p0 = (a + j) * 3, p1 = (a + j + 1) * 3;
      arr[i * 3] = P.lines[p0] + (P.lines[p1] - P.lines[p0]) * f;
      arr[i * 3 + 1] = P.lines[p0 + 1] + (P.lines[p1 + 1] - P.lines[p0 + 1]) * f;
      arr[i * 3 + 2] = P.lines[p0 + 2] + (P.lines[p1 + 2] - P.lines[p0 + 2]) * f;
    }
    pos.needsUpdate = true;
  }

  // ------------------------------------------------------------------ ground, camera
  bounds(): THREE.Box3 {
    const box = new THREE.Box3();
    for (const g of [this.models, this.results]) {
      g.updateMatrixWorld(true);
      for (const c of g.children) if (c.visible) box.expandByObject(c);
    }
    return box;
  }

  private updateGround() {
    const box = this.bounds();
    if (box.isEmpty()) return;
    const size = box.getSize(new THREE.Vector3());
    const L = Math.max(size.x, size.y, size.z, 1e-3);
    const z0 = Math.abs(box.min.z) < 0.02 * L ? 0 : box.min.z - 0.15 * size.z;
    const extent = L * 6;
    const c = box.getCenter(new THREE.Vector3());
    this.ground.position.set(c.x, c.y, z0);
    this.ground.scale.set(extent, extent, 1);
    // grid: 1-2-5 spacing giving ~20 lines across the model
    if (this.grid) {
      this.grid.geometry.dispose();
      (this.grid.material as THREE.Material).dispose();
      this.helpers.remove(this.grid);
    }
    const raw = L / 8;
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const step = (raw / mag < 2 ? 1 : raw / mag < 5 ? 2 : 5) * mag;
    const half = Math.ceil((extent / 2) / step) * step;
    const v: number[] = [];
    const cx = Math.round(c.x / step) * step, cy = Math.round(c.y / step) * step;
    for (let x = -half; x <= half + 1e-9; x += step) v.push(cx + x, cy - half, z0, cx + x, cy + half, z0);
    for (let y = -half; y <= half + 1e-9; y += step) v.push(cx - half, cy + y, z0, cx + half, cy + y, z0);
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(v, 3));
    this.grid = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: "#3a424b", transparent: true, opacity: 0.55 }));
    this.grid.raycast = () => {};
    this.grid.userData.step = step;
    this.helpers.add(this.grid);
    // shadow camera around the model
    const r = L * 1.2;
    this.key.position.set(c.x - L * 0.8, c.y - L * 0.5, c.z + L * 1.6);
    this.key.target.position.copy(c);
    const sc = this.key.shadow.camera as THREE.OrthographicCamera;
    sc.left = -r; sc.right = r; sc.top = r; sc.bottom = -r; sc.near = 0.01; sc.far = L * 6;
    sc.updateProjectionMatrix();
    this.camera.near = L / 500;
    this.camera.far = L * 200;
    this.camera.updateProjectionMatrix();
  }

  gridStep(): number | undefined {
    return this.grid?.userData.step;
  }

  setGridVisible(v: boolean) {
    this.helpers.visible = v;
    this.needsRender = true;
  }

  fit(view: ViewPreset | null = null) {
    const box = this.bounds();
    if (box.isEmpty()) return;
    const c = box.getCenter(new THREE.Vector3());
    const r = box.getBoundingSphere(new THREE.Sphere()).radius || 1;
    const dir = new THREE.Vector3();
    switch (view ?? "iso") {
      case "front": dir.set(-1, 0, 0); break; // nose points to -x
      case "rear": dir.set(1, 0, 0); break;
      case "left": dir.set(0, -1, 0); break; // driver's left is -y
      case "right": dir.set(0, 1, 0); break;
      case "top": dir.set(0, 0, 1); break;
      case "bottom": dir.set(0, 0, -1); break;
      default: dir.set(-1, -0.85, 0.55); break;
    }
    dir.normalize();
    const dist = r / Math.sin(THREE.MathUtils.degToRad(this.camera.fov / 2)) * 1.05;
    this.camera.position.copy(c).addScaledVector(dir, dist);
    if (view === "top" || view === "bottom") this.camera.up.set(-1, 0, 0);
    else this.camera.up.set(0, 0, 1);
    this.controls.target.copy(c);
    this.camera.lookAt(c);
    this.controls.update();
    this.needsRender = true;
    this.onCameraChange?.();
  }

  // ------------------------------------------------------------------ picking, markers
  pick(clientX: number, clientY: number): PickHit | null {
    const rect = this.canvas.getBoundingClientRect();
    const ndc = new THREE.Vector2(((clientX - rect.left) / rect.width) * 2 - 1, -((clientY - rect.top) / rect.height) * 2 + 1);
    const ray = new THREE.Raycaster();
    ray.setFromCamera(ndc, this.camera);
    const targets: THREE.Object3D[] = [];
    for (const s of this.surfaces.values()) if (s.mesh.visible && s.mesh.parent?.visible) targets.push(s.mesh);
    const hits = ray.intersectObjects(targets, false).filter((h) => !this.clipping || this.clipPlane.distanceToPoint(h.point) >= -1e-9);
    const h = hits[0];
    if (!h) return null;
    const mesh = h.object as THREE.Mesh;
    let value: number | undefined;
    const vals = mesh.userData.values as Float32Array | undefined;
    if (vals && h.face) {
      const bary = new THREE.Vector3();
      const pos = mesh.geometry.getAttribute("position");
      const a = new THREE.Vector3().fromBufferAttribute(pos, h.face.a).applyMatrix4(mesh.matrixWorld);
      const b = new THREE.Vector3().fromBufferAttribute(pos, h.face.b).applyMatrix4(mesh.matrixWorld);
      const c = new THREE.Vector3().fromBufferAttribute(pos, h.face.c).applyMatrix4(mesh.matrixWorld);
      THREE.Triangle.getBarycoord(h.point, a, b, c, bary);
      value = vals[h.face.a] * bary.x + vals[h.face.b] * bary.y + vals[h.face.c] * bary.z;
    }
    return { point: h.point.clone(), meshId: mesh.userData.id, meshName: mesh.name, value, normal: h.face?.normal.clone() };
  }

  setMarkers(points: THREE.Vector3[], line = false) {
    this.drawPoints(this.markers, points, line);
  }

  /** Points that belong to the setup (fixed joints, where a remote force acts), kept apart from measure and probe markers. */
  setPins(points: THREE.Vector3[]) {
    this.drawPoints(this.pins, points, false, true);
  }

  private drawPoints(group: THREE.Group, points: THREE.Vector3[], line: boolean, outlined = false) {
    this.clearGroup(group);
    const box = this.bounds();
    const L = box.isEmpty() ? 1 : box.getSize(new THREE.Vector3()).length();
    for (const p of points) {
      const r = L * (outlined ? 0.005 : 0.004);
      const m = new THREE.Mesh(new THREE.SphereGeometry(r, 12, 8), new THREE.MeshBasicMaterial({ color: "#e9d6b0", depthTest: false }));
      m.position.copy(p);
      m.renderOrder = 11;
      group.add(m);
      if (outlined) {
        // a dark ring behind the dot, so it reads on a light part as well as on the background
        const o = new THREE.Mesh(new THREE.SphereGeometry(r * 1.6, 12, 8), new THREE.MeshBasicMaterial({ color: "#15181c", depthTest: false }));
        o.position.copy(p);
        o.renderOrder = 10;
        group.add(o);
      }
    }
    if (line && points.length >= 2) {
      const g = new THREE.BufferGeometry().setFromPoints(points);
      const l = new THREE.Line(g, new THREE.LineBasicMaterial({ color: "#e9d6b0", depthTest: false }));
      l.renderOrder = 10;
      group.add(l);
    }
    this.needsRender = true;
  }

  /** Outline circles drawn over the model (found wheels): centre, axis ("x" | "y" | "z") and radius in metres. */
  setRings(rings: { center: number[]; axis: string; radius: number; highlight?: boolean }[]) {
    this.clearGroup(this.guides);
    for (const r of rings) {
      const n = 96;
      const pts: THREE.Vector3[] = [];
      const ax = "xyz".indexOf(r.axis);
      const [u, v] = [0, 1, 2].filter((k) => k !== ax);
      for (const rad of [r.radius, r.radius * 0.04]) {
        for (let i = 0; i <= n; i++) {
          const a = (i / n) * Math.PI * 2;
          const p = [...r.center];
          p[u] += rad * Math.cos(a);
          p[v] += rad * Math.sin(a);
          pts.push(new THREE.Vector3(p[0], p[1], p[2]));
        }
        const g = new THREE.BufferGeometry().setFromPoints(pts.splice(0));
        const l = new THREE.Line(g, new THREE.LineBasicMaterial({ color: r.highlight ? "#f1c27d" : "#e9d6b0", depthTest: false, transparent: true, opacity: 0.95 }));
        l.renderOrder = 11;
        l.raycast = () => {};
        this.guides.add(l);
      }
    }
    this.needsRender = true;
  }

  project(p: THREE.Vector3): { x: number; y: number; visible: boolean } {
    const v = p.clone().project(this.camera);
    const r = this.canvas.getBoundingClientRect();
    return { x: ((v.x + 1) / 2) * r.width, y: ((1 - v.y) / 2) * r.height, visible: v.z < 1 };
  }

  screenshot(): string {
    this.renderer.render(this.scene, this.camera);
    return this.renderer.domElement.toDataURL("image/png");
  }
}
