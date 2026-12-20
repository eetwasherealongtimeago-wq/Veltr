import { useEffect, useState } from "react";
import * as THREE from "three";
import { api, f32, u32, type FieldInfo, type MeshPayload } from "../api";
import type { MeshData } from "./scene";

interface GeometryPayload { model: string; revision: number; components: (MeshPayload & { key: string; role?: string; visible?: boolean; color?: string | null })[] }
interface SurfacePayload { parts: (MeshPayload & { group?: string })[]; ranges: Record<string, number[] | null>; fields: Record<string, FieldInfo> }

const geomCache = new Map<string, Promise<GeometryPayload>>();
const surfCache = new Map<string, Promise<SurfacePayload>>();

/** `version` must change whenever the model's geometry or transform changes. */
export function modelGeometry(mid: string, version: number | string) {
  const k = `${mid}@${version}`;
  if (!geomCache.has(k)) {
    const p = api.get<GeometryPayload>(`/models/${mid}/geometry?max_faces=400000`);
    p.catch(() => geomCache.delete(k));
    geomCache.set(k, p);
  }
  return geomCache.get(k)!;
}

export function runSurface(rid: string) {
  if (!surfCache.has(rid)) {
    const p = api.get<SurfacePayload>(`/runs/${rid}/surface`);
    p.catch(() => surfCache.delete(rid));
    surfCache.set(rid, p);
  }
  return surfCache.get(rid)!;
}

export function poseMatrix(pose?: { position?: number[]; roll_deg?: number; pitch_deg?: number; yaw_deg?: number }): THREE.Matrix4 {
  const p = pose?.position || [0, 0, 0];
  const d = THREE.MathUtils.degToRad;
  // matches the backend: R = Rz(yaw) Ry(pitch) Rx(roll); three.js Euler order "ZYX" is the same product
  const e = new THREE.Euler(d(pose?.roll_deg || 0), d(pose?.pitch_deg || 0), d(pose?.yaw_deg || 0), "ZYX");
  return new THREE.Matrix4().compose(new THREE.Vector3(p[0], p[1], p[2]), new THREE.Quaternion().setFromEuler(e), new THREE.Vector3(1, 1, 1));
}

/** Clay meshes for a list of (model, revision, optional pose matrix, id prefix). */
export function useModelMeshes(items: { mid: string; revision: number | string; matrix?: THREE.Matrix4; prefix: string; hidden?: Set<string> }[]) {
  const [meshes, setMeshes] = useState<MeshData[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const key = items.map((i) => `${i.prefix}:${i.mid}@${i.revision}:${i.matrix?.elements.join(",") ?? ""}`).join("|");
  useEffect(() => {
    let alive = true;
    setError(null);
    if (!items.length) {
      setMeshes([]);
      return;
    }
    Promise.all(items.map((it) => modelGeometry(it.mid, it.revision).then((g) => ({ it, g }))))
      .then((res) => {
        if (!alive) return;
        const out: MeshData[] = [];
        for (const { it, g } of res)
          for (const c of g.components)
            out.push({
              id: `${it.prefix}:${c.key}`,
              name: c.name,
              positions: f32(c.positions),
              indices: u32(c.indices),
              role: c.role,
              color: c.color,
              visible: c.visible !== false,
              matrix: it.matrix,
            });
        setMeshes(out);
      })
      .catch((e) => alive && setError(String(e.message || e)));
    return () => {
      alive = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);
  return { meshes, error };
}

export function surfaceToMeshes(s: SurfacePayload): MeshData[] {
  return s.parts.map((p, i) => ({
    id: `part${i}`,
    name: p.group || p.name,
    positions: f32(p.positions),
    indices: u32(p.indices),
    scalars: Object.fromEntries(Object.entries(p.scalars || {}).map(([k, v]) => [k, f32(v)])),
    vectors: Object.fromEntries(Object.entries(p.vectors || {}).map(([k, v]) => [k, f32(v)])),
  }));
}

export type { SurfacePayload };
