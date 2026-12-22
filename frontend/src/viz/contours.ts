/**
 * Isolines (contour lines) of a scalar field: marching triangles on a triangle mesh, and on a regular grid (each
 * cell split into two triangles, which avoids the saddle ambiguity of marching squares). Values are interpolated
 * linearly along the edges, so a line passes exactly where the linear interpolant equals the level.
 */

/** Contour levels: "nice" round values strictly inside [min, max], about ``count`` of them. */
export function contourLevels(min: number, max: number, count: number): number[] {
  if (!(max > min) || count < 1) return [];
  const raw = (max - min) / (count + 1);
  const p = 10 ** Math.floor(Math.log10(raw));
  // the round step (1, 2, 2.5 or 5 x 10^k) nearest the even spacing asked for
  const step = [1, 2, 2.5, 5, 10].map((m) => m * p).reduce((b, s) => (Math.abs(Math.log(s / raw)) < Math.abs(Math.log(b / raw)) ? s : b));
  const out: number[] = [];
  for (let v = Math.ceil(min / step + 1e-9) * step; v < max - 1e-12 * Math.abs(max); v += step) out.push(+v.toPrecision(12));
  return out.filter((v) => v > min && v < max);
}

/** Crossing of level ``L`` on the edge a-b (values va, vb): the fraction along the edge, or -1. */
function cross(va: number, vb: number, L: number): number {
  if (!(Number.isFinite(va) && Number.isFinite(vb))) return -1;
  if ((va < L && vb < L) || (va >= L && vb >= L)) return -1;
  return (L - va) / (vb - va);
}

/**
 * Isolines on a triangle mesh. Returns segment end points (x, y, z per point, two points per segment). With
 * ``normals`` and ``offset``, each point is pushed off the surface along the interpolated normal so the line is not
 * hidden by the surface it lies on.
 */
export function meshIsolines(pos: ArrayLike<number>, idx: ArrayLike<number>, vals: ArrayLike<number>, levels: number[],
  normals?: ArrayLike<number>, offset = 0): Float32Array {
  const out: number[] = [];
  const P = (i: number, j: number, t: number) => {
    for (let c = 0; c < 3; c++) {
      let x = pos[i * 3 + c] + t * (pos[j * 3 + c] - pos[i * 3 + c]);
      if (normals) x += offset * (normals[i * 3 + c] + t * (normals[j * 3 + c] - normals[i * 3 + c]));
      out.push(x);
    }
  };
  for (let f = 0; f + 2 < idx.length; f += 3) {
    const a = idx[f], b = idx[f + 1], c = idx[f + 2];
    const va = vals[a], vb = vals[b], vc = vals[c];
    if (!(Number.isFinite(va) && Number.isFinite(vb) && Number.isFinite(vc))) continue;
    const lo = Math.min(va, vb, vc), hi = Math.max(va, vb, vc);
    for (const L of levels) {
      if (L < lo || L > hi) continue;
      const e: [number, number, number][] = [];
      let t = cross(va, vb, L); if (t >= 0) e.push([a, b, t]);
      t = cross(vb, vc, L); if (t >= 0) e.push([b, c, t]);
      t = cross(vc, va, L); if (t >= 0) e.push([c, a, t]);
      if (e.length === 2) { P(...e[0]); P(...e[1]); }
    }
  }
  return new Float32Array(out);
}

/**
 * Isolines on a regular grid of ``n0`` x ``n1`` values (row-major, index i0 * n1 + i1). Returns segment end points
 * as fractional grid coordinates (u = i0, v = i1), two numbers per point.
 */
export function gridIsolines(vals: ArrayLike<number>, n0: number, n1: number, levels: number[]): Float32Array {
  const out: number[] = [];
  const corner = [[0, 0], [1, 0], [1, 1], [0, 1]];
  for (let i = 0; i + 1 < n0; i++)
    for (let j = 0; j + 1 < n1; j++) {
      const v = corner.map(([di, dj]) => vals[(i + di) * n1 + j + dj]);
      if (!v.every(Number.isFinite)) continue;
      const lo = Math.min(...v), hi = Math.max(...v);
      for (const tri of [[0, 1, 2], [0, 2, 3]]) {
        for (const L of levels) {
          if (L < lo || L > hi) continue;
          const pts: number[] = [];
          for (let k = 0; k < 3; k++) {
            const p = tri[k], q = tri[(k + 1) % 3];
            const t = cross(v[p], v[q], L);
            if (t >= 0) pts.push(i + corner[p][0] + t * (corner[q][0] - corner[p][0]), j + corner[p][1] + t * (corner[q][1] - corner[p][1]));
          }
          if (pts.length === 4) out.push(...pts);
        }
      }
    }
  return new Float32Array(out);
}
