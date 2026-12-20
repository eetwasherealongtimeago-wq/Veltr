"""D3Q19 lattice Boltzmann kernels (numba, fused pull-scheme stream + collide).

Collision: regularised BGK (second-order Hermite projection of the
non-equilibrium part, Latt & Chopard 2006) with a Smagorinsky subgrid model
(Hou et al. 1996). Walls: half-way bounce-back with moving-wall correction
(Ladd 1994); forces by momentum exchange.
"""
from __future__ import annotations

import numpy as np

from ..core.jit import njit, prange

C = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
              [1, 1, 0], [-1, -1, 0], [1, -1, 0], [-1, 1, 0], [1, 0, 1], [-1, 0, -1], [1, 0, -1], [-1, 0, 1],
              [0, 1, 1], [0, -1, -1], [0, 1, -1], [0, -1, 1]], dtype=np.int64)
W = np.array([1 / 3] + [1 / 18] * 6 + [1 / 36] * 12, dtype=np.float64)
OPP = np.array([0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17], dtype=np.int64)


def _mirror(axis):
    out = np.zeros(19, np.int64)
    for i in range(19):
        c = C[i].copy()
        c[axis] = -c[axis]
        out[i] = int(np.flatnonzero((C == c).all(1))[0])
    return out


MIRY = _mirror(1)
MIRZ = _mirror(2)

# boundary codes
BC_SLIP, BC_PERIODIC, BC_WALL, BC_FARFIELD = 0, 1, 2, 3


@njit(parallel=True, fastmath=True)
def step(f_src, f_dst, solid, obj, obj_kind, obj_center, obj_omega, obj_vel,
         u_in, tau0, cs2_smag, sponge_start, sponge_tau,
         bc_y, bc_zlo, bc_zhi, wall_zlo_u,
         rho_out, ux_out, uy_out, uz_out, force_acc, ref_point):
    nx = f_src.shape[1]
    ny = f_src.shape[2]
    nz = f_src.shape[3]
    nobj = force_acc.shape[1]
    uix, uiy, uiz = u_in[0], u_in[1], u_in[2]
    usq_in = uix * uix + uiy * uiy + uiz * uiz
    for x in prange(nx):
        fl = np.empty(19)
        for k in range(nobj):
            for q in range(6):
                force_acc[x, k, q] = 0.0
        tau_base = tau0
        if x >= sponge_start:
            tau_base = tau0 + (sponge_tau - tau0) * (x - sponge_start) / max(nx - 1 - sponge_start, 1)
        for y in range(ny):
            for z in range(nz):
                if solid[x, y, z]:
                    continue
                # ---------------- gather (pull) with boundary handling
                for i in range(19):
                    cx = C[i, 0]
                    cy = C[i, 1]
                    cz = C[i, 2]
                    xs = x - cx
                    ys = y - cy
                    zs = z - cz
                    ii = i
                    # inlet / outlet in x
                    if xs < 0:
                        cu = cx * uix + cy * uiy + cz * uiz
                        fl[i] = W[i] * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * usq_in)
                        continue
                    if xs >= nx:
                        xs = nx - 1
                    # lateral (y) boundaries
                    if ys < 0 or ys >= ny:
                        if bc_y == 1:
                            ys = ys % ny
                        elif bc_y == 3:
                            cu = cx * uix + cy * uiy + cz * uiz
                            fl[i] = W[i] * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * usq_in)
                            continue
                        else:  # slip: specular reflection
                            ys = y
                            ii = MIRY[i]
                    # vertical boundaries
                    if zs < 0:
                        if bc_zlo == 2:  # no-slip wall (possibly moving)
                            cu = cx * wall_zlo_u[0] + cy * wall_zlo_u[1] + cz * wall_zlo_u[2]
                            fl[i] = f_src[OPP[i], x, y, z] + 6.0 * W[i] * cu
                            continue
                        elif bc_zlo == 1:
                            zs = zs % nz
                        elif bc_zlo == 3:
                            cu = cx * uix + cy * uiy + cz * uiz
                            fl[i] = W[i] * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * usq_in)
                            continue
                        else:
                            zs = z
                            ii = MIRZ[ii]
                    elif zs >= nz:
                        if bc_zhi == 1:
                            zs = zs % nz
                        elif bc_zhi == 3:
                            cu = cx * uix + cy * uiy + cz * uiz
                            fl[i] = W[i] * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * usq_in)
                            continue
                        else:
                            zs = z
                            ii = MIRZ[ii]
                    if solid[xs, ys, zs]:
                        # half-way bounce-back from a solid object
                        o = obj[xs, ys, zs]
                        uwx = 0.0
                        uwy = 0.0
                        uwz = 0.0
                        if obj_kind[o] == 1:  # rotating
                            rx = xs - obj_center[o, 0]
                            ry = ys - obj_center[o, 1]
                            rz = zs - obj_center[o, 2]
                            uwx = obj_omega[o, 1] * rz - obj_omega[o, 2] * ry
                            uwy = obj_omega[o, 2] * rx - obj_omega[o, 0] * rz
                            uwz = obj_omega[o, 0] * ry - obj_omega[o, 1] * rx
                        elif obj_kind[o] == 2:  # translating
                            uwx = obj_vel[o, 0]
                            uwy = obj_vel[o, 1]
                            uwz = obj_vel[o, 2]
                        fo = f_src[OPP[i], x, y, z]
                        fb = fo + 6.0 * W[i] * (cx * uwx + cy * uwy + cz * uwz)
                        fl[i] = fb
                        # momentum exchange: momentum given to the solid along c_opp = -c_i
                        s = fo + fb
                        fx = -cx * s
                        fy = -cy * s
                        fz = -cz * s
                        px = x - 0.5 * cx - ref_point[0]
                        py = y - 0.5 * cy - ref_point[1]
                        pz = z - 0.5 * cz - ref_point[2]
                        force_acc[x, o, 0] += fx
                        force_acc[x, o, 1] += fy
                        force_acc[x, o, 2] += fz
                        force_acc[x, o, 3] += py * fz - pz * fy
                        force_acc[x, o, 4] += pz * fx - px * fz
                        force_acc[x, o, 5] += px * fy - py * fx
                        continue
                    fl[i] = f_src[ii, xs, ys, zs]
                # ---------------- moments
                rho = 0.0
                jx = 0.0
                jy = 0.0
                jz = 0.0
                for i in range(19):
                    v = fl[i]
                    rho += v
                    jx += v * C[i, 0]
                    jy += v * C[i, 1]
                    jz += v * C[i, 2]
                ux = jx / rho
                uy = jy / rho
                uz = jz / rho
                usq = ux * ux + uy * uy + uz * uz
                # non-equilibrium stress
                pxx = 0.0
                pyy = 0.0
                pzz = 0.0
                pxy = 0.0
                pxz = 0.0
                pyz = 0.0
                for i in range(19):
                    cx = C[i, 0]
                    cy = C[i, 1]
                    cz = C[i, 2]
                    cu = cx * ux + cy * uy + cz * uz
                    feq = W[i] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * usq)
                    fn = fl[i] - feq
                    pxx += cx * cx * fn
                    pyy += cy * cy * fn
                    pzz += cz * cz * fn
                    pxy += cx * cy * fn
                    pxz += cx * cz * fn
                    pyz += cy * cz * fn
                pnorm = np.sqrt(pxx * pxx + pyy * pyy + pzz * pzz + 2.0 * (pxy * pxy + pxz * pxz + pyz * pyz))
                tau = 0.5 * (tau_base + np.sqrt(tau_base * tau_base + 18.0 * 1.4142135623730951 * cs2_smag * pnorm / rho))
                om = 1.0 - 1.0 / tau
                tr = (pxx + pyy + pzz) / 3.0
                for i in range(19):
                    cx = C[i, 0]
                    cy = C[i, 1]
                    cz = C[i, 2]
                    cu = cx * ux + cy * uy + cz * uz
                    feq = W[i] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * usq)
                    qp = (cx * cx * pxx + cy * cy * pyy + cz * cz * pzz
                          + 2.0 * (cx * cy * pxy + cx * cz * pxz + cy * cz * pyz)) - tr
                    f_dst[i, x, y, z] = feq + om * 4.5 * W[i] * qp
                rho_out[x, y, z] = rho
                ux_out[x, y, z] = ux
                uy_out[x, y, z] = uy
                uz_out[x, y, z] = uz


@njit(parallel=True)
def init_equilibrium(f, solid, ux0, uy0, uz0):
    nx, ny, nz = f.shape[1], f.shape[2], f.shape[3]
    usq = ux0 * ux0 + uy0 * uy0 + uz0 * uz0
    for x in prange(nx):
        for y in range(ny):
            for z in range(nz):
                for i in range(19):
                    cu = C[i, 0] * ux0 + C[i, 1] * uy0 + C[i, 2] * uz0
                    f[i, x, y, z] = W[i] * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * usq)


@njit(parallel=True)
def accumulate(acc_rho, acc_ux, acc_uy, acc_uz, acc_u2, rho, ux, uy, uz):
    nx = rho.shape[0]
    for x in prange(nx):
        for y in range(rho.shape[1]):
            for z in range(rho.shape[2]):
                acc_rho[x, y, z] += rho[x, y, z]
                a = ux[x, y, z]
                b = uy[x, y, z]
                c = uz[x, y, z]
                acc_ux[x, y, z] += a
                acc_uy[x, y, z] += b
                acc_uz[x, y, z] += c
                acc_u2[x, y, z] += a * a + b * b + c * c


@njit(fastmath=True)
def _trilinear(F, px, py, pz):
    nx, ny, nz = F.shape
    if px < 0 or py < 0 or pz < 0 or px > nx - 1 or py > ny - 1 or pz > nz - 1:
        return np.nan
    i = min(int(px), nx - 2)
    j = min(int(py), ny - 2)
    k = min(int(pz), nz - 2)
    fx = px - i
    fy = py - j
    fz = pz - k
    c00 = F[i, j, k] * (1 - fx) + F[i + 1, j, k] * fx
    c10 = F[i, j + 1, k] * (1 - fx) + F[i + 1, j + 1, k] * fx
    c01 = F[i, j, k + 1] * (1 - fx) + F[i + 1, j, k + 1] * fx
    c11 = F[i, j + 1, k + 1] * (1 - fx) + F[i + 1, j + 1, k + 1] * fx
    c0 = c00 * (1 - fy) + c10 * fy
    c1 = c01 * (1 - fy) + c11 * fy
    return c0 * (1 - fz) + c1 * fz


@njit(parallel=True)
def streamlines(ux, uy, uz, solid, seeds, h, max_steps, out_pts, out_speed, out_len):
    """RK4 streamlines in lattice coordinates; writes up to max_steps points per seed."""
    ns = seeds.shape[0]
    nx, ny, nz = ux.shape
    for s in prange(ns):
        px = seeds[s, 0]
        py = seeds[s, 1]
        pz = seeds[s, 2]
        n = 0
        for it in range(max_steps):
            ix = int(px + 0.5)
            iy = int(py + 0.5)
            iz = int(pz + 0.5)
            if ix < 0 or iy < 0 or iz < 0 or ix >= nx or iy >= ny or iz >= nz:
                break
            if solid[ix, iy, iz]:
                break
            vx = _trilinear(ux, px, py, pz)
            vy = _trilinear(uy, px, py, pz)
            vz = _trilinear(uz, px, py, pz)
            sp = np.sqrt(vx * vx + vy * vy + vz * vz)
            if not (sp > 1e-9):
                break
            out_pts[s, n, 0] = px
            out_pts[s, n, 1] = py
            out_pts[s, n, 2] = pz
            out_speed[s, n] = sp
            n += 1
            # RK4 with unit-speed parametrisation (step h in cells)
            k1x, k1y, k1z = vx / sp, vy / sp, vz / sp
            ax = _trilinear(ux, px + 0.5 * h * k1x, py + 0.5 * h * k1y, pz + 0.5 * h * k1z)
            ay = _trilinear(uy, px + 0.5 * h * k1x, py + 0.5 * h * k1y, pz + 0.5 * h * k1z)
            az = _trilinear(uz, px + 0.5 * h * k1x, py + 0.5 * h * k1y, pz + 0.5 * h * k1z)
            s2 = np.sqrt(ax * ax + ay * ay + az * az)
            if not (s2 > 1e-9):
                break
            k2x, k2y, k2z = ax / s2, ay / s2, az / s2
            ax = _trilinear(ux, px + 0.5 * h * k2x, py + 0.5 * h * k2y, pz + 0.5 * h * k2z)
            ay = _trilinear(uy, px + 0.5 * h * k2x, py + 0.5 * h * k2y, pz + 0.5 * h * k2z)
            az = _trilinear(uz, px + 0.5 * h * k2x, py + 0.5 * h * k2y, pz + 0.5 * h * k2z)
            s3 = np.sqrt(ax * ax + ay * ay + az * az)
            if not (s3 > 1e-9):
                break
            k3x, k3y, k3z = ax / s3, ay / s3, az / s3
            ax = _trilinear(ux, px + h * k3x, py + h * k3y, pz + h * k3z)
            ay = _trilinear(uy, px + h * k3x, py + h * k3y, pz + h * k3z)
            az = _trilinear(uz, px + h * k3x, py + h * k3y, pz + h * k3z)
            s4 = np.sqrt(ax * ax + ay * ay + az * az)
            if not (s4 > 1e-9):
                break
            k4x, k4y, k4z = ax / s4, ay / s4, az / s4
            px += h / 6.0 * (k1x + 2 * k2x + 2 * k3x + k4x)
            py += h / 6.0 * (k1y + 2 * k2y + 2 * k3y + k4y)
            pz += h / 6.0 * (k1z + 2 * k2z + 2 * k3z + k4z)
        out_len[s] = n
