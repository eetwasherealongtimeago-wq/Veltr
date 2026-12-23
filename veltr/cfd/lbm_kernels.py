"""D3Q19 lattice Boltzmann kernels (numba, fused pull-scheme stream + collide).

Collision: regularised BGK (second-order Hermite projection of the
non-equilibrium part, Latt & Chopard 2006) with a Smagorinsky subgrid model
(Hou et al. 1996). Walls: half-way bounce-back with moving-wall correction
(Ladd 1994); forces by momentum exchange relative to the reference state (gauge pressure).

Optional wall model (``wall_model=1``): at fluid nodes next to a wall the
tangential velocity of the previous step is fed to the Werner-Wengle power law
(viscous sublayer below y+ = 11.81) to get the friction velocity u_tau. The
node's eddy viscosity is set to the mixing-length value kappa*y*u_tau, and the
bounce-back wall velocity is given a tangential slip u_s chosen so that the
resolved shear across the half cell, (nu + nu_t)(u_t - u_s)/y, equals
u_tau^2. This is the slip-velocity form of an equilibrium wall function; it is
appropriate for attached boundary layers and approximate at separation.
A node with walls on opposite sides (a gap under one cell wide, such as the
wedge where a tyre meets the road) has no wall direction: the summed link
directions cancel, and a slip along whatever direction is left drove the
Concept GT example unstable within 50 steps. Such nodes (summed wall-link
direction under WALL_COHERENCE of the summed link weights) get plain
bounce-back with the wall-node relaxation floor instead.
"""
from __future__ import annotations

import numpy as np

from ..core.jit import njit, prange

C = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
              [1, 1, 0], [-1, -1, 0], [1, -1, 0], [-1, 1, 0], [1, 0, 1], [-1, 0, -1], [1, 0, -1], [-1, 0, 1],
              [0, 1, 1], [0, -1, -1], [0, 1, -1], [0, -1, 1]], dtype=np.int64)
W = np.array([1 / 3] + [1 / 18] * 6 + [1 / 36] * 12, dtype=np.float64)
OPP = np.array([0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17], dtype=np.int64)
CLEN = np.sqrt((C * C).sum(1)).astype(np.float64)
# |sum of w_i c_i| / sum of w_i |c_i| over a node's wall links: 0.78 next to a flat wall, 0.51 in a 90-degree
# inside corner, near 0 between opposite walls
WALL_COHERENCE = 0.3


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

KAPPA = 0.41
WW_A = 8.3
WW_B = 1.0 / 7.0
Y_WALL = 0.5  # wall distance of the first node for half-way bounce-back (cells)


@njit(fastmath=True)
def _wall_velocity(o, xs, ys, zs, obj_kind, obj_center, obj_omega, obj_vel):
    if obj_kind[o] == 1:  # rotating
        rx = xs - obj_center[o, 0]
        ry = ys - obj_center[o, 1]
        rz = zs - obj_center[o, 2]
        return (obj_omega[o, 1] * rz - obj_omega[o, 2] * ry,
                obj_omega[o, 2] * rx - obj_omega[o, 0] * rz,
                obj_omega[o, 0] * ry - obj_omega[o, 1] * rx)
    if obj_kind[o] == 2:  # translating
        return obj_vel[o, 0], obj_vel[o, 1], obj_vel[o, 2]
    return 0.0, 0.0, 0.0


@njit(fastmath=True)
def friction_velocity(ut, y, nu):
    """Werner-Wengle: u+ = y+ below y+ = 11.81, else u+ = 8.3 y+^(1/7)."""
    utau = np.sqrt(nu * ut / y)
    if y * utau / nu > 11.81:
        utau = (ut / (WW_A * (y / nu) ** WW_B)) ** (1.0 / (1.0 + WW_B))
    return utau


@njit(parallel=True, fastmath=True)
def step(f_src, f_dst, solid, obj, obj_kind, obj_center, obj_omega, obj_vel,
         u_in, tau0, cs2_smag, sponge_start, sponge_tau,
         bc_y, bc_zlo, bc_zhi, wall_zlo_u,
         rho_out, ux_out, uy_out, uz_out, force_acc, ref_point, wall_model, nu_mol, interp, bidx, qtab, tau_wall_min):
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
                # ---------------- wall model: slip velocity from the previous step's velocity
                slx = 0.0
                sly = 0.0
                slz = 0.0
                nut_w = -1.0
                brow = bidx[x, y, z] if interp != 0 else -1
                if wall_model != 0:
                    nwx = 0.0
                    nwy = 0.0
                    nwz = 0.0
                    awx = 0.0
                    awy = 0.0
                    awz = 0.0
                    swl = 0.0
                    nl = 0
                    for i in range(1, 19):
                        cx = C[i, 0]
                        cy = C[i, 1]
                        cz = C[i, 2]
                        xs = x - cx
                        ys = y - cy
                        zs = z - cz
                        if zs < 0:
                            if bc_zlo == 2:
                                nl += 1
                                swl += W[i] * CLEN[i]
                                nwx += W[i] * cx
                                nwy += W[i] * cy
                                nwz += W[i] * cz
                                awx += wall_zlo_u[0]
                                awy += wall_zlo_u[1]
                                awz += wall_zlo_u[2]
                            continue
                        if xs < 0 or xs >= nx or ys < 0 or ys >= ny or zs >= nz:
                            continue
                        if solid[xs, ys, zs]:
                            vx, vy, vz = _wall_velocity(obj[xs, ys, zs], xs, ys, zs, obj_kind, obj_center, obj_omega, obj_vel)
                            nl += 1
                            swl += W[i] * CLEN[i]
                            nwx += W[i] * cx
                            nwy += W[i] * cy
                            nwz += W[i] * cz
                            awx += vx
                            awy += vy
                            awz += vz
                    if nl > 0:
                        nn = np.sqrt(nwx * nwx + nwy * nwy + nwz * nwz)
                        if nn <= WALL_COHERENCE * swl:  # walls on opposite sides: no wall direction
                            nut_w = max(0.0, (tau_wall_min - tau_base) / 3.0)
                        else:
                            nwx /= nn
                            nwy /= nn
                            nwz /= nn
                            # wall distance: weighted mean of q_i (c_i . n) over the wall links (0.5 without q)
                            ywall = Y_WALL
                            if brow >= 0:
                                sw = 0.0
                                sy = 0.0
                                for i in range(1, 19):
                                    qi = qtab[brow, i]
                                    if qi > 0.0:
                                        cn = C[i, 0] * nwx + C[i, 1] * nwy + C[i, 2] * nwz
                                        if cn > 0.0:
                                            sw += W[i]
                                            sy += W[i] * qi * cn
                                if sw > 0.0:
                                    ywall = min(max(sy / sw, 0.15), 1.0)
                            rx = ux_out[x, y, z] - awx / nl
                            ry = uy_out[x, y, z] - awy / nl
                            rz = uz_out[x, y, z] - awz / nl
                            un = rx * nwx + ry * nwy + rz * nwz
                            tx = rx - un * nwx
                            ty = ry - un * nwy
                            tz = rz - un * nwz
                            ut = np.sqrt(tx * tx + ty * ty + tz * tz)
                            if ut > 1e-12:
                                utau = friction_velocity(ut, ywall, nu_mol)
                                nut_w = max(KAPPA * ywall * utau, (tau_wall_min - tau_base) / 3.0)
                                nu_tot = (tau_base - 0.5) / 3.0 + nut_w
                                us = ut - utau * utau * ywall / nu_tot
                                if us > 0.0:
                                    f_s = us / ut
                                    slx = f_s * tx
                                    sly = f_s * ty
                                    slz = f_s * tz
                            else:
                                nut_w = max(0.0, (tau_wall_min - tau_base) / 3.0)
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
                        if bc_zlo == 2:  # no-slip wall (possibly moving), plus wall-model slip
                            cu = cx * (wall_zlo_u[0] + slx) + cy * (wall_zlo_u[1] + sly) + cz * (wall_zlo_u[2] + slz)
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
                        uwx, uwy, uwz = _wall_velocity(o, xs, ys, zs, obj_kind, obj_center, obj_omega, obj_vel)
                        uwx += slx
                        uwy += sly
                        uwz += slz
                        fo = f_src[OPP[i], x, y, z]
                        cuw = 6.0 * W[i] * (cx * uwx + cy * uwy + cz * uwz)
                        fb = fo + cuw
                        if brow >= 0:
                            # interpolated bounce-back (Bouzidi, Firdaouss & Lallemand 2001), wall at fraction q
                            q = qtab[brow, i]
                            if q > 0.0 and q < 0.5:
                                xn = x + cx
                                yn = y + cy
                                zn = z + cz
                                if 0 <= xn < nx and 0 <= yn < ny and 0 <= zn < nz and not solid[xn, yn, zn]:
                                    fb = 2.0 * q * fo + (1.0 - 2.0 * q) * f_src[OPP[i], xn, yn, zn] + cuw
                            elif q >= 0.5:
                                fb = (fo + (2.0 * q - 1.0) * f_src[i, x, y, z] + cuw) / (2.0 * q)
                        fl[i] = fb
                        # momentum exchange: momentum given to the solid along c_opp = -c_i. The rest state at the
                        # reference density (2 w_i rho_ref, rho_ref = 1) is subtracted so forces are gauge forces: it
                        # sums to zero over a closed surface, but not over bodies that touch the ground (wheels), where
                        # the absolute lattice pressure on the unbalanced contact area would otherwise add a large
                        # spurious down-force.
                        s = fo + fb - 2.0 * W[i]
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
                if nut_w >= 0.0:  # wall node: mixing-length eddy viscosity from the wall model
                    tau = tau_base + 3.0 * nut_w
                else:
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
