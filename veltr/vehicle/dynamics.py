"""Transient vehicle dynamics: the physics engine behind interactive driving and the automated drivers.

Both the person at the wheel and the automated test drivers drive this same model, built from the same vehicle
definition as the lap simulation and the road scenarios (``Vehicle``: mass and inertia, axle positions, suspension
rates, anti-roll bars, bump travel, the Magic Formula tyres of ``tire.py``, the powertrain of ``powertrain.py`` and
the aero map). It is integrated with a fixed step (1 ms by default, semi-implicit Euler) and has:

* chassis: longitudinal, lateral and yaw motion in the road plane; heave, roll and pitch of the sprung mass;
* four unsprung masses on the wheel rates, dampers (from the damping ratio), anti-roll bars and bump and rebound
  stops, standing on a radial tyre spring and damper (the wheel leaves the road when its load reaches zero);
  lateral load transfer is split between the roll centres (geometric) and the springs and bars (elastic);
* each tyre: combined-slip Magic Formula forces and aligning moment with load sensitivity, first-order transient
  slip (relaxation lengths), low-speed damping, rolling resistance and the empirical tread-temperature grip window;
* each wheel's spin; the engine (or motor) inertia; a friction clutch in series with the driveline's torsional
  compliance; the gearbox with its shift time; open, locked or clutch-type limited-slip differentials; a
  torque-splitting centre differential for all-wheel drive;
* brakes with the fixed bias, a handbrake on the rear wheels, and optional generic ABS and traction control;
* aerodynamic drag and side force from the air velocity relative to the car (wind included), and downforce at
  each axle from the aero map at the current front and rear ride heights;
* the road: grade, banking and vertical curvature of the track, ISO 8608 surface roughness, kerbs, grass beyond
  the track edges and the weather's grip.

What it leaves out, stated with every result: camber change and steering compliance (the wheels steer in parallel
with zero camber), anti-dive and anti-squat geometry (longitudinal links act at ground level), the unsprung masses'
own inertial load transfer, aerodynamic pitch and yaw moments (forces act at the axles and the centre of mass),
tyre inflation pressure and turn slip, and collisions (there are no barriers; grass continues beyond the edges).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..core.jit import njit
from .model import G, Vehicle
from .powertrain import RPM_TO_RADS
from .tire import MagicFormulaTire

# ------------------------------------------------------------------ tyre parameter vector
TYRE_PARAMS = ["Fz0", "R0", "kz", "cz",
               "pCx1", "pDx1", "pDx2", "pDx3", "pEx1", "pEx2", "pEx3", "pEx4", "pKx1", "pKx2", "pKx3", "pHx1", "pHx2", "pVx1", "pVx2",
               "pCy1", "pDy1", "pDy2", "pDy3", "pEy1", "pEy2", "pEy3", "pEy4", "pKy1", "pKy2", "pKy3", "pHy1", "pHy2", "pHy3",
               "pVy1", "pVy2", "pVy3", "pVy4",
               "rBx1", "rBx2", "rCx1", "rEx1", "rEx2", "rHx1", "rBy1", "rBy2", "rBy3", "rCy1", "rEy1", "rEy2", "rHy1", "rHy2",
               "rVy1", "rVy2", "rVy3", "rVy4", "rVy5", "rVy6",
               "qBz1", "qCz1", "qDz1", "qEz1", "qsy1", "qsy3", "qsy4", "Vref",
               "relaxation_length_y", "relaxation_length_x", "T_opt", "T_window", "T_loss", "thermal_capacity", "thermal_h0",
               "thermal_h1", "heat_fraction", "lambda_mu"]
NTP = len(TYRE_PARAMS)
# a few indices used outside the force function
TP_FZ0, TP_R0, TP_KZ, TP_CZ = 0, 1, 2, 3
TP_QSY1, TP_QSY3, TP_QSY4, TP_VREF = 61, 62, 63, 64
TP_SIGY, TP_SIGX, TP_TOPT, TP_TWIN, TP_TLOSS, TP_TCAP, TP_TH0, TP_TH1, TP_HFRAC, TP_LMU = 65, 66, 67, 68, 69, 70, 71, 72, 73, 74
TP_PKX1, TP_PKX2, TP_PKX3, TP_PKY1, TP_PKY2 = 12, 13, 14, 27, 28


def tyre_vector(t: MagicFormulaTire) -> np.ndarray:
    return np.array([float(getattr(t, k)) for k in TYRE_PARAMS], float)


@njit
def _sgn(x):
    if x > 0.0:
        return 1.0
    if x < 0.0:
        return -1.0
    return 0.0


@njit
def _mfc(B, C, D, E, x):
    Bx = B * x
    return D * math.sin(C * math.atan(Bx - E * (Bx - math.atan(Bx))))


@njit
def mf_forces(p, kappa, alpha, Fz, gamma, grip):
    """Combined-slip (Fx, Fy, Mz) of the Magic Formula in ``tire.py`` for one wheel. ``grip`` multiplies the friction
    (the tyre's lambda_mu times the road and temperature factors)."""
    if Fz <= 0.0:
        return 0.0, 0.0, 0.0
    Fz0 = p[0]
    R0 = p[1]
    dfz = (max(Fz, 1e-6) - Fz0) / Fz0
    # longitudinal, pure slip
    pCx1, pDx1, pDx2, pDx3, pEx1, pEx2, pEx3, pEx4 = p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11]
    pKx1, pKx2, pKx3, pHx1, pHx2, pVx1, pVx2 = p[12], p[13], p[14], p[15], p[16], p[17], p[18]
    kx = kappa + pHx1 + pHx2 * dfz
    mux = (pDx1 + pDx2 * dfz) * (1.0 - pDx3 * gamma * gamma) * grip
    Dx = mux * Fz
    Ex = min((pEx1 + pEx2 * dfz + pEx3 * dfz * dfz) * (1.0 - pEx4 * _sgn(kx)), 1.0)
    Kx = Fz * (pKx1 + pKx2 * dfz) * math.exp(pKx3 * dfz)
    Bx = Kx / (pCx1 * Dx + 1e-9)
    Fx0 = _mfc(Bx, pCx1, Dx, Ex, kx) + Fz * (pVx1 + pVx2 * dfz)
    # lateral, pure slip
    pCy1, pDy1, pDy2, pDy3, pEy1, pEy2, pEy3, pEy4 = p[19], p[20], p[21], p[22], p[23], p[24], p[25], p[26]
    pKy1, pKy2, pKy3, pHy1, pHy2, pHy3 = p[27], p[28], p[29], p[30], p[31], p[32]
    pVy1, pVy2, pVy3, pVy4 = p[33], p[34], p[35], p[36]
    ay = alpha + pHy1 + pHy2 * dfz + pHy3 * gamma
    muy = (pDy1 + pDy2 * dfz) * (1.0 - pDy3 * gamma * gamma) * grip
    Dy = muy * Fz
    Ey = min((pEy1 + pEy2 * dfz) * (1.0 - (pEy3 + pEy4 * gamma) * _sgn(ay)), 1.0)
    Ky = pKy1 * Fz0 * math.sin(2.0 * math.atan(Fz / (pKy2 * Fz0))) * (1.0 - pKy3 * abs(gamma))
    By = Ky / (pCy1 * Dy + 1e-9)
    SV = Fz * ((pVy1 + pVy2 * dfz) + (pVy3 + pVy4 * dfz) * gamma)
    Fy0 = _mfc(By, pCy1, Dy, Ey, ay) + SV
    # combined slip weighting
    rBx1, rBx2, rCx1, rEx1, rEx2, rHx1 = p[37], p[38], p[39], p[40], p[41], p[42]
    rBy1, rBy2, rBy3, rCy1, rEy1, rEy2, rHy1, rHy2 = p[43], p[44], p[45], p[46], p[47], p[48], p[49], p[50]
    rVy1, rVy2, rVy3, rVy4, rVy5, rVy6 = p[51], p[52], p[53], p[54], p[55], p[56]
    Bxa = rBx1 * math.cos(math.atan(rBx2 * kappa))
    Exa = min(rEx1 + rEx2 * dfz, 1.0)
    a_s = alpha + rHx1
    Gxa = math.cos(rCx1 * math.atan(Bxa * a_s - Exa * (Bxa * a_s - math.atan(Bxa * a_s)))) / \
        math.cos(rCx1 * math.atan(Bxa * rHx1 - Exa * (Bxa * rHx1 - math.atan(Bxa * rHx1))))
    Byk = rBy1 * math.cos(math.atan(rBy2 * (alpha - rBy3)))
    Eyk = min(rEy1 + rEy2 * dfz, 1.0)
    SHyk = rHy1 + rHy2 * dfz
    k_s = kappa + SHyk
    Gyk = math.cos(rCy1 * math.atan(Byk * k_s - Eyk * (Byk * k_s - math.atan(Byk * k_s)))) / \
        math.cos(rCy1 * math.atan(Byk * SHyk - Eyk * (Byk * SHyk - math.atan(Byk * SHyk))))
    DVyk = muy * Fz * (rVy1 + rVy2 * dfz + rVy3 * gamma) * math.cos(math.atan(rVy4 * alpha))
    SVyk = DVyk * math.sin(rVy5 * math.atan(rVy6 * kappa))
    Fx = max(Gxa, 0.0) * Fx0
    Fy = max(Gyk, 0.0) * Fy0 + SVyk
    qBz1, qCz1, qDz1, qEz1 = p[57], p[58], p[59], p[60]
    t = qDz1 * R0 * Fz / Fz0 * math.cos(qCz1 * math.atan(qBz1 * alpha - qEz1 * (qBz1 * alpha - math.atan(qBz1 * alpha))))
    Mz = -t * math.cos(alpha) * Fy
    return Fx, Fy, Mz


# ------------------------------------------------------------------ state, inputs, parameters, outputs
# state vector
S_X, S_Y, S_PSI, S_VX, S_VY, S_R = 0, 1, 2, 3, 4, 5
S_Z, S_VZ, S_PHI, S_PHID, S_TH, S_THD = 6, 7, 8, 9, 10, 11
S_ZU, S_VU, S_W, S_KAP, S_ALP = 12, 16, 20, 24, 28  # 4 each
S_WE, S_CLT, S_DIFF = 32, 33, 34  # engine speed, clutch/driveline twist, diff twist front/rear (34, 35)
S_TT = 36  # tyre temperatures (4)
S_IDX, S_S, S_N, S_T, S_LAPS, S_LAPT = 40, 41, 42, 43, 44, 45
S_GEAR, S_SHT, S_SHG, S_STALL, S_LIM = 46, 47, 48, 49, 50
S_ABS, S_TC = 51, 55  # ABS brake factors (4), traction-control torque factor
S_ZR = 56  # road height under each wheel at the last step (4)
S_STEER, S_CLE, S_DIST, S_OFF, S_PREVS, S_GRIND, S_SPIN = 60, 61, 62, 63, 64, 65, 66
S_SYNC = 67  # time left of an automated clutch's controlled re-engagement after a shift
NS = 72

# inputs
I_STEER, I_THR, I_BRK, I_CLU, I_HB, I_GEAR, I_AUTOCL, I_REVM, I_ABS, I_TC, I_HPAT = 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10
NI = 12

# parameters
(P_M, P_MS, P_IX, P_IY, P_IZ, P_A, P_B, P_H, P_TF, P_TR, P_RCF, P_RCR, P_DXS,
 P_KF, P_KR, P_CF, P_CR, P_KAF, P_KAR, P_MUF, P_MUR, P_TRVF, P_TRVR, P_FSF, P_FSR, P_FZF, P_FZR,
 P_IW, P_MAXSTEER, P_TBMAX, P_BIAS,
 P_EV, P_IE, P_IDLE, P_RED, P_FRIC, P_EVT, P_EVP, P_EVMAX, P_EVREG,
 P_FD, P_ETA, P_SHIFT, P_DRIVEN, P_AWDF, P_DIFF, P_DPRE, P_DLP, P_DLC, P_CLCAP, P_KDL, P_KDIFF,
 P_RHO, P_AREF, P_CS, P_WX, P_WY, P_MU, P_MUG, P_RRG, P_TAMB, P_TTRK, P_VAQ, P_THERM,
 P_G, P_RHF, P_RHR, P_MTRAIL, P_HALFW, P_RDX, P_CLOSED, P_LEN, P_KERBH, P_NGEAR, P_SRATIO, P_MUKERB, P_ROUGH, P_KERBW,
 P_KERBMAP) = range(79)
NP = 80

# outputs (the state of the last step, for drivers, telemetry and the renderer)
(O_V, O_AX, O_AY, O_R, O_BETA, O_RPM, O_GEAR, O_THR, O_BRK, O_STEER, O_SWTQ, O_RHF, O_RHR, O_ROLL, O_PITCH,
 O_ENGTQ, O_DRVTQ, O_CLSLIP, O_DRAG, O_DFF, O_DFR, O_AYG, O_GRIND, O_LIMIT, O_STALL, O_SHIFTING, O_CLUTCH, O_ABSACT, O_TCACT,
 O_HEAD_ERR, O_YAWACC, O_ACLAMP) = range(32)
O_FZ, O_FX, O_FY, O_ALPHA, O_KAPPA, O_SURF, O_TT, O_DEFL, O_WSPD, O_SLIDE, O_STOP = 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72
NO = 76

# track table columns: T_HL/T_HR are the distances from the centreline to the left and right edges of the road,
# T_KL/T_KR the widths of the kerbs beyond them (0 where there is none; with rule-placed kerbs a 1/0 flag, the width
# then being P_KERBW)
T_S, T_X, T_Y, T_Z, T_HD, T_K, T_GR, T_BK, T_KV, T_KERB, T_CH, T_SH, T_HL, T_HR, T_KL, T_KR = range(16)
NTC = 16

SURF_ROAD, SURF_KERB, SURF_GRASS = 0, 1, 2


@njit
def _interp_curve(x, xs, ys):
    """np.interp with left = first value and right = 0 (Engine.max_torque)."""
    n = xs.shape[0]
    if x <= xs[0]:
        return ys[0]
    if x > xs[n - 1]:
        return 0.0
    for i in range(1, n):
        if x <= xs[i]:
            f = (x - xs[i - 1]) / (xs[i] - xs[i - 1])
            return ys[i - 1] + f * (ys[i] - ys[i - 1])
    return ys[n - 1]


@njit
def _bil(AM, g, i, j, i1, j1, nr, u, w):
    v00 = AM[g + i * nr + j]
    v01 = AM[g + i * nr + j1]
    v10 = AM[g + i1 * nr + j]
    v11 = AM[g + i1 * nr + j1]
    return (1 - u) * ((1 - w) * v00 + w * v01) + u * ((1 - w) * v10 + w * v11)


@njit
def _aero(AM, rhf, rhr):
    """Cd, Cl_front, Cl_rear by bilinear interpolation on the tabulated aero map, clamped to its range."""
    nf = int(AM[0])
    nr = int(AM[1])
    o = 2
    fx = AM[o:o + nf]
    ry = AM[o + nf:o + nf + nr]
    base = o + nf + nr
    if nf == 1 and nr == 1:
        return AM[base], AM[base + 1], AM[base + 2], False
    clamped = rhf < fx[0] or rhf > fx[nf - 1] or rhr < ry[0] or rhr > ry[nr - 1]
    a = min(max(rhf, fx[0]), fx[nf - 1])
    b = min(max(rhr, ry[0]), ry[nr - 1])
    i = 0
    while i < nf - 2 and a > fx[i + 1]:
        i += 1
    j = 0
    while j < nr - 2 and b > ry[j + 1]:
        j += 1
    u = (a - fx[i]) / (fx[i + 1] - fx[i]) if nf > 1 else 0.0
    w = (b - ry[j]) / (ry[j + 1] - ry[j]) if nr > 1 else 0.0
    i1 = min(i + 1, nf - 1)
    j1 = min(j + 1, nr - 1)
    c0 = _bil(AM, base, i, j, i1, j1, nr, u, w)
    c1 = _bil(AM, base + nf * nr, i, j, i1, j1, nr, u, w)
    c2 = _bil(AM, base + 2 * nf * nr, i, j, i1, j1, nr, u, w)
    return c0, c1, c2, clamped


@njit
def _project(TRK, x, y, hint, closed, global_search):
    """Nearest station and the (s, n) of a point: n positive to the left of the centreline."""
    n = TRK.shape[0]
    best = hint
    bd = 1e30
    if global_search:
        for i in range(n):
            d = (x - TRK[i, T_X]) ** 2 + (y - TRK[i, T_Y]) ** 2
            if d < bd:
                bd = d
                best = i
    else:
        for j in range(-6, 7):
            i = hint + j
            if closed:
                i = i % n
            elif i < 0 or i >= n:
                continue
            d = (x - TRK[i, T_X]) ** 2 + (y - TRK[i, T_Y]) ** 2
            if d < bd:
                bd = d
                best = i
    # project onto the segment ahead or behind the nearest station
    i = best
    dx = x - TRK[i, T_X]
    dy = y - TRK[i, T_Y]
    along = dx * TRK[i, T_CH] + dy * TRK[i, T_SH]
    nn = -dx * TRK[i, T_SH] + dy * TRK[i, T_CH]
    s = TRK[i, T_S] + along
    return best, s, nn


@njit
def _rough(RG, P, s, n):
    """Road height (m) from the two ISO 8608 profiles, blended across the width."""
    if P[P_ROUGH] < 0.5:
        return 0.0
    m = RG.shape[1]
    L = m * P[P_RDX]
    ss = s % L if L > 0 else s
    f = ss / P[P_RDX]
    i = int(f)
    u = f - i
    i0 = i % m
    i1 = (i + 1) % m
    a = RG[0, i0] * (1 - u) + RG[0, i1] * u
    b = RG[1, i0] * (1 - u) + RG[1, i1] * u
    w = 0.5 + n / (2.0 * max(P[P_HALFW], 1.0))
    w = min(max(w, 0.0), 1.0)
    return a * (1 - w) + b * w


@njit
def advance(S, P, TF, TR, GR, ENG, AM, TRK, RG, INP, nsteps, dt, OUT):
    """Advance the vehicle ``nsteps`` steps of ``dt`` seconds with fixed driver inputs ``INP``."""
    ntrk = TRK.shape[0]
    closed = P[P_CLOSED] > 0.5
    L = P[P_LEN]
    xw = np.empty(4)
    yw = np.empty(4)
    xw[0] = P[P_A]
    xw[1] = P[P_A]
    xw[2] = -P[P_B]
    xw[3] = -P[P_B]
    yw[0] = 0.5 * P[P_TF]
    yw[1] = -0.5 * P[P_TF]
    yw[2] = 0.5 * P[P_TR]
    yw[3] = -0.5 * P[P_TR]
    Fz = np.zeros(4)
    Fx = np.zeros(4)
    Fy = np.zeros(4)
    Mz = np.zeros(4)
    Fxb = np.zeros(4)
    Fyb = np.zeros(4)
    Fs = np.zeros(4)
    Td = np.zeros(4)
    Tb = np.zeros(4)
    Re = np.zeros(4)
    zr = np.zeros(4)
    surf = np.zeros(4)
    slide = np.zeros(4)
    defl = np.zeros(4)
    alpha_a = np.zeros(4)
    stop = np.zeros(4)
    g0 = P[P_G]
    m = P[P_M]
    ms = P[P_MS]
    h = P[P_H]
    for _k in range(nsteps):
        t = S[S_T]
        vx = S[S_VX]
        vy = S[S_VY]
        r = S[S_R]
        psi = S[S_PSI]
        # ------------------------------------------------ where on the road
        hint = int(S[S_IDX])
        gs = hint < 0
        idx, s_loc, n_loc = _project(TRK, S[S_X], S[S_Y], max(hint, 0), closed, gs)
        S[S_IDX] = idx
        if closed:
            s_loc = s_loc % L
            ds_ = s_loc - S[S_PREVS]
            if gs:
                ds_ = 0.0
            if ds_ < -0.5 * L:
                ds_ += L
                frac = (L - S[S_PREVS]) / max(L - S[S_PREVS] + s_loc, 1e-9)
                S[S_LAPS] += 1.0
                S[S_LAPT] = t + min(max(frac, 0.0), 1.0) * dt
            elif ds_ > 0.5 * L:
                ds_ -= L
                S[S_LAPS] -= 1.0
            S[S_S] += ds_
        else:
            S[S_S] = s_loc
        S[S_PREVS] = s_loc
        S[S_N] = n_loc
        th_g = TRK[idx, T_GR]
        bank = TRK[idx, T_BK]
        kv = TRK[idx, T_KV]
        psi_rel = psi - TRK[idx, T_HD]
        psi_rel = (psi_rel + math.pi) % (2 * math.pi) - math.pi
        cpr = math.cos(psi_rel)
        spr = math.sin(psi_rel)
        gx = -g0 * math.sin(th_g) * cpr + g0 * math.sin(bank) * spr
        gy = g0 * math.sin(th_g) * spr + g0 * math.sin(bank) * cpr
        gn = g0 * math.cos(th_g) * math.cos(bank) + vx * vx * kv
        if gn < 0.0:
            gn = 0.0
        # ------------------------------------------------ steering
        steer = INP[I_STEER]
        ms_ = P[P_MAXSTEER]
        if steer > ms_:
            steer = ms_
        elif steer < -ms_:
            steer = -ms_
        S[S_STEER] = steer
        # ------------------------------------------------ suspension forces (body up, wheel down when positive)
        z = S[S_Z]
        phi = S[S_PHI]
        th = S[S_TH]
        dxs = P[P_DXS]
        for i in range(4):
            front = i < 2
            xs_i = xw[i] - dxs
            zs = z + yw[i] * phi - xs_i * th
            vs = S[S_VZ] + yw[i] * S[S_PHID] - xs_i * S[S_THD]
            d = S[S_ZU + i] - zs
            defl[i] = d
            k = P[P_KF] if front else P[P_KR]
            c = P[P_CF] if front else P[P_CR]
            fs0 = P[P_FSF] if front else P[P_FSR]
            trav = P[P_TRVF] if front else P[P_TRVR]
            f = fs0 + k * d
            if f < 0.0:
                f = 0.0
            stop[i] = 0.0
            if d > trav:
                f += 10.0 * k * (d - trav) + 40.0 * k * (d - trav) * (d - trav) / max(trav, 0.01)
                stop[i] = 1.0
            droop = -fs0 / k - 0.02
            if d < droop:
                f -= 10.0 * k * (droop - d)
                stop[i] = -1.0
            Fs[i] = f + c * (S[S_VU + i] - vs)
        da = defl[0] - defl[1]
        Fs[0] += P[P_KAF] * da
        Fs[1] -= P[P_KAF] * da
        da = defl[2] - defl[3]
        Fs[2] += P[P_KAR] * da
        Fs[3] -= P[P_KAR] * da
        # ------------------------------------------------ the road under each wheel, tyre loads
        hl = TRK[idx, T_HL]
        hr = TRK[idx, T_HR]
        off_count = 0
        for i in range(4):
            front = i < 2
            s_i = s_loc + xw[i] * cpr - yw[i] * spr
            n_i = n_loc + xw[i] * spr + yw[i] * cpr
            hz = _rough(RG, P, s_i, n_i)
            surf[i] = SURF_ROAD
            if n_i > hl or n_i < -hr:
                if n_i > 0.0:
                    over = n_i - hl
                    kw = TRK[idx, T_KL]
                else:
                    over = -n_i - hr
                    kw = TRK[idx, T_KR]
                if kw > 0.0 and P[P_KERBMAP] < 0.5:
                    kw = P[P_KERBW] if kw > 0.5 else 0.0
                kerb = over < kw
                if kerb:
                    surf[i] = SURF_KERB
                    ph = (s_i % 1.2) / 1.2
                    hz += P[P_KERBH] * (0.75 + 0.25 * math.sin(2 * math.pi * ph))
                else:
                    surf[i] = SURF_GRASS
                    hz += -0.02 + 0.01 * math.sin(0.9 * s_i + 1.7 * n_i) * math.sin(0.37 * s_i)
                    off_count += 1
            dzr = (hz - S[S_ZR + i]) / dt if S[S_T] > 0 else 0.0
            S[S_ZR + i] = hz
            zr[i] = hz
            tp = TF if front else TR
            fz0 = P[P_FZF] if front else P[P_FZR]
            f = tp[TP_KZ] * (fz0 / tp[TP_KZ] + hz - S[S_ZU + i]) + tp[TP_CZ] * (dzr - S[S_VU + i])
            Fz[i] = f if f > 0.0 else 0.0
            Re[i] = tp[TP_R0] - Fz[i] / tp[TP_KZ] / 3.0
        if off_count >= 2:
            S[S_OFF] += dt
        # ------------------------------------------------ wind and aero
        cps = math.cos(psi)
        sps = math.sin(psi)
        wbx = P[P_WX] * cps + P[P_WY] * sps
        wby = -P[P_WX] * sps + P[P_WY] * cps
        ua = vx - wbx
        va = vy - wby
        Va2 = ua * ua + va * va
        Va = math.sqrt(Va2)
        qA = 0.5 * P[P_RHO] * Va2 * P[P_AREF]
        zsf = z - (P[P_A] - dxs) * th
        zsr = z + (P[P_B] + dxs) * th
        cd, clf, clr, aclamp = _aero(AM, P[P_RHF] + zsf, P[P_RHR] + zsr)
        Fdx = 0.0
        Fdy = 0.0
        if Va > 1e-3:
            Fdx = -cd * qA * ua / Va
            Fdy = -cd * qA * va / Va
            yaw_deg = math.degrees(math.atan2(va, max(abs(ua), 1e-3)))
            Fdy += -P[P_CS] * yaw_deg * qA
        Dfront = -clf * qA
        Drear = -clr * qA
        # ------------------------------------------------ grip factors
        aq = 1.0
        if P[P_VAQ] > 0.0:
            rv = abs(vx) / P[P_VAQ]
            aq = 1.0 / (1.0 + rv ** 6)
        # ------------------------------------------------ tyres
        cs_ = math.cos(steer)
        sn_ = math.sin(steer)
        for i in range(4):
            front = i < 2
            tp = TF if front else TR
            vwx = vx - r * yw[i]
            vwy = vy + r * xw[i]
            if front:
                vxw = vwx * cs_ + vwy * sn_
                vyw = -vwx * sn_ + vwy * cs_
            else:
                vxw = vwx
                vyw = vwy
            avx = abs(vxw)
            fzr = max(Fz[i], 1.0) / tp[TP_FZ0]
            sig_y = max(tp[TP_SIGY] * math.sqrt(fzr), 0.05)
            sig_x = max(tp[TP_SIGX] * math.sqrt(fzr), 0.03)
            vsx = S[S_W + i] * Re[i] - vxw
            # transient slip: sigma d(kappa')/dt + |Vx| kappa' = Vsx (and the same for the slip angle)
            ax_ = avx / sig_x * dt
            if ax_ > 1e-9:
                kss = vsx / avx
                e = math.exp(-ax_)
                S[S_KAP + i] = kss + (S[S_KAP + i] - kss) * e
            else:
                S[S_KAP + i] += vsx / sig_x * dt
            ay_ = avx / sig_y * dt
            if ay_ > 1e-9:
                ass = -vyw / avx
                e = math.exp(-ay_)
                S[S_ALP + i] = ass + (S[S_ALP + i] - ass) * e
            else:
                S[S_ALP + i] += -vyw / sig_y * dt
            kap = min(max(S[S_KAP + i], -3.0), 3.0)
            S[S_KAP + i] = kap
            ta = min(max(S[S_ALP + i], -6.0), 6.0)
            S[S_ALP + i] = ta
            alpha = math.atan(ta)
            alpha_a[i] = alpha
            mu_s = P[P_MU] * aq
            if surf[i] == SURF_KERB:
                mu_s = P[P_MU] * P[P_MUKERB] * aq
            elif surf[i] == SURF_GRASS:
                mu_s = P[P_MUG]
            grip = tp[TP_LMU] * mu_s
            if P[P_THERM] > 0.5:
                x = (S[S_TT + i] - tp[TP_TOPT]) / tp[TP_TWIN]
                grip *= max(1.0 - tp[TP_TLOSS] * x * x, 0.35)
            fx, fy, mz = mf_forces(tp, kap, alpha, Fz[i], 0.0, grip)
            # low-speed damping (the transient-slip model is undamped at standstill)
            vlow = 3.0
            if avx < vlow:
                wlow = 0.5 * (1.0 + math.cos(math.pi * avx / vlow))
                Kx = max(Fz[i], 0.0) * (tp[TP_PKX1] + tp[TP_PKX2] * (fzr - 1.0)) * math.exp(tp[TP_PKX3] * (fzr - 1.0))
                Ky = tp[TP_PKY1] * tp[TP_FZ0] * math.sin(2.0 * math.atan(max(Fz[i], 0.0) / (tp[TP_PKY2] * tp[TP_FZ0])))
                cx = 2.0 * math.sqrt(max(Kx / sig_x, 0.0) * P[P_IW] / (Re[i] * Re[i]))
                cy = 2.0 * math.sqrt(max(Ky / sig_y, 0.0) * 0.25 * m)
                fx += wlow * cx * vsx
                fy += -wlow * cy * vyw
                # never more than the friction can give
                lim = 1.3 * grip * Fz[i]
                fx = min(max(fx, -lim), lim)
                fy = min(max(fy, -lim), lim)
            Fx[i] = fx
            Fy[i] = fy
            Mz[i] = mz
            slide[i] = abs(fx * vsx) + abs(fy * vyw)
            if front:
                Fxb[i] = fx * cs_ - fy * sn_
                Fyb[i] = fx * sn_ + fy * cs_
            else:
                Fxb[i] = fx
                Fyb[i] = fy
        # ------------------------------------------------ powertrain
        gear = int(S[S_GEAR])
        req = int(INP[I_GEAR])
        ngear = int(P[P_NGEAR])
        thr = min(max(INP[I_THR], 0.0), 1.0)
        brk = min(max(INP[I_BRK], 0.0), 1.0)
        auto_cl = INP[I_AUTOCL] > 0.5 or P[P_EV] > 0.5
        we = S[S_WE]
        driven = int(P[P_DRIVEN])
        f_awd = P[P_AWDF]
        wcf = 0.5 * (S[S_W] + S[S_W + 1])
        wcr = 0.5 * (S[S_W + 2] + S[S_W + 3])
        if driven == 0:
            wc = wcf
            jw = 2.0 * P[P_IW]
        elif driven == 1:
            wc = wcr
            jw = 2.0 * P[P_IW]
        else:
            wc = f_awd * wcf + (1.0 - f_awd) * wcr
            jw = 4.0 * P[P_IW]
        shifting = S[S_SHT] > 0.0
        if shifting:
            S[S_SHT] -= dt
            if S[S_SHT] <= 0.0:
                S[S_SHT] = 0.0
                gear = int(S[S_SHG])
                S[S_GEAR] = gear
                S[S_CLT] = 0.0
                shifting = False
                if auto_cl:
                    S[S_SYNC] = 0.6
        elif req != gear and req >= -1 and req <= ngear:
            if req == 0 or (not auto_cl and INP[I_CLU] > 0.6) or P[P_EV] > 0.5:
                gear = req
                S[S_GEAR] = gear
                S[S_CLT] = 0.0
            else:
                rr = GR[0] if req == -1 else GR[max(req, 0)]
                w_t = rr * P[P_FD] * wc
                ok = True
                if INP[I_HPAT] > 0.5 and not auto_cl:
                    ok = abs(we - w_t) < 45.0 and thr < 0.3  # a clutchless H-pattern shift needs matched revs
                if ok:
                    S[S_SHT] = P[P_SHIFT]
                    S[S_SHG] = req
                    shifting = P[P_SHIFT] > 0.0
                    if not shifting:
                        gear = req
                        S[S_GEAR] = gear
                    S[S_CLT] = 0.0
                else:
                    S[S_GRIND] = t
        ratio = 0.0
        if not shifting and gear != 0:
            ratio = (GR[0] if gear == -1 else GR[gear]) * P[P_FD]
        # engine torque
        rpm = we / RPM_TO_RADS
        thr_e = thr
        if shifting:
            tg = int(S[S_SHG])
            if tg > 0 and tg < gear and INP[I_REVM] > 0.5:
                w_t = GR[tg] * P[P_FD] * wc  # blip to match the lower gear
                thr_e = min(max((w_t - we) * 0.08, 0.0), 1.0)
            elif tg > gear:
                thr_e = 0.0  # ignition cut on an upshift
        if P[P_EV] > 0.5:
            rr_ = max(abs(rpm), 1.0)
            if abs(we) <= P[P_EVMAX]:
                tmax = min(P[P_EVT], P[P_EVP] / (rr_ * RPM_TO_RADS))
            else:
                tmax = 0.0
            treg = min(0.5 * P[P_EVT], P[P_EVREG] / (rr_ * RPM_TO_RADS)) * min(rr_ / 300.0, 1.0)
            Te = thr_e * tmax * S[S_TC] - (1.0 - thr_e) * treg * _sgn(we) * 0.35
            if gear == -1:
                Te = thr_e * tmax * S[S_TC] * 0.5 - (1.0 - thr_e) * treg * _sgn(we) * 0.35
        else:
            if S[S_STALL] > 0.5:
                Te = -P[P_FRIC] * _sgn(we)
                if S[S_CLE] < 0.1 or gear == 0 or shifting:
                    S[S_STALL] = 0.0
                    we = P[P_IDLE]
                    S[S_WE] = we
            else:
                tfull = _interp_curve(rpm, ENG[0], ENG[1])
                tdrag = P[P_FRIC] * (0.6 + 0.4 * rpm / max(P[P_RED] / RPM_TO_RADS, 1.0))
                if we > P[P_RED]:
                    S[S_LIM] = 1.0
                elif we < P[P_RED] - 15.0:
                    S[S_LIM] = 0.0
                if S[S_LIM] > 0.5:
                    thr_e = 0.0
                Te = thr_e * tfull * S[S_TC] - (1.0 - thr_e) * tdrag
                if we < P[P_IDLE]:
                    Te += min(3.0 * (P[P_IDLE] - we), 0.4 * _interp_curve(P[P_IDLE] / RPM_TO_RADS, ENG[0], ENG[1]))
        # clutch engagement
        if P[P_EV] > 0.5:
            cle = 1.0
        elif auto_cl:
            if ratio == 0.0:
                target = 1.0
            else:
                w_link = abs(ratio * wc)
                if w_link >= 1.05 * P[P_IDLE] and abs(we - ratio * wc) < 60.0:
                    target = 1.0
                else:
                    w_launch = P[P_IDLE] + (P[P_RED] - P[P_IDLE]) * 0.25 * (0.3 + thr)
                    target = min(max((we - 1.05 * P[P_IDLE]) / max(w_launch - 1.05 * P[P_IDLE], 1.0), 0.0), 1.0)
                    if w_link >= 1.05 * P[P_IDLE]:
                        target = max(target, 0.6)
            cle = S[S_CLE]
            if target > cle:
                cle = min(target, cle + 3.0 * dt)
            else:
                cle = max(target, cle - 12.0 * dt)
        else:
            cle = min(max((1.0 - INP[I_CLU] - 0.15) / 0.55, 0.0), 1.0)
        S[S_CLE] = cle
        # clutch in series with the driveline compliance (elastic until the clutch slips)
        Tcl = 0.0
        if ratio != 0.0:
            G2 = ratio * ratio
            ke = P[P_KDL] / G2
            jeq = P[P_IE] * (jw / G2) / (P[P_IE] + jw / G2)
            ce = 2.0 * 0.3 * math.sqrt(ke * jeq)
            dw = we - ratio * wc
            tw = S[S_CLT] + dw * dt
            T = ke * tw + ce * dw
            cap = P[P_CLCAP] * cle
            if S[S_SYNC] > 0.0:
                # an automated clutch brings the engine to the new gear's speed by controlled slip (in about
                # 0.2 s), transmitting about the engine torque rather than its full capacity
                S[S_SYNC] -= dt
                if abs(dw) < 8.0:
                    S[S_SYNC] = 0.0
                else:
                    # the clutch carries the driver's demand; the engine's torque is trimmed (ignition retard on
                    # an upshift, a blip on a downshift) so that it reaches the new gear's speed in about 0.2 s
                    cap = min(cap, max(Te, 0.0) + 0.05 * P[P_CLCAP])
                    Te = _sgn(dw) * cap - P[P_IE] * dw / 0.2
                    Te = min(max(Te, -2.0 * P[P_FRIC]), _interp_curve(rpm, ENG[0], ENG[1]))
            if abs(T) > cap:
                T = _sgn(T) * cap
                tw = (T - ce * dw) / ke
            S[S_CLT] = tw
            Tcl = T
        else:
            S[S_CLT] = 0.0
        # stall: engine dragged below a third of idle with the clutch in
        if P[P_EV] < 0.5 and S[S_STALL] < 0.5 and we < 0.35 * P[P_IDLE] and cle > 0.5 and ratio != 0.0:
            S[S_STALL] = 1.0
        eta = P[P_ETA]
        Tc = ratio * Tcl * (eta if Tcl * we >= 0.0 else 1.0 / eta)
        for i in range(4):
            Td[i] = 0.0
        tf_ = 0.0
        tr_ = 0.0
        if driven == 0:
            tf_ = Tc
        elif driven == 1:
            tr_ = Tc
        else:
            tf_ = f_awd * Tc
            tr_ = (1.0 - f_awd) * Tc
        dkind = int(P[P_DIFF])
        for ax_i in range(2):
            Tax = tf_ if ax_i == 0 else tr_
            il = 2 * ax_i
            ir = il + 1
            is_driven = (driven == 2) or (driven == ax_i)
            if not is_driven:
                continue
            if dkind == 0:
                Td[il] = 0.5 * Tax
                Td[ir] = 0.5 * Tax
            else:
                dwd = S[S_W + il] - S[S_W + ir]
                kd = P[P_KDIFF]
                cdd = 2.0 * 0.5 * math.sqrt(kd * P[P_IW])
                tw = S[S_DIFF + ax_i] + dwd * dt
                Tbias = kd * tw + cdd * dwd
                if dkind == 1:
                    cap = 1e9
                else:
                    coast = Tax * wc < 0.0
                    cap = P[P_DPRE] + (P[P_DLC] if coast else P[P_DLP]) * abs(Tax)
                if abs(Tbias) > cap:
                    Tbias = _sgn(Tbias) * cap
                    tw = (Tbias - cdd * dwd) / kd
                S[S_DIFF + ax_i] = tw
                Td[il] = 0.5 * Tax - 0.5 * Tbias
                Td[ir] = 0.5 * Tax + 0.5 * Tbias
        # brakes, ABS
        tb = brk * P[P_TBMAX]
        Tb[0] = Tb[1] = 0.5 * tb * P[P_BIAS]
        Tb[2] = Tb[3] = 0.5 * tb * (1.0 - P[P_BIAS])
        hb = min(max(INP[I_HB], 0.0), 1.0)
        if hb > 0.0:
            Tb[2] += 0.25 * hb * P[P_TBMAX]
            Tb[3] += 0.25 * hb * P[P_TBMAX]
        abs_act = 0.0
        abs_on = INP[I_ABS] > 0.5 and brk > 0.05 and abs(vx) > 3.0
        # production-style ABS: each front wheel on its own; the rear axle "select-low" (both rears follow the
        # wheel slipping most) at a lower slip, which keeps side grip at the rear (the job of EBD)
        for i in range(2):
            if abs_on and S[S_KAP + i] < -0.12:
                S[S_ABS + i] = max(S[S_ABS + i] - 30.0 * dt, 0.15)
                abs_act = 1.0
            else:
                S[S_ABS + i] = min(S[S_ABS + i] + 12.0 * dt, 1.0)
        if abs_on and min(S[S_KAP + 2], S[S_KAP + 3]) < -0.07:
            S[S_ABS + 2] = max(S[S_ABS + 2] - 30.0 * dt, 0.15)
            abs_act = 1.0
        else:
            S[S_ABS + 2] = min(S[S_ABS + 2] + 12.0 * dt, 1.0)
        S[S_ABS + 3] = S[S_ABS + 2]
        for i in range(4):
            Tb[i] *= S[S_ABS + i]
        tc_act = 0.0
        if INP[I_TC] > 0.5 and abs(vx) > 1.0:
            spin = 0.0
            for i in range(4):
                is_dr = (driven == 2) or (driven == 0 and i < 2) or (driven == 1 and i >= 2)
                if is_dr and S[S_KAP + i] > spin:
                    spin = S[S_KAP + i]
            if spin > 0.15:
                S[S_TC] = max(S[S_TC] - 15.0 * dt, 0.1)
                tc_act = 1.0
            else:
                S[S_TC] = min(S[S_TC] + 4.0 * dt, 1.0)
        else:
            S[S_TC] = 1.0
        # ------------------------------------------------ chassis in the road plane
        sfx = 0.0
        sfy = 0.0
        smz = 0.0
        for i in range(4):
            sfx += Fxb[i]
            sfy += Fyb[i]
            smz += xw[i] * Fyb[i] - yw[i] * Fxb[i] + Mz[i]
        Fx_tot = sfx + Fdx
        Fy_tot = sfy + Fdy
        ax_acc = Fx_tot / m
        ay_acc = Fy_tot / m
        dvx = ax_acc + gx + r * vy
        dvy = ay_acc + gy - r * vx
        dr = smz / P[P_IZ]
        # ------------------------------------------------ sprung mass: heave, roll, pitch
        # forces the suspension links pass to the body: the tyre forces less what accelerates the unsprung masses
        muf2 = 2.0 * P[P_MUF]
        mur2 = 2.0 * P[P_MUR]
        Fyf = Fyb[0] + Fyb[1] - muf2 * ay_acc
        Fyr = Fyb[2] + Fyb[3] - mur2 * ay_acc
        Fxl = sfx - (muf2 + mur2) * ax_acc
        roll_m = (h - P[P_RCF]) * Fyf + (h - P[P_RCR]) * Fyr
        hrc = P[P_RCF] * P[P_B] / (P[P_A] + P[P_B]) + P[P_RCR] * P[P_A] / (P[P_A] + P[P_B])
        roll_m += ms * gn * (h - hrc) * phi
        pitch_m = -h * Fxl + (P[P_A] - dxs) * Dfront - (P[P_B] + dxs) * Drear
        heave_f = -ms * gn - Dfront - Drear
        for i in range(4):
            heave_f += Fs[i]
            roll_m += Fs[i] * yw[i]
            pitch_m += -(xw[i] - dxs) * Fs[i]
        dvz = heave_f / ms
        dphid = roll_m / P[P_IX]
        dthd = pitch_m / P[P_IY]
        # ------------------------------------------------ unsprung masses: geometric load transfer through the roll
        # centres, and the transfer from the unsprung masses' own inertia acting at the wheel centres
        Lwb = P[P_A] + P[P_B]
        for i in range(4):
            front = i < 2
            mu_ = P[P_MUF] if front else P[P_MUR]
            t_ = P[P_TF] if front else P[P_TR]
            hrc_ = P[P_RCF] if front else P[P_RCR]
            fya = Fyf if front else Fyr
            mu2 = muf2 if front else mur2
            Rw = (TF[TP_R0] if front else TR[TP_R0])
            sgn_y = 1.0 if yw[i] > 0 else -1.0
            f_link = (fya * hrc_ + mu2 * ay_acc * Rw) * sgn_y / t_
            f_link += (muf2 + mur2) * ax_acc * Rw / Lwb * (0.5 if front else -0.5)
            S[S_VU + i] += dt * (Fz[i] - Fs[i] - mu_ * gn + f_link) / mu_
        # ------------------------------------------------ wheel spin
        for i in range(4):
            front = i < 2
            tp = TF if front else TR
            frr = Fz[i] * (tp[TP_QSY1] + tp[TP_QSY3] * abs(vx) / tp[TP_VREF] + tp[TP_QSY4] * (vx / tp[TP_VREF]) ** 4)
            if surf[i] == SURF_GRASS:
                frr *= P[P_RRG]
            w = S[S_W + i]
            trr = -frr * Re[i] * math.tanh(w * Re[i] / 0.5)
            wf = w + dt * (Td[i] - Fx[i] * Re[i] + trr) / P[P_IW]
            lock = dt * Tb[i] / P[P_IW]
            if abs(wf) <= lock:
                S[S_W + i] = 0.0
            else:
                S[S_W + i] = wf - _sgn(wf) * lock
        # engine
        we_new = we + dt * (Te - Tcl) / P[P_IE]
        if P[P_EV] < 0.5 and we_new < 0.0:
            we_new = 0.0
        S[S_WE] = we_new
        # ------------------------------------------------ integrate the body
        S[S_VX] = vx + dt * dvx
        S[S_VY] = vy + dt * dvy
        S[S_R] = r + dt * dr
        S[S_VZ] += dt * dvz
        S[S_PHID] += dt * dphid
        S[S_THD] += dt * dthd
        S[S_Z] += dt * S[S_VZ]
        S[S_PHI] += dt * S[S_PHID]
        S[S_TH] += dt * S[S_THD]
        for i in range(4):
            S[S_ZU + i] += dt * S[S_VU + i]
        ch = math.cos(th_g)
        S[S_X] += dt * (S[S_VX] * cps - S[S_VY] * sps) * ch
        S[S_Y] += dt * (S[S_VX] * sps + S[S_VY] * cps) * ch
        S[S_PSI] = psi + dt * S[S_R]
        S[S_DIST] += dt * math.sqrt(S[S_VX] ** 2 + S[S_VY] ** 2)
        S[S_T] = t + dt
        # ------------------------------------------------ tyre temperatures (empirical lumped tread model)
        V = math.sqrt(vx * vx + vy * vy)
        for i in range(4):
            tp = TF if i < 2 else TR
            hh = tp[TP_TH0] + tp[TP_TH1] * V
            # heat: a share of the sliding power plus the rolling (hysteresis) loss; lost to the air and the road
            p_roll = Fz[i] * (tp[TP_QSY1] + tp[TP_QSY3] * V / tp[TP_VREF] + tp[TP_QSY4] * (V / tp[TP_VREF]) ** 4) * V
            S[S_TT + i] += dt * (tp[TP_HFRAC] * slide[i] + p_roll
                                 - hh * (S[S_TT + i] - P[P_TAMB] - 0.3 * (P[P_TTRK] - P[P_TAMB]))) / tp[TP_TCAP]
        # spin: the car travelling more than 60 degrees from where it points at speed
        if V > 3.0 and abs(math.atan2(vy, vx)) > 1.05:
            S[S_SPIN] = 1.0
        # ------------------------------------------------ outputs
        OUT[O_V] = V
        OUT[O_AX] = ax_acc
        OUT[O_AY] = ay_acc
        OUT[O_R] = r
        OUT[O_BETA] = math.atan2(vy, abs(vx)) if V > 0.5 else 0.0
        OUT[O_RPM] = we / RPM_TO_RADS
        OUT[O_GEAR] = gear
        OUT[O_THR] = thr
        OUT[O_BRK] = brk
        OUT[O_STEER] = steer
        # torque about the steering axes (pneumatic and mechanical trail), at the steering wheel
        rack = 0.0
        for i in range(2):
            rack += Mz[i] - P[P_MTRAIL] * Fy[i]
        OUT[O_SWTQ] = rack / max(P[P_SRATIO], 1.0)
        OUT[O_RHF] = P[P_RHF] + zsf
        OUT[O_RHR] = P[P_RHR] + zsr
        OUT[O_ROLL] = phi
        OUT[O_PITCH] = th
        OUT[O_ENGTQ] = Te
        OUT[O_DRVTQ] = Tc
        OUT[O_CLSLIP] = we - ratio * wc if ratio != 0.0 else 0.0
        OUT[O_DRAG] = -Fdx
        OUT[O_DFF] = Dfront
        OUT[O_DFR] = Drear
        OUT[O_AYG] = ay_acc / g0
        OUT[O_GRIND] = 1.0 if t - S[S_GRIND] < 0.3 and S[S_GRIND] > 0 else 0.0
        OUT[O_LIMIT] = S[S_LIM]
        OUT[O_STALL] = S[S_STALL]
        OUT[O_SHIFTING] = 1.0 if shifting else 0.0
        OUT[O_CLUTCH] = cle
        OUT[O_ABSACT] = abs_act
        OUT[O_TCACT] = tc_act
        OUT[O_HEAD_ERR] = psi_rel
        OUT[O_YAWACC] = dr
        for i in range(4):
            OUT[O_FZ + i] = Fz[i]
            OUT[O_FX + i] = Fx[i]
            OUT[O_FY + i] = Fy[i]
            OUT[O_ALPHA + i] = alpha_a[i]
            OUT[O_KAPPA + i] = S[S_KAP + i]
            OUT[O_SURF + i] = surf[i]
            OUT[O_TT + i] = S[S_TT + i]
            OUT[O_DEFL + i] = defl[i]
            OUT[O_WSPD + i] = S[S_W + i] * Re[i]
            OUT[O_SLIDE + i] = slide[i]
            OUT[O_STOP + i] = stop[i]
        OUT[O_ACLAMP] = 1.0 if aclamp else 0.0
    return S


# ------------------------------------------------------------------ weather
WEATHER: dict[str, dict] = {
    "dry": {"name": "Dry", "mu": 1.0, "air_c": 20.0, "track_c": 28.0, "rain": 0.0, "grass_mu": 0.55, "kerb_mu": 0.9,
            "basis": "Tyre data taken as dry asphalt."},
    "hot": {"name": "Hot and dry", "mu": 1.0, "air_c": 34.0, "track_c": 50.0, "rain": 0.0, "grass_mu": 0.5, "kerb_mu": 0.9,
            "basis": "Dry grip; hot air (lower density) and a hot track warm the tyres."},
    "cold": {"name": "Cold and dry", "mu": 1.0, "air_c": 4.0, "track_c": 5.0, "rain": 0.0, "grass_mu": 0.5, "kerb_mu": 0.85,
             "basis": "Dry grip; cold air (higher density) and a cold track keep the tyres below their window."},
    "damp": {"name": "Damp", "mu": 0.85, "air_c": 14.0, "track_c": 15.0, "rain": 0.15, "grass_mu": 0.4, "kerb_mu": 0.7,
             "basis": "Grip assumed between dry (1.0) and wet asphalt (0.7)."},
    "wet": {"name": "Wet", "mu": 0.7, "air_c": 12.0, "track_c": 13.0, "rain": 0.6, "grass_mu": 0.3, "kerb_mu": 0.55,
            "basis": "Wet asphalt, typical range 0.5 to 0.8 of dry grip."},
    "standing_water": {"name": "Heavy rain, standing water", "mu": 0.65, "air_c": 11.0, "track_c": 12.0, "rain": 1.0,
                       "grass_mu": 0.25, "kerb_mu": 0.5, "aquaplane": True,
                       "basis": "Wet grip falling with speed near the aquaplaning speed (illustrative)."},
    "snow": {"name": "Packed snow", "mu": 0.3, "air_c": -3.0, "track_c": -3.0, "rain": 0.0, "snow": 1.0, "grass_mu": 0.25,
             "kerb_mu": 0.3, "basis": "Packed snow, typical range 0.2 to 0.35 of dry grip."},
    "ice": {"name": "Ice", "mu": 0.1, "air_c": -5.0, "track_c": -6.0, "rain": 0.0, "snow": 0.4, "grass_mu": 0.15, "kerb_mu": 0.1,
            "basis": "Ice, typical range 0.05 to 0.15 of dry grip."},
}


@dataclass
class Weather:
    kind: str = "dry"
    wind_speed: float = 0.0  # m/s
    wind_from_deg: float = 0.0  # direction the wind blows from, degrees anticlockwise from the track's +x axis
    air_c: float | None = None
    track_c: float | None = None
    pressure_pa: float = 101325.0
    humidity: float = 0.5
    tyre_pressure_kpa: float = 230.0  # for the aquaplaning speed

    @classmethod
    def from_dict(cls, d: dict | None) -> "Weather":
        d = dict(d or {})
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def to_dict(self) -> dict:
        w = WEATHER[self.kind]
        return {"kind": self.kind, "name": w["name"], "mu": w["mu"], "air_c": self.air(), "track_c": self.track(),
                "wind_speed": self.wind_speed, "wind_from_deg": self.wind_from_deg, "rain": w.get("rain", 0.0),
                "snow": w.get("snow", 0.0), "aquaplane_kmh": self.aquaplane_speed() * 3.6 if w.get("aquaplane") else None,
                "basis": w["basis"]}

    def spec(self) -> dict:
        if self.kind not in WEATHER:
            raise ValueError(f"unknown weather {self.kind!r}; choose from {', '.join(WEATHER)}")
        return WEATHER[self.kind]

    def air(self) -> float:
        return self.spec()["air_c"] if self.air_c is None else float(self.air_c)

    def track(self) -> float:
        return self.spec()["track_c"] if self.track_c is None else float(self.track_c)

    def density(self) -> float:
        from ..cfd import atmosphere
        return float(atmosphere.conditions(self.air(), self.pressure_pa, self.humidity).density)

    def aquaplane_speed(self) -> float:
        """Horne's dynamic hydroplaning speed, 9 sqrt(p[psi]) knots (an aircraft-tyre rule, used as an estimate)."""
        psi = self.tyre_pressure_kpa / 6.894757
        return 9.0 * math.sqrt(psi) * 0.514444


# ------------------------------------------------------------------ road data
@dataclass
class Road:
    """The track as the physics sees it: stations every ``ds`` metres plus surface roughness profiles."""
    name: str
    table: np.ndarray  # (n, NTC)
    rough: np.ndarray  # (2, m) road heights of two lateral lines (m)
    rough_dx: float
    length: float
    closed: bool
    half_width: float  # typical (median) half width; the edges at each station are the table's T_HL and T_HR
    roughness_class: str | None
    meta: dict = field(default_factory=dict)
    kerb_map: bool = False  # T_KL/T_KR hold surveyed kerb widths (m) rather than rule-placed 1/0 flags

    @property
    def edges(self) -> tuple[np.ndarray, np.ndarray]:
        """Distances from the centreline to the left and right road edges at every station (m)."""
        return self.table[:, T_HL], self.table[:, T_HR]

    def station(self, s: float) -> int:
        i = int(round((s % self.length if self.closed else min(max(s, 0.0), self.length)) / (self.length / len(self.table))))
        return i % len(self.table) if self.closed else min(i, len(self.table) - 1)

    def pose(self, s: float, n: float = 0.0) -> tuple[float, float, float]:
        i = self.station(s)
        row = self.table[i]
        return (float(row[T_X] - n * row[T_SH]), float(row[T_Y] + n * row[T_CH]), float(row[T_HD]))

    def kerb_widths(self, rule_width: float = 1.2) -> tuple[np.ndarray, np.ndarray]:
        """Kerb widths left and right of the road at every station (m, 0 where there is none)."""
        kl, kr = self.table[:, T_KL], self.table[:, T_KR]
        if self.kerb_map:
            return kl, kr
        return (kl > 0.5) * rule_width, (kr > 0.5) * rule_width

    def geometry(self, every: int = 1, kerb_width: float = 1.2) -> dict:
        t = self.table[::every]
        kl, kr = self.kerb_widths(kerb_width)
        return {"name": self.name, "length_m": self.length, "closed": self.closed, "width": 2 * self.half_width,
                "s": t[:, T_S], "x": t[:, T_X], "y": t[:, T_Y], "z": t[:, T_Z], "heading": t[:, T_HD], "bank": t[:, T_BK],
                "grade": t[:, T_GR], "curvature": t[:, T_K], "kerb": t[:, T_KERB],
                "edge_left": t[:, T_HL], "edge_right": t[:, T_HR], "kerb_left": kl[::every], "kerb_right": kr[::every],
                "kerb_map": self.kerb_map}


def _periodic_smooth(a: np.ndarray, n: int, closed: bool) -> np.ndarray:
    if n <= 1:
        return a
    k = np.ones(n) / n
    if closed:
        pad = np.concatenate([a[-n:], a, a[:n]])
        return np.convolve(pad, k, "same")[n:-n]
    pad = np.concatenate([np.full(n, a[0]), a, np.full(n, a[-1])])
    return np.convolve(pad, k, "same")[n:-n]


def periodic_road_profile(road_class: str, length: float, dx: float, seed: int) -> np.ndarray:
    """ISO 8608 road heights every ``dx`` metres over ``length``, periodic so a closed track joins without a step."""
    from .scenarios import road_psd
    n = max(int(round(length / dx)), 16)
    if n % 2:
        n += 1
    rng = np.random.default_rng(seed)
    freqs = np.fft.rfftfreq(n, d=length / n)  # cycles per metre
    df = 1.0 / length
    psd = np.zeros_like(freqs)
    psd[1:] = road_psd(road_class, freqs[1:])
    amp = np.sqrt(2 * psd * df)
    ph = rng.uniform(0, 2 * np.pi, len(freqs))
    spec = amp * np.exp(1j * ph) * n / 2
    spec[0] = 0.0
    return np.fft.irfft(spec, n)


def road_from_track(track, ds: float = 1.0, roughness: str | None = "A", kerbs: bool = True, seed: int = 7,
                    vertical_curve_m: float | None = None) -> Road:
    """Stations along the centreline with heading, curvature, grade, banking, vertical curvature, the road edges and
    the kerbs.

    Grade changes between straight-and-corner segments are rounded over ``vertical_curve_m`` (a vertical curve), so
    the road surface the wheels roll over has no kinks: 25 m unless the track gives its own (a surveyed profile that is
    already smooth keeps its shorter crests). A track with surveyed edges (``edge_left``/``edge_right``) and kerbs
    (``kerb_left``/``kerb_right``, widths in metres) keeps them; otherwise the road is ``width`` wide everywhere and,
    with ``kerbs``, kerbs are placed by rule on both sides through the corners.
    """
    if vertical_curve_m is None:
        vertical_curve_m = float((getattr(track, "meta", None) or {}).get("vertical_curve_m", 25.0))
    x, y = np.asarray(track.x, float), np.asarray(track.y, float)
    z = np.zeros_like(x) if track.z is None else np.asarray(track.z, float)
    b = np.zeros_like(x) if track.bank is None else np.asarray(track.bank, float)
    hw = 0.5 * float(track.width)
    el = getattr(track, "edge_left", None)
    er = getattr(track, "edge_right", None)
    el = np.full_like(x, hw) if el is None else np.asarray(el, float)
    er = np.full_like(x, hw) if er is None else np.asarray(er, float)
    kl0, kr0 = getattr(track, "kerb_left", None), getattr(track, "kerb_right", None)
    kerb_map = kl0 is not None and kr0 is not None
    kl0 = np.zeros_like(x) if kl0 is None else np.asarray(kl0, float)
    kr0 = np.zeros_like(x) if kr0 is None else np.asarray(kr0, float)
    if track.closed:
        x, y, z, b, el, er, kl0, kr0 = (np.append(a, a[0]) for a in (x, y, z, b, el, er, kl0, kr0))
    s0 = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    L = float(s0[-1])
    if L < 20:
        raise ValueError("the track is shorter than 20 m")
    n = max(int(round(L / ds)), 32)
    su = np.linspace(0.0, L, n, endpoint=not track.closed)
    step = L / n if track.closed else L / (n - 1)
    xu, yu, zu, bu, hlu, hru = (np.interp(su, s0, a) for a in (x, y, z, b, el, er))
    # kerbs keep their ends: the width of the nearest point, not a blend into the stretch without kerb
    near = np.clip(np.searchsorted(s0, su + 1e-9) - 1, 0, len(s0) - 1)
    near = np.where((near + 1 < len(s0)) & (su - s0[near] > 0.5 * (s0[np.minimum(near + 1, len(s0) - 1)] - s0[near])),
                    near + 1, near)
    klu, kru = kl0[near], kr0[near]
    win = max(int(round(vertical_curve_m / step)), 1)
    zu = _periodic_smooth(zu, win, track.closed)
    bu = _periodic_smooth(bu, max(win // 2, 1), track.closed)
    if track.closed:
        dx = (np.roll(xu, -1) - np.roll(xu, 1)) / 2
        dy = (np.roll(yu, -1) - np.roll(yu, 1)) / 2
        dz = (np.roll(zu, -1) - np.roll(zu, 1)) / (2 * step)
        d2z = (np.roll(zu, -1) - 2 * zu + np.roll(zu, 1)) / step ** 2
    else:
        dx, dy = np.gradient(xu), np.gradient(yu)
        dz = np.gradient(zu, step)
        d2z = np.gradient(dz, step)
    hd = np.unwrap(np.arctan2(dy, dx))
    if track.closed:
        dh = (np.roll(hd, -1) - np.roll(hd, 1))
        dh = (dh + np.pi) % (2 * np.pi) - np.pi
        kap = dh / (2 * step)
    else:
        kap = np.gradient(hd, step)
    kap = _periodic_smooth(kap, 3, track.closed)
    d2z = _periodic_smooth(d2z, max(win // 3, 1), track.closed)
    grade = np.arctan(dz)
    kerb = np.zeros(n)
    if kerb_map:
        if not kerbs:
            klu, kru = np.zeros(n), np.zeros(n)
        kerb = ((klu > 0) | (kru > 0)).astype(float)
    elif kerbs:
        corner = np.abs(kap) > 1 / 300.0
        pad = max(int(round(12.0 / step)), 1)
        k2 = np.convolve(np.concatenate([corner[-pad:], corner, corner[:pad]]) if track.closed else
                         np.concatenate([np.zeros(pad), corner, np.zeros(pad)]), np.ones(2 * pad + 1), "same")[pad:-pad]
        kerb = (k2 > 0).astype(float)
        klu, kru = kerb.copy(), kerb.copy()
    else:
        klu, kru = np.zeros(n), np.zeros(n)
    table = np.zeros((n, NTC))
    table[:, T_S] = su
    table[:, T_X] = xu
    table[:, T_Y] = yu
    table[:, T_Z] = zu
    table[:, T_HD] = hd
    table[:, T_K] = kap
    table[:, T_GR] = grade
    table[:, T_BK] = bu
    table[:, T_KV] = d2z / (1 + dz * dz) ** 1.5
    table[:, T_KERB] = kerb
    table[:, T_CH] = np.cos(hd)
    table[:, T_SH] = np.sin(hd)
    table[:, T_HL] = hlu
    table[:, T_HR] = hru
    table[:, T_KL] = klu
    table[:, T_KR] = kru
    rdx = 0.05
    if roughness:
        rough = np.stack([periodic_road_profile(roughness, L, rdx, seed), periodic_road_profile(roughness, L, rdx, seed + 1)])
    else:
        rough = np.zeros((2, 4))
    return Road(track.name, table, rough, rdx, L, bool(track.closed), float(np.median(0.5 * (hlu + hru))), roughness,
                {"segments": track.meta.get("segments"), "warnings": list(track.meta.get("warnings", [])),
                 "sections": track.meta.get("sections")}, kerb_map=kerb_map)


# ------------------------------------------------------------------ vehicle parameters
def aero_table(aero, n: int = 9) -> np.ndarray:
    """The aero map tabulated on a ride-height grid (Cd, Cl_front, Cl_rear), as the interpolation in model.py gives it."""
    if len(aero.samples) >= 2:
        rf = np.array([s["rh_front"] for s in aero.samples], float)
        rr = np.array([s["rh_rear"] for s in aero.samples], float)
        fg = np.linspace(rf.min(), rf.max(), n) if np.ptp(rf) > 1e-9 else np.array([rf.mean()])
        rg = np.linspace(rr.min(), rr.max(), n) if np.ptp(rr) > 1e-9 else np.array([rr.mean()])
        tab = np.zeros((3, len(fg), len(rg)))
        for i, a in enumerate(fg):
            for j, b in enumerate(rg):
                c = aero.coefficients(a, b, 0.0)
                tab[:, i, j] = c["Cd"], c["Cl_front"], c["Cl_rear"]
        if len(fg) == 1 and len(rg) == 1:
            return np.array([1, 1, fg[0], rg[0], *tab[:, 0, 0]], float)
        if len(fg) == 1:
            fg = np.array([fg[0] - 1.0, fg[0] + 1.0])
            tab = np.repeat(tab, 2, axis=1)
        if len(rg) == 1:
            rg = np.array([rg[0] - 1.0, rg[0] + 1.0])
            tab = np.repeat(tab, 2, axis=2)
        return np.concatenate([[len(fg), len(rg)], fg, rg, tab[0].ravel(), tab[1].ravel(), tab[2].ravel()]).astype(float)
    return np.array([1, 1, aero.rh_front_nominal, aero.rh_rear_nominal, aero.Cd, aero.Cl_front, aero.Cl_rear], float)


@dataclass
class Options:
    tyre_temperature: bool = True  # the empirical temperature-grip window
    roughness: str | None = "A"  # ISO 8608 class of the track surface, None for a perfectly smooth road
    kerbs: bool = True
    driveline_stiffness: float = 18000.0  # N m/rad at the differential (half shafts and propshaft), representative
    diff_stiffness: float = 15000.0  # N m/rad across a locking differential
    clutch_capacity_factor: float = 1.4  # clutch torque capacity / peak engine torque
    mechanical_trail: float = 0.025  # m, caster trail for the steering torque
    kerb_height: float = 0.025
    kerb_width: float = 1.2
    wheel_inertia: float | None = None  # kg m^2 per wheel; None estimates it from the unsprung mass and radius
    dt: float = 0.001

    @classmethod
    def from_dict(cls, d: dict | None) -> "Options":
        d = dict(d or {})
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def wheel_inertia_estimate(v: Vehicle) -> float:
    """Wheel, tyre and brake disc spin inertia per wheel (kg m^2): 60 % of the unsprung mass at 0.75 of the radius."""
    m = 0.6 * 0.5 * (v.unsprung_mass_front + v.unsprung_mass_rear)
    R = 0.5 * (v.tire_front.R0 + v.tire_rear.R0)
    return float(max(m * (0.75 * R) ** 2, 0.3))


def vehicle_params(v: Vehicle, weather: Weather, road: Road, opts: Options) -> dict:
    """Pack the vehicle definition, weather and road for the physics kernel."""
    P = np.zeros(NP)
    pt = v.powertrain
    unit = pt.unit
    m = float(v.mass)
    muf, mur = float(v.unsprung_mass_front), float(v.unsprung_mass_rear)
    ms = m - 2 * muf - 2 * mur
    if ms <= 0.2 * m:
        raise ValueError("the unsprung masses are more than 80 % of the vehicle mass: check the vehicle definition")
    a, b = v.a, v.b
    P[P_M], P[P_MS] = m, ms
    P[P_IX], P[P_IY], P[P_IZ] = (float(x) for x in v.inertia)
    P[P_A], P[P_B], P[P_H] = a, b, v.cg_height
    P[P_TF], P[P_TR] = v.track_front, v.track_rear
    P[P_RCF], P[P_RCR] = v.roll_center_front, v.roll_center_rear
    P[P_DXS] = -2 * (muf * a - mur * b) / ms
    P[P_KF], P[P_KR] = v.wheel_rate_front, v.wheel_rate_rear
    W = m * G
    fz_f, fz_r = W * v.weight_front / 2, W * (1 - v.weight_front) / 2
    fs_f, fs_r = fz_f - muf * G, fz_r - mur * G
    if fs_f <= 0 or fs_r <= 0:
        raise ValueError("an unsprung mass is heavier than its corner's share of the vehicle: check the vehicle definition")
    P[P_FSF], P[P_FSR], P[P_FZF], P[P_FZR] = fs_f, fs_r, fz_f, fz_r
    P[P_CF] = 2 * v.damping_ratio * math.sqrt(v.wheel_rate_front * fs_f / G)
    P[P_CR] = 2 * v.damping_ratio * math.sqrt(v.wheel_rate_rear * fs_r / G)
    P[P_KAF] = v.arb_front * 180 / math.pi / v.track_front ** 2
    P[P_KAR] = v.arb_rear * 180 / math.pi / v.track_rear ** 2
    P[P_MUF], P[P_MUR] = muf, mur
    P[P_TRVF], P[P_TRVR] = v.bump_travel_front, v.bump_travel_rear
    P[P_IW] = float(opts.wheel_inertia or wheel_inertia_estimate(v))
    P[P_MAXSTEER] = math.radians(v.max_steer_deg)
    P[P_SRATIO] = v.steering_ratio
    P[P_TBMAX], P[P_BIAS] = v.max_brake_torque, v.brake_bias_front
    ev = getattr(unit, "kind", "ice") == "ev"
    P[P_EV] = 1.0 if ev else 0.0
    P[P_IE] = float(getattr(unit, "inertia", 0.15))
    if ev:
        P[P_IDLE] = 0.0
        P[P_RED] = unit.max_rpm * RPM_TO_RADS
        P[P_EVT], P[P_EVP], P[P_EVMAX], P[P_EVREG] = unit.peak_torque, unit.peak_power, unit.max_rpm * RPM_TO_RADS, unit.regen_power
        eng = np.array([[0.0, unit.max_rpm], [unit.peak_torque, unit.peak_torque]], float)
        peak_t = unit.peak_torque
    else:
        P[P_IDLE] = unit.idle_rpm * RPM_TO_RADS
        P[P_RED] = unit.redline_rpm * RPM_TO_RADS
        P[P_FRIC] = unit.friction_torque
        eng = np.array([list(map(float, unit.rpm)), list(map(float, unit.torque))], float)
        peak_t = float(np.max(unit.torque))
    P[P_FD], P[P_ETA], P[P_SHIFT] = pt.final_drive, pt.efficiency, pt.shift_time
    P[P_DRIVEN] = {"front": 0, "rear": 1, "awd": 2}.get(pt.driven_axle, 1)
    P[P_AWDF] = pt.awd_front_fraction
    P[P_DIFF] = {"open": 0, "locked": 1, "lsd": 2}.get(pt.differential.kind, 0)
    P[P_DPRE], P[P_DLP], P[P_DLC] = pt.differential.preload, pt.differential.locking_power, pt.differential.locking_coast
    P[P_CLCAP] = (1e7 if ev else opts.clutch_capacity_factor * peak_t)
    P[P_KDL], P[P_KDIFF] = opts.driveline_stiffness, opts.diff_stiffness
    P[P_RHO] = weather.density()
    P[P_AREF], P[P_CS] = v.aero.ref_area, v.aero.Cs_per_deg
    # the wind blows from wind_from_deg: its velocity points the other way
    wd = math.radians(weather.wind_from_deg)
    P[P_WX], P[P_WY] = -weather.wind_speed * math.cos(wd), -weather.wind_speed * math.sin(wd)
    spec = weather.spec()
    P[P_MU], P[P_MUG], P[P_MUKERB] = spec["mu"], spec["grass_mu"], spec["kerb_mu"]
    P[P_RRG] = 6.0
    P[P_TAMB], P[P_TTRK] = weather.air(), weather.track()
    P[P_VAQ] = weather.aquaplane_speed() if spec.get("aquaplane") else 0.0
    P[P_THERM] = 1.0 if opts.tyre_temperature else 0.0
    P[P_G] = G
    P[P_RHF], P[P_RHR] = v.aero.rh_front_nominal, v.aero.rh_rear_nominal
    P[P_MTRAIL] = opts.mechanical_trail
    P[P_HALFW] = road.half_width
    P[P_RDX] = road.rough_dx
    P[P_CLOSED] = 1.0 if road.closed else 0.0
    P[P_LEN] = road.length
    P[P_KERBH], P[P_KERBW] = opts.kerb_height, opts.kerb_width
    P[P_KERBMAP] = 1.0 if road.kerb_map else 0.0
    P[P_ROUGH] = 1.0 if road.roughness_class else 0.0
    ratios = list(map(float, pt.gear_ratios))
    P[P_NGEAR] = len(ratios)
    GR = np.array([-1.1 * ratios[0], *ratios], float)
    return {"P": P, "TF": tyre_vector(v.tire_front), "TR": tyre_vector(v.tire_rear), "GR": GR, "ENG": eng,
            "AM": aero_table(v.aero)}


def roll_stiffness_split(v: Vehicle) -> float:
    """Front share of the roll stiffness of springs and anti-roll bars (what the transient model uses)."""
    kf = v.wheel_rate_front * v.track_front ** 2 / 2 + v.arb_front * 180 / math.pi
    kr = v.wheel_rate_rear * v.track_rear ** 2 / 2 + v.arb_rear * 180 / math.pi
    return kf / (kf + kr)


LIMITATIONS = [
    "Wheels steer in parallel with no camber change, Ackermann or steering compliance.",
    "No anti-dive or anti-squat geometry: longitudinal suspension forces act at ground level.",
    "Unsprung masses carry vertical motion only; their own inertial load transfer is left out (a few % of the total).",
    "Drag, side force and downforce act at the centre of mass and the axles: no aerodynamic pitch or yaw moment.",
    "Tyre temperature uses the empirical lumped model of the tyre definition, not a validated thermal tyre model.",
    "Clutch capacity, driveline and differential stiffness, wheel inertia and steering trail are representative values "
    "unless set.",
    "No barriers or collisions; grass with reduced grip continues beyond the kerbs.",
]


class VehicleSim:
    """One car on one road in one weather, stepped by ``step``. Not thread-safe; make one per thread."""

    def __init__(self, vehicle: Vehicle, road: Road, weather: Weather | None = None, options: Options | None = None):
        self.vehicle = vehicle
        self.road = road
        self.weather = weather or Weather()
        self.opts = options or Options()
        pk = vehicle_params(vehicle, self.weather, road, self.opts)
        self.P, self.TF, self.TR, self.GR, self.ENG, self.AM = pk["P"], pk["TF"], pk["TR"], pk["GR"], pk["ENG"], pk["AM"]
        self.TRK = np.ascontiguousarray(road.table)
        self.RG = np.ascontiguousarray(road.rough)
        self.S = np.zeros(NS)
        self.OUT = np.zeros(NO)
        self.INP = np.zeros(NI)
        self.dt = float(self.opts.dt)
        self.ngear = len(vehicle.powertrain.gear_ratios)
        self.reset()

    # ---------------------------------------------------------------- set-up
    def gear_for_speed(self, speed: float) -> int:
        if speed < 1.0:
            return 1
        R = self.vehicle.wheel_radius()
        best, bestF = 1, -1.0
        for g in range(1, self.ngear + 1):
            rpm = speed / R * self.GR[g] * self.P[P_FD] / RPM_TO_RADS
            if rpm > 0.95 * self.P[P_RED] / RPM_TO_RADS:
                continue
            F = float(np.interp(rpm, self.ENG[0], self.ENG[1])) * self.GR[g]
            if F > bestF:
                best, bestF = g, F
        return best

    def shift_rpms(self) -> tuple[np.ndarray, np.ndarray]:
        """Upshift engine speeds (where the next gear gives more wheel force, or the limiter) and the downshift speeds
        that land each lower gear below its upshift point."""
        if getattr(self, "_shift", None) is None:
            pt = self.vehicle.powertrain
            red = float(self.P[P_RED] / RPM_TO_RADS)
            up = np.full(self.ngear + 1, 0.97 * red)
            try:
                for sp in pt.shift_points(self.vehicle.wheel_radius()):
                    up[sp["from_gear"]] = min(float(sp["rpm"]), 0.97 * red)
            except Exception:
                pass
            down = np.zeros(self.ngear + 1)
            for g in range(2, self.ngear + 1):
                # after a downshift from g to g-1 the engine speed rises by ratio(g-1)/ratio(g); keep it 8 % under the upshift
                down[g] = 0.92 * up[g - 1] * self.GR[g] / self.GR[g - 1]
            self._shift = (up, down)
        return self._shift

    def auto_gear(self, throttle: float = 1.0, brake: float = 0.0, up_scale: float = 1.0) -> int:
        """The gear an automatic gearbox would select now (used by keyboard driving and the automated drivers);
        ``up_scale`` below 1 changes up earlier."""
        g = int(self.S[S_GEAR])
        if self.S[S_SHT] > 0:
            return int(self.S[S_SHG])
        if self.S[S_T] - getattr(self, "_last_shift", -9.0) < 0.6 and float(self.OUT[O_LIMIT]) < 0.5:
            return g
        if g <= 0:
            return g if self.speed > 0.5 or g < 0 else 1
        up, down = self.shift_rpms()
        rpm = float(self.OUT[O_RPM])
        idle = float(self.P[P_IDLE] / RPM_TO_RADS)
        R = self.vehicle.wheel_radius()
        road_rpm = abs(float(self.S[S_VX])) / R * self.GR[g] * self.P[P_FD] / RPM_TO_RADS
        new = g
        if g < self.ngear and max(road_rpm, rpm) >= up_scale * up[g] and throttle > 0.05:
            new = g + 1
        elif g > 1 and (road_rpm < up_scale * down[g] or (road_rpm < 1.15 * idle)):
            new = g - 1
        if new != g:
            self._last_shift = float(self.S[S_T])
        return new

    def reset(self, s: float = 0.0, n: float = 0.0, speed: float = 0.0, heading_offset: float = 0.0, gear: int | None = None):
        """Put the car on the road at distance ``s``, lateral offset ``n`` (left +), travelling at ``speed``."""
        S = self.S
        S[:] = 0.0
        x, y, hd = self.road.pose(s, n)
        S[S_X], S[S_Y], S[S_PSI] = x, y, hd + heading_offset
        S[S_VX] = speed
        for i in range(4):
            tp = self.TF if i < 2 else self.TR
            fz = self.P[P_FZF] if i < 2 else self.P[P_FZR]
            S[S_W + i] = speed / (tp[TP_R0] - fz / tp[TP_KZ] / 3.0)
            S[S_TT + i] = self.weather.track() if speed < 1 else max(self.weather.track(), 0.6 * float(tp[TP_TOPT]))
            S[S_ABS + i] = 1.0
        g = gear if gear is not None else self.gear_for_speed(speed)
        S[S_GEAR] = g
        S[S_SHG] = g
        S[S_TC] = 1.0
        S[S_IDX] = -1
        S[S_CLE] = 1.0 if speed > 1 else 0.0
        ratio = self.GR[g] * self.P[P_FD] if g != 0 else 0.0
        R = self.vehicle.wheel_radius()
        S[S_WE] = max(abs(ratio) * speed / R, self.P[P_IDLE]) if self.P[P_EV] < 0.5 else ratio * speed / R
        S[S_GRIND] = -10.0
        self.INP[:] = 0.0
        self.INP[I_GEAR] = g
        self.INP[I_AUTOCL] = 1.0
        self.INP[I_REVM] = 1.0
        # settle the suspension onto the road (static deflections) with the first projection
        advance(S, self.P, self.TF, self.TR, self.GR, self.ENG, self.AM, self.TRK, self.RG, self.INP, 1, 1e-6, self.OUT)
        S[S_T] = 0.0
        S[S_LAPS] = 0.0
        S[S_LAPT] = 0.0
        S[S_S] = S[S_PREVS] if self.road.closed else S[S_S]
        S[S_OFF] = 0.0
        S[S_DIST] = 0.0
        S[S_SPIN] = 0.0
        return self

    def place(self, s: float, n: float = 0.0, speed: float = 0.0, gear: int | None = None):
        """Move the car to (s, n) at ``speed`` keeping the clock, lap count and distance (after a spin or a reset)."""
        keep = {k: float(self.S[k]) for k in (S_T, S_LAPS, S_LAPT, S_S, S_DIST, S_OFF)}
        temps = self.S[S_TT:S_TT + 4].copy()
        inp = self.INP.copy()
        self.reset(s, n, speed, gear=gear)
        for k, val in keep.items():
            self.S[k] = val
        self.S[S_TT:S_TT + 4] = temps
        self.INP[:] = inp
        self.INP[I_GEAR] = self.S[S_GEAR]
        return self

    # ---------------------------------------------------------------- stepping
    def step(self, n: int = 1, **inputs) -> np.ndarray:
        """Advance ``n`` steps. Inputs: steer (road-wheel angle, rad, + left), throttle, brake, clutch, handbrake,
        gear, auto_clutch, rev_match, abs, tc, h_pattern."""
        if inputs:
            self.set_inputs(**inputs)
        advance(self.S, self.P, self.TF, self.TR, self.GR, self.ENG, self.AM, self.TRK, self.RG, self.INP, int(n), self.dt, self.OUT)
        return self.OUT

    KEYS = {"steer": I_STEER, "throttle": I_THR, "brake": I_BRK, "clutch": I_CLU, "handbrake": I_HB, "gear": I_GEAR,
            "auto_clutch": I_AUTOCL, "rev_match": I_REVM, "abs": I_ABS, "tc": I_TC, "h_pattern": I_HPAT}

    def set_inputs(self, **inputs):
        for k, v in inputs.items():
            self.INP[self.KEYS[k]] = float(v)

    # ---------------------------------------------------------------- read-outs
    @property
    def t(self) -> float:
        return float(self.S[S_T])

    @property
    def speed(self) -> float:
        return float(math.hypot(self.S[S_VX], self.S[S_VY]))

    @property
    def gear(self) -> int:
        return int(self.S[S_GEAR])

    def snapshot(self) -> dict:
        S, O = self.S, self.OUT
        return {"t": float(S[S_T]), "x": float(S[S_X]), "y": float(S[S_Y]), "psi": float(S[S_PSI]), "s": float(S[S_S]),
                "n": float(S[S_N]), "speed": float(O[O_V]), "vx": float(S[S_VX]), "vy": float(S[S_VY]), "r": float(S[S_R]),
                "ax": float(O[O_AX]), "ay": float(O[O_AY]), "beta": float(O[O_BETA]), "rpm": float(O[O_RPM]),
                "gear": int(S[S_GEAR]), "steer": float(S[S_STEER]), "roll": float(S[S_PHI]), "pitch": float(S[S_TH]),
                "heave": float(S[S_Z]), "laps": int(S[S_LAPS]), "lap_cross": float(S[S_LAPT]),
                "fz": O[O_FZ:O_FZ + 4].tolist(), "fx": O[O_FX:O_FX + 4].tolist(), "fy": O[O_FY:O_FY + 4].tolist(),
                "alpha": O[O_ALPHA:O_ALPHA + 4].tolist(), "kappa": O[O_KAPPA:O_KAPPA + 4].tolist(),
                "surface": O[O_SURF:O_SURF + 4].tolist(), "tyre_c": O[O_TT:O_TT + 4].tolist(),
                "wheel_spin": S[S_W:S_W + 4].tolist(), "zu": S[S_ZU:S_ZU + 4].tolist(),
                "steer_torque": float(O[O_SWTQ]), "grind": bool(O[O_GRIND] > 0.5), "stalled": bool(O[O_STALL] > 0.5),
                "limiter": bool(O[O_LIMIT] > 0.5), "clutch": float(O[O_CLUTCH]), "abs": bool(O[O_ABSACT] > 0.5),
                "tc": bool(O[O_TCACT] > 0.5), "rh_front": float(O[O_RHF]), "rh_rear": float(O[O_RHR])}
