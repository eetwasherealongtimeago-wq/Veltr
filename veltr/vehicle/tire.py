"""Pacejka Magic Formula tyre model (MF 5.2 structure, steady state + first-order transients).

Sign convention (Veltr vehicle frame): positive slip angle ``alpha`` produces
positive lateral force, and positive slip ratio ``kappa`` (driving) produces
positive longitudinal force. Camber ``gamma`` is positive when the wheel top
leans toward +Fy, so camber thrust adds to Fy. The coefficients are the
magnitudes of the usual ISO-signed MF parameters, so published sets can be
entered with ``MagicFormulaTire.from_iso``.

Included: pure-slip Fx/Fy with load sensitivity and camber, combined slip
through the MF weighting functions G_xa / G_yk, pneumatic-trail aligning
moment, rolling resistance, relaxation-length lag, and an empirical
temperature-grip window.

Not included: MF 6.x inflation-pressure terms, turn slip, belt dynamics.
The temperature model is an empirical lumped model, not a validated thermal
tyre model.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np


def _mf(B, C, D, E, x):
    Bx = B * x
    return D * np.sin(C * np.arctan(Bx - E * (Bx - np.arctan(Bx))))


@dataclass
class MagicFormulaTire:
    name: str = "Passenger car tyre (representative)"
    Fz0: float = 4000.0  # nominal load (N)
    R0: float = 0.3135  # unloaded radius (m)
    width: float = 0.205
    kz: float = 210000.0  # vertical stiffness (N/m)
    cz: float = 500.0  # vertical damping (N s/m)
    # ---- longitudinal, pure slip
    pCx1: float = 1.685
    pDx1: float = 1.210
    pDx2: float = -0.037
    pDx3: float = 0.0
    pEx1: float = 0.344
    pEx2: float = 0.095
    pEx3: float = -0.020
    pEx4: float = 0.0
    pKx1: float = 21.51
    pKx2: float = -0.163
    pKx3: float = 0.245
    pHx1: float = 0.0
    pHx2: float = 0.0
    pVx1: float = 0.0
    pVx2: float = 0.0
    # ---- lateral, pure slip
    pCy1: float = 1.30
    pDy1: float = 0.990
    pDy2: float = -0.145
    pDy3: float = 11.23
    pEy1: float = -1.003
    pEy2: float = -0.537
    pEy3: float = 0.083
    pEy4: float = 0.0
    pKy1: float = 19.5
    pKy2: float = 2.130
    pKy3: float = 0.028
    pHy1: float = 0.0
    pHy2: float = 0.0
    pHy3: float = 0.0
    pVy1: float = 0.0
    pVy2: float = 0.0
    pVy3: float = 0.532  # camber thrust (per rad, x Fz)
    pVy4: float = -0.039
    # ---- combined slip
    rBx1: float = 12.35
    rBx2: float = 10.77
    rCx1: float = 1.092
    rEx1: float = 0.0
    rEx2: float = 0.0
    rHx1: float = 0.0
    rBy1: float = 6.461
    rBy2: float = 4.196
    rBy3: float = 0.0
    rCy1: float = 1.081
    rEy1: float = 0.0
    rEy2: float = 0.0
    rHy1: float = 0.0
    rHy2: float = 0.0
    rVy1: float = 0.0
    rVy2: float = 0.0
    rVy3: float = 0.0
    rVy4: float = 35.44
    rVy5: float = 1.9
    rVy6: float = 10.71
    # ---- aligning moment (pneumatic trail)
    qBz1: float = 10.0
    qCz1: float = 1.15
    qDz1: float = 0.09  # peak trail / R0
    qEz1: float = -1.5
    # ---- rolling resistance  Fr = Fz (qsy1 + qsy3 |V|/Vref + qsy4 (V/Vref)^4)
    qsy1: float = 0.012
    qsy3: float = 0.0
    qsy4: float = 0.0005
    Vref: float = 16.7
    # ---- transients
    relaxation_length_y: float = 0.45  # m at Fz0
    relaxation_length_x: float = 0.15
    # ---- empirical temperature window (grip multiplier)
    T_opt: float = 80.0  # C
    T_window: float = 60.0  # C half-width where grip falls by `T_loss`
    T_loss: float = 0.15
    thermal_capacity: float = 9000.0  # J/K (tread + carcass lumped)
    thermal_h0: float = 15.0  # W/K at standstill (to the air and the road)
    thermal_h1: float = 2.2  # W/K per m/s (forced convection)
    heat_fraction: float = 0.6  # share of sliding power entering the tread (the rolling loss is added in full)
    lambda_mu: float = 1.0  # road friction scaling (1 dry asphalt, ~0.6 wet, ~0.1 ice)
    notes: str = ("Representative passenger tyre (~205/60R15): MF 5.2 structure with coefficients tuned to typical "
                  "behaviour (cornering stiffness ~1050 N/deg and peak slip angle ~9 deg at 4 kN, mu ~1.0 lateral / "
                  "1.2 longitudinal). Not a specific product; load measured .tir data for quantitative work.")
    meta: dict = field(default_factory=dict)

    # ---------------------------------------------------------------- pure slip
    def _dfz(self, Fz):
        return (np.maximum(Fz, 1e-6) - self.Fz0) / self.Fz0

    def grip_factor(self, temperature=None):
        if temperature is None:
            return self.lambda_mu
        x = (np.asarray(temperature, float) - self.T_opt) / self.T_window
        return self.lambda_mu * np.maximum(1.0 - self.T_loss * x * x, 0.35)

    def mu_y(self, Fz, gamma=0.0, temperature=None):
        dfz = self._dfz(Fz)
        return (self.pDy1 + self.pDy2 * dfz) * (1 - self.pDy3 * gamma ** 2) * self.grip_factor(temperature)

    def mu_x(self, Fz, gamma=0.0, temperature=None):
        dfz = self._dfz(Fz)
        return (self.pDx1 + self.pDx2 * dfz) * (1 - self.pDx3 * gamma ** 2) * self.grip_factor(temperature)

    def cornering_stiffness(self, Fz, gamma=0.0):
        Fz = np.maximum(Fz, 1e-6)
        return self.pKy1 * self.Fz0 * np.sin(2 * np.arctan(Fz / (self.pKy2 * self.Fz0))) * (1 - self.pKy3 * np.abs(gamma))

    def slip_stiffness(self, Fz):
        Fz = np.maximum(Fz, 1e-6)
        dfz = self._dfz(Fz)
        return Fz * (self.pKx1 + self.pKx2 * dfz) * np.exp(self.pKx3 * dfz)

    def fx_pure(self, kappa, Fz, gamma=0.0, temperature=None):
        Fz = np.maximum(Fz, 0.0)
        dfz = self._dfz(Fz)
        kx = kappa + self.pHx1 + self.pHx2 * dfz
        D = self.mu_x(Fz, gamma, temperature) * Fz
        E = np.minimum((self.pEx1 + self.pEx2 * dfz + self.pEx3 * dfz ** 2) * (1 - self.pEx4 * np.sign(kx)), 1.0)
        K = self.slip_stiffness(Fz)
        B = K / (self.pCx1 * D + 1e-9)
        return _mf(B, self.pCx1, D, E, kx) + Fz * (self.pVx1 + self.pVx2 * dfz)

    def fy_pure(self, alpha, Fz, gamma=0.0, temperature=None):
        Fz = np.maximum(Fz, 0.0)
        dfz = self._dfz(Fz)
        ay = alpha + self.pHy1 + self.pHy2 * dfz + self.pHy3 * gamma
        D = self.mu_y(Fz, gamma, temperature) * Fz
        E = np.minimum((self.pEy1 + self.pEy2 * dfz) * (1 - (self.pEy3 + self.pEy4 * gamma) * np.sign(ay)), 1.0)
        K = self.cornering_stiffness(Fz, gamma)
        B = K / (self.pCy1 * D + 1e-9)
        SV = Fz * ((self.pVy1 + self.pVy2 * dfz) + (self.pVy3 + self.pVy4 * dfz) * gamma)
        return _mf(B, self.pCy1, D, E, ay) + SV

    # ---------------------------------------------------------------- combined
    def forces(self, kappa, alpha, Fz, gamma=0.0, temperature=None):
        """Combined-slip (Fx, Fy, Mz). Works on scalars or numpy arrays."""
        kappa = np.asarray(kappa, float)
        alpha = np.asarray(alpha, float)
        Fz = np.maximum(np.asarray(Fz, float), 0.0)
        dfz = self._dfz(Fz)
        Fx0 = self.fx_pure(kappa, Fz, gamma, temperature)
        Fy0 = self.fy_pure(alpha, Fz, gamma, temperature)
        # G_xa : reduction of Fx by slip angle
        Bxa = self.rBx1 * np.cos(np.arctan(self.rBx2 * kappa))
        Exa = np.minimum(self.rEx1 + self.rEx2 * dfz, 1.0)
        a_s = alpha + self.rHx1
        Gxa = np.cos(self.rCx1 * np.arctan(Bxa * a_s - Exa * (Bxa * a_s - np.arctan(Bxa * a_s)))) / \
            np.cos(self.rCx1 * np.arctan(Bxa * self.rHx1 - Exa * (Bxa * self.rHx1 - np.arctan(Bxa * self.rHx1))))
        # G_yk : reduction of Fy by slip ratio
        Byk = self.rBy1 * np.cos(np.arctan(self.rBy2 * (alpha - self.rBy3)))
        Eyk = np.minimum(self.rEy1 + self.rEy2 * dfz, 1.0)
        SHyk = self.rHy1 + self.rHy2 * dfz
        k_s = kappa + SHyk
        Gyk = np.cos(self.rCy1 * np.arctan(Byk * k_s - Eyk * (Byk * k_s - np.arctan(Byk * k_s)))) / \
            np.cos(self.rCy1 * np.arctan(Byk * SHyk - Eyk * (Byk * SHyk - np.arctan(Byk * SHyk))))
        DVyk = self.mu_y(Fz, gamma, temperature) * Fz * (self.rVy1 + self.rVy2 * dfz + self.rVy3 * gamma) * np.cos(np.arctan(self.rVy4 * alpha))
        SVyk = DVyk * np.sin(self.rVy5 * np.arctan(self.rVy6 * kappa))
        Fx = np.maximum(Gxa, 0.0) * Fx0
        Fy = np.maximum(Gyk, 0.0) * Fy0 + SVyk
        # aligning moment from pneumatic trail on the pure-slip lateral force, reduced by combined slip
        t = self.qDz1 * self.R0 * Fz / self.Fz0 * np.cos(self.qCz1 * np.arctan(self.qBz1 * alpha - self.qEz1 * (self.qBz1 * alpha - np.arctan(self.qBz1 * alpha))))
        Mz = -t * np.cos(alpha) * Fy
        return Fx, Fy, Mz

    def rolling_resistance(self, Fz, V):
        v = np.abs(V) / self.Vref
        return np.maximum(Fz, 0.0) * (self.qsy1 + self.qsy3 * v + self.qsy4 * v ** 4)

    def loaded_radius(self, Fz):
        return self.R0 - np.maximum(Fz, 0.0) / self.kz

    def effective_rolling_radius(self, Fz):
        # radial tyres: R_e ~ R0 - delta/3 (between loaded and free radius)
        return self.R0 - np.maximum(Fz, 0.0) / self.kz / 3.0

    # ---------------------------------------------------------------- envelopes
    def peak_lateral(self, Fz, gamma=0.0, temperature=None, n: int = 400):
        a = np.linspace(0.0, 0.35, n)
        F = self.fy_pure(a, Fz, gamma, temperature)
        i = int(np.argmax(F))
        return float(F[i]), float(a[i])

    def peak_longitudinal(self, Fz, temperature=None, n: int = 400):
        k = np.linspace(0.0, 0.5, n)
        F = self.fx_pure(k, Fz, 0.0, temperature)
        i = int(np.argmax(F))
        return float(F[i]), float(k[i])

    def friction_ellipse(self, Fz, n_dir: int = 36, temperature=None) -> np.ndarray:
        """Combined-slip force envelope (Fx, Fy) by scanning slip directions."""
        pts = []
        for th in np.linspace(-np.pi, np.pi, n_dir, endpoint=False):
            s = np.linspace(0.0, 0.6, 120)
            k, a = s * np.cos(th), s * np.sin(th) * 0.6
            Fx, Fy, _ = self.forces(k, a, Fz, 0.0, temperature)
            i = int(np.argmax(np.hypot(Fx, Fy)))
            pts.append((float(Fx[i]), float(Fy[i])))
        return np.array(pts)

    # ---------------------------------------------------------------- transients / thermal
    def relax(self, alpha_lag, alpha, V, dt, Fz=None):
        """First-order slip-angle lag: d(alpha')/dt = |V|/sigma (alpha - alpha')."""
        sigma = self.relaxation_length_y * (1.0 if Fz is None else np.sqrt(np.maximum(Fz, 1.0) / self.Fz0))
        k = np.abs(V) / max(sigma, 1e-3) * dt
        return alpha_lag + (alpha - alpha_lag) * (1 - np.exp(-k))

    def temperature_step(self, T, sliding_power, V, T_ambient, dt, rolling_power=0.0):
        """Lumped tread temperature: C dT/dt = f P_slide + P_roll - h(V)(T - T_amb). Empirical."""
        h = self.thermal_h0 + self.thermal_h1 * abs(V)
        dT = (self.heat_fraction * sliding_power + rolling_power - h * (T - T_ambient)) / self.thermal_capacity
        return T + dT * dt

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "MagicFormulaTire":
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)

    @classmethod
    def from_iso(cls, params: dict, **kw) -> "MagicFormulaTire":
        """Build from an ISO-signed MF parameter dict (e.g. read from a .tir file)."""
        flip = {"pDy1", "pKy1", "pDy3", "pVy3", "rBx2", "rVy6", "pEy3"}
        d = {}
        for k, v in params.items():
            if k in cls.__dataclass_fields__:
                d[k] = abs(v) if k in flip else v
        d.update(kw)
        return cls(**d)


def read_tir(path: str) -> dict:
    """Parse the coefficients of a .tir (TNO/Adams MF) tyre property file into ISO-signed names.

    Use with ``MagicFormulaTire.from_iso(read_tir(path))``.
    """
    names = {"FNOMIN": "Fz0", "UNLOADED_RADIUS": "R0", "WIDTH": "width", "VERTICAL_STIFFNESS": "kz", "VERTICAL_DAMPING": "cz"}
    out = {}
    with open(path, errors="replace") as fh:
        for line in fh:
            line = line.split("$")[0].strip()
            if "=" not in line or line.startswith("["):
                continue
            k, v = (t.strip() for t in line.split("=", 1))
            try:
                val = float(v.strip("'"))
            except ValueError:
                continue
            ku = k.upper()
            if ku in names:
                out[names[ku]] = val
            elif ku.startswith("QS"):
                out[ku.lower()] = val  # rolling resistance: QSY1 -> qsy1
            elif len(ku) >= 4 and ku[0] in "PRQ":
                out[ku[0].lower() + ku[1] + ku[2:].lower()] = val  # PCX1 -> pCx1
    return out


def racing_slick() -> MagicFormulaTire:
    """Generic racing slick: illustrative values (higher grip, stiffer, narrower thermal window).

    Not data for any real tyre. Fit your own coefficients (``read_tir``) for
    quantitative work.
    """
    return MagicFormulaTire(
        name="Racing slick (generic, illustrative)", Fz0=3000.0, R0=0.33, width=0.305, kz=280000.0,
        pDx1=1.65, pDx2=-0.10, pKx1=30.0, pDy1=1.60, pDy2=-0.12, pDy3=4.0, pKy1=22.0, pKy2=2.6, pCy1=1.35,
        pEy1=-0.6, pEy2=-0.3, pVy3=0.30, relaxation_length_y=0.35, T_opt=90.0, T_window=45.0, T_loss=0.25,
        thermal_capacity=12000.0, thermal_h0=20.0, thermal_h1=3.6,
        qsy1=0.015, notes="Illustrative slick parameters; replace with measured data for quantitative work.")


TIRES = {"passenger": MagicFormulaTire, "slick": racing_slick}
