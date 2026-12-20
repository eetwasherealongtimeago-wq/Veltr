"""Surrogate models for expensive simulations, and Bayesian optimisation.

``GaussianProcess``: ARD squared-exponential kernel with a constant mean,
hyperparameters by maximum likelihood (multi-start L-BFGS-B). Inputs are
scaled to the unit cube and outputs standardised. It gives a predictive
standard deviation, so the UI can show where a surrogate is extrapolating.

Surrogate predictions are estimates, never results. The optimisation layer
re-runs the real simulation on any design it recommends before reporting it
as verified.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import norm


class GaussianProcess:
    def __init__(self, lower, upper, noise: float | None = None, restarts: int = 5, seed: int = 0):
        self.lo, self.hi = np.asarray(lower, float), np.asarray(upper, float)
        self.fixed_noise = noise
        self.restarts, self.seed = restarts, seed

    def _u(self, X):
        return (np.atleast_2d(X) - self.lo) / np.where(self.hi > self.lo, self.hi - self.lo, 1.0)

    def _K(self, A, B, ls, sf2):
        d = (A[:, None, :] - B[None, :, :]) / ls
        return sf2 * np.exp(-0.5 * (d * d).sum(-1))

    def _nll(self, theta):
        d = self.U.shape[1]
        ls, sf2 = np.exp(theta[:d]), np.exp(theta[d])
        sn2 = self.fixed_noise if self.fixed_noise is not None else np.exp(theta[d + 1])
        K = self._K(self.U, self.U, ls, sf2) + (sn2 + 1e-10) * np.eye(len(self.U))
        try:
            c = cho_factor(K, lower=True)
        except np.linalg.LinAlgError:
            return 1e25
        a = cho_solve(c, self.y)
        return float(0.5 * self.y @ a + np.log(np.diag(c[0])).sum())

    def fit(self, X, y):
        self.U = self._u(X)
        y = np.asarray(y, float)
        self.ym, self.ys = y.mean(), y.std() if y.std() > 0 else 1.0
        self.y = (y - self.ym) / self.ys
        d = self.U.shape[1]
        rng = np.random.default_rng(self.seed)
        nth = d + 1 + (0 if self.fixed_noise is not None else 1)
        bounds = [(np.log(0.03), np.log(10.0))] * d + [(np.log(0.05), np.log(20.0))]
        if self.fixed_noise is None:
            bounds += [(np.log(1e-8), np.log(0.5))]
        best = None
        for r in range(self.restarts):
            th0 = np.array([rng.uniform(*b) for b in bounds]) if r else np.array([np.log(0.3)] * d + [0.0] + ([np.log(1e-4)] if nth > d + 1 else []))
            res = minimize(self._nll, th0, method="L-BFGS-B", bounds=bounds)
            if best is None or res.fun < best.fun:
                best = res
        th = best.x
        self.ls, self.sf2 = np.exp(th[:d]), np.exp(th[d])
        self.sn2 = self.fixed_noise if self.fixed_noise is not None else np.exp(th[d + 1])
        K = self._K(self.U, self.U, self.ls, self.sf2) + (self.sn2 + 1e-10) * np.eye(len(self.U))
        self.c = cho_factor(K, lower=True)
        self.alpha = cho_solve(self.c, self.y)
        return self

    def predict(self, X, return_std: bool = True):
        Us = self._u(X)
        Ks = self._K(Us, self.U, self.ls, self.sf2)
        mu = Ks @ self.alpha * self.ys + self.ym
        if not return_std:
            return mu
        v = cho_solve(self.c, Ks.T)
        var = np.maximum(self.sf2 - (Ks * v.T).sum(1), 1e-12)
        return mu, np.sqrt(var) * self.ys

    def loo(self) -> dict:
        """Closed-form leave-one-out residuals (Rasmussen & Williams eq. 5.12)."""
        Kinv = cho_solve(self.c, np.eye(len(self.U)))
        res = self.alpha / np.diag(Kinv) * self.ys
        y = self.y * self.ys + self.ym
        rmse = float(np.sqrt(np.mean(res ** 2)))
        return {"rmse": rmse, "relative_rmse": rmse / max(np.ptp(y), 1e-12),
                "q2": float(1 - np.sum(res ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-30))}

    def length_scales(self) -> np.ndarray:
        return self.ls * (self.hi - self.lo)


def expected_improvement(mu, sd, best, xi: float = 0.01):
    sd = np.maximum(sd, 1e-12)
    z = (best - mu - xi) / sd
    return (best - mu - xi) * norm.cdf(z) + sd * norm.pdf(z)


def bayes_opt(f, lower, upper, n_init: int = 8, n_iter: int = 20, seed: int = 0, callback=None, X_init=None, y_init=None) -> dict:
    """Minimise an expensive scalar f with a GP and expected improvement."""
    from scipy.stats import qmc
    lo, hi = np.asarray(lower, float), np.asarray(upper, float)
    d = len(lo)
    if X_init is None:
        X = lo + qmc.LatinHypercube(d=d, seed=seed).random(n_init) * (hi - lo)
        y = np.array([float(f(x)) for x in X])
    else:
        X, y = np.atleast_2d(X_init).astype(float), np.asarray(y_init, float)
    rng = np.random.default_rng(seed)
    hist = []
    for it in range(n_iter):
        gp = GaussianProcess(lo, hi, seed=seed + it).fit(X, y)
        cand = lo + rng.random((2000 * d, d)) * (hi - lo)
        # also search locally around the incumbent
        xb = X[np.argmin(y)]
        cand = np.vstack([cand, np.clip(xb + rng.normal(0, 0.05, (500, d)) * (hi - lo), lo, hi)])
        mu, sd = gp.predict(cand)
        ei = expected_improvement(mu, sd, y.min())
        xn = cand[np.argmax(ei)]
        yn = float(f(xn))
        X, y = np.vstack([X, xn]), np.append(y, yn)
        hist.append({"iteration": it + 1, "x": xn.tolist(), "y": yn, "best": float(y.min()), "max_ei": float(ei.max())})
        if callback and callback(it + 1, xn, yn) is False:
            break
    i = int(np.argmin(y))
    return {"x": X[i], "y": float(y[i]), "X": X, "Y": y, "history": hist}
