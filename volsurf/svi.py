"""Raw SVI per expiry and an SSVI surface across expiries, with numerical arbitrage checks.

Raw SVI (Gatheral 2004):  w(k) = a + b (rho (k - m) + sqrt((k - m)^2 + s^2))
SSVI (Gatheral and Jacquier 2014):  w(k, theta) = theta/2 (1 + rho phi k + sqrt((phi k + rho)^2 + 1 - rho^2)),
with power-law phi(theta) = eta / (theta^gamma (1 + theta)^(1 - gamma)).
Arbitrage is checked numerically on a grid rather than assumed: butterfly via Durrleman's
g(k) >= 0, calendar via total variance non-decreasing in maturity at fixed k.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

K_GRID = np.linspace(-1.0, 1.0, 401)


def svi_w(k, a, b, rho, m, s):
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + s ** 2))


def durrleman_g(k, w_fn, h=1e-4):
    w = w_fn(k)
    w1 = (w_fn(k + h) - w_fn(k - h)) / (2 * h)
    w2 = (w_fn(k + h) - 2 * w + w_fn(k - h)) / h ** 2
    return (1 - k * w1 / (2 * w)) ** 2 - w1 ** 2 / 4 * (1 / w + 0.25) + w2 / 2


def fit_svi(k, w, weights):
    """Least squares on total variance, several starts; weights ~ 1 / bid-ask width."""
    best = None
    wmin = max(w.min(), 1e-6)
    for m0 in (k[np.argmin(w)], 0.0):
        for rho0 in (-0.5, 0.0, 0.3):
            x0 = [wmin * 0.5, 0.1, rho0, m0, 0.1]
            lb = [-1.0, 1e-6, -0.999, -1.5, 1e-4]
            ub = [w.max() * 2, 5.0, 0.999, 1.5, 3.0]
            try:
                r = least_squares(lambda p: weights * (svi_w(k, *p) - w), x0, bounds=(lb, ub), max_nfev=4000)
            except ValueError:
                continue
            p = r.x
            if p[0] + p[1] * p[4] * np.sqrt(1 - p[2] ** 2) < 0:   # keep minimum total variance non-negative
                continue
            if best is None or r.cost < best.cost:
                best = r
    return best.x


def ssvi_w(k, theta, rho, eta, gamma):
    phi = eta / (theta ** gamma * (1 + theta) ** (1 - gamma))
    return theta / 2 * (1 + rho * phi * k + np.sqrt((phi * k + rho) ** 2 + 1 - rho ** 2))


def fit_ssvi(slices):
    """slices: list of (T, k, w, weights) sorted by T. Fits rho, eta, gamma and one theta per expiry.

    theta is kept non-decreasing by fitting log-increments; butterfly freedom is imposed with the
    Gatheral-Jacquier sufficient conditions theta*phi*(1+|rho|) <= 4 and theta*phi^2*(1+|rho|) <= 4,
    added as penalties so the optimiser stays inside them.
    """
    n = len(slices)
    atm = np.array([max(np.interp(0.0, s[1], s[2]), 1e-5) for s in slices])
    atm = np.maximum.accumulate(atm)
    inc0 = np.log(np.diff(np.concatenate([[0.0], atm])) + 1e-6)
    x0 = np.concatenate([[-0.2, 1.0, 0.4], inc0])

    def unpack(x):
        rho, eta, gamma = np.tanh(x[0]), np.exp(x[1]), 1 / (1 + np.exp(-x[2])) * 0.5
        theta = np.cumsum(np.exp(x[3:]))
        return rho, eta, gamma, theta

    def resid(x):
        rho, eta, gamma, theta = unpack(x)
        r = [s[3] * (ssvi_w(s[1], th, rho, eta, gamma) - s[2]) for s, th in zip(slices, theta)]
        phi = eta / (theta ** gamma * (1 + theta) ** (1 - gamma))
        c1 = np.maximum(0, theta * phi * (1 + abs(rho)) - 4)
        c2 = np.maximum(0, theta * phi ** 2 * (1 + abs(rho)) - 4)
        return np.concatenate(r + [1e3 * c1, 1e3 * c2])

    x0[1] = np.log(1.0)
    r = least_squares(resid, x0, max_nfev=20000)
    return unpack(r.x)


def butterfly_violation(w_fn, k=K_GRID):
    g = durrleman_g(k, w_fn)
    return bool(np.any(g < -1e-8)) or bool(np.any(w_fn(k) <= 0))


def overlap_grid(r1, r2, n=201):
    lo, hi = max(r1[0], r2[0]), min(r1[1], r2[1])
    return np.linspace(lo, hi, n) if hi > lo else np.array([0.0])


def calendar_violations(w_fns, ranges):
    """Count adjacent expiry pairs whose total variance decreases somewhere on the strikes both quote."""
    bad = 0
    for (f1, r1), (f2, r2) in zip(zip(w_fns, ranges), zip(w_fns[1:], ranges[1:])):
        k = overlap_grid(r1, r2)
        if np.any(f2(k) < f1(k) - 1e-9):
            bad += 1
    return bad


def essvi_w(k, theta, rho, psi):
    """Extended SSVI slice (Hendriks and Martini 2019): per-expiry theta, rho and psi = theta * phi."""
    phi = psi / theta
    return theta / 2 * (1 + rho * phi * k + np.sqrt((phi * k + rho) ** 2 + 1 - rho ** 2))


def fit_essvi(slices, k_grid=np.linspace(-1.0, 1.0, 201)):
    """Slice-by-slice eSSVI calibration from the shortest expiry out.

    Each slice must satisfy the Gatheral-Jacquier butterfly conditions psi(1+|rho|) <= 4 and
    psi^2 (1+|rho|) <= 4 theta, and lie on or above the previous slice on k_grid (no calendar
    arbitrage). Constraints enter as steep penalties; the result is checked numerically afterwards.
    """
    params, prev = [], None
    for T, k, w, wt in slices:
        atm = max(float(np.interp(0.0, k, w)), 1e-6)
        best = None
        for rho0 in (-0.4, -0.1, 0.2):
            for psi0 in (0.1 * np.sqrt(atm), 0.5 * np.sqrt(atm)):
                x0 = [np.log(atm), np.arctanh(rho0), np.log(psi0)]

                def resid(x, k=k, w=w, wt=wt, prev=prev):
                    th, rho, psi = np.exp(x[0]), np.tanh(x[1]), np.exp(x[2])
                    r = wt * (essvi_w(k, th, rho, psi) - w)
                    pen = [max(0.0, psi * (1 + abs(rho)) - 3.999), max(0.0, psi ** 2 * (1 + abs(rho)) - 4 * th)]
                    if prev is not None:
                        gap = essvi_w(k_grid, *prev) - essvi_w(k_grid, th, rho, psi)
                        pen.append(np.sqrt(np.sum(np.maximum(gap, 0.0) ** 2)))
                    return np.concatenate([r, 1e4 * np.median(wt) * np.array(pen)])

                r = least_squares(resid, x0, max_nfev=5000)
                if best is None or r.cost < best.cost:
                    best = r
        p = (float(np.exp(best.x[0])), float(np.tanh(best.x[1])), float(np.exp(best.x[2])))
        params.append(p)
        prev = p
    return params

