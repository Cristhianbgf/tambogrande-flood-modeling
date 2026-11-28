"""Rating curve Q = a * (h - h0)^b: evaluation, fitting and error metrics."""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares


def rating_q(h, a: float, b: float, h0: float):
    """Discharge from level; NaN where h <= h0 (the curve is undefined there)."""
    h = np.asarray(h, dtype=float)
    d = h - h0
    return np.where(d > 0, a * np.power(np.where(d > 0, d, 1.0), b), np.nan)


def fit_rating(h, q, weight_power: float = 0.0) -> dict:
    """Fit a, b, h0 by least squares.

    Residuals are (Q_fit - Q_obs) / Q_obs**weight_power. With 0 (default) the fit minimises
    absolute discharge errors, so floods dominate; with 1 it minimises relative errors, so low
    flows weigh as much as floods. Only pairs with Q > 0 are used. Several starting points
    avoid poor local minima.
    """
    h = np.asarray(h, dtype=float)
    q = np.asarray(q, dtype=float)
    ok = np.isfinite(h) & np.isfinite(q) & (q > 0)
    h, q = h[ok], q[ok]
    if h.size < 5:
        raise ValueError("Too few points to fit a rating curve")
    hmin = h.min()
    best = None
    for b0 in (1.0, 1.5, 2.0, 3.0):
        for gap in (0.05, 0.3, 1.0):
            h00 = hmin - gap
            a0 = float(np.median(q / np.power(h - h00, b0)))

            def resid(p):
                a, b, h0 = np.exp(p[0]), p[1], p[2]
                return (a * np.power(h - h0, b) - q) / np.power(q, weight_power)

            lo = [-np.inf, 0.3, hmin - 10.0]
            hi = [np.inf, 6.0, hmin - 1e-3]
            res = least_squares(resid, [np.log(a0), b0, h00], bounds=(lo, hi))
            if best is None or res.cost < best.cost:
                best = res
    a, b, h0 = float(np.exp(best.x[0])), float(best.x[1]), float(best.x[2])
    return {"a": a, "b": b, "h0": h0, "n": int(h.size),
            "h_min": float(h.min()), "h_max": float(h.max())}


def metrics(q_obs, q_fit) -> dict:
    q_obs, q_fit = np.asarray(q_obs, float), np.asarray(q_fit, float)
    ss_res = np.sum((q_obs - q_fit) ** 2)
    ss_tot = np.sum((q_obs - q_obs.mean()) ** 2)
    return {"r2": float(1 - ss_res / ss_tot),
            "bias_m3s": float(np.mean(q_fit - q_obs)),
            "bias_pct": float(100 * np.sum(q_fit - q_obs) / np.sum(q_obs)),
            "mare_pct": float(100 * np.mean(np.abs(q_fit - q_obs) / q_obs))}


def tercile_errors(q_obs, q_fit) -> list[dict]:
    """Bias and mean absolute relative error within terciles of observed discharge."""
    q_obs, q_fit = np.asarray(q_obs, float), np.asarray(q_fit, float)
    edges = np.quantile(q_obs, [0, 1 / 3, 2 / 3, 1])
    out = []
    for i, name in enumerate(("low", "mid", "high")):
        m = (q_obs >= edges[i]) & (q_obs <= edges[i + 1]) if i == 2 else \
            (q_obs >= edges[i]) & (q_obs < edges[i + 1])
        out.append({"tercile": name, "q_from": float(edges[i]), "q_to": float(edges[i + 1]),
                    "n": int(m.sum()),
                    "bias_pct": float(100 * np.sum(q_fit[m] - q_obs[m]) / np.sum(q_obs[m])),
                    "mare_pct": float(100 * np.mean(np.abs(q_fit[m] - q_obs[m]) / q_obs[m]))})
    return out
