"""Travel-time model, its calibration, and coverage sets.

Travel time from base i to ZIP j in period t:      a + b_t x OSRM_ij
Response time used for coverage:                    a + b_t x OSRM_ij + dispatch_delay
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear


def response_times(osrm: pd.DataFrame, a: float, b_t: float, dispatch_delay: float) -> pd.DataFrame:
    """Calibrated response-time matrix (minutes), same layout as the OSRM matrix."""
    return a + b_t * osrm + dispatch_delay


def coverage_sets(tau: pd.DataFrame, threshold: float) -> dict[str, list[str]]:
    """N_j: bases i that reach demand ZIP j within the threshold."""
    ok = tau.to_numpy(dtype=float) <= threshold
    idx = np.array(tau.index)
    return {j: list(idx[ok[:, c]]) for c, j in enumerate(tau.columns)}


def zips_covered_per_base(tau: pd.DataFrame, threshold: float) -> pd.Series:
    """Number of demand ZIPs each base reaches within the threshold (own ZIP included)."""
    return (tau <= threshold).sum(axis=1)


def fit_travel(osrm_q: np.ndarray, obs_q: np.ndarray, a_bounds, b_bounds):
    """Fit a shared a and b_t per period to observed quantiles (least squares on relative error).

    osrm_q, obs_q: arrays of shape (n_periods, n_quantiles). For fixed dispatch
    decisions the simulated quantile is exactly a + b_t x quantile(OSRM), so the
    relative residual (a + b_t x osrm_q) / obs_q - 1 is linear in the parameters.
    Parameter vector: [a, b_1, ..., b_k]. Returns (a, b, result).
    """
    k, nq = osrm_q.shape
    rows = []
    for t in range(k):
        for q in range(nq):
            r = np.zeros(k + 1)
            r[0] = 1.0 / obs_q[t, q]
            r[1 + t] = osrm_q[t, q] / obs_q[t, q]
            rows.append(r)
    lo = np.r_[a_bounds[0], np.full(k, b_bounds[0])]
    hi = np.r_[a_bounds[1], np.full(k, b_bounds[1])]
    res = lsq_linear(np.array(rows), np.ones(len(rows)), bounds=(lo, hi))
    return float(res.x[0]), res.x[1:], res


def on_bound(x: np.ndarray, bounds, tol: float = 1e-3) -> np.ndarray:
    """True where a parameter sits on (within tol of) either bound."""
    x = np.atleast_1d(x)
    return (np.abs(x - bounds[0]) <= tol) | (np.abs(x - bounds[1]) <= tol)


def read_travel_params(path) -> tuple[float, dict[str, float]]:
    """Calibrated (a, b_t by period) from data/processed/travel_factors.csv."""
    f = pd.read_csv(path)
    return float(f["a_min"].iloc[0]), dict(zip(f["period"], f["b"]))
