"""MEXCLP allocation model (Daskin 1983) with Grot-style busy fraction.

maximise   sum_j d_j sum_k (1 - q) q^(k-1) y_jk
subject to sum_k y_jk <= sum_i w_ij x_i         for all j
           (binary coverage: w_ij = 1 if i in N_j, else 0;
            probabilistic coverage: w_ij = p_ij, the probability that an ambulance
            from base i reaches ZIP j within the threshold - the expected-coverage
            approximation, cf. Gago-Carro et al. 2025, Comput. Oper. Res. 107208)
           sum_i x_i = P
           0 <= x_i <= max_per_base, integer;  k = 1..K
           y_jk binary (binary coverage) or continuous in [0, 1] (probabilistic coverage).
Because the weights (1 - q) q^(k-1) decrease in k, the optimal y fills levels in order,
so no ordering constraint y_jk >= y_j(k+1) is needed. With continuous y the objective
is the piecewise-linear interpolation of the MEXCLP coverage curve in fractional capacity.

`min_alloc` adds x_i >= value constraints (used for counterfactuals).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import math

import numpy as np
import pandas as pd
import pulp
from scipy.stats import norm

from src import travel


@dataclass
class Solution:
    status: str
    objective: float
    x: dict[str, int]
    solve_s: float
    hit_time_limit: bool
    k_cap: int
    coverage_count: dict[str, float] = field(default_factory=dict)  # sum_i w_ij x_i
    mip_gap: float = float("nan")                                   # (bound - objective) / objective
    continuous_y: bool = False

    def cap_binds(self) -> bool:
        """True if some ZIP has more capacity in range than the k cap can count."""
        if self.continuous_y:
            return any(v > self.k_cap + 1e-9 for v in self.coverage_count.values())
        return any(math.floor(v + 1e-9) > self.k_cap for v in self.coverage_count.values())


def coverage_sets_for_period(osrm: pd.DataFrame, a: float, b_t: float, dispatch_delay: float,
                             threshold: float) -> dict[str, list[str]]:
    """N_j under the calibrated response times of one period."""
    return travel.coverage_sets(travel.response_times(osrm, a, b_t, dispatch_delay), threshold)


def weights_of(Nj) -> dict[str, float]:
    """Coverage weights for one ZIP: a list of bases means weight 1 each."""
    return Nj if isinstance(Nj, dict) else {i: 1.0 for i in Nj}


def radius_weight(t: np.ndarray, radius: float, taper_width: float = 0.0) -> np.ndarray:
    """1 for t <= radius, falling linearly to 0 at radius + taper_width (hard cut if width is 0)."""
    if taper_width <= 0:
        return (t <= radius).astype(float)
    return np.clip((radius + taper_width - t) / taper_width, 0.0, 1.0)


def probabilistic_coverage(tau: pd.DataFrame, threshold: float, sigma: float, radius: float,
                           taper_width: float = 0.0) -> dict[str, dict[str, float]]:
    """p_ij = Phi((ln threshold - ln tau_ij) / sigma) x radius weight; tau rows = bases."""
    t = tau.to_numpy(dtype=float)
    p = norm.cdf((np.log(threshold) - np.log(t)) / sigma) * radius_weight(t, radius, taper_width)
    cols, idx = list(tau.columns), list(tau.index)
    return {cols[j]: {idx[i]: float(p[i, j]) for i in range(len(idx)) if p[i, j] > 0} for j in range(len(cols))}


def coverage_for(tau: pd.DataFrame, threshold: float, mode: str, sigma: float | None = None,
                 radius: float | None = None, taper_width: float = 0.0):
    """Coverage weights by ZIP under the configured coverage model."""
    if mode == "binary":
        return travel.coverage_sets(tau, threshold)
    if mode == "probabilistic":
        return probabilistic_coverage(tau, threshold, sigma, radius, taper_width)
    raise ValueError(f"unknown coverage model {mode!r}")


def solve_mexclp(d: dict[str, float], N: dict, bases: list[str], P: int, q: float,
                 max_per_base: int, k_cap: int, time_limit_s: float, mip_gap: float,
                 min_alloc: dict[str, int] | None = None, threads: int | None = None,
                 continuous_y: bool = False, fix_alloc: dict[str, int] | None = None) -> Solution:
    """Build and solve one MEXCLP instance with HiGHS (PuLP 4 API: variables via prob.add_variable)."""
    prob = pulp.LpProblem("mexclp", pulp.LpMaximize)
    x = {i: prob.add_variable(f"x_{i}", 0, max_per_base, cat="Integer") for i in bases}
    w = [(1 - q) * q ** (k - 1) for k in range(1, k_cap + 1)]
    y = {}
    W = {j: weights_of(Nj) for j, Nj in N.items()}
    for j, Wj in W.items():
        cap = sum(Wj.values()) * max_per_base                   # more is never reachable
        kmax = min(k_cap, math.ceil(cap - 1e-9) if continuous_y else math.floor(cap + 1e-9), P)
        for k in range(1, kmax + 1):
            y[j, k] = prob.add_variable(f"y_{j}_{k}", 0, 1, cat="Continuous" if continuous_y else "Binary")
    prob += pulp.lpSum(d[j] * w[k - 1] * v for (j, k), v in y.items())
    for j, Wj in W.items():
        yj = [y[j, k] for k in range(1, k_cap + 1) if (j, k) in y]
        if yj:
            prob += pulp.lpSum(yj) <= pulp.lpSum(w_ * x[i] for i, w_ in Wj.items()), f"cov_{j}"
    prob += pulp.lpSum(x.values()) == P, "fleet"
    for i, m in (min_alloc or {}).items():
        prob += x[i] >= m, f"min_{i}"
    for i, m in (fix_alloc or {}).items():
        prob += x[i] == m, f"fix_{i}"

    solver = pulp.HiGHS(msg=False, timeLimit=time_limit_s, gapRel=mip_gap, threads=threads)
    t0 = time.perf_counter()
    stats = prob.solve(solver)                              # PuLP 4 returns LpSolveStats
    dt = time.perf_counter() - t0
    xs = {i: int(round(v.value() or 0)) for i, v in x.items()}
    cov = {j: float(sum(w_ * xs[i] for i, w_ in Wj.items())) for j, Wj in W.items()}
    obj = float(stats.objective) if stats.has_solution else float("nan")
    gap = abs(stats.best_bound - obj) / max(abs(obj), 1e-12) if stats.has_solution else float("nan")
    return Solution(status=stats.status.name, objective=obj, x=xs, solve_s=dt,
                    hit_time_limit=dt >= time_limit_s * 0.98, k_cap=k_cap, coverage_count=cov, mip_gap=gap,
                    continuous_y=continuous_y)


def solve_with_k_cap(d, N, bases, P, q, cfg: dict, min_alloc=None, fix_alloc=None) -> tuple[Solution, list[int]]:
    """Solve, raising the k cap by `k_cap_step` until it no longer binds. Returns (solution, caps tried)."""
    k = cfg["k_cap"]
    tried = []
    continuous_y = any(isinstance(v, dict) for v in N.values())   # probabilistic weights -> continuous y
    while True:
        tried.append(k)
        sol = solve_mexclp(d, N, bases, P, q, cfg["max_per_base"], k,
                           cfg["solver"]["time_limit_s"], cfg["solver"]["mip_gap"], min_alloc,
                           cfg["solver"].get("threads"), continuous_y, fix_alloc)
        if not sol.cap_binds() or k >= cfg["k_cap_max"]:
            return sol, tried
        k = min(k + cfg["k_cap_step"], cfg["k_cap_max"])


def expected_coverage_share(sol: Solution, d: dict[str, float]) -> float:
    """Objective as a share of total demand weight (expected share of demand covered)."""
    return sol.objective / sum(d.values())


def share_with_any_cover(sol: Solution, d: dict[str, float]) -> float:
    """Share of demand weight in ZIPs whose expected number of units in range is at least 1."""
    tot = sum(d.values())
    return sum(v for j, v in d.items() if sol.coverage_count[j] >= 1) / tot


def allocation_frame(sols: dict, bases: list[str]) -> pd.DataFrame:
    return pd.DataFrame({key: [s.x[i] for i in bases] for key, s in sols.items()},
                        index=pd.Index(bases, name="zipcode"))


def demand_weights(zrates: pd.DataFrame, period: str, column: str) -> dict[str, float]:
    """Demand weight d_j for one period from zip_period_rates."""
    s = zrates[zrates["period"] == period].set_index("zipcode")[column]
    return {z: float(v) for z, v in s.items()}


def check_alloc_sum(sol: Solution, P: int) -> bool:
    return int(np.sum(list(sol.x.values()))) == P
