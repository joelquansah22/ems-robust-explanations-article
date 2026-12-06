"""Counterfactual explanations for MEXCLP allocations.

For base i with optimal allocation x_i*, find the smallest change delta to ZIP i's
features such that the allocation with x_i >= x_i* + 1 is (near-)optimal:

    Z_constrained(delta) >= alpha * Z_optimal(delta)

Features of ZIP i, each changed relative to its baseline:
- rate_per_hour:        ZIP i's call rate  (also feeds the busy fraction q)
- lt_share:             ZIP i's share of life-threatening calls (capped at 1)
- travel_factor_local:  multiplier (1 + delta) on travel times into ZIP i (supported, but
                        not in the active feature set since 2026-12-04).
The active features come from config `counterfactual.features`.
Demand weight d_i = rate_i x lt_share_i. Distance = sum_f |delta_f| / max_change_f.

Search: directional bisection along each single-feature direction and one joint
direction (all active features moved by the same scaled step s in [0, 1]).
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import model

FEATURES = ["rate_per_hour", "lt_share", "travel_factor_local"]   # all supported features


@dataclass
class Instance:
    """Everything needed to build the MEXCLP for one period and demand vector."""
    zips: list[str]
    rate: pd.Series            # calls per hour by ZIP
    lt_share: pd.Series        # life-threatening share by ZIP
    travel: pd.DataFrame       # a + b_t x OSRM, rows = bases, columns = ZIPs (minutes)
    dispatch_delay: float
    threshold: float
    fleet: int
    busy_hours: float          # hours an ambulance is busy per call (travel + service) / 60
    q_cap: float
    cfg: dict
    k_cap: int                 # starting k cap (raised automatically if it binds)
    coverage_mode: str = "binary"   # "binary" or "probabilistic"
    sigma: float | None = None      # log-sd of travel time (probabilistic coverage)
    radius: float | None = None     # dispatch radius (minutes); taper starts here
    taper_width: float = 0.0        # p falls linearly to 0 over this many minutes past the radius

    def d(self, rate=None, lt=None) -> dict[str, float]:
        r = self.rate if rate is None else rate
        s = self.lt_share if lt is None else lt
        return {z: float(r[z] * s[z]) for z in self.zips}

    def q(self, rate=None) -> float:
        r = self.rate if rate is None else rate
        return min(self.q_cap, float(r.sum()) * self.busy_hours / self.fleet)

    def coverage(self, travel=None) -> dict:
        """Coverage weights by ZIP (lists for binary, {base: p} for probabilistic)."""
        tr = self.travel if travel is None else travel
        return model.coverage_for(tr + self.dispatch_delay, self.threshold, self.coverage_mode,
                                  self.sigma, self.radius, self.taper_width)


def direction_vectors(features: list[str] = FEATURES) -> dict[str, dict[str, float]]:
    """Unit directions in scaled feature space; 'joint' moves all active features together."""
    dirs = {f: {g: float(g == f) for g in features} for f in features}
    dirs["joint"] = {g: 1.0 for g in features}
    return dirs


def deltas(direction: dict[str, float], s: float, max_change: dict[str, float]) -> dict[str, float]:
    """Relative change per active feature at step s in [0, 1] along a direction."""
    return {f: s * v * max_change[f] for f, v in direction.items()}


def scaled_norm(delta: dict[str, float], max_change: dict[str, float]) -> float:
    return float(sum(abs(v) / max_change[f] for f, v in delta.items()))


def changed_inputs(inst: Instance, base: str, delta: dict[str, float]):
    """Demand weights, coverage sets and busy fraction after changing ZIP `base`'s features."""
    rate = inst.rate.copy()
    lt = inst.lt_share.copy()
    rate[base] *= 1 + delta.get("rate_per_hour", 0.0)
    lt[base] = min(1.0, lt[base] * (1 + delta.get("lt_share", 0.0)))
    tr = inst.travel
    if delta.get("travel_factor_local", 0.0) != 0:
        tr = tr.copy()
        tr[base] = tr[base] * (1 + delta["travel_factor_local"])
    return inst.d(rate, lt), inst.coverage(tr), inst.q(rate)


class SuspendedSolve(RuntimeError):
    pass


def solve(inst: Instance, d, N, q, min_alloc=None, fix_alloc=None) -> model.Solution:
    cfg = dict(inst.cfg)
    cfg["k_cap"] = inst.k_cap
    sol, _ = model.solve_with_k_cap(d, N, inst.zips, inst.fleet, q, cfg, min_alloc, fix_alloc)
    if sol.solve_s > 2 * inst.cfg["solver"]["time_limit_s"]:
        # Wall time far beyond the limit means the process was suspended (e.g. system standby);
        # the result is not trusted and is not saved, so a rerun recomputes it.
        raise SuspendedSolve(f"solve took {sol.solve_s:.0f} s, over twice the time limit")
    if sol.status == "Optimal":
        return sol
    if sol.status == "TimeLimit" and np.isfinite(sol.objective):
        sol.hit_time_limit = True            # kept with its incumbent; callers count and report it
        return sol
    raise RuntimeError(f"solver status {sol.status}")


@dataclass
class Check:
    holds: bool
    z_opt: float
    z_con: float
    solves: int
    solve_times: list[float]
    time_limit_hits: int


def condition(inst: Instance, base: str, x_star: int, delta: dict[str, float], alpha: float) -> Check:
    """Does forcing x_base >= x_star + 1 stay within alpha of the optimum after the change?"""
    d, N, q = changed_inputs(inst, base, delta)
    opt = solve(inst, d, N, q)
    if opt.x[base] >= x_star + 1:                          # the free optimum already gives the extra unit
        return Check(True, opt.objective, opt.objective, 1, [opt.solve_s], int(opt.hit_time_limit))
    con = solve(inst, d, N, q, {base: x_star + 1})
    holds = con.objective >= alpha * opt.objective
    return Check(holds, opt.objective, con.objective, 2, [opt.solve_s, con.solve_s],
                 int(opt.hit_time_limit) + int(con.hit_time_limit))


def search_direction(inst: Instance, base: str, x_star: int, name: str, direction: dict[str, float],
                     cf_cfg: dict) -> dict:
    """Far end first, then bisection for the smallest step s at which the condition holds."""
    mc, alpha, steps = cf_cfg["max_change"], cf_cfg["alpha"], cf_cfg["bisection_steps"]
    solves, times, hits = 0, [], 0

    def check(s):
        nonlocal solves, hits
        c = condition(inst, base, x_star, deltas(direction, s, mc), alpha)
        solves += c.solves
        times.extend(c.solve_times)
        hits += c.time_limit_hits
        return c

    far = check(1.0)
    out = {"direction": name, "valid": far.holds, "solves": 0, "solve_times": [], "time_limit_hits": 0}
    if far.holds:
        lo, hi = 0.0, 1.0                                   # condition fails at 0 (checked at selection)
        for _ in range(steps):
            mid = (lo + hi) / 2
            if check(mid).holds:
                hi = mid
            else:
                lo = mid
        dl = deltas(direction, hi, mc)
        out.update({"step": hi, "delta": dl, "norm": scaled_norm(dl, mc),
                    "support": [f for f in FEATURES if dl.get(f, 0) != 0]})
    out.update({"solves": solves, "solve_times": times, "time_limit_hits": hits})
    return out


def timed_search(inst: Instance, base: str, x_star: int, name: str, cf_cfg: dict) -> dict:
    """One direction for one base, with its wall time (a unit of parallel work)."""
    t0 = time.perf_counter()
    out = search_direction(inst, base, x_star, name, direction_vectors(cf_cfg["features"])[name], cf_cfg)
    out["runtime_s"] = time.perf_counter() - t0
    return out


def combine(base: str, x_star: int, res: list[dict]) -> dict:
    """Counterfactual for one base from its per-direction results: smallest valid norm wins."""
    valid = [r for r in res if r["valid"]]
    best = min(valid, key=lambda r: r["norm"]) if valid else None
    return {
        "base": base, "x_star": x_star, "directions": res,
        "valid_directions": [r["direction"] for r in valid],
        "best_direction": best["direction"] if best else None,
        "support": best["support"] if best else None,
        "magnitude": best["delta"] if best else None,
        "norm": best["norm"] if best else None,
        "solves": sum(r["solves"] for r in res),
        "solve_times": [t for r in res for t in r["solve_times"]],
        "time_limit_hits": sum(r["time_limit_hits"] for r in res),
        "runtime_s": sum(r.get("runtime_s", 0.0) for r in res),
    }


def explain_base(inst: Instance, base: str, x_star: int, cf_cfg: dict) -> dict:
    """Counterfactual for one base, all four directions in sequence (no parallelism)."""
    return combine(base, x_star, [timed_search(inst, base, x_star, n, cf_cfg)
                                  for n in direction_vectors(cf_cfg["features"])])


def flip_profile(inst: Instance, base: str, x_star: int, direction: dict[str, float], cf_cfg: dict,
                 n_points: int) -> tuple[list[float], list[bool], list[float]]:
    """Condition at evenly spaced steps 0..1 along one direction (single-flip check)."""
    pts = list(np.linspace(0, 1, n_points))
    held, times = [], []
    for s in pts:
        c = condition(inst, base, x_star, deltas(direction, s, cf_cfg["max_change"]), cf_cfg["alpha"])
        held.append(c.holds)
        times.extend(c.solve_times)
    return pts, held, times


def flip_task(inst: Instance, base: str, x_star: int, name: str, cf_cfg: dict, n_points: int) -> dict:
    """Single-flip profile for one base and direction (a unit of parallel work)."""
    pts, held, times = flip_profile(inst, base, x_star, direction_vectors(cf_cfg["features"])[name], cf_cfg,
                                    n_points)
    return {"points": pts, "held": held, "times": times}


def n_flips(held: list[bool]) -> int:
    return int(sum(a != b for a, b in zip(held, held[1:])))


def tie_check(inst: Instance, base: str, x_star: int, z_opt: float, tol: float, max_per_base: int,
              d=None, N=None, q=None) -> dict:
    """Is the optimum unique for `base`? Re-solve with x_base fixed to x* - 1 and x* + 1.

    Tied if either objective is within `tol` of z_opt. Infeasible sides (x* = 0 or
    x* = max_per_base) are skipped. Defaults to the instance's own demand.
    """
    d = inst.d() if d is None else d
    N = inst.coverage() if N is None else N
    q = inst.q() if q is None else q
    out = {"base": base, "x_star": x_star, "z_opt": z_opt, "tol": tol}
    times, hits = [], 0
    for side, val in (("minus", x_star - 1), ("plus", x_star + 1)):
        if val < 0 or val > max_per_base:
            out[f"z_{side}"] = None
            continue
        sol = solve(inst, d, N, q, fix_alloc={base: val})
        out[f"z_{side}"] = sol.objective
        times.append(sol.solve_s)
        hits += int(sol.hit_time_limit)
    out["tied"] = any(out[f"z_{s}"] is not None and z_opt - out[f"z_{s}"] <= tol for s in ("minus", "plus"))
    out["solve_times"] = times
    out["time_limit_hits"] = hits
    return out
