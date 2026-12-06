"""Scenario counterfactual tasks and instability metrics.

Tasks (each a unit of parallel work):
- baseline_task:  optimal allocation in one scenario (x*_s, Z_s).
- zero_tie_task:  for one base in one scenario, does forcing x*_s + 1 already satisfy the
                  counterfactual condition (trivial, zero change)? Plus the tie check.
- transfer_task:  is a counterfactual found in scenario s still valid in other scenarios?

Metrics per base, over scenarios:
- explainable_share:   share of scenarios with a valid counterfactual (zero change counts).
- support_instability: share of pairs of scenarios with a valid counterfactual whose supports differ.
- magnitude_cv:        coefficient of variation (sample sd / mean) of the norm over valid scenarios.
- validity_transfer:   mean over s of the share of tested other scenarios where the change holds.
- tie_share:           share of scenarios in which the base's optimum is tied.
"""
from __future__ import annotations

import itertools

import numpy as np

from src import counterfactual as cf


def baseline_task(inst) -> dict:
    sol = cf.solve(inst, inst.d(), inst.coverage(), inst.q())
    return {"z": sol.objective, "x": sol.x, "k_cap": sol.k_cap, "solve_s": sol.solve_s,
            "mip_gap": sol.mip_gap, "q": inst.q(), "time_limit_hits": int(sol.hit_time_limit)}


def zero_tie_task(inst, base: str, x_star: int, z_opt: float, alpha: float, tol: float,
                  max_per_base: int) -> dict:
    """Zero-change condition (one constrained solve; Z_opt is the scenario baseline) and tie check."""
    out = {"base": base, "x_star": x_star, "z_opt": z_opt}
    if x_star >= max_per_base:
        out.update({"at_max": True, "trivial": False, "z_con": None})
        times, hits = [], 0
    else:
        con = cf.solve(inst, inst.d(), inst.coverage(), inst.q(), {base: x_star + 1})
        out.update({"at_max": False, "z_con": con.objective, "trivial": bool(con.objective >= alpha * z_opt)})
        times, hits = [con.solve_s], int(con.hit_time_limit)
    tie = cf.tie_check(inst, base, x_star, z_opt, tol, max_per_base)
    out.update({"tied": tie["tied"], "z_minus": tie["z_minus"], "z_plus": tie["z_plus"]})
    out["solve_times"] = times + tie["solve_times"]
    out["time_limit_hits"] = hits + tie["time_limit_hits"]
    return out


def transfer_task(insts: list, base: str, x_stars: list[int], delta: dict[str, float], alpha: float) -> dict:
    """Condition for the same change `delta` in each of the given scenarios."""
    held, times, hits = [], [], 0
    for inst, xs in zip(insts, x_stars):
        c = cf.condition(inst, base, xs, delta, alpha)
        held.append(bool(c.holds))
        times.extend(c.solve_times)
        hits += c.time_limit_hits
    return {"held": held, "solve_times": times, "time_limit_hits": hits}


def pick_transfer_targets(n: int, k: int, bases: list[str], seed: int) -> dict[tuple[str, int], list[int]]:
    """For every (base, scenario), k other scenarios chosen at random (fixed seed, fixed order)."""
    rng = np.random.default_rng(seed)
    out = {}
    for b in bases:
        for s in range(n):
            others = [t for t in range(n) if t != s]
            out[b, s] = sorted(int(t) for t in rng.choice(others, size=min(k, len(others)), replace=False))
    return out


def support_instability(supports: list[str]) -> float:
    """Share of unordered pairs with different supports; NaN with fewer than 2."""
    if len(supports) < 2:
        return float("nan")
    pairs = list(itertools.combinations(supports, 2))
    return float(np.mean([a != b for a, b in pairs]))


def magnitude_cv(norms: list[float]) -> float:
    """Sample sd / mean of the norms; NaN with fewer than 2 or a zero mean."""
    v = np.asarray(norms, dtype=float)
    if len(v) < 2 or v.mean() == 0:
        return float("nan")
    return float(v.std(ddof=1) / v.mean())


STATES = ["none", "zero_change", "nontrivial"]


def state_switch_rate(states: list[str]) -> float:
    """Share of unordered scenario pairs whose outcome states differ."""
    return support_instability(states)


def planner_zero_task(inst, base: str, x_bar: int, z_opt: float, alpha: float) -> dict:
    """Planner view zero check: does x_base >= x_bar + 1 hold within alpha of the scenario optimum?"""
    con = cf.solve(inst, inst.d(), inst.coverage(), inst.q(), {base: x_bar + 1})
    return {"z_con": con.objective, "trivial": bool(con.objective >= alpha * z_opt),
            "solve_times": [con.solve_s], "time_limit_hits": int(con.hit_time_limit)}


def condition_task(inst, base: str, x_target_minus_1: int, delta: dict, alpha: float) -> dict:
    """Counterfactual condition for target x_target_minus_1 + 1 at the instance's demand."""
    c = cf.condition(inst, base, x_target_minus_1, delta, alpha)
    return {"holds": bool(c.holds), "z_opt": c.z_opt, "z_con": c.z_con, "solve_times": c.solve_times,
            "time_limit_hits": c.time_limit_hits}
