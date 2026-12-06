"""Worker tuning before Stage 5 (decision 2026-12-04).

Times the same 20 scenario-demand solves (2 scenarios x [baseline, 8 marginal bases
forced to x* + 1, one tie fix], gap from config) at several worker counts, reports
total solves per second, and projects the Stage 5 runtime (30 scenarios, consecutive
jobs of under 60 minutes) from the best rate.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from src import counterfactual as cf  # noqa: E402
from src import load, model, scenarios  # noqa: E402
from stage4_counterfactuals import build_instance  # noqa: E402

WORKER_COUNTS = [4, 6, 8, 12]
N_TUNING_SCENARIOS = 2


def timed_solve(inst, min_alloc, fix_alloc) -> dict:
    """One MIP at the instance's demand; returns the in-worker solve time."""
    t0 = time.perf_counter()
    sol = cf.solve(inst, inst.d(), inst.coverage(), inst.q(), min_alloc, fix_alloc)
    return {"solve_s": sol.solve_s, "task_s": time.perf_counter() - t0, "objective": sol.objective}


def _noop(i):
    return i


def main() -> None:
    cfg = load.load_config()
    period, rho = cfg["stage4"]["period"], cfg["rho"]
    out_dir = load.ROOT / cfg["paths"]["outputs_dir"] / "stage5"
    out_dir.mkdir(parents=True, exist_ok=True)
    s4_dir = load.ROOT / cfg["paths"]["outputs_dir"] / f"stage4_{cfg['coverage']['output_tag']}"

    inst = build_instance(cfg, period, rho)
    base_sol, _ = model.solve_with_k_cap(inst.d(), inst.coverage(), inst.zips, inst.fleet, inst.q(), cfg)
    inst.k_cap = base_sol.k_cap
    L = pd.read_csv(s4_dir / "losses_all_bases.csv", dtype={"zipcode": str}).set_index("zipcode")
    sel = list(L[L["selected"]].index)
    x_star = base_sol.x

    per = pd.read_csv(load.ROOT / cfg["paths"]["processed_dir"] / "periods.csv")
    sc = scenarios.scenario_set(load.read_rates(cfg, "train"), per, period, N_TUNING_SCENARIOS,
                                cfg["scenarios"]["horizon_weeks"], cfg["seed"])
    tasks = []
    for s, demand in sc.items():
        si = scenarios.apply_to_instance(inst, demand)
        tasks.append((si, None, None))
        tasks += [(si, {z: x_star[z] + 1}, None) for z in sel]
        z_tie = next(z for z in sel if x_star[z] > 0)
        tasks.append((si, None, {z_tie: x_star[z_tie] - 1}))
    print(f"== Worker tuning: {period}, rho {rho}, fleet {inst.fleet}, gap {cfg['solver']['mip_gap']}, "
          f"{len(tasks)} scenario-demand solves from {N_TUNING_SCENARIOS} scenarios ==")

    rows = []
    for w in WORKER_COUNTS:
        Parallel(n_jobs=w, backend=cfg["parallel"]["backend"])(delayed(_noop)(i) for i in range(w))  # warm pool
        t0 = time.perf_counter()
        res = Parallel(n_jobs=w, backend=cfg["parallel"]["backend"], timeout=cfg["parallel"]["task_timeout_s"])(
            delayed(timed_solve)(*t) for t in tasks)
        wall = time.perf_counter() - t0
        st = [r["solve_s"] for r in res]
        rows.append({"workers": w, "solves": len(res), "wall_s": wall, "solves_per_s": len(res) / wall,
                     "median_solve_s": float(np.median(st)), "max_solve_s": float(np.max(st))})
        print(f"  {w:2d} workers: {len(res)} solves in {wall:6.1f} s -> {len(res) / wall:.2f} solves/s; "
              f"median in-worker solve {np.median(st):.2f} s, max {np.max(st):.2f} s")
    T = pd.DataFrame(rows)
    T.to_csv(out_dir / "worker_tuning.csv", index=False)
    best = T.loc[T["solves_per_s"].idxmax()]
    print(f"  Best: {int(best['workers'])} workers ({best['solves_per_s']:.2f} solves/s)")
    project(cfg, float(best["solves_per_s"]), int(best["workers"]), s4_dir, out_dir)


def project(cfg: dict, rate: float, workers: int, s4_dir: Path, out_dir: Path) -> None:
    """Stage 5 (and the Stage 6 weekday_night scenario job) at the tuned rate."""
    D = pd.read_csv(s4_dir / "counterfactuals_mean_demand.csv", dtype={"zipcode": str})
    nb, ns = len(D), cfg["scenarios"]["n"]
    nd = len(cfg["counterfactual"]["features"]) + 1
    steps = cfg["counterfactual"]["bisection_steps"]
    avg_dir = float(D["solves"].mean())                  # Stage 4 average direction solves per base
    worst_dir = nd * (1 + steps) * 2
    transfer = nb * ns * 10 * 2                          # validity transfer: 10 other scenarios, <= 2 solves
    exp = ns * (1 + nb * (2 + 2 + avg_dir)) + transfer   # baseline + zero check + tie check + directions
    worst = ns * (1 + nb * (2 + 2 + worst_dir)) + transfer
    te, tw = exp / rate / 60, worst / rate / 60
    job = cfg["max_job_minutes"]
    print(f"\n== Stage 5 projection: {nb} bases x {ns} scenarios, {workers} workers at {rate:.2f} solves/s ==")
    print(f"  Per base and scenario: 2 zero-check + 2 tie-check + directions (Stage 4 average {avg_dir:.1f}, "
          f"worst {worst_dir}); 1 baseline per scenario; validity transfer {transfer:,} solves at most")
    print(f"  Expected {exp:,.0f} solves -> {te:.0f} min ({int(np.ceil(te / (0.9 * job)))} jobs of under {job} min)")
    print(f"  Worst    {worst:,.0f} solves -> {tw:.0f} min ({int(np.ceil(tw / (0.9 * job)))} jobs of under {job} min)")
    verdict = "within" if tw <= 120 else ("expected within, worst over" if te <= 120 else "OVER")
    print(f"  120-minute total limit: {verdict}")
    print("  Stage 6 weekday_night scenario job: same solve count; its speed is not yet timed (fleet 75).")
    pd.DataFrame([{"stage": "stage5", "workers": workers, "solves_per_s": rate, "solves_expected": exp,
                   "solves_worst": worst, "minutes_expected": te, "minutes_worst": tw}]).to_csv(
        out_dir / "projection.csv", index=False)


if __name__ == "__main__":
    main()
