"""Stage 6 projection (section 0): time representative solves, project every job, stop if over the limit.

1. Baseline solve for each mean-demand setting (checkpointed; reused by the mean-demand job).
2. Two constrained solves per setting (a random base forced to x* + 1) as the timing sample.
3. Projected solves per job; time = solves / rate, where the rate is the measured Stage 5
   throughput scaled by (Stage 5 median solve / this setting's median solve).
Exit code 2 if the expected total exceeds stage6.max_total_minutes.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import counterfactual as cf  # noqa: E402
from src import instability as ins  # noqa: E402
from src import load, parallel, setting  # noqa: E402


def constrained_sample(inst, base: str, x_star: int) -> dict:
    sol = cf.solve(inst, inst.d(), inst.coverage(), inst.q(), {base: x_star + 1})
    return {"solve_s": sol.solve_s, "hit": bool(sol.hit_time_limit)}


def main() -> int:
    cfg = load.load_config()
    s6, cf_cfg = cfg["stage6"], cfg["counterfactual"]
    out_dir = load.ROOT / cfg["paths"]["outputs_dir"] / "stage6"
    out_dir.mkdir(parents=True, exist_ok=True)
    ck_root = load.ROOT / cfg["paths"]["checkpoints_dir"] / "stage6_md"
    log_path = out_dir / "parallel_events.log"
    sts = setting.settings_list(cfg)
    insts = {st.key: setting.build_instance(cfg, st) for st in sts}
    for st in sts:
        (ck_root / st.key).mkdir(parents=True, exist_ok=True)
    print(f"== Stage 6 projection: {len(sts)} mean-demand settings, {cfg['n_jobs']} workers ==")
    base, restarts = parallel.run_tasks([(ck_root / st.key / "baseline.json", ins.baseline_task, (insts[st.key],))
                                         for st in sts], cfg, log_path)
    base = dict(zip([st.key for st in sts], base))
    rng = np.random.default_rng(cfg["seed"])
    tasks, keys = [], []
    for st in sts:
        b = base[st.key]
        insts[st.key].k_cap = int(b["k_cap"])
        free = [z for z, v in b["x"].items() if v < cfg["max_per_base"]]
        for z in rng.choice(free, size=2, replace=False):
            tasks.append((ck_root / st.key / f"timing_{z}.json", constrained_sample, (insts[st.key], str(z), b["x"][z])))
            keys.append(st.key)
    samp, restarts = parallel.run_tasks(tasks, cfg, log_path, False, restarts)
    t_by = pd.DataFrame({"key": keys, "solve_s": [s["solve_s"] for s in samp]}).groupby("key")["solve_s"].median()
    base_rate, base_med = s6["stage5_rate_solves_per_s"], s6["stage5_median_solve_s"]

    nd, steps = len(cf_cfg["features"]) + 1, cf_cfg["bisection_steps"]
    avg_dir, worst_dir = 16.9, nd * (1 + steps) * 2          # Stage 4 average; worst case per base
    rows = []
    for st in sts:
        b = base[st.key]
        free = sum(v < cfg["max_per_base"] for v in b["x"].values())
        rate = base_rate * base_med / t_by[st.key]
        e = 1 + free + 8 * (avg_dir + 2)
        w = 1 + 38 + 8 * (worst_dir + 2)
        rows.append({"job": "mean demand", "item": st.key, "solve_s": t_by[st.key], "q": b["q"],
                     "fleet": insts[st.key].fleet, "solves_exp": e, "solves_worst": w,
                     "min_exp": e / rate / 60, "min_worst": w / rate / 60})

    # scenario jobs, from Stage 5 counts
    S = pd.read_csv(load.ROOT / cfg["paths"]["outputs_dir"] / "stage5" / "scenario_counterfactuals.csv",
                    dtype={"zipcode": str})
    ns, k = cfg["scenarios"]["n"], cfg["scenarios"]["transfer_n"]
    low = S[S["x_star"] < S["x_star_mean"]]
    own_avg = float(S.loc[~S["trivial"], "solves"].mean())
    xbar_same = S.groupby("zipcode").apply(lambda g: (g["x_star"] == g["x_star_mean"]).all())
    moving = S[S["zipcode"].isin(xbar_same[~xbar_same].index)]
    pl_extra_e = len(low) * (1 + own_avg) + int(moving["valid"].sum()) * k * 1.5
    pl_extra_w = len(low) * (1 + worst_dir) + len(moving) * k * 2
    frac_e = pl_extra_e / 5605
    robust_e, robust_w = (1 + steps) * ns * 1.5, (1 + steps) * ns * 2
    peak_rate = base_rate * base_med / t_by["weekday_peak/main"]
    night_rate = base_rate * base_med / t_by["weekday_night/main"]
    own_e, own_w = 5605, ns * (1 + 8 * (4 + worst_dir)) + 8 * ns * k * 2
    rows += [
        {"job": "scenarios", "item": "weekday_peak planner view (new target solves)", "solves_exp": pl_extra_e,
         "solves_worst": pl_extra_w, "min_exp": pl_extra_e / peak_rate / 60, "min_worst": pl_extra_w / peak_rate / 60},
        {"job": "scenarios", "item": "weekday_night own view (as Stage 5)", "solves_exp": own_e, "solves_worst": own_w,
         "min_exp": own_e / night_rate / 60, "min_worst": own_w / night_rate / 60},
        {"job": "scenarios", "item": "weekday_night planner view (new target solves)", "solves_exp": own_e * frac_e,
         "solves_worst": pl_extra_w, "min_exp": own_e * frac_e / night_rate / 60,
         "min_worst": pl_extra_w / night_rate / 60},
        {"job": "robust", "item": "weekday_peak (6 bases)", "solves_exp": 6 * robust_e, "solves_worst": 6 * robust_w,
         "min_exp": 6 * robust_e / peak_rate / 60, "min_worst": 6 * robust_w / peak_rate / 60},
        {"job": "robust", "item": "weekday_night (up to 8 bases)", "solves_exp": 8 * robust_e,
         "solves_worst": 8 * robust_w, "min_exp": 8 * robust_e / night_rate / 60,
         "min_worst": 8 * robust_w / night_rate / 60},
    ]
    P = pd.DataFrame(rows)
    P.to_csv(out_dir / "projection.csv", index=False)
    with pd.option_context("display.width", 200, "display.precision", 2, "display.max_rows", 100):
        print(P.to_string(index=False))
    g = P.groupby("job")[["solves_exp", "min_exp", "min_worst"]].sum()
    print("\n" + g.round(1).to_string())
    tot_e, tot_w = P["min_exp"].sum(), P["min_worst"].sum()
    print(f"\n  Planner view, weekday_peak: {len(low)} (scenario, base) cases with x*_s below the mean-demand x*; "
          f"{int((S['x_star'] > S['x_star_mean']).sum())} above (zero change, no solve)")
    print(f"  TOTAL Stage 6: expected {tot_e:.0f} min, worst {tot_w:.0f} min (limit {s6['max_total_minutes']} min); "
          f"pool restarts {restarts}")
    if tot_e > s6["max_total_minutes"]:
        print("STOP: expected total exceeds the limit; not starting.")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
