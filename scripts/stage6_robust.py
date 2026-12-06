"""Stage 6 robust counterfactuals (decision 2026-12-04) for one main period.

Bases with planner-view explainable_share >= stage6.cuts.c_robust.min_explainable (cut c); one direction per base
(its most common valid direction among nontrivial scenarios); planner target x_bar + 1.
The robust change is the smallest step s in (0, 1] (bisection, `bisection_steps`) at which the
condition holds in at least `robust_validity` of the scenarios. Far end first; validity is assumed
to rise with s (as in 4.2). If the condition already holds with zero change in at least
`robust_validity` of scenarios, the robust change is zero.
Usage: stage6_robust.py --period weekday_peak
Exit codes: 0 finished, 3 job time used (rerun to resume), 4 Stage 6 total budget used.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import counterfactual as cf  # noqa: E402
from src import load, parallel, scenarios, setting  # noqa: E402


def robust_check(inst, base: str, x_bar: int, delta: dict, alpha: float) -> dict:
    c = cf.condition(inst, base, x_bar, delta, alpha)
    return {"holds": bool(c.holds), "solve_times": c.solve_times, "time_limit_hits": c.time_limit_hits}


def main(period: str) -> int:
    cfg = load.load_config()
    cf_cfg, s6 = cfg["counterfactual"], cfg["stage6"]
    cut = s6["cuts"]["c_robust"]                                   # cut c: fewer steps, higher eligibility
    ns, alpha, steps, mc = setting.n_scenarios(cfg, period), cf_cfg["alpha"], cut["bisection_steps"], cf_cfg["max_change"]
    need = cfg["robust_validity"]
    out_root = load.ROOT / cfg["paths"]["outputs_dir"] / "stage6"
    sdir = out_root / "scenarios" / period
    ck = load.ROOT / cfg["paths"]["checkpoints_dir"] / "stage6_robust" / period
    ck.mkdir(parents=True, exist_ok=True)
    M = pd.read_csv(sdir / "instability_by_base.csv", dtype={"zipcode": str})
    M = M[M["view"] == "planner"].set_index("zipcode")
    S = pd.read_csv(sdir / "scenario_counterfactuals.csv", dtype={"zipcode": str})
    S = S[S["view"] == "planner"]
    elig = list(M[M["explainable_share"] >= cut["min_explainable"]].index)
    print(f"== Stage 6 robust counterfactuals: {period}, {ns} scenarios, {steps} bisection steps; eligible "
          f"(explainable_share >= {cut['min_explainable']}): {elig}; not eligible: "
          f"{[z for z in M.index if z not in elig]} ==")

    inst = setting.build_instance(cfg, setting.Setting(period))
    b0 = json.loads((load.ROOT / cfg["paths"]["checkpoints_dir"] / "stage6_md" / period / "main" / "baseline.json")
                    .read_text())
    inst.k_cap = int(b0["k_cap"])
    per = pd.read_csv(load.ROOT / cfg["paths"]["processed_dir"] / "periods.csv")
    sc = scenarios.scenario_set(load.read_rates(cfg, "train"), per, period, ns, cfg["scenarios"]["horizon_weeks"],
                                cfg["seed"])
    insts = {s: scenarios.apply_to_instance(inst, d) for s, d in sc.items()}
    for s in range(ns):                                           # k caps found in the scenario baselines
        bf = (load.ROOT / cfg["paths"]["checkpoints_dir"] /
              (f"stage5_{cfg['coverage']['output_tag']}" if period == cfg["stage5"]["period"]
               else f"stage6_scen/{period}") / f"base_s{s}.json")
        insts[s].k_cap = max(inst.k_cap, int(json.loads(bf.read_text())["k_cap"]))
    dirs = cf.direction_vectors(cf_cfg["features"])
    runner = parallel.ChunkRunner(cfg, out_root / "runtime_state.json", out_root / "parallel_events.log",
                                  s6["resume_hard_stop_minutes"])

    state = {}
    for z in elig:
        zero = float(M.loc[z, "share_zero_change"])
        d = M.loc[z, "most_common_direction"]
        if zero >= need:
            state[z] = {"done": True, "result": "zero change", "step": 0.0, "validity": zero, "direction": None}
        elif not isinstance(d, str):
            state[z] = {"done": True, "result": "no nontrivial direction", "direction": None}
        else:
            state[z] = {"done": False, "direction": d, "lo": 0, "hi": 2 ** steps, "checked_far": False,
                        "validity_at": {}}

    def tasks_for(z, kstep):
        d = state[z]["direction"]
        delta = cf.deltas(dirs[d], kstep / 2 ** steps, mc)
        xbar = int(M.loc[z, "x_bar"])
        return [(ck / f"rb_{z}_{d}_{kstep}of{2 ** steps}_s{s}.json", robust_check, (insts[s], z, xbar, delta, alpha))
                for s in range(ns)]

    try:
        for rnd in range(steps + 1):
            work = {}
            for z, st in state.items():
                if st["done"]:
                    continue
                kstep = 2 ** steps if not st["checked_far"] else (st["lo"] + st["hi"]) // 2
                work[z] = kstep
            if not work:
                break
            allt = [t for z, kk in work.items() for t in tasks_for(z, kk)]
            res = runner.run(f"round {rnd}", allt)
            for i, (z, kk) in enumerate(work.items()):
                v = float(np.mean([r["holds"] for r in res[i * ns:(i + 1) * ns]]))
                st = state[z]
                st["validity_at"][kk] = v
                if not st["checked_far"]:
                    st["checked_far"] = True
                    if v < need:
                        st.update({"done": True, "result": "none within bounds"})
                elif v >= need:
                    st["hi"] = kk
                else:
                    st["lo"] = kk
                if not st["done"] and st["hi"] - st["lo"] <= 1:
                    st.update({"done": True, "result": "robust", "step": st["hi"] / 2 ** steps,
                               "validity": st["validity_at"][st["hi"]]})
    except parallel.JobTimeUsed as e:
        print(f"\nJOB TIME USED during '{e}' after {runner.elapsed() / 60:.1f} min; rerun to resume.")
        return 3
    except parallel.TotalBudgetUsed as e:
        print(f"\nHARD STOP: real compute passed {s6['resume_hard_stop_minutes']} min during '{e}'.")
        return 4

    rows = []
    for z in M.index:
        g = S[(S["zipcode"] == z) & (S["state"] == "nontrivial")]
        med = float(g["norm"].median()) if len(g) else np.nan
        same_dir = g[g["best_direction"] == M.loc[z, "most_common_direction"]]
        r = {"period": period, "zipcode": z, "explainable_share": M.loc[z, "explainable_share"],
             "eligible": z in elig, "bisection_steps": steps, "n_scenarios": ns, "median_single_norm": med,
             "median_single_norm_same_direction": float(same_dir["norm"].median()) if len(same_dir) else np.nan}
        if z in state:
            st = state[z]
            r.update({"result": st["result"], "direction": st.get("direction")})
            if st["result"] == "robust":
                delta = cf.deltas(dirs[st["direction"]], st["step"], mc)
                r.update({"step": st["step"], "robust_norm": cf.scaled_norm(delta, mc), "validity": st["validity"],
                          **{f"robust_delta_{f}": v for f, v in delta.items()}})
            elif st["result"] == "zero change":
                r.update({"step": 0.0, "robust_norm": 0.0, "validity": st["validity"]})
            elif "validity_at" in st and 2 ** steps in st["validity_at"]:
                r["validity_at_bound"] = st["validity_at"][2 ** steps]
            r["validity_profile"] = json.dumps({f"{k}/{2 ** steps}": v for k, v in
                                                sorted(st.get("validity_at", {}).items())})
        else:
            r["result"] = "not eligible"
        if pd.notna(r.get("robust_norm", np.nan)) and med > 0:
            r["norm_ratio_robust_to_median"] = r["robust_norm"] / med
        rows.append(r)
    R = pd.DataFrame(rows)
    R.to_csv(sdir / "robust_counterfactuals.csv", index=False)
    with pd.option_context("display.width", 250, "display.precision", 3, "display.max_columns", 30):
        print(R.drop(columns=["validity_profile"], errors="ignore").to_string(index=False))
    print(f"  This job {runner.elapsed() / 60:.1f} min; Stage 6 cumulative "
          f"{(runner.previous_s + runner.elapsed()) / 60:.1f} min; pool restarts {runner.restarts}")
    runner.save()
    return 0


if __name__ == "__main__":
    p = sys.argv[sys.argv.index("--period") + 1]
    sys.exit(main(p))
