"""Stage 6 resume projection (decision 2026-12-04): components, then cuts a-d in order until <= budget.

Components: remaining losses, mean-demand counterfactual runs (main and sensitivity), weekday_night
scenarios (both views), weekday_peak planner-view recompute, robust counterfactuals.
Rates: measured Stage 5 throughput scaled by each setting's timed solve (outputs/stage6/projection.csv).
Prints the projection after each cut and writes outputs/stage6/projection_resume.csv.
Exit code 0 if a cut set meets the budget (the cuts are written to outputs/stage6/cuts_applied.json),
2 if even all cuts leave it over.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src import load, setting  # noqa: E402

AVG_DIR, TIE = 16.9, 2                     # Stage 4 average direction solves per base; tie check


def main() -> int:
    cfg = load.load_config()
    s6 = cfg["stage6"]
    out = load.ROOT / cfg["paths"]["outputs_dir"] / "stage6"
    ckmd = load.ROOT / cfg["paths"]["checkpoints_dir"] / "stage6_md"
    P = pd.read_csv(out / "projection.csv")
    t = P[P["job"] == "mean demand"].set_index("item")["solve_s"]
    base_rate, base_med = s6["stage5_rate_solves_per_s"], s6["stage5_median_solve_s"]
    rate = lambda key: base_rate * base_med / t[key]                     # noqa: E731
    S5 = pd.read_csv(load.ROOT / cfg["paths"]["outputs_dir"] / "stage5" / "instability_by_base.csv",
                     dtype={"zipcode": str})
    main_periods = cfg["main_periods"]

    def project(cut: set[str]) -> pd.DataFrame:
        rows = []
        sts = [st for st in setting.settings_list(cfg)
               if "a" not in cut or st.label == "main" or st.period in main_periods]
        # remaining losses
        loss_e = 0.0
        for st in sts:
            if "b" in cut and st.label != "main":
                continue
            missing = 38 - len(glob.glob(str(ckmd / st.key / "loss_*.json")))
            loss_e += missing / rate(st.key) / 60
        rows.append(("remaining losses", loss_e))
        md = sum(8 * (AVG_DIR + TIE) / rate(st.key) / 60 for st in sts)
        rows.append((f"mean-demand runs ({len(sts)} settings)", md))
        ns_night = 20 if "d" in cut else cfg["scenarios"]["n"]
        night_own = 5605 * ns_night / 30 / rate("weekday_night/main") / 60
        pl_peak = 1546.25 / rate("weekday_peak/main") / 60          # from the first projection
        pl_night = 1546.25 * ns_night / 30 / rate("weekday_night/main") / 60
        rows.append((f"weekday_night scenarios, own view ({ns_night})", night_own))
        rows.append(("planner-view recompute (peak + night)", pl_peak + pl_night))
        steps = 4 if "c" in cut else cfg["counterfactual"]["bisection_steps"]
        thr = 0.7 if "c" in cut else s6["robust_min_explainable"]
        nb = int((S5["explainable_share"] >= thr).sum())          # Stage 5 shares as the estimate, both periods
        rob = (nb * (1 + steps) * 30 * 1.5 / rate("weekday_peak/main")
               + nb * (1 + steps) * ns_night * 1.5 / rate("weekday_night/main")) / 60
        rows.append((f"robust ({nb} bases per period, {steps} steps, share >= {thr})", rob))
        return pd.DataFrame(rows, columns=["component", "minutes"])

    budget = 40
    applied, rec = set(), []
    for step in ["", "a", "b", "c", "d"]:
        if step:
            applied.add(step)
        D = project(applied)
        tot = D["minutes"].sum()
        label = "no cuts" if not step else "cuts " + ", ".join(sorted(applied))
        print(f"\n== {label}: {tot:.1f} min ==")
        print(D.round(1).to_string(index=False))
        rec += [{"cuts": label, **r} for r in D.to_dict("records")]
        if tot <= budget:
            break
    pd.DataFrame(rec).to_csv(out / "projection_resume.csv", index=False)
    (out / "cuts_applied.json").write_text(json.dumps({"cuts": sorted(applied), "projected_min": tot}))
    print(f"\nCuts applied: {sorted(applied) or 'none'}; final projection {tot:.1f} min (budget {budget}).")
    if tot > budget:
        print("STOP: still over the budget after all cuts.")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
