"""Projection for adding one main period to Stage 6 (decision 2026-12-05: weekend_peak).

Components: sensitivity-variant losses and searches (bases fixed from the main setting),
scenario runs in both views, robust counterfactuals. Rates as in stage6_projection.py.
Usage: stage6_projection_period.py --period weekend_peak
Exit code 2 if the projection exceeds the real compute left under the hard stop.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src import load, setting  # noqa: E402

AVG_DIR, TIE = 16.9, 2


def main(period: str) -> int:
    cfg = load.load_config()
    s6 = cfg["stage6"]
    out = load.ROOT / cfg["paths"]["outputs_dir"] / "stage6"
    ckmd = load.ROOT / cfg["paths"]["checkpoints_dir"] / "stage6_md"
    t = pd.read_csv(out / "projection.csv").query("job == 'mean demand'").set_index("item")["solve_s"]
    rate = lambda key: s6["stage5_rate_solves_per_s"] * s6["stage5_median_solve_s"] / t[key]   # noqa: E731
    T = pd.read_csv(out / "mean_demand" / period / "main" / "counterfactuals_mean_demand.csv", dtype={"zipcode": str})
    bases = list(T["zipcode"])
    variants = [st for st in setting.settings_list(cfg, apply_cuts=True) if st.period == period and st.label != "main"]
    rows = []
    for st in variants:
        done = {Path(f).stem.removeprefix("loss_") for f in glob.glob(str(ckmd / st.key / "loss_*.json"))}
        miss = len([z for z in bases if z not in done])
        dirs = len(list((ckmd / st.key).glob("dir_*.json"))) if (ckmd / st.key).exists() else 0
        n = miss + max(0, len(bases) * (AVG_DIR + TIE) - dirs)
        rows.append((f"variant {st.label} ({miss} losses + searches)", n, n / rate(st.key) / 60))
    ns = setting.n_scenarios(cfg, period)
    r = rate(f"{period}/main")
    own = 5605 * ns / 30                              # Stage 5 solves per scenario, both phases and transfer
    pl = 1546.25 * ns / 30                            # planner-view extra solves per scenario (weekday_peak)
    cut = s6["cuts"]["c_robust"]
    rob = 4 * (1 + cut["bisection_steps"]) * ns * 1.5
    rows += [(f"scenarios, own view ({ns})", own, own / r / 60),
             (f"planner-view extra ({ns})", pl, pl / r / 60),
             (f"robust (about 4 bases, {cut['bisection_steps']} steps)", rob, rob / r / 60)]
    P = pd.DataFrame(rows, columns=["component", "solves", "minutes"])
    used = json.loads((out / "runtime_state.json").read_text())["runtime_s"] / 60
    left = s6["resume_hard_stop_minutes"] - used
    print(f"== Projection: add {period} (bases {bases}) ==")
    print(P.round(1).to_string(index=False))
    print(f"  Total {P['minutes'].sum():.1f} min; real compute used since resume {used:.1f} min; "
          f"left under the {s6['resume_hard_stop_minutes']}-min hard stop: {left:.1f} min")
    P.to_csv(out / f"projection_{period}.csv", index=False)
    return 0 if P["minutes"].sum() <= left else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[sys.argv.index("--period") + 1]))
