"""Stage 5 diagnostics: separate explanation instability from changes in the scenario optimum.

- transfer_same_x: validity transfer only over target scenarios where the base's x* equals x*_s.
- support_instability_nonzero: support instability without zero-change counterfactuals.
- rate_joint_gap: where both the rate and joint directions are valid, the relative norm gap
  (small gaps mean the best direction can switch on a small difference).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import instability as ins  # noqa: E402
from src import load  # noqa: E402


def main() -> None:
    cfg = load.load_config()
    ns, tag = cfg["scenarios"]["n"], cfg["coverage"]["output_tag"]
    out = load.ROOT / cfg["paths"]["outputs_dir"] / "stage5"
    ck = load.ROOT / cfg["paths"]["checkpoints_dir"] / f"stage5_{tag}"
    S = pd.read_csv(out / "scenario_counterfactuals.csv", dtype={"zipcode": str})
    sel = list(dict.fromkeys(S["zipcode"]))
    targets = ins.pick_transfer_targets(ns, cfg["scenarios"]["transfer_n"], sel, cfg["scenarios"]["transfer_seed"])
    xs = {s: json.loads((ck / f"base_s{s}.json").read_text())["x"] for s in range(ns)}
    rows = []
    for z in sel:
        b = S[S["zipcode"] == z]
        v = b[b["valid"]]
        same, diff = [], []
        for r in v.itertuples():
            held = json.loads((ck / f"tr_{z}_s{r.scenario}.json").read_text())["held"]
            for t, h in zip(targets[z, r.scenario], held):
                (same if xs[t][z] == r.x_star else diff).append(h)
        gaps = []
        for r in b[(~b["trivial"]) & (~b["at_max"])].itertuples():
            d = {n: json.loads((ck / f"dir_s{r.scenario}_{z}_{n}.json").read_text()) for n in ("rate_per_hour", "joint")}
            if d["rate_per_hour"]["valid"] and d["joint"]["valid"]:
                a, j = d["rate_per_hour"]["norm"], d["joint"]["norm"]
                gaps.append(abs(a - j) / min(a, j))
        nz = v[v["support"] != "{}"]
        rows.append({"zipcode": z, "share_x_star_differs": float((b["x_star"] != b["x_star_mean"]).mean()),
                     "transfer_same_x": np.mean(same) if same else np.nan, "n_same_x": len(same),
                     "transfer_diff_x": np.mean(diff) if diff else np.nan, "n_diff_x": len(diff),
                     "support_instability_nonzero": ins.support_instability(list(nz["support"])),
                     "both_rate_joint_valid": len(gaps),
                     "rate_joint_gap_median": float(np.median(gaps)) if gaps else np.nan})
    D = pd.DataFrame(rows)
    D.to_csv(out / "diagnostics.csv", index=False)
    with pd.option_context("display.width", 200, "display.precision", 3):
        print(D.to_string(index=False))
    print(f"\nMedian transfer_same_x = {D['transfer_same_x'].median():.3f}; "
          f"median support_instability_nonzero = {D['support_instability_nonzero'].median():.3f}")


if __name__ == "__main__":
    main()
