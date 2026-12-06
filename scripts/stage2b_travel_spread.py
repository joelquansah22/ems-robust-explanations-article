"""Stage 2b: travel-time spread per period for probabilistic coverage.

sigma_t = ln(p75_t / median_t) / z_0.75 from the observed October 2024 travel
times used as Stage 2 calibration targets. Diagnostic: implied 90th percentile
median_t x exp(z_0.90 x sigma_t) against the observed one.

Run from the project root:  .venv/Scripts/python scripts/stage2b_travel_spread.py
Writes data/processed/travel_sigma.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm  # noqa: E402

from src import load  # noqa: E402


def main() -> None:
    cfg = load.load_config()
    cal = pd.read_csv(load.ROOT / cfg["paths"]["outputs_dir"] / "stage2" / "calibration_table.csv")
    z75, z90 = norm.ppf(0.75), norm.ppf(0.90)
    out = pd.DataFrame({"period": cal["period"], "obs_median": cal["obs_median"], "obs_p75": cal["obs_p75"],
                        "obs_p90": cal["obs_p90"]})
    out["sigma"] = np.log(out["obs_p75"] / out["obs_median"]) / z75
    out["implied_p90"] = out["obs_median"] * np.exp(z90 * out["sigma"])
    out["p90_gap"] = out["implied_p90"] / out["obs_p90"] - 1
    out.to_csv(load.ROOT / cfg["paths"]["processed_dir"] / cfg["coverage"]["sigma_file"], index=False)
    with pd.option_context("display.precision", 3, "display.width", 200):
        print(out.to_string(index=False))


if __name__ == "__main__":
    main()
