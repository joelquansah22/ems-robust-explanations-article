"""Model settings for Stage 6: one period plus overrides of rho, threshold or demand weight.

A setting's label names its output and checkpoint folders, e.g. `weekday_night/main`.
Demand weight 'lt' is expected life-threatening calls per hour (d = rate x lt_share);
'all' is all calls (lt_share set to 1, so the lt_share feature cannot change d).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import counterfactual as cf
from src import fleet, load, travel

PERIODS = ["weekday_night", "weekday_peak", "weekday_shoulder", "weekend_night", "weekend_shoulder", "weekend_peak"]


@dataclass(frozen=True)
class Setting:
    period: str
    label: str = "main"
    rho: float | None = None
    threshold: float | None = None
    demand: str = "lt"

    @property
    def key(self) -> str:
        return f"{self.period}/{self.label}"


def settings_list(cfg: dict, apply_cuts: bool = False) -> list[Setting]:
    """Mean-demand settings: all six periods x the configured variants.

    With apply_cuts (cut a, decision 2026-12-04), variants other than 'main' are kept only for
    stage6.cuts.a_variant_periods.
    """
    keep = cfg["stage6"]["cuts"]["a_variant_periods"] if apply_cuts else PERIODS
    return [Setting(period=p, label=v["label"], rho=v.get("rho"), threshold=v.get("threshold"),
                    demand=v.get("demand", "lt"))
            for p in PERIODS for v in cfg["stage6"]["mean_demand_settings"] if v["label"] == "main" or p in keep]


def n_scenarios(cfg: dict, period: str) -> int:
    """Scenario count for a period: stage6.scenario_counts overrides scenarios.n (weekend_peak 20)."""
    return int(cfg["stage6"].get("scenario_counts", {}).get(period, cfg["scenarios"]["n"]))


def build_instance(cfg: dict, st: Setting) -> cf.Instance:
    """Counterfactual instance (mean demand) for one setting."""
    rho = cfg["rho"] if st.rho is None else st.rho
    proc = load.ROOT / cfg["paths"]["processed_dir"]
    osrm = load.read_matrix(cfg, "time")
    zips = list(osrm.index)
    osrm = osrm[zips]
    per = pd.read_csv(proc / "periods.csv")
    a, b_by = travel.read_travel_params(proc / "travel_factors.csv")
    ft = pd.read_csv(proc / "fleet_by_period.csv")
    row = ft[(ft["period"] == st.period) & np.isclose(ft["rho"], rho)]
    if row.empty:
        raise ValueError(f"no fleet for {st.period} at rho {rho}")
    row = row.iloc[0]
    zr = fleet.zip_period_rates(load.read_rates(cfg, "train"), per)
    zr = zr[zr["period"] == st.period].set_index("zipcode").reindex(zips)
    rate = zr["rate_per_hour"].astype(float)
    lt = (zr["lt_rate_per_hour"] / zr["rate_per_hour"]).astype(float)
    if st.demand == "all":
        lt = pd.Series(1.0, index=rate.index)
    sigma = float(pd.read_csv(proc / cfg["coverage"]["sigma_file"]).set_index("period")["sigma"][st.period])
    inst = cf.Instance(
        zips=zips, rate=rate, lt_share=lt, travel=a + b_by[st.period] * osrm,
        dispatch_delay=cfg["dispatch_delay_min"],
        threshold=cfg["threshold_min"] if st.threshold is None else st.threshold,
        fleet=int(row["fleet"]), busy_hours=float(row["workload_mean"] / row["calls_per_hour"]), q_cap=0.95,
        cfg=cfg, k_cap=cfg["k_cap"], coverage_mode=cfg["coverage"]["model"], sigma=sigma,
        radius=cfg["coverage"].get("dispatch_radius_min"), taper_width=cfg["coverage"].get("taper_width_min", 0.0))
    if not np.isclose(inst.q(), row["q"], atol=1e-6):
        raise ValueError(f"busy fraction {inst.q()} does not match fleet table {row['q']}")
    return inst
