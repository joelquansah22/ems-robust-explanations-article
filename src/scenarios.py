"""Poisson demand scenarios.

For period t and scenario s, every ZIP j and every hour of day h in the period is
drawn over `horizon_weeks` weeks: the cell's count over those weeks is
Poisson(n_days x lambda_jh), where n_days is the number of matching days (5 per
week for weekdays, 2 for weekends). The scenario rate is the mean count per
period hour. Life-threatening calls are drawn the same way from
`lt_rate_per_hour`. The generator is seeded with seed + scenario index.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DAYS_PER_WEEK = {"weekday": 5, "weekend": 2}


def period_cells(rates: pd.DataFrame, periods: pd.DataFrame, period: str) -> pd.DataFrame:
    """Training rate rows (ZIP x hour of day) that belong to one period, in a fixed order."""
    m = rates.merge(periods[["day_type", "hour_of_day", "period"]], on=["day_type", "hour_of_day"])
    m = m[m["period"] == period].sort_values(["zipcode", "day_type", "hour_of_day"]).reset_index(drop=True)
    if m.empty:
        raise ValueError(f"no rate rows for period {period!r}")
    return m


def draw_scenario(cells: pd.DataFrame, horizon_weeks: int, seed: int, s: int) -> pd.DataFrame:
    """One scenario: rate_per_hour and lt_rate_per_hour by ZIP (index = zipcode)."""
    rng = np.random.default_rng(seed + s)
    days = cells["day_type"].map(DAYS_PER_WEEK).to_numpy() * horizon_weeks
    calls = rng.poisson(days * cells["rate_per_hour"].to_numpy())
    lt = rng.poisson(days * cells["lt_rate_per_hour"].to_numpy())
    g = pd.DataFrame({"zipcode": cells["zipcode"], "calls": calls, "lt": lt, "hours": days})
    g = g.groupby("zipcode")[["calls", "lt", "hours"]].sum()
    return pd.DataFrame({"rate_per_hour": g["calls"] / g["hours"], "lt_rate_per_hour": g["lt"] / g["hours"]})


def scenario_set(rates: pd.DataFrame, periods: pd.DataFrame, period: str, n: int, horizon_weeks: int,
                 seed: int) -> dict[int, pd.DataFrame]:
    """Scenarios 0..n-1 for one period."""
    cells = period_cells(rates, periods, period)
    return {s: draw_scenario(cells, horizon_weeks, seed, s) for s in range(n)}


def apply_to_instance(inst, sc: pd.DataFrame):
    """Copy of a counterfactual Instance with demand replaced by one scenario's rates."""
    import dataclasses
    rate = sc["rate_per_hour"].reindex(inst.zips).astype(float)
    lt = (sc["lt_rate_per_hour"].reindex(inst.zips) / rate.where(rate > 0)).fillna(0.0).astype(float)
    return dataclasses.replace(inst, rate=rate, lt_share=lt)
