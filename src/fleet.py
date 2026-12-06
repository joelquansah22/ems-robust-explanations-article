"""Fleet size per period from peak-hour workload and a target utilisation rho.

peak workload_t = peak_hour_calls_t x (mean_travel_min_t + service_time_min) / 60
mean workload_t = calls_per_hour_t  x (mean_travel_min_t + service_time_min) / 60
fleet_t         = ceil(peak workload_t / rho)
q_t             = mean workload_t / fleet_t   (busy fraction used in the MEXCLP)
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def zip_period_rates(rates: pd.DataFrame, periods: pd.DataFrame) -> pd.DataFrame:
    """Mean calls and life-threatening calls per hour for each (period, ZIP)."""
    m = rates.merge(periods[["day_type", "hour_of_day", "period"]], on=["day_type", "hour_of_day"])
    g = m.groupby(["period", "zipcode"])[["calls", "life_threatening", "n_hours"]].sum()
    g["rate_per_hour"] = g["calls"] / g["n_hours"]
    g["lt_rate_per_hour"] = g["life_threatening"] / g["n_hours"]
    return g[["rate_per_hour", "lt_rate_per_hour"]].reset_index()


def peak_hour_calls(rates: pd.DataFrame, periods: pd.DataFrame) -> pd.Series:
    """Highest mean hourly Brooklyn call rate among the hours of each period."""
    tot = rates.groupby(["day_type", "hour_of_day"])["rate_per_hour"].sum().reset_index()
    m = tot.merge(periods[["day_type", "hour_of_day", "period"]], on=["day_type", "hour_of_day"])
    return m.groupby("period")["rate_per_hour"].max()


def mean_travel_by_period(calls: pd.DataFrame, period_col: str = "period") -> pd.Series:
    """Observed mean travel time (minutes) per period, ignoring missing values."""
    return calls.groupby(period_col)["incident_travel_tm_seconds_qy"].mean() / 60.0


def fleet_size(workload: float, rho: float) -> int:
    return int(math.ceil(workload / rho - 1e-9))


def fleet_table(calls_per_hour: pd.Series, peak_calls: pd.Series, mean_travel_min: pd.Series,
                service_min: float, rhos: list[float], q_cap: float = 0.95) -> pd.DataFrame:
    """One row per (period, rho): fleet_t from peak-hour workload, q_t from mean workload."""
    rows = []
    for p in calls_per_hour.index:
        busy = (mean_travel_min[p] + service_min) / 60.0
        wl_mean, wl_peak = calls_per_hour[p] * busy, peak_calls[p] * busy
        for rho in rhos:
            f = fleet_size(wl_peak, rho)
            q = wl_mean / f
            rows.append({"period": p, "rho": rho, "calls_per_hour": calls_per_hour[p],
                         "peak_hour_calls": peak_calls[p], "mean_travel_min": mean_travel_min[p],
                         "workload_mean": wl_mean, "workload_peak": wl_peak,
                         "fleet": f, "q": min(q, q_cap), "q_cap_binds": bool(q > q_cap)})
    return pd.DataFrame(rows)


def period_allocations(zrates: pd.DataFrame, fleets: dict[str, int], zips: list[str],
                       max_per_base: int, allocate) -> dict[str, np.ndarray]:
    """Allocation proportional to each period's ZIP demand, using `allocate(weights, fleet, cap)`."""
    out = {}
    for p, f in fleets.items():
        w = zrates[zrates["period"] == p].set_index("zipcode")["rate_per_hour"].reindex(zips).to_numpy()
        out[p] = allocate(w, f, max_per_base)
    return out
