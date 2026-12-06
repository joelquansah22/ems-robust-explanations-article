"""Time-period clustering (Grot 2024 style).

Hours of one day type are clustered with agglomerative hierarchical clustering
on two standardised features: the mean call count in that hour and the hour of
day itself. Including the hour pushes the clusters towards contiguous blocks.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage


def standardise(x: np.ndarray) -> np.ndarray:
    """Z-score each column."""
    x = np.asarray(x, dtype=float)
    return (x - x.mean(axis=0)) / x.std(axis=0)


def hour_features(n_hours: int, encoding: str = "cyclic") -> np.ndarray:
    """Hour-of-day features: 'cyclic' gives sin/cos of 2*pi*h/24, 'linear' gives h."""
    h = np.arange(n_hours)
    if encoding == "cyclic":
        ang = 2 * np.pi * h / n_hours
        return np.column_stack([np.sin(ang), np.cos(ang)])
    if encoding == "linear":
        return h.reshape(-1, 1).astype(float)
    raise ValueError(f"unknown hour encoding {encoding!r}")


def cluster_hours(calls: np.ndarray, n_periods: int, method: str = "ward",
                  encoding: str = "cyclic") -> np.ndarray:
    """Return a raw cluster label (1..n_periods) for each hour 0..len(calls)-1.

    Every feature column (calls, and each hour column) is standardised.
    """
    feats = standardise(np.column_stack([calls, hour_features(len(calls), encoding)]))
    tree = linkage(feats, method=method)
    return fcluster(tree, t=n_periods, criterion="maxclust")


def name_clusters(calls: np.ndarray, labels: np.ndarray, names: list[str]) -> np.ndarray:
    """Map raw labels to names, ordered by mean call rate (lowest first)."""
    uniq = np.unique(labels)
    if len(uniq) != len(names):
        raise ValueError(f"{len(uniq)} clusters but {len(names)} names")
    means = {lab: calls[labels == lab].mean() for lab in uniq}
    order = sorted(uniq, key=means.get)
    mapping = {lab: names[i] for i, lab in enumerate(order)}
    return np.array([mapping[lab] for lab in labels])


def count_runs(hours: list[int], n_hours: int = 24, circular: bool = False) -> int:
    """Number of contiguous blocks formed by a set of hours.

    With circular=True, hour 23 and hour 0 count as adjacent.
    """
    s = sorted(set(hours))
    if not s:
        return 0
    runs = 1 + sum(1 for a, b in zip(s, s[1:]) if b != a + 1)
    if circular and runs > 1 and s[0] == 0 and s[-1] == n_hours - 1:
        runs -= 1
    return runs


def build_periods(profile: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Cluster each day type and return one row per (day_type, hour)."""
    pcfg = cfg["periods"]
    rows = []
    for day_type in cfg["expected"]["day_types"]:
        n = cfg[f"n_periods_{day_type}"]
        names = pcfg[f"names_{day_type}"]
        calls = profile[day_type].to_numpy(dtype=float)
        labels = cluster_hours(calls, n, pcfg["linkage"], pcfg["hour_encoding"])
        named = name_clusters(calls, labels, names)
        for h, nm in enumerate(named):
            rows.append({"day_type": day_type, "hour_of_day": h,
                         "period": f"{day_type}_{nm}", "profile_calls_2024": calls[h]})
    return pd.DataFrame(rows)


def contiguity_report(periods: pd.DataFrame, n_hours: int = 24) -> pd.DataFrame:
    """Blocks per period, linear (0..23) and circular (23 next to 0)."""
    out = []
    for period, g in periods.groupby("period", sort=False):
        hrs = g["hour_of_day"].tolist()
        out.append({"period": period,
                    "hours": hours_label(hrs, n_hours),
                    "n_hours": len(hrs),
                    "blocks_linear": count_runs(hrs, n_hours, circular=False),
                    "blocks_circular": count_runs(hrs, n_hours, circular=True)})
    return pd.DataFrame(out)


def hours_label(hours: list[int], n_hours: int = 24) -> str:
    """Readable hour ranges; a block crossing midnight is shown as e.g. '22-6'."""
    s = sorted(set(hours))
    runs, start = [], s[0]
    for a, b in zip(s, s[1:] + [None]):
        if b != a + 1:
            runs.append([start, a])
            start = b
    if len(runs) > 1 and runs[0][0] == 0 and runs[-1][1] == n_hours - 1:
        runs[0][0] = runs.pop()[0]          # merge the wrap-around block
    return ", ".join(f"{a}" if a == b else f"{a}-{b}" for a, b in runs)


def compare_periods(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Hours whose period label differs between two period tables."""
    m = old.merge(new, on=["day_type", "hour_of_day"], suffixes=("_old", "_new"))
    moved = m[m["period_old"] != m["period_new"]]
    return moved[["day_type", "hour_of_day", "period_old", "period_new"]].reset_index(drop=True)


def period_rates(periods: pd.DataFrame, rates: pd.DataFrame) -> pd.DataFrame:
    """Mean Brooklyn-wide calls and life-threatening calls per hour, by period."""
    total = (rates.groupby(["day_type", "hour_of_day"])[["rate_per_hour", "lt_rate_per_hour"]]
             .sum().reset_index())
    merged = periods.merge(total, on=["day_type", "hour_of_day"], how="left")
    return (merged.groupby("period", sort=False)
            .agg(mean_profile_calls_2024=("profile_calls_2024", "mean"),
                 mean_rate_train=("rate_per_hour", "mean"),
                 mean_lt_rate_train=("lt_rate_per_hour", "mean"))
            .reset_index())
