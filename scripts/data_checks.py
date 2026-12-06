"""Data checks quoted in the paper (written before drafting, 2026-12-05).

1. Poisson check: for each ZIP x day type x hour-of-day cell in 2023-2024, the variance / mean of
   the call count over all calendar hours in that cell (zero-call hours included); the median and
   interquartile range over the 38 x 2 x 24 cells.
2. ZIP-level 2025 change against the 2023-2024 annual mean, recomputed from the call file and
   compared with `change_2025_vs_pooled_pct` in the ZIP summary.
3. Correlation between 2025 validity (share of valid single-scenario explanations, planner view)
   and the base ZIP's 2025 demand change, from outputs/stage7/table_holdout_2025.csv.
Outputs: outputs/data_checks/*.csv and summary.csv.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from src import load  # noqa: E402


def poisson_check(calls: pd.DataFrame, rates: pd.DataFrame) -> pd.DataFrame:
    """Variance / mean of hourly counts per ZIP x day type x hour, with zero-call hours included."""
    c = calls[calls["year"].isin([2023, 2024])].copy()
    c["hour_start"] = c["incident_datetime"].dt.floor("h")
    counts = c.groupby(["zipcode", "hour_start"]).size()
    hours = pd.date_range("2023-01-01 00:00", "2024-12-31 23:00", freq="h")
    zips = sorted(c["zipcode"].unique())
    full = counts.reindex(pd.MultiIndex.from_product([zips, hours], names=["zipcode", "hour_start"]),
                          fill_value=0).rename("n").reset_index()
    full["day_type"] = np.where(full["hour_start"].dt.day_of_week >= 5, "weekend", "weekday")
    full["hour_of_day"] = full["hour_start"].dt.hour
    g = full.groupby(["zipcode", "day_type", "hour_of_day"])["n"]
    out = pd.DataFrame({"calls": g.sum(), "n_hours": g.size(), "mean": g.mean(), "var": g.var(ddof=1)})
    out["var_over_mean"] = out["var"] / out["mean"]
    out = out.reset_index()
    chk = out.merge(rates[["zipcode", "day_type", "hour_of_day", "calls", "n_hours"]],
                    on=["zipcode", "day_type", "hour_of_day"], suffixes=("", "_rates"))
    out.attrs["rates_match"] = bool(len(chk) == len(out) and (chk["calls"] == chk["calls_rates"]).all()
                                    and (chk["n_hours"] == chk["n_hours_rates"]).all())
    return out


def change_2025(calls: pd.DataFrame, summ: pd.DataFrame) -> pd.DataFrame:
    """2025 calls against the mean of 2023 and 2024, per ZIP, in per cent."""
    t = calls.groupby(["zipcode", "year"]).size().unstack()
    ch = pd.DataFrame({"calls_2023": t[2023], "calls_2024": t[2024], "calls_2025": t[2025]})
    ch["change_2025_pct"] = 100 * (ch["calls_2025"] / ((ch["calls_2023"] + ch["calls_2024"]) / 2) - 1)
    ch = ch.join(summ.set_index("zipcode")["change_2025_vs_pooled_pct"])
    ch["diff_vs_summary"] = ch["change_2025_pct"] - ch["change_2025_vs_pooled_pct"]
    return ch.reset_index()


def main() -> int:
    cfg = load.load_config()
    root = load.ROOT
    out = root / cfg["paths"]["outputs_dir"] / "data_checks"
    out.mkdir(parents=True, exist_ok=True)
    calls = pd.read_csv(root / "brooklyn_2023_2025_clean_calls.csv", dtype={"zipcode": str},
                        usecols=["incident_datetime", "year", "zipcode"], parse_dates=["incident_datetime"])
    rates = pd.read_csv(root / "rates_train_2023_2024.csv", dtype={"zipcode": str})
    summ = pd.read_csv(root / "brooklyn_zip_summary_2023_2025.csv", dtype={"zipcode": str})

    P = poisson_check(calls, rates)
    P.to_csv(out / "poisson_check_cells.csv", index=False)
    C = change_2025(calls, summ)
    C.to_csv(out / "change_2025_by_zip.csv", index=False)

    H = pd.read_csv(root / cfg["paths"]["outputs_dir"] / "stage7" / "table_holdout_2025.csv", dtype={"zipcode": str})
    V = H[["period", "zipcode", "single_share_valid_2025", "change_2025_pct"]].dropna()
    V.to_csv(out / "validity_vs_change_2025.csv", index=False)
    pr = stats.pearsonr(V["change_2025_pct"], V["single_share_valid_2025"])
    sr = stats.spearmanr(V["change_2025_pct"], V["single_share_valid_2025"])

    full = pd.read_csv(root / "brooklyn_2023_2025_clean_calls.csv", dtype={"zipcode": str},
                       usecols=["year", "life_threat", "incident_travel_tm_seconds_qy"])
    train = full[full["year"].isin([2023, 2024])]
    cent = pd.read_csv(root / "brooklyn_zip_centroids.csv", dtype={"zipcode": str})
    osrm_raw = json.loads((root / "osrm_table.json").read_text())
    snap = {z: s["distance"] for z, s in zip(cent["zipcode"], osrm_raw["sources"])}
    T = pd.read_csv(root / "brooklyn_osrm_travel_min.csv", dtype={"from_zip": str}).set_index("from_zip")
    T.columns = T.columns.astype(str)
    assert list(T.index) == list(cent["zipcode"]), "OSRM matrix and centroid file differ in ZIP order"
    tf = pd.read_csv(root / cfg["paths"]["processed_dir"] / "travel_factors.csv").set_index("period")
    iso = "11239"
    nearest_osrm = T.loc[[z for z in T.index if z != iso], iso].min()
    a, b = tf.loc["weekday_peak", "a_min"], tf.loc["weekday_peak", "b"]
    q = P["var_over_mean"].quantile([0.25, 0.5, 0.75])
    # Cleaning facts that can be checked on the clean file (the raw download is not in the project).
    clean = pd.read_csv(root / "brooklyn_2023_2025_clean_calls.csv", dtype={"zipcode": str})
    lt_rule = bool((clean["life_threat"] == clean["final_severity_level_code"].isin([1, 2, 3])).all())
    # Within-ZIP travel time: half the side of a square of the ZIP's land area at the median OSRM speed.
    Dk = pd.read_csv(root / "brooklyn_osrm_distance_km.csv", dtype={"from_zip": str}).set_index("from_zip")
    off = ~np.eye(len(T), dtype=bool)
    speed = float(np.median(Dk.values[off] / (T.values[off] / 60)))
    area_km2 = cent.set_index("zipcode").loc[T.index, "land_area_sqmi"].to_numpy() * 2.589988
    within = np.sqrt(area_km2) / 2 / speed * 60
    rows = [
        ("clean_duplicate_rows", int(clean.duplicated().sum()), ""),
        ("clean_dispatch_areas", ";".join(sorted(clean["incident_dispatch_area"].unique())), ""),
        ("clean_missing_zip", int(clean["zipcode"].isna().sum()), ""),
        ("clean_min_calls_zip_year", int(clean.groupby(["zipcode", "year"]).size().min()), "threshold 100"),
        ("life_threat_equals_final_severity_1_to_3", lt_rule, ""),
        ("osrm_median_speed_kmh", speed, "off-diagonal pairs, distance / time"),
        ("within_zip_min_computed_min", float(within.min()), "half side of land-area square / median speed"),
        ("within_zip_min_computed_max", float(within.max()), ""),
        ("within_zip_max_abs_diff_vs_matrix_diagonal", float(np.abs(within - np.diag(T.values)).max()),
         "against brooklyn_osrm_travel_min.csv diagonal"),
        ("calls_2023", int((full["year"] == 2023).sum()), ""),
        ("calls_2024", int((full["year"] == 2024).sum()), ""),
        ("calls_2025", int((full["year"] == 2025).sum()), ""),
        ("life_threat_share_2023_24", float(train["life_threat"].mean()), "final severity 1-3"),
        ("travel_time_missing_share_all", float(full["incident_travel_tm_seconds_qy"].isna().mean()), "2023-2025"),
        ("osrm_snap_m_max", max(snap.values()), max(snap, key=snap.get)),
        ("osrm_snap_m_median", float(np.median(list(snap.values()))), "38 internal points"),
        ("osrm_snap_m_11239", snap[iso], ""),
        ("isolation_11239_nearest_other_base_osrm_min", float(nearest_osrm), "OSRM, other base to 11239"),
        ("isolation_11239_nearest_other_base_calibrated_weekday_peak_min",
         float(a + b * nearest_osrm + cfg["dispatch_delay_min"]), "a + b_t x OSRM + dispatch delay"),
        ("n_calls_total", len(calls), "rows in the clean call file"),
        ("n_zips", calls["zipcode"].nunique(), ""),
        ("poisson_cells", len(P), "ZIP x day type x hour, 2023-2024"),
        ("poisson_rates_table_match", P.attrs["rates_match"], "cell calls and hours equal rates_train_2023_2024.csv"),
        ("poisson_var_over_mean_median", q[0.5], ""),
        ("poisson_var_over_mean_q25", q[0.25], ""),
        ("poisson_var_over_mean_q75", q[0.75], ""),
        ("change_2025_min_pct", C["change_2025_pct"].min(), C.loc[C["change_2025_pct"].idxmin(), "zipcode"]),
        ("change_2025_max_pct", C["change_2025_pct"].max(), C.loc[C["change_2025_pct"].idxmax(), "zipcode"]),
        ("change_2025_max_abs_diff_vs_summary", C["diff_vs_summary"].abs().max(), "recomputed against summary file"),
        ("zip_total_corr_2023_24_vs_2025",
         np.corrcoef((C["calls_2023"] + C["calls_2024"]) / 2, C["calls_2025"])[0, 1], "Pearson over 38 ZIPs"),
        ("validity_change_n", len(V), "base x period with any valid single-scenario explanation"),
        ("validity_change_pearson_r", pr.statistic, f"p = {pr.pvalue:.3f} (descriptive only)"),
        ("validity_change_spearman_rho", sr.statistic, f"p = {sr.pvalue:.3f} (descriptive only)"),
    ]
    S = pd.DataFrame(rows, columns=["check", "value", "note"])
    S.to_csv(out / "summary.csv", index=False)
    print(S.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
