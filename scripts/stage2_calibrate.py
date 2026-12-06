"""Stage 2: fleet per period from peak-hour workload, then calibrate travel = a + b_t x OSRM.

Run from the project root:  .venv/Scripts/python scripts/stage2_calibrate.py
Writes data/processed/fleet_by_period.csv, data/processed/travel_factors.csv
(only if every acceptance check passes) and outputs/stage2/*.

Calibration is a fixed-point loop. Given the dispatch decisions of one
simulation run, each period's simulated quantile is exactly a_t + b x (quantile
of the OSRM times used), so a and b_t are refitted by bounded linear least
squares on relative errors; then the simulation is rerun with the new values.
The replay has no random element, so the objective is deterministic.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from tqdm import tqdm  # noqa: E402

from src import fleet, load, simulate, travel  # noqa: E402


def read_training_calls(cfg: dict, periods: pd.DataFrame) -> pd.DataFrame:
    """2023-2024 calls with their period label (2025 rows are dropped on read)."""
    c = pd.read_csv(load.raw_path("calls", cfg), dtype={"zipcode": str},
                    usecols=["incident_datetime", "year", "zipcode", "incident_travel_tm_seconds_qy"],
                    parse_dates=["incident_datetime"])
    c = c[c["year"].isin([2023, 2024])].reset_index(drop=True)
    return c.join(simulate.label_hours(c["incident_datetime"], periods)[["period"]])


def quantiles_by_period(values, pidx, mask, k, qs) -> np.ndarray:
    return np.array([[np.quantile(values[mask & (pidx == p)], q) for q in qs] for p in range(k)])


def main() -> None:
    cfg = load.load_config()
    cal, tm = cfg["calibration"], cfg["travel_model"]
    out_dir = load.ROOT / cfg["paths"]["outputs_dir"] / "stage2"
    proc_dir = load.ROOT / cfg["paths"]["processed_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    osrm_df = load.read_matrix(cfg, "time")
    zips = list(osrm_df.index)
    osrm_df = osrm_df[zips]
    osrm = osrm_df.to_numpy(dtype=float)                  # rows = bases, columns = ZIPs
    per = pd.read_csv(proc_dir / "periods.csv")
    names = list(dict.fromkeys(per["period"]))
    k = len(names)

    # ---- fleet per period from workload --------------------------------------
    train_calls = read_training_calls(cfg, per)
    zrates = fleet.zip_period_rates(load.read_rates(cfg, "train"), per)
    train_rates = load.read_rates(cfg, "train")
    cph = zrates.groupby("period")["rate_per_hour"].sum().reindex(names)
    peak = fleet.peak_hour_calls(train_rates, per).reindex(names)
    mtr = fleet.mean_travel_by_period(train_calls).reindex(names)
    rhos = sorted({cfg["rho"], *cfg["rho_sensitivity"]})
    ft = fleet.fleet_table(cph, peak, mtr, cfg["service_time_min"], rhos)
    ft.to_csv(proc_dir / "fleet_by_period.csv", index=False)
    print("== Fleet per period (peak-hour training rate, 2023-2024 mean travel) ==")
    wide = ft.pivot(index="period", columns="rho", values="fleet").reindex(names)
    wide.columns = [f"fleet_rho_{r}" for r in wide.columns]
    summ = ft.drop_duplicates("period").set_index("period")[["calls_per_hour", "peak_hour_calls", "mean_travel_min",
                                                          "workload_mean", "workload_peak"]]
    with pd.option_context("display.width", 200, "display.precision", 2):
        qw = ft.pivot(index="period", columns="rho", values="q").reindex(names)
        qw.columns = [f"q_rho_{r}" for r in qw.columns]
        print(summ.join(wide).join(qw).to_string())
    print(f"  q_t cap (0.95) binds anywhere: {bool(ft['q_cap_binds'].any())}")

    # ---- simulation inputs ---------------------------------------------------
    start = pd.Timestamp(cal["month"] + "-01")
    end = start + pd.offsets.MonthBegin(1)
    warm = start - pd.Timedelta(days=cal["warmup_days"])
    month = train_calls[(train_calls["incident_datetime"] >= warm) & (train_calls["incident_datetime"] < end)]
    calls = simulate.prepare_calls(month.drop(columns="period"), zips, per, names, t0=warm)
    fleets = ft[ft["rho"] == cal["rho"]].set_index("period")["fleet"].to_dict()
    allocs = fleet.period_allocations(zrates, fleets, zips, cfg["max_per_base"], simulate.proportional_allocation)
    pd.DataFrame(allocs, index=zips).rename_axis("zipcode").to_csv(out_dir / "allocation_used.csv")
    s_times, s_targets = simulate.shift_schedule(warm, end, per, allocs)

    t_min = calls["t_min"].to_numpy()
    zidx = calls["zip_idx"].to_numpy(int)
    pidx = calls["period_idx"].to_numpy(int)
    scored = (calls["incident_datetime"] >= start).to_numpy()
    obs = calls["incident_travel_tm_seconds_qy"].to_numpy() / 60.0
    has_obs = scored & ~np.isnan(obs)
    qs = cal["targets"]
    dq = cal["diagnostic_quantiles"]
    obs_q = quantiles_by_period(obs, pidx, has_obs, k, qs)
    obs_dq = quantiles_by_period(obs, pidx, has_obs, k, dq)
    print(f"\n== Calibration on {cal['month']} at rho = {cal['rho']} ==")
    print(f"  Calls: {scored.sum():,} scored (+{(~scored).sum():,} warm-up); {has_obs.sum():,} with observed travel")

    def run(a: float, b: np.ndarray) -> simulate.SimResult:
        return simulate.simulate(t_min, zidx, pidx, osrm, np.full(k, a), b, cfg["service_time_min"],
                                 s_times, s_targets)

    a = float(np.mean(tm["a_bounds"]))
    b = np.full(k, np.mean(tm["b_bounds"]))
    t0 = time.perf_counter()
    res = run(a, b)
    per_run = time.perf_counter() - t0
    n_runs = cal["max_iter"] + 2
    print(f"  One simulation run: {per_run:.1f} s. Projected worst case: {n_runs} runs = "
          f"{n_runs * per_run / 60:.1f} min (budget 15 min)")
    if n_runs * per_run / 60 > 15:
        sys.exit("Projection exceeds the Stage 2 budget; stopping.")

    trace = []
    for it in tqdm(range(cal["max_iter"]), desc="fixed point"):
        osrm_q = quantiles_by_period(res.osrm_min, pidx, scored, k, qs)
        a_new, b_new, _ = travel.fit_travel(osrm_q, obs_q, tm["a_bounds"], tm["b_bounds"])
        move = max(abs(a_new - a), np.abs(b_new - b).max())
        a, b = a_new, b_new
        trace.append({"iter": it + 1, "a": a, **{f"b_{n}": v for n, v in zip(names, b)}, "max_move": move})
        res = run(a, b)
        if move < cal["converge_tol"]:
            break
    pd.DataFrame(trace).to_csv(out_dir / "fixed_point_trace.csv", index=False)
    converged = trace[-1]["max_move"] < cal["converge_tol"]
    print(f"  Fixed point: {len(trace)} iterations, converged: {converged}")

    # Diagnostic only: the same fit without bounds, on the final dispatch decisions.
    osrm_q = quantiles_by_period(res.osrm_min, pidx, scored, k, qs)
    a_free, b_free, _ = travel.fit_travel(osrm_q, obs_q, (-np.inf, np.inf), (-np.inf, np.inf))
    print(f"  Unbounded fit (diagnostic, not used): a = {a_free:.3f}, b_t = {np.round(b_free, 3)}")

    # ---- results table --------------------------------------------------------
    sim_q = quantiles_by_period(res.travel_min, pidx, scored, k, qs)
    sim_dq = quantiles_by_period(res.travel_min, pidx, scored, k, dq)
    long_wait = res.wait_min > cal["max_wait_min"]
    rows = []
    for p in range(k):
        m = scored & (pidx == p)
        rows.append({"period": names[p], "fleet": fleets[names[p]], "a_min": a, "b": b[p],
                     "sim_median": sim_q[p, 0], "obs_median": obs_q[p, 0], "rel_median": sim_q[p, 0] / obs_q[p, 0] - 1,
                     "sim_p75": sim_q[p, 1], "obs_p75": obs_q[p, 1], "rel_p75": sim_q[p, 1] / obs_q[p, 1] - 1,
                     "sim_p90": sim_dq[p, 0], "obs_p90": obs_dq[p, 0],
                     "rel_p90_diag": sim_dq[p, 0] / obs_dq[p, 0] - 1,
                     "share_wait_gt_2min": float(long_wait[m].mean()),
                     "osrm_median_used": osrm_q[p, 0], "osrm_p75_used": osrm_q[p, 1]})
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "calibration_table.csv", index=False)
    with pd.option_context("display.width", 250, "display.precision", 3):
        print("\n" + table.drop(columns=["a_min"]).to_string(index=False))
    print(f"  a = {a:.4f} min")

    # ---- coverage per base under the calibrated times ------------------------
    cov_rows = []
    for p in range(k):
        tau = travel.response_times(osrm_df, a, b[p], cfg["dispatch_delay_min"])
        for thr in cal["coverage_thresholds"]:
            cnt = travel.zips_covered_per_base(tau, thr)
            cov_rows += [{"period": names[p], "threshold_min": thr, "zipcode": z, "zips_covered": int(v)}
                         for z, v in cnt.items()]
    cov = pd.DataFrame(cov_rows)
    cov.to_csv(out_dir / "coverage_per_base.csv", index=False)
    cov_sum = (cov.groupby(["period", "threshold_min"])["zips_covered"]
               .agg(["median", "min", "max", lambda s: int((s == 0).sum())])
               .rename(columns={"<lambda_0>": "bases_covering_none"}).reset_index())
    cov_sum["period"] = pd.Categorical(cov_sum["period"], names, ordered=True)
    cov_sum = cov_sum.sort_values(["period", "threshold_min"])
    print("\n== Demand ZIPs covered per base (own ZIP included) ==")
    print(cov_sum.to_string(index=False))
    thr_c = cal["coverage_check_threshold"]
    at_c = cov_sum[cov_sum["threshold_min"] == thr_c]
    low = at_c[at_c["median"] < cal["min_median_zips_covered"]]

    # ---- acceptance checks -----------------------------------------------------
    checks = {
        f"a in {tm['a_bounds']} and off its bounds":
            bool(tm["a_bounds"][0] <= a <= tm["a_bounds"][1] and not travel.on_bound(a, tm["a_bounds"]).any()),
        f"every b_t in {tm['b_bounds']} and off its bounds":
            bool(((b >= tm["b_bounds"][0]) & (b <= tm["b_bounds"][1])).all()
                 and not travel.on_bound(b, tm["b_bounds"]).any()),
        f"median within {cal['median_tol']:.0%} every period": bool((table["rel_median"].abs() <= cal["median_tol"]).all()),
        f"p75 within {cal['p75_tol']:.0%} every period": bool((table["rel_p75"].abs() <= cal["p75_tol"]).all()),
        f"< {cal['max_wait_share']:.0%} of calls wait > {cal['max_wait_min']} min every period":
            bool((table["share_wait_gt_2min"] < cal["max_wait_share"]).all()),
        f"median base covers >= {cal['min_median_zips_covered']} ZIPs within {thr_c} min every period":
            bool(len(low) == 0),
    }
    print(f"\n  Optimiser stop rule (max move < {cal['converge_tol']}): "
          f"{'met' if converged else 'NOT met'} after {len(trace)} iterations")
    print("\n== Acceptance checks ==")
    for name, ok in checks.items():
        print(f"  {'PASS' if ok else 'FAIL'}: {name}")
    on_b = [names[p] for p in np.flatnonzero(travel.on_bound(b, tm["b_bounds"]))]
    if on_b:
        print(f"  b_t on a bound: {on_b}")
    if len(low):
        print(f"  Periods below the coverage check: {list(low['period'].astype(str))}")

    factors_path = proc_dir / "travel_factors.csv"
    cov_paths = [proc_dir / "coverage_per_base.csv", proc_dir / "coverage_summary.csv"]
    if all(checks.values()):
        table[["period", "a_min", "b"]].to_csv(factors_path, index=False)
        cov.to_csv(cov_paths[0], index=False)
        cov_sum.to_csv(cov_paths[1], index=False)
        print(f"  All checks passed: wrote {factors_path.relative_to(load.ROOT)}, "
              f"{cov_paths[0].name}, {cov_paths[1].name}")
    else:
        factors_path.unlink(missing_ok=True)
        for cp in cov_paths:
            cp.unlink(missing_ok=True)
        print("  Calibration NOT accepted: data/processed/travel_factors.csv not written.")
    print(f"Total Stage 2 runtime: {(time.perf_counter() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
