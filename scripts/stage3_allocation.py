"""Stage 3: MEXCLP for the busiest weekday period at the fleets for each rho.

Run from the project root:  .venv/Scripts/python scripts/stage3_allocation.py [--force]
Writes outputs/stage3/* and one checkpoint per solve in outputs/checkpoints/stage3/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from src import fleet, load, model, travel  # noqa: E402


def resolve_n_jobs(n_jobs: int, n_tasks: int) -> int:
    """joblib-style n_jobs (negative = cores + 1 + n_jobs), capped at the number of tasks."""
    from joblib import cpu_count
    n = n_jobs if n_jobs > 0 else max(1, cpu_count() + 1 + n_jobs)
    return max(1, min(n, n_tasks))


def run_one(rho, d, N, bases, P, q, cfg, ck_path: Path, force: bool) -> dict:
    """Solve one rho (with k-cap raising), or read its checkpoint."""
    if ck_path.exists() and not force:
        return json.loads(ck_path.read_text())
    sol, tried = model.solve_with_k_cap(d, N, bases, P, q, cfg)
    rec = {"rho": rho, "fleet": P, "q": q, "status": sol.status, "objective": sol.objective,
           "x": sol.x, "coverage_count": sol.coverage_count, "solve_s": sol.solve_s,
           "hit_time_limit": sol.hit_time_limit, "mip_gap": sol.mip_gap, "k_cap_used": sol.k_cap, "k_caps_tried": tried,
           "cap_binds": sol.cap_binds()}
    ck_path.write_text(json.dumps(rec, indent=1))
    return rec


def main(force: bool = False) -> None:
    cfg = load.load_config()
    s3 = cfg["stage3"]
    period, thr = s3["period"], cfg["threshold_min"]
    mode = cfg["coverage"]["model"]
    suffix = "" if mode == "binary" else f"_{cfg['coverage'].get('output_tag', mode)}"
    out_dir = load.ROOT / cfg["paths"]["outputs_dir"] / f"stage3{suffix}"
    ck_dir = load.ROOT / cfg["paths"]["checkpoints_dir"] / f"stage3{suffix}"
    proc = load.ROOT / cfg["paths"]["processed_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    ck_dir.mkdir(parents=True, exist_ok=True)

    osrm = load.read_matrix(cfg, "time")
    bases = list(osrm.index)
    osrm = osrm[bases]
    per = pd.read_csv(proc / "periods.csv")
    a, b_by = travel.read_travel_params(proc / "travel_factors.csv")
    ft = pd.read_csv(proc / "fleet_by_period.csv")
    zrates = fleet.zip_period_rates(load.read_rates(cfg, "train"), per)
    d = model.demand_weights(zrates, period, s3["demand_column"])
    sig = pd.read_csv(proc / cfg["coverage"]["sigma_file"]).set_index("period")["sigma"]
    tau = travel.response_times(osrm, a, b_by[period], cfg["dispatch_delay_min"])
    radius = cfg["coverage"]["dispatch_radius_min"]
    taper = cfg["coverage"].get("taper_width_min", 0.0)
    N = model.coverage_for(tau, thr, mode, float(sig[period]), radius, taper)

    print(f"== Stage 3: MEXCLP, {period}, threshold {thr} min, d_j = {s3['demand_column']} ==")
    W = {j: model.weights_of(v) for j, v in N.items()}
    print(f"  Coverage model: {mode}" + (f" (sigma = {sig[period]:.3f}, dispatch radius {radius} min, "
                                          f"taper to {radius + taper} min)" if mode != "binary" else ""))
    if mode != "binary":
        tv = tau.to_numpy()
        in_taper = (tv > radius) & (tv < radius + taper)
        print(f"  Base-ZIP pairs in the taper zone ({radius}-{radius + taper} min): {int(in_taper.sum())} of {tv.size}; "
              f"within {radius} min: {int((tv <= radius).sum())}; ZIPs with at least one taper pair: "
              f"{int(in_taper.any(axis=0).sum())}")
    print(f"  Sum of coverage weights per ZIP: median {np.median([sum(w.values()) for w in W.values()]):.2f}, "
          f"range {min(sum(w.values()) for w in W.values()):.2f}-{max(sum(w.values()) for w in W.values()):.2f}")
    print(f"  Travel: a = {a:.2f}, b_t = {b_by[period]:.3f}; bases within the radius (nonzero weight) per ZIP: "
          f"median {np.median([len(v) for v in N.values()]):.0f}, "
          f"min {min(len(v) for v in N.values())}, max {max(len(v) for v in N.values())}")
    jobs = []
    for rho in s3["rhos"]:
        row = ft[(ft["period"] == period) & np.isclose(ft["rho"], rho)].iloc[0]
        P, q = int(row["fleet"]), float(row["q"])
        tag = "" if mode == "binary" else f"_r{radius}"
        tag = tag + (f"_t{taper}" if mode != "binary" and taper else "")
        jobs.append((rho, P, q, ck_dir / f"{period}_rho{rho}_thr{thr}{tag}.json"))
    recs = Parallel(n_jobs=resolve_n_jobs(cfg["n_jobs"], len(jobs)))(
        delayed(run_one)(rho, d, N, bases, P, q, cfg, ck, force) for rho, P, q, ck in jobs)
    recs = sorted(recs, key=lambda r: r["fleet"])

    # ---- tables ----------------------------------------------------------------
    tot = sum(d.values())
    summ = pd.DataFrame([{
        "rho": r["rho"], "fleet": r["fleet"], "q": r["q"], "status": r["status"],
        "objective": r["objective"], "expected_coverage": r["objective"] / tot,
        "share_any_cover": sum(v for j, v in d.items() if r["coverage_count"][j] >= 1) / tot,
        "min_in_range": min(r["coverage_count"].values()), "max_in_range": max(r["coverage_count"].values()),
        "bases_used": sum(1 for v in r["x"].values() if v > 0),
        "k_cap_used": r["k_cap_used"], "k_caps_tried": str(r["k_caps_tried"]), "cap_binds": r["cap_binds"],
        "solve_s": r["solve_s"], "mip_gap": r["mip_gap"], "hit_time_limit": r["hit_time_limit"]} for r in recs])
    summ.to_csv(out_dir / "summary.csv", index=False)
    alloc = pd.DataFrame({f"x_rho_{r['rho']}": pd.Series(r["x"]) for r in recs}).reindex(bases)
    alloc.insert(0, "lt_rate_per_hour", pd.Series(d))
    alloc.insert(1, "rate_per_hour", zrates[zrates["period"] == period].set_index("zipcode")["rate_per_hour"])
    alloc.index.name = "zipcode"
    alloc = alloc.sort_values("lt_rate_per_hour", ascending=False)
    alloc.to_csv(out_dir / "allocation_by_base.csv")
    with pd.option_context("display.width", 220, "display.precision", 4):
        print("\n" + summ.to_string(index=False))
        print("\nAllocation by base (sorted by life-threatening demand):")
        print(alloc.to_string())

    main = next(r for r in recs if np.isclose(r["rho"], cfg["rho"]))
    ein = pd.Series(main["coverage_count"])
    print(f"\n  Coverage structure: bases within radius per ZIP min {min(len(v) for v in N.values())}, "
          f"median {np.median([len(v) for v in N.values()]):.0f}, max {max(len(v) for v in N.values())}; "
          f"expected ambulances in range per ZIP at fleet {main['fleet']}: min {ein.min():.2f}, "
          f"median {ein.median():.2f}, max {ein.max():.2f}")
    changes = allocation_changes(alloc, recs)
    changes.to_csv(out_dir / "allocation_changes_between_fleets.csv")

    # ---- acceptance checks ------------------------------------------------------
    ok_all = True
    print("\n== Acceptance checks ==")
    optimal = all(r["status"] == "Optimal" and not r["hit_time_limit"] for r in recs)
    ok_all &= optimal
    print(f"  {'PASS' if optimal else 'FAIL'}: all solves optimal within {cfg['solver']['time_limit_s']} s ("
          + ", ".join(f"fleet {r['fleet']}: {r['status']} {r['solve_s']:.2f} s" for r in recs) + ")")
    cov = summ["expected_coverage"].to_numpy()
    step = cfg["coverage"].get("min_coverage_step", 0.0) if mode != "binary" else 0.0
    rises = bool(np.all(np.diff(cov) > step))
    ok_all &= rises
    print(f"  {'PASS' if rises else 'FAIL'}: coverage rises with fleet by more than {step} "
          + " < ".join(f"{c:.4f}" for c in cov) + f" (steps {np.round(np.diff(cov), 4).tolist()})")
    if mode != "binary":
        cmain = main["objective"] / tot
        flat_ok = cmain < cfg["coverage"]["max_coverage_main"]
        ok_all &= flat_ok
        print(f"  {'PASS' if flat_ok else 'FAIL'}: expected coverage at rho {cfg['rho']} = {cmain:.4f} "
              f"< {cfg['coverage']['max_coverage_main']}")
    lowz = alloc.nsmallest(s3["n_low_demand"], "lt_rate_per_hour").index
    for r in recs:
        col = f"x_rho_{r['rho']}"
        k4 = alloc.loc[s3["k4_zips"], col]
        lo = alloc.loc[lowz, col]
        ok = k4.mean() > lo.mean() and k4.min() >= lo.max()
        print(f"  {'PASS' if ok else 'FAIL'}: fleet {r['fleet']}: K4 ZIPs {dict(k4)} (mean {k4.mean():.2f}) vs "
              f"{len(lowz)} lowest-demand ZIPs mean {lo.mean():.2f}, max {lo.max()}")
    q_ok = bool((summ["q"] < 0.95).all())
    ok_all &= q_ok
    print(f"  {'PASS' if q_ok else 'FAIL'}: q_t below 0.95 at every fleet ("
          + ", ".join(f"fleet {r['fleet']}: {r['q']:.3f}" for r in recs) + ")")
    binds = summ["cap_binds"].any()
    ok_all &= not binds
    print(f"  {'FAIL' if binds else 'PASS'}: k cap does not bind (caps used: "
          + ", ".join(f"fleet {r['fleet']}: {r['k_cap_used']} (tried {r['k_caps_tried']})" for r in recs) + ")")
    print("\n  Allocation changes between consecutive fleets (bases that change):")
    print(changes[changes.filter(like="change").ne(0).any(axis=1)].to_string())
    big = changes[changes["flag_5plus_to_0"] != ""]
    print("  Bases going from 5 or more ambulances to 0: " + ("none" if big.empty else
          "; ".join(f"{z}: {f}" for z, f in big["flag_5plus_to_0"].items())))
    plot_map(recs, d, out_dir / "allocation_map.png", cfg, period, thr, mode)
    print(f"  Plot: {(out_dir / 'allocation_map.png').relative_to(load.ROOT)}")
    if mode != "binary":
        compare_with_binary(alloc, cfg, out_dir)
        if not flat_ok:
            report_thresholds(cfg, d, tau, sig[period], radius, bases, period, ft, taper)
    print(f"\nStage 3 checks {'ALL PASSED' if ok_all else 'NOT ALL PASSED'}")
    if not ok_all:
        sys.exit(1)


def allocation_changes(alloc: pd.DataFrame, recs: list[dict]) -> pd.DataFrame:
    """Change in ambulances per base between consecutive fleets, with a flag for 5+ -> 0."""
    cols = [f"x_rho_{r['rho']}" for r in recs]                # ordered by fleet
    fleets = [r["fleet"] for r in recs]
    out = alloc[cols].copy()
    flags = pd.Series("", index=alloc.index)
    for (c0, f0), (c1, f1) in zip(zip(cols, fleets), zip(cols[1:], fleets[1:])):
        out[f"change_{f0}_to_{f1}"] = alloc[c1] - alloc[c0]
        hit = (alloc[c0] >= 5) & (alloc[c1] == 0)
        for z in alloc.index[hit]:
            flags[z] += f"fleet {f0}->{f1}: {int(alloc.loc[z, c0])} -> 0 "
    out["flag_5plus_to_0"] = flags.str.strip()
    return out


def report_thresholds(cfg, d, tau, sigma, radius, bases, period, ft, taper=0.0) -> None:
    """Coverage at the main rho, radius fixed, for thresholds 12 and 15 (for the user's choice)."""
    row = ft[(ft["period"] == period) & np.isclose(ft["rho"], cfg["rho"])].iloc[0]
    print(f"\n== Coverage at rho {cfg['rho']} (fleet {int(row['fleet'])}), radius {radius} min, by threshold ==")
    for thr in (12, 15):
        N = model.coverage_for(tau, thr, "probabilistic", float(sigma), radius, taper)
        sol, _ = model.solve_with_k_cap(d, N, bases, int(row["fleet"]), float(row["q"]), cfg)
        print(f"  threshold {thr} min: expected coverage {sol.objective / sum(d.values()):.4f} "
              f"({sol.status}, {sol.solve_s:.1f} s, k cap {sol.k_cap})")


def compare_with_binary(alloc: pd.DataFrame, cfg: dict, out_dir: Path) -> None:
    """Allocation at the main rho under this coverage model against the binary Stage 3 run."""
    bin_path = load.ROOT / cfg["paths"]["outputs_dir"] / "stage3" / "allocation_by_base.csv"
    if not bin_path.exists():
        return
    col = f"x_rho_{cfg['rho']}"
    b = pd.read_csv(bin_path, dtype={"zipcode": str}).set_index("zipcode")[col]
    c = pd.DataFrame({"lt_rate_per_hour": alloc["lt_rate_per_hour"], "binary": b.reindex(alloc.index),
                      "probabilistic": alloc[col]})
    c["change"] = c["probabilistic"] - c["binary"]
    c.to_csv(out_dir / f"compare_binary_rho_{cfg['rho']}.csv")
    moved = int(c["change"].abs().sum() / 2)
    print(f"\n== Allocation at rho {cfg['rho']}: probabilistic vs binary ==")
    print(f"  Ambulances moved: {moved} of {int(c['binary'].sum())}; bases used: binary {(c['binary'] > 0).sum()}, "
          f"probabilistic {(c['probabilistic'] > 0).sum()}")
    print(f"  Correlation with LT demand: binary {c['binary'].corr(c['lt_rate_per_hour']):.2f}, "
          f"probabilistic {c['probabilistic'].corr(c['lt_rate_per_hour']):.2f}")
    print(c[c["change"] != 0].sort_values("change").to_string())


def plot_map(recs, d, path, cfg, period, thr, mode="binary") -> None:
    """Centroid scatter sized by ambulances, coloured by life-threatening demand."""
    cent = load.read_centroids(cfg).set_index("zipcode")
    dem = pd.Series(d).reindex(cent.index)
    fig, axes = plt.subplots(1, len(recs), figsize=(5 * len(recs), 5.6), sharex=True, sharey=True)
    for ax, r in zip(np.atleast_1d(axes), recs):
        x = pd.Series(r["x"]).reindex(cent.index)
        ax.scatter(cent["lon"], cent["lat"], s=4, c="grey", zorder=1)
        sc = ax.scatter(cent["lon"], cent["lat"], s=60 * x, c=dem, cmap="viridis", alpha=0.75,
                        edgecolor="black", linewidth=0.5, zorder=2)
        for z, v in x.items():
            if v > 0:
                ax.annotate(str(v), (cent.loc[z, "lon"], cent.loc[z, "lat"]), ha="center", va="center", fontsize=7)
        ax.set_title(f"rho {r['rho']}: fleet {r['fleet']}")
        ax.set_aspect(1 / np.cos(np.radians(cent["lat"].mean())))
        ax.set_xlabel("longitude")
    np.atleast_1d(axes)[0].set_ylabel("latitude")
    fig.colorbar(sc, ax=axes, shrink=0.8, label="life-threatening calls per hour")
    fig.suptitle(f"MEXCLP allocation ({mode} coverage), {period}, {thr}-minute threshold "
                 "(marker area and label = ambulances)")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main(force="--force" in sys.argv)
