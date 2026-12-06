"""Stage 4: marginal bases and their counterfactuals at mean demand (weekday_peak, main rho).

Run from the project root:  .venv/Scripts/python scripts/stage4_counterfactuals.py [--force]
Writes outputs/stage4/* and checkpoints in outputs/checkpoints/stage4/.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import counterfactual as cf  # noqa: E402
from src import fleet, load, model, parallel, travel  # noqa: E402


def build_instance(cfg: dict, period: str, rho: float) -> cf.Instance:
    proc = load.ROOT / cfg["paths"]["processed_dir"]
    osrm = load.read_matrix(cfg, "time")
    zips = list(osrm.index)
    osrm = osrm[zips]
    per = pd.read_csv(proc / "periods.csv")
    a, b_by = travel.read_travel_params(proc / "travel_factors.csv")
    ft = pd.read_csv(proc / "fleet_by_period.csv")
    row = ft[(ft["period"] == period) & np.isclose(ft["rho"], rho)].iloc[0]
    zr = fleet.zip_period_rates(load.read_rates(cfg, "train"), per)
    zr = zr[zr["period"] == period].set_index("zipcode").reindex(zips)
    inst = cf.Instance(
        zips=zips, rate=zr["rate_per_hour"].astype(float),
        lt_share=(zr["lt_rate_per_hour"] / zr["rate_per_hour"]).astype(float),
        travel=a + b_by[period] * osrm, dispatch_delay=cfg["dispatch_delay_min"],
        threshold=cfg["threshold_min"], fleet=int(row["fleet"]),
        busy_hours=float(row["workload_mean"] / row["calls_per_hour"]), q_cap=0.95, cfg=cfg,
        k_cap=cfg["k_cap"], coverage_mode=cfg["coverage"]["model"],
        sigma=float(pd.read_csv(proc / cfg["coverage"]["sigma_file"]).set_index("period")["sigma"][period]),
        radius=cfg["coverage"].get("dispatch_radius_min"), taper_width=cfg["coverage"].get("taper_width_min", 0.0))
    if not np.isclose(inst.q(), row["q"], atol=1e-6):
        raise ValueError(f"busy fraction {inst.q()} does not match fleet table {row['q']}")
    return inst


def loss_for_base(inst: cf.Instance, base: str, x_star: int, z_opt: float, max_per_base: int) -> dict:
    """Z_optimal - Z_constrained for forcing one extra ambulance at `base` (mean demand)."""
    if x_star >= max_per_base:
        return {"zipcode": base, "x_star": x_star, "z_con": np.nan, "loss": np.inf, "solve_s": np.nan}
    sol = cf.solve(inst, inst.d(), inst.coverage(), inst.q(), {base: x_star + 1})
    return {"zipcode": base, "x_star": x_star, "z_con": sol.objective, "loss": z_opt - sol.objective,
            "solve_s": sol.solve_s}


def main(force: bool = False) -> None:
    cfg = load.load_config()
    cf_cfg, mcfg, s4 = cfg["counterfactual"], cfg["marginal"], cfg["stage4"]
    period, rho = s4["period"], cfg["rho"]
    mode = cfg["coverage"]["model"]
    suffix = "" if mode == "binary" else f"_{cfg['coverage'].get('output_tag', mode)}"
    out_dir = load.ROOT / cfg["paths"]["outputs_dir"] / f"stage4{suffix}"
    ck_dir = load.ROOT / cfg["paths"]["checkpoints_dir"] / f"stage4{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)
    ck_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "parallel_events.log"
    workers = cfg["n_jobs"]
    t_all = time.perf_counter()
    restarts = 0

    inst = build_instance(cfg, period, rho)
    ft = pd.read_csv(load.ROOT / cfg["paths"]["processed_dir"] / "fleet_by_period.csv")
    night = ft[(ft["period"] == "weekday_night") & np.isclose(ft["rho"], rho)]["fleet"].iloc[0]
    print(f"== Stage 4: {period}, rho {rho} (fleet {inst.fleet}; weekday_night fleet at this rho: {night}) ==")
    print(f"  Coverage model: {mode}" + ("" if mode == "binary" else
          f" (sigma {inst.sigma:.3f}, dispatch radius {inst.radius} min, taper to "
          f"{inst.radius + inst.taper_width} min, continuous y)"))
    print(f"  Counterfactual features: {cf_cfg['features']} ({len(cf_cfg['features']) + 1} directions)")
    print(f"  q = {inst.q():.4f}, threshold {inst.threshold} min, alpha = {cf_cfg['alpha']}, "
          f"MIP gap {cfg['solver']['mip_gap']}, HiGHS threads {cfg['solver']['threads']}, "
          f"up to {workers} workers, task timeout {cfg['parallel']['task_timeout_s']} s")

    # ---- baseline --------------------------------------------------------------
    base_sol, tried = model.solve_with_k_cap(inst.d(), inst.coverage(), inst.zips, inst.fleet, inst.q(), cfg)
    inst.k_cap = base_sol.k_cap
    z_opt, x_star = base_sol.objective, base_sol.x
    tol = cfg["solver"]["mip_gap"] * z_opt
    print(f"  Baseline: Z = {z_opt:.6f}, status {base_sol.status}, k cap {base_sol.k_cap} (tried {tried}), "
          f"solve {base_sol.solve_s:.3f} s, gap {base_sol.mip_gap:.1e}")

    # ---- losses for all 38 bases (also the timing sample) ------------------------
    t0 = time.perf_counter()
    tasks = [(ck_dir / f"{period}_rho{rho}_loss_{z}.json", loss_for_base,
              (inst, z, x_star[z], z_opt, cfg["max_per_base"])) for z in inst.zips]
    losses, restarts = parallel.run_tasks(tasks, cfg, log_path, force, restarts)
    print(f"  Loss solves: {len(losses)} in {time.perf_counter() - t0:.1f} s wall")
    L = pd.DataFrame(losses).set_index("zipcode")
    L["rate_per_hour"] = inst.rate
    L["lt_rate_per_hour"] = pd.Series(inst.d())
    L["loss_rel"] = L["loss"] / z_opt
    min_loss = mcfg["min_loss_factor"] * tol
    trivial_tol = (1 - cf_cfg["alpha"]) * z_opt
    L["trivial_at_zero"] = L["loss"] <= trivial_tol
    L["eligible"] = (~L.index.isin(mcfg["exclude"])) & (L["x_star"] < cfg["max_per_base"]) & (L["loss"] >= min_loss)
    L["note"] = np.select(
        [L.index.isin(mcfg["exclude"]), L["x_star"] >= cfg["max_per_base"], L["loss"] < min_loss],
        ["excluded (isolated)", "at max_per_base", "loss below 100 x tolerance"], "")
    L = L.sort_values("loss")
    sel = list(L[L["eligible"]].index[: cfg["n_marginal_bases"]])
    L["selected"] = L.index.isin(sel)
    L.to_csv(out_dir / "losses_all_bases.csv")
    plot_losses(L, min_loss, out_dir / "loss_histogram.png", period, inst.fleet)

    med_solve = float(np.nanmedian(L["solve_s"]))
    with pd.option_context("display.width", 220, "display.precision", 6):
        print("\n" + L[["x_star", "loss", "loss_rel", "lt_rate_per_hour", "note", "selected"]].to_string())
    print(f"\n  Solver tolerance = gap x Z = {tol:.3e}; minimum loss for selection = {min_loss:.3e}; "
          f"trivial-at-zero threshold (1 - alpha) x Z = {trivial_tol:.3e}")
    print(f"  Bases with loss below the minimum: {int((L['loss'] < min_loss).sum())}; "
          f"trivial at zero: {int(L['trivial_at_zero'].sum())}")
    print(f"  Selected marginal bases: {sel}")

    trivial_sel = [z for z in sel if L.loc[z, "trivial_at_zero"]]
    if trivial_sel:
        sys.exit(f"STOP: selected bases need zero change: {trivial_sel}")
    if len(sel) < cfg["n_marginal_bases"]:
        print(f"  WARNING: only {len(sel)} eligible bases")

    # ---- projection before the counterfactual job --------------------------------
    n_cf = len(sel) * (len(cf_cfg["features"]) + 1) * (1 + cf_cfg["bisection_steps"]) * 2
    n_flip = s4["flip_check_bases"] * (len(cf_cfg["features"]) + 1) * s4["flip_check_points"] * 2
    proj = (n_cf + n_flip) * med_solve / workers / 60
    print(f"\n  Timing sample: median parallel solve {med_solve:.3f} s over {L['solve_s'].notna().sum()} solves")
    print(f"  Projection: up to {n_cf} counterfactual + {n_flip} flip-check solves, {workers} workers -> "
          f"about {proj:.1f} min")
    if proj > cfg["max_job_minutes"]:
        sys.exit("Projection exceeds max_job_minutes; stopping.")
    if med_solve > s4["slow_solve_stop_s"]:
        sys.exit(f"STOP: median solve {med_solve:.3f} s exceeds {s4['slow_solve_stop_s']} s; reporting.")

    # ---- counterfactuals and single-flip check (one task per base x direction) ------
    names = list(cf.direction_vectors(cf_cfg["features"]))
    nd = len(names)
    flip_bases = sel[: s4["flip_check_bases"]]
    cf_tasks = [(ck_dir / f"{period}_rho{rho}_cf_{z}_{n}.json", cf.timed_search, (inst, z, x_star[z], n, cf_cfg))
                for z in sel for n in names]
    flip_tasks = [(ck_dir / f"{period}_rho{rho}_flip_{z}_{n}.json", cf.flip_task,
                   (inst, z, x_star[z], n, cf_cfg, s4["flip_check_points"])) for z in flip_bases for n in names]
    t0 = time.perf_counter()
    tol_abs = cfg["solver"]["mip_gap"] * z_opt
    tie_tasks = [(ck_dir / f"{period}_rho{rho}_tie_{z}.json", cf.tie_check,
                  (inst, z, x_star[z], z_opt, tol_abs, cfg["max_per_base"])) for z in sel]
    out, restarts = parallel.run_tasks(cf_tasks + flip_tasks + tie_tasks, cfg, log_path, force, restarts)
    ties = out[len(cf_tasks) + len(flip_tasks):]
    out = out[: len(cf_tasks) + len(flip_tasks)]
    wall = time.perf_counter() - t0
    by_dir, flips = out[: len(cf_tasks)], out[len(cf_tasks):]
    res = [cf.combine(z, x_star[z], by_dir[i * nd:(i + 1) * nd]) for i, z in enumerate(sel)]

    rows = []
    for r in res:
        m = r["magnitude"] or {}
        rows.append({"zipcode": r["base"], "x_star": r["x_star"], "loss": L.loc[r["base"], "loss"],
                     "best_direction": r["best_direction"],
                     "support": "{" + ", ".join(r["support"]) + "}" if r["support"] else "none within bounds",
                     **{f"delta_{f}": m.get(f, np.nan) for f in cf_cfg["features"]},
                     "norm": r["norm"], "valid_directions": ", ".join(r["valid_directions"]),
                     "solves": r["solves"], "runtime_s": r["runtime_s"], "time_limit_hits": r["time_limit_hits"]})
    T = pd.DataFrame(rows)
    T.to_csv(out_dir / "counterfactuals_mean_demand.csv", index=False)
    dir_rows = [{"zipcode": r["base"], "direction": d["direction"], "valid": d["valid"],
                 "step": d.get("step"), "norm": d.get("norm"), "solves": d["solves"], "runtime_s": d.get("runtime_s")}
                for r in res for d in r["directions"]]
    D = pd.DataFrame(dir_rows)
    D.to_csv(out_dir / "counterfactual_directions.csv", index=False)
    with pd.option_context("display.width", 250, "display.precision", 4):
        print("\n== Counterfactuals (mean demand) ==")
        print(T.to_string(index=False))
        print("\nNorm by direction (blank = no counterfactual within bounds):")
        print(D.pivot(index="zipcode", columns="direction", values="norm").reindex(sel).round(4).to_string())

    # ---- support breakdown and floor flag ------------------------------------------
    floor = 1 / 2 ** cf_cfg["bisection_steps"]
    print("\n== Support breakdown ==")
    best_counts = T["best_direction"].value_counts().reindex(names, fill_value=0)
    valid_counts = {n: int(D[(D["direction"] == n) & D["valid"]].shape[0]) for n in names}
    print("  Best (smallest-norm) direction: " + ", ".join(f"{n}: {int(best_counts[n])}" for n in names))
    print("  Directions valid within bounds: " + ", ".join(f"{n}: {valid_counts[n]} of {len(sel)}" for n in names))
    uses = {f: int(T["support"].str.contains(f).sum()) for f in cf_cfg["features"]}
    print("  Counterfactuals whose support includes: " + ", ".join(f"{f}: {v}" for f, v in uses.items()))
    at_floor = D[D["valid"] & np.isclose(D["step"].astype(float), floor)]
    best_floor = T[[np.isclose(D[(D["zipcode"] == r.zipcode) & (D["direction"] == r.best_direction)]["step"].astype(float),
                               floor).any() if r.best_direction else False for r in T.itertuples()]]
    print(f"  At the bisection floor (s = 1/{2 ** cf_cfg['bisection_steps']}): best counterfactual for "
          f"{list(best_floor['zipcode']) or 'none'}; any valid direction: "
          + ("none" if at_floor.empty else ", ".join(f"{r.zipcode}/{r.direction}" for r in at_floor.itertuples())))
    none_b = list(T.loc[T["support"] == "none within bounds", "zipcode"])
    print(f"  None within bounds: {none_b or 'none'}")

    # ---- ties --------------------------------------------------------------------
    TT = pd.DataFrame([{k: v for k, v in tt.items() if k != "solve_times"} for tt in ties])
    TT["tie_share"] = TT["tied"].astype(float)          # one demand vector (mean demand) per base here
    TT.to_csv(out_dir / "ties_mean_demand.csv", index=False)
    print("\n== Ties at mean demand (x_i fixed to x* - 1 and x* + 1; tied if within gap x Z = "
          f"{tol_abs:.2e}) ==")
    for r in TT.itertuples():
        zm = "n/a" if r.z_minus is None or pd.isna(r.z_minus) else f"{r.z_opt - r.z_minus:.2e}"
        zp = "n/a" if r.z_plus is None or pd.isna(r.z_plus) else f"{r.z_opt - r.z_plus:.2e}"
        print(f"  {r.base}: x* = {r.x_star}, loss at x*-1 = {zm}, loss at x*+1 = {zp} -> "
              f"{'TIED' if r.tied else 'unique'} (tie share {r.tie_share:.0%})")

    print("\n== Single-flip check (condition at s = 0, 1/8, ..., 1; 1 = holds) ==")
    flip_rows = []
    for (z, n), f in zip([(z, n) for z in flip_bases for n in names], flips):
        k = cf.n_flips(f["held"])
        step = D[(D["zipcode"] == z) & (D["direction"] == n)]["step"].iloc[0]
        pat = "".join("1" if h else "0" for h in f["held"])
        flip_rows.append({"zipcode": z, "direction": n, "pattern": pat, "flips": k, "bisection_step": step})
        print(f"  {z} {n:20s} {pat}  flips={k}" + ("  <-- MORE THAN ONE FLIP" if k > 1 else "")
              + (f"  bisection s* = {step:.4f}" if pd.notna(step) else ""))
    pd.DataFrame(flip_rows).to_csv(out_dir / "single_flip_check.csv", index=False)

    # ---- timing and projections --------------------------------------------------
    all_times = [t for r in res for t in r["solve_times"]] + [t for f in flips for t in f["times"]]
    n_solves = len(all_times)
    med = float(np.median(all_times))
    rate = n_solves / wall if wall > 0 else float("nan")
    avg_solves = float(np.mean([r["solves"] for r in res]))
    print("\n== Timing ==")
    print(f"  Counterfactual + flip job: {n_solves} solves in {wall:.1f} s wall with {workers} workers "
          f"-> {rate:.1f} solves/s; pool restarts: {restarts}")
    print("  Runtime per base (s, summed over its direction tasks): "
          + ", ".join(f"{r['base']}: {r['runtime_s']:.1f} ({r['solves']} solves)" for r in res))
    print(f"  Median MIP solve time (in worker, incl. model build): {med:.3f} s; "
          f"time-limit hits: {sum(r['time_limit_hits'] for r in res)}")
    project(cfg, med, rate, avg_solves, out_dir, nd)
    print(f"Total Stage 4 runtime: {(time.perf_counter() - t_all) / 60:.1f} min")


def project(cfg: dict, med: float, rate: float, avg_solves: float, out_dir: Path, nd: int = 4) -> None:
    """Projected solves and wall time for Stage 5 and each Stage 6 job, at the measured parallel rate."""
    nb, ns = cfg["n_marginal_bases"], cfg["scenarios"]["n"]
    steps = cfg["counterfactual"]["bisection_steps"]
    per_base_max = 2 + 2 + nd * (1 + steps) * 2     # zero check (2) + tie check (2) + directions
    per_base_exp = 2 + 2 + avg_solves              # zero check + tie check + observed average
    transfer = nb * ns * 10 * 2                      # validity transfer, 10 other scenarios
    robust = nb * nd * (1 + steps) * ns * 2          # robust counterfactual, one period
    n_mean = 3 + 5                                   # 3 rho + 5 sensitivities per period, mean demand

    def mean_runs(per_base):
        return n_mean * (1 + 38 + nb * per_base)

    def scen(per_base):
        return ns * (1 + nb * per_base) + transfer

    jobs = [("Stage 5 (weekday_peak scenarios)", scen(per_base_exp), scen(per_base_max))]
    for p in ["weekday_peak", "weekday_night", "weekday_shoulder", "weekend_night", "weekend_shoulder", "weekend_peak"]:
        e, m = mean_runs(avg_solves), mean_runs(nd * (1 + steps) * 2)
        if p == "weekday_peak":
            e, m = e + robust, m + robust
        if p == "weekday_night":
            e, m = e + scen(per_base_exp) + robust, m + scen(per_base_max) + robust
        jobs.append((f"Stage 6 job: {p}", e, m))
    print(f"\n== Projections at the measured parallel rate ({rate:.1f} solves/s; median solve {med:.3f} s) ==")
    out = []
    for name, e, m in jobs:
        te, tm = e / rate / 60, m / rate / 60
        flag = "  <-- worst case over 60 min" if tm > cfg["max_job_minutes"] else ""
        out.append({"job": name, "solves_expected": e, "solves_worst": m, "minutes_expected": te, "minutes_worst": tm})
        print(f"  {name:38s} expected {e:7,.0f} solves {te:5.1f} min | worst {m:7,.0f} solves {tm:5.1f} min{flag}")
    tot_e = sum(o["minutes_expected"] for o in out)
    tot_m = sum(o["minutes_worst"] for o in out)
    print(f"  Total Stages 5-6: expected {tot_e:.0f} min, worst {tot_m:.0f} min")
    print("  Stage 6 jobs: each period runs mean demand at 3 rho + 5 sensitivities (threshold 12/20, service 45/90, "
          "all-call demand); weekday_peak adds robust counterfactuals; weekday_night adds " + f"{ns} scenarios + robust.")
    pd.DataFrame(out).to_csv(out_dir / "projections.csv", index=False)


def plot_losses(L: pd.DataFrame, min_loss: float, path: Path, period: str, fleet_n: int) -> None:
    fin = L[np.isfinite(L["loss"]) & (L["loss"] > 0)]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = np.logspace(np.log10(fin["loss"].min()) - 0.1, np.log10(fin["loss"].max()) + 0.1, 25)
    ax.hist(fin["loss"], bins=bins, color="#4c78a8", edgecolor="white", label="all bases")
    ax.hist(fin.loc[fin["selected"], "loss"], bins=bins, color="#f58518", edgecolor="white", label="selected")
    ax.axvline(min_loss, color="black", ls="--", lw=1, label="100 x solver tolerance")
    ax.set_xscale("log")
    ax.set_xlabel("loss Z_optimal - Z_constrained (expected covered LT calls per hour)")
    ax.set_ylabel("bases")
    n_inf = int((~np.isfinite(L["loss"])).sum())
    ax.set_title(f"Loss from one extra ambulance per base, {period}, fleet {fleet_n}"
                 + (f" ({n_inf} at max_per_base not shown)" if n_inf else ""))
    ax.legend()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main(force="--force" in sys.argv)
