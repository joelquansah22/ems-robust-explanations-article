"""Stage 5: first instability test (go / no-go).

weekday_peak, main rho, the 8 marginal bases fixed at mean demand (Stage 4), 30 Poisson
demand scenarios. Per scenario and base: the scenario optimum x*_s, a zero-change check,
a tie check, the three directional searches, and validity transfer to 5 other scenarios.

Runs as consecutive jobs of under `max_job_minutes`: work is split into chunks, each
task writes its own checkpoint, and once `job_stop_fraction` of the job time has passed
no new chunk is started and the script exits with code 3. Rerun to resume.
Exit codes: 0 finished, 2 projection over the limit, 3 job time used (rerun to resume).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from tqdm import tqdm  # noqa: E402

from src import counterfactual as cf  # noqa: E402
from src import instability as ins  # noqa: E402
from src import load, model, parallel, scenarios  # noqa: E402
from stage4_counterfactuals import build_instance  # noqa: E402

JOB_DONE, JOB_OVER_LIMIT, JOB_RESUME = 0, 2, 3


class JobTimeUsed(Exception):
    pass


class Runner:
    """Runs task lists in chunks under a per-job time budget, with restarts counted across jobs."""

    def __init__(self, cfg: dict, ck_dir: Path, log_path: Path):
        self.cfg, self.ck_dir, self.log_path = cfg, ck_dir, log_path
        s5 = cfg["stage5"]
        self.t0 = time.perf_counter()
        self.stop_after = cfg["max_job_minutes"] * 60 * s5["job_stop_fraction"]
        self.chunk = cfg["n_jobs"] * s5["chunk_per_worker"]
        self.restart_file = ck_dir / "restarts.json"
        self.restarts = json.loads(self.restart_file.read_text())["restarts"] if self.restart_file.exists() else 0
        self.solve_count, self.solve_wall = 0, 0.0

    def run(self, name: str, tasks: list) -> list[dict]:
        pending = [t for t in tasks if not Path(t[0]).exists()]
        chunks = [pending[i:i + self.chunk] for i in range(0, len(pending), self.chunk)]
        print(f"  {name}: {len(tasks)} tasks, {len(pending)} to run")
        for ch in tqdm(chunks, desc=name, unit="chunk", file=sys.stdout, mininterval=10):
            if time.perf_counter() - self.t0 > self.stop_after:
                raise JobTimeUsed(name)
            t = time.perf_counter()
            _, self.restarts = parallel.run_tasks(ch, self.cfg, self.log_path, False, self.restarts)
            self.solve_wall += time.perf_counter() - t
            self.restart_file.write_text(json.dumps({"restarts": self.restarts}))
        return [json.loads(Path(p).read_text()) for p, _, _ in tasks]


def projection(cfg: dict, nb: int, ns: int, avg_dir: float, rate: float) -> tuple[float, float]:
    nd = len(cfg["counterfactual"]["features"]) + 1
    steps = cfg["counterfactual"]["bisection_steps"]
    transfer = nb * ns * cfg["scenarios"]["transfer_n"] * 2
    exp = ns * (1 + nb * (2 + 2 + avg_dir)) + transfer
    worst = ns * (1 + nb * (2 + 2 + nd * (1 + steps) * 2)) + transfer
    print(f"== Projection: {nb} bases x {ns} scenarios, {cfg['n_jobs']} workers at {rate:.2f} solves/s ==")
    print(f"  Validity transfer: {cfg['scenarios']['transfer_n']} other scenarios -> at most {transfer:,} solves")
    print(f"  Expected {exp:,.0f} solves -> {exp / rate / 60:.0f} min; worst {worst:,.0f} solves -> "
          f"{worst / rate / 60:.0f} min (limit {cfg['stage5']['max_total_minutes']} min in total, "
          f"jobs of under {cfg['max_job_minutes']} min)")
    return exp / rate / 60, worst / rate / 60


def main(smoke: bool = False) -> int:
    cfg = load.load_config()
    if smoke:                                  # pipeline check: 2 scenarios, separate folders
        cfg["scenarios"]["n"], cfg["scenarios"]["transfer_n"] = 2, 1
    s5, cf_cfg = cfg["stage5"], cfg["counterfactual"]
    period, rho, ns = s5["period"], cfg["rho"], cfg["scenarios"]["n"]
    tag = cfg["coverage"]["output_tag"]
    out_dir = load.ROOT / cfg["paths"]["outputs_dir"] / ("stage5_smoke" if smoke else "stage5")
    ck_dir = load.ROOT / cfg["paths"]["checkpoints_dir"] / (f"stage5_{tag}" + ("_smoke" if smoke else ""))
    s4_dir = load.ROOT / cfg["paths"]["outputs_dir"] / f"stage4_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    ck_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "parallel_events.log"

    # ---- Stage 4 inputs: marginal bases, mean-demand counterfactuals, flags ----------
    L = pd.read_csv(s4_dir / "losses_all_bases.csv", dtype={"zipcode": str}).set_index("zipcode")
    sel = list(L[L["selected"]].sort_values("loss").index)
    T4 = pd.read_csv(s4_dir / "counterfactuals_mean_demand.csv", dtype={"zipcode": str}).set_index("zipcode")
    D4 = pd.read_csv(s4_dir / "counterfactual_directions.csv", dtype={"zipcode": str})
    flags = {}
    for z in sel:
        bd = T4.loc[z, "best_direction"]
        if isinstance(bd, str):
            step = D4[(D4["zipcode"] == z) & (D4["direction"] == bd)]["step"].iloc[0]
            if np.isclose(step, 1.0):
                flags[z] = "valid only at the bound under mean demand"
        else:
            flags[z] = "none within bounds under mean demand"
    rate = float(pd.read_csv(load.ROOT / cfg["paths"]["outputs_dir"] / "stage5" / "projection.csv")["solves_per_s"].iloc[0])
    _, worst = projection(cfg, len(sel), ns, float(T4["solves"].mean()), rate)
    if worst > s5["max_total_minutes"]:
        print("STOP: projection exceeds the total limit; not starting.")
        return JOB_OVER_LIMIT

    # ---- instances --------------------------------------------------------------------
    inst = build_instance(cfg, period, rho)
    base_sol, _ = model.solve_with_k_cap(inst.d(), inst.coverage(), inst.zips, inst.fleet, inst.q(), cfg)
    inst.k_cap = base_sol.k_cap
    x_mean = base_sol.x
    per = pd.read_csv(load.ROOT / cfg["paths"]["processed_dir"] / "periods.csv")
    sc = scenarios.scenario_set(load.read_rates(cfg, "train"), per, period, ns,
                                cfg["scenarios"]["horizon_weeks"], cfg["seed"])
    insts = {s: scenarios.apply_to_instance(inst, d) for s, d in sc.items()}
    tot = pd.Series({s: float(d["rate_per_hour"].sum()) for s, d in sc.items()})
    lt_tot = pd.Series({s: float(d["lt_rate_per_hour"].sum()) for s, d in sc.items()})
    print(f"== Stage 5: {period}, rho {rho}, fleet {inst.fleet}, {ns} scenarios, bases {sel} ==")
    print(f"  Scenario Brooklyn calls/h: mean {tot.mean():.2f} (mean demand {inst.rate.sum():.2f}), "
          f"range {tot.min():.2f}-{tot.max():.2f}; LT calls/h range {lt_tot.min():.2f}-{lt_tot.max():.2f}")

    runner = Runner(cfg, ck_dir, log_path)
    alpha, mpb, gap = cf_cfg["alpha"], cfg["max_per_base"], cfg["solver"]["mip_gap"]
    names = list(cf.direction_vectors(cf_cfg["features"]))
    try:
        # A. scenario baselines
        base = runner.run("baselines", [(ck_dir / f"base_s{s}.json", ins.baseline_task, (insts[s],))
                                        for s in range(ns)])
        for s, b in enumerate(base):
            insts[s].k_cap = max(inst.k_cap, int(b["k_cap"]))
        xs = {s: base[s]["x"] for s in range(ns)}
        zs = {s: base[s]["z"] for s in range(ns)}
        # B. zero-change and tie checks
        keys = [(s, z) for s in range(ns) for z in sel]
        zt = runner.run("zero+tie", [(ck_dir / f"zt_s{s}_{z}.json", ins.zero_tie_task,
                                      (insts[s], z, xs[s][z], zs[s], alpha, gap * zs[s], mpb)) for s, z in keys])
        zt = dict(zip(keys, zt))
        # C. directional searches where the base can gain and the zero change is not enough
        todo = [(s, z) for s, z in keys if not zt[s, z]["trivial"] and not zt[s, z]["at_max"]]
        dkeys = [(s, z, n) for s, z in todo for n in names]
        dres = runner.run("directions", [(ck_dir / f"dir_s{s}_{z}_{n}.json", cf.timed_search,
                                          (insts[s], z, xs[s][z], n, cf_cfg)) for s, z, n in dkeys])
        dres = dict(zip(dkeys, dres))
        # assemble per (scenario, base)
        rows = []
        for s, z in keys:
            r = {"scenario": s, "zipcode": z, "x_star": xs[s][z], "x_star_mean": x_mean[z], "z_opt": zs[s],
                 "tied": zt[s, z]["tied"], "trivial": zt[s, z]["trivial"], "at_max": zt[s, z]["at_max"],
                 "time_limit_hits": int(base[s].get("time_limit_hits", 0)) + int(zt[s, z].get("time_limit_hits", 0))
                 + sum(int(dres[s, z, n]["time_limit_hits"]) for n in names if (s, z, n) in dres)}
            if zt[s, z]["trivial"]:
                r.update({"valid": True, "best_direction": "zero change", "support": "{}", "norm": 0.0,
                          **{f"delta_{f}": 0.0 for f in cf_cfg["features"]}, "valid_directions": "zero change",
                          "at_bound": False, "at_floor": False, "solves": 0})
            elif zt[s, z]["at_max"]:
                r.update({"valid": False, "support": "at max_per_base", "valid_directions": "", "solves": 0})
            else:
                c = cf.combine(z, xs[s][z], [dres[s, z, n] for n in names])
                best = next((d for d in c["directions"] if d["direction"] == c["best_direction"]), None)
                r.update({"valid": c["norm"] is not None, "best_direction": c["best_direction"],
                          "support": "{" + ", ".join(c["support"]) + "}" if c["support"] else "none within bounds",
                          "norm": c["norm"],
                          **{f"delta_{f}": (c["magnitude"] or {}).get(f, np.nan) for f in cf_cfg["features"]},
                          "valid_directions": ", ".join(c["valid_directions"]),
                          "at_bound": bool(best and np.isclose(best["step"], 1.0)),
                          "at_floor": bool(best and np.isclose(best["step"], 1 / 2 ** cf_cfg["bisection_steps"])),
                          "solves": c["solves"]})
            rows.append(r)
        S = pd.DataFrame(rows)
        S.to_csv(out_dir / "scenario_counterfactuals.csv", index=False)
        # D. validity transfer
        targets = ins.pick_transfer_targets(ns, cfg["scenarios"]["transfer_n"], sel, cfg["scenarios"]["transfer_seed"])
        V = S[S["valid"]]
        tkeys = [(r.zipcode, int(r.scenario)) for r in V.itertuples()]
        ttasks = []
        for z, s in tkeys:
            r = S[(S["scenario"] == s) & (S["zipcode"] == z)].iloc[0]
            delta = {f: float(r[f"delta_{f}"]) for f in cf_cfg["features"]}
            tg = targets[z, s]
            ttasks.append((ck_dir / f"tr_{z}_s{s}.json", ins.transfer_task,
                           ([insts[t] for t in tg], z, [xs[t][z] for t in tg], delta, alpha)))
        tres = dict(zip(tkeys, runner.run("transfer", ttasks)))
    except JobTimeUsed as e:
        print(f"\nJOB TIME USED during '{e}' after {(time.perf_counter() - runner.t0) / 60:.1f} min; "
              f"rerun to resume from checkpoints (pool restarts so far: {runner.restarts}).")
        return JOB_RESUME
    except parallel.TooManyRestarts as e:
        print(f"STOP: {e}")
        raise

    S["transfer_share"] = [np.mean(tres[z, int(s)]["held"]) if (z, int(s)) in tres else np.nan
                           for z, s in zip(S["zipcode"], S["scenario"])]
    S["transfer_time_limit_hits"] = [int(tres[z, int(s)].get("time_limit_hits", 0)) if (z, int(s)) in tres else 0
                                     for z, s in zip(S["zipcode"], S["scenario"])]
    S.to_csv(out_dir / "scenario_counterfactuals.csv", index=False)
    report(cfg, S, sel, flags, T4, out_dir, runner, base, zt, dres, tres)
    return JOB_DONE


def report(cfg, S, sel, flags, T4, out_dir, runner, base, zt, dres, tres) -> None:
    M = metrics(S, sel, flags, T4)
    M.to_csv(out_dir / "instability_by_base.csv", index=False)
    print_metrics(M)
    go_no_go(M, out_dir / "go_no_go.csv", "all scenarios")
    hit = (S["time_limit_hits"] + S["transfer_time_limit_hits"]) > 0
    print("\n== Solver time-limit hits (30 s; incumbent kept) ==\n  (scenario, base) results with any hit: "
          f"{int(hit.sum())} of {len(S)}; total hits {int(S['time_limit_hits'].sum() + S['transfer_time_limit_hits'].sum())}")
    if hit.any():
        print("  Affected: " + ", ".join(f"s{r.scenario}/{r.zipcode}" for r in S[hit].itertuples()))
        M2 = metrics(S[~hit], sel, flags, T4)
        M2.to_csv(out_dir / "instability_by_base_no_time_limit.csv", index=False)
        print("  Robustness: metrics with those results excluded")
        print_metrics(M2)
        go_no_go(M2, out_dir / "go_no_go_no_time_limit.csv", "excluding time-limit results")
    timing(base, zt, dres, tres, runner)


def metrics(S, sel, flags, T4) -> pd.DataFrame:
    rows = []
    for z in sel:
        b = S[S["zipcode"] == z]
        v = b[b["valid"]]
        dr = v["delta_rate_per_hour"].astype(float)
        mean_cf = T4.loc[z, "support"] if z in T4.index else ""
        rows.append({
            "zipcode": z, "x_star_mean": int(b["x_star_mean"].iloc[0]),
            "x_star_scenarios": f"{b['x_star'].min()}-{b['x_star'].max()}",
            "share_x_star_differs": float((b["x_star"] != b["x_star_mean"]).mean()),
            "mean_demand_cf": mean_cf, "mean_demand_norm": T4.loc[z, "norm"],
            "explainable_share": float(b["valid"].mean()),
            "n_valid": int(len(v)),
            "support_instability": ins.support_instability(list(v["support"])),
            "magnitude_cv": ins.magnitude_cv(list(v["norm"].astype(float))),
            "validity_transfer": float(v["transfer_share"].mean()) if len(v) else np.nan,
            "tie_share": float(b["tied"].mean()),
            "trivial_share": float(b["trivial"].mean()),
            "demand_change_median": float(dr.median()) if len(v) else np.nan,
            "demand_change_min": float(dr.min()) if len(v) else np.nan,
            "demand_change_max": float(dr.max()) if len(v) else np.nan,
            "norm_median": float(v["norm"].median()) if len(v) else np.nan,
            "supports": "; ".join(f"{k} x{c}" for k, c in b["support"].value_counts().items()),
            "at_bound_count": int(v["at_bound"].fillna(False).astype(bool).sum()) if len(v) else 0,
            "at_floor_count": int(v["at_floor"].fillna(False).astype(bool).sum()) if len(v) else 0,
            "flag": flags.get(z, ""),
        })
    return pd.DataFrame(rows)


def print_metrics(M) -> None:
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.precision", 3):
        print("\n== Per base, across scenarios ==")
        print(M[["zipcode", "x_star_mean", "x_star_scenarios", "explainable_share", "n_valid", "support_instability",
                 "magnitude_cv", "validity_transfer", "tie_share", "trivial_share", "demand_change_median",
                 "demand_change_min", "demand_change_max"]].to_string(index=False))
        print("\n  Supports by base:")
        for r in M.itertuples():
            print(f"   {r.zipcode}: {r.supports}" + (f"   [{r.flag}]" if r.flag else "")
                  + (f"   at bound in {r.at_bound_count} valid scenarios" if r.at_bound_count else "")
                  + (f"   at floor in {r.at_floor_count}" if r.at_floor_count else ""))



def go_no_go(M, path, label) -> None:
    si_med = float(M["support_instability"].median())
    vt_med = float(M["validity_transfer"].median())
    mid = M[(M["explainable_share"] >= 0.2) & (M["explainable_share"] <= 0.8)]["zipcode"].tolist()
    c1, c2, c3 = si_med > 0.2, vt_med < 0.8, bool(mid)
    print(f"\n== Go / no-go ({label}) ==")
    print(f"  Median support_instability = {si_med:.3f} (support if > 0.2): {'YES' if c1 else 'no'}")
    print(f"  Median validity_transfer   = {vt_med:.3f} (support if < 0.8): {'YES' if c2 else 'no'}")
    print(f"  Bases with explainable_share in [0.2, 0.8]: {mid or 'none'}: {'YES' if c3 else 'no'}")
    print(f"  Hypothesis {'HAS SUPPORT' if (c1 or c2 or c3) else 'NOT SUPPORTED'} under the stated rule.")
    pd.DataFrame([{"median_support_instability": si_med, "median_validity_transfer": vt_med,
                   "bases_explainable_mid": ";".join(mid), "c_support_instability": c1,
                   "c_validity_transfer": c2, "c_explainable_share": c3,
                   "hypothesis_supported": c1 or c2 or c3}]).to_csv(path, index=False)


def timing(base, zt, dres, tres, runner) -> None:

    times = ([b["solve_s"] for b in base] + [t for v in zt.values() for t in v["solve_times"]]
             + [t for v in dres.values() for t in v["solve_times"]] + [t for v in tres.values() for t in v["solve_times"]])
    print("\n== Timing (this job; earlier jobs' work was read from checkpoints) ==")
    print(f"  Solves recorded in all checkpoints: {len(times)}; median in-worker solve {np.median(times):.2f} s; "
          f"pool restarts in stage: {runner.restarts}; this job {(time.perf_counter() - runner.t0) / 60:.1f} min")
    tl = int(sum(v["time_limit_hits"] for v in dres.values()))
    print(f"  Direction searches hitting the solver time limit: {tl}")


if __name__ == "__main__":
    sys.exit(main(smoke="--smoke" in sys.argv))
