"""Stage 6 mean-demand runs (with the resume cuts of 2026-12-04/05).

Settings: the main setting (rho 0.75, threshold 15, LT weight) for all six periods; the variants
(rho 0.65/0.85, threshold 12/20, all calls) only for stage6.cuts.a_variant_periods (cut a).
Marginal bases: chosen under each period's main setting (4.3) and kept fixed across its variants
(cut b). In a variant a fixed base can be at max_per_base (no counterfactual possible) or already
satisfy the condition with zero change; otherwise the three directions are searched.
weekday_peak/main reuses the Stage 4 counterfactual and tie checkpoints (same setting).
Outputs: outputs/stage6/mean_demand/<period>/<label>/ and summary tables in outputs/stage6/.
Exit codes: 0 finished, 3 job time used (rerun to resume), 4 hard stop on real compute.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import counterfactual as cf  # noqa: E402
from src import explain, load, parallel, setting  # noqa: E402
from src import instability as ins  # noqa: E402


def reuse_stage4(cfg: dict, ck_peak: Path, sel: list[str], x_star: dict, names: list[str]) -> int:
    """Copy Stage 4's direction and tie checkpoints for weekday_peak/main (same setting)."""
    tag = cfg["coverage"]["output_tag"]
    s4 = load.ROOT / cfg["paths"]["outputs_dir"] / f"stage4_{tag}"
    T4 = pd.read_csv(s4 / "counterfactuals_mean_demand.csv", dtype={"zipcode": str})
    if list(T4["zipcode"]) != sel or any(int(x) != x_star[z] for z, x in zip(T4["zipcode"], T4["x_star"])):
        raise RuntimeError("weekday_peak/main selection or allocation differs from Stage 4; cannot reuse")
    ck4 = load.ROOT / cfg["paths"]["checkpoints_dir"] / f"stage4_{tag}"
    pre = f"{cfg['stage4']['period']}_rho{cfg['rho']}"
    n = 0
    for z in sel:
        pairs = [(ck4 / f"{pre}_cf_{z}_{d}.json", ck_peak / f"dir_{z}_{d}.json") for d in names]
        pairs.append((ck4 / f"{pre}_tie_{z}.json", ck_peak / f"tie_{z}.json"))
        for src, dst in pairs:
            if not dst.exists():
                shutil.copyfile(src, dst)
                n += 1
    return n


def main() -> int:
    cfg = load.load_config()
    cf_cfg, s6 = cfg["counterfactual"], cfg["stage6"]
    alpha, mpb = cf_cfg["alpha"], cfg["max_per_base"]
    out_root = load.ROOT / cfg["paths"]["outputs_dir"] / "stage6"
    ck_root = load.ROOT / cfg["paths"]["checkpoints_dir"] / "stage6_md"
    runner = parallel.ChunkRunner(cfg, out_root / "runtime_state.json", out_root / "parallel_events.log",
                                  s6["resume_hard_stop_minutes"])
    sts = setting.settings_list(cfg, apply_cuts=True)
    insts = {st.key: setting.build_instance(cfg, st) for st in sts}
    names = list(cf.direction_vectors(cf_cfg["features"]))
    print(f"== Stage 6 mean demand: {len(sts)} settings (cut a), bases fixed across variants (cut b), "
          f"{cfg['n_jobs']} workers; keep-awake {runner.awake} ==", flush=True)
    try:
        base = dict(zip([st.key for st in sts], runner.run(
            "baselines", [(ck_root / st.key / "baseline.json", ins.baseline_task, (insts[st.key],)) for st in sts])))
        for st in sts:
            insts[st.key].k_cap = int(base[st.key]["k_cap"])
        mains = [st for st in sts if st.label == "main"]
        lkeys = [(st.key, z) for st in mains for z in insts[st.key].zips]
        lres = runner.run("losses (main settings)", [(ck_root / k / f"loss_{z}.json", explain.loss_task,
                                                      (insts[k], z, base[k]["x"][z], base[k]["z"], mpb))
                                                     for k, z in lkeys])
        Ls, sel = {}, {}
        for st in mains:
            Ls[st.key] = explain.select_marginal([r for (k, _), r in zip(lkeys, lres) if k == st.key], cfg,
                                                 base[st.key]["z"])
            sel[st.key] = list(Ls[st.key][Ls[st.key]["selected"]].index)
        n4 = reuse_stage4(cfg, ck_root / "weekday_peak" / "main", sel["weekday_peak/main"],
                          {z: int(base["weekday_peak/main"]["x"][z]) for z in sel["weekday_peak/main"]}, names)
        print(f"  weekday_peak/main: {n4} checkpoints copied from Stage 4 (same bases and allocation)")
        variants = [st for st in sts if st.label != "main"]
        for st in variants:
            sel[st.key] = sel[f"{st.period}/main"]
        vkeys = [(st.key, z) for st in variants for z in sel[st.key]]
        vres = runner.run("losses (variants, fixed bases)", [(ck_root / k / f"loss_{z}.json", explain.loss_task,
                                                              (insts[k], z, base[k]["x"][z], base[k]["z"], mpb))
                                                             for k, z in vkeys])
        for st in variants:
            rr = [r for (k, _), r in zip(vkeys, vres) if k == st.key]
            Ls[st.key] = (pd.DataFrame(rr).set_index("zipcode") if rr else
                          pd.DataFrame(columns=["x_star", "loss", "time_limit_hits"], index=pd.Index([], name="zipcode")))
        status = {}
        for st in sts:
            L, z_opt = Ls[st.key], base[st.key]["z"]
            for z in sel[st.key]:
                x = base[st.key]["x"][z]
                status[st.key, z] = ("at max_per_base" if x >= mpb else
                                     "zero change" if L.loc[z, "loss"] <= (1 - alpha) * z_opt else "search")
        srch = [(k, z) for (k, z), v in status.items() if v == "search"]
        dkeys = [(k, z, n) for k, z in srch for n in names]
        dres = runner.run("directions", [(ck_root / k / f"dir_{z}_{n}.json", cf.timed_search,
                                          (insts[k], z, base[k]["x"][z], n, cf_cfg)) for k, z, n in dkeys])
        tkeys = [(st.key, z) for st in sts for z in sel[st.key]]
        tres = runner.run("ties", [(ck_root / k / f"tie_{z}.json", cf.tie_check,
                                    (insts[k], z, base[k]["x"][z], base[k]["z"],
                                     cfg["solver"]["mip_gap"] * base[k]["z"], mpb)) for k, z in tkeys])
    except parallel.JobTimeUsed as e:
        print(f"\nJOB TIME USED during '{e}' after {runner.elapsed() / 60:.1f} min; rerun to resume.")
        return 3
    except parallel.TotalBudgetUsed as e:
        print(f"\nHARD STOP: real compute passed {s6['resume_hard_stop_minutes']} min during '{e}'.")
        return 4

    dres = dict(zip(dkeys, dres))
    tres = dict(zip(tkeys, tres))
    floor = 1 / 2 ** cf_cfg["bisection_steps"]
    summary, settings_rows, alloc = [], [], {}
    for st in sts:
        k, inst, b = st.key, insts[st.key], base[st.key]
        d = out_root / "mean_demand" / k
        d.mkdir(parents=True, exist_ok=True)
        L = Ls[k].copy()
        L["rate_per_hour"] = inst.rate
        L["d_weight"] = pd.Series(inst.d())
        L.to_csv(d / "losses_all_bases.csv")
        if not sel[k]:                                      # saturated: no base meets the 4.3 rule
            settings_rows.append({"period": st.period, "setting": st.label, "fleet": inst.fleet, "q": inst.q(),
                                  "expected_coverage": b["z"] / sum(inst.d().values()), "z_opt": b["z"],
                                  "n_bases": 0, "note": "no marginal bases (saturated)"})
            if st.label == "main":
                alloc[st.period] = pd.Series(b["x"])
            continue
        zs = [z for z in sel[k] if status[k, z] == "search"]
        T, D = explain.assemble(zs, b["x"], L, {(z, n): dres[k, z, n] for z in zs for n in names},
                                names, cf_cfg["features"], floor)
        extra = [{"zipcode": z, "x_star": b["x"][z], "loss": L.loc[z, "loss"], "best_direction": status[k, z],
                  "support": "{}" if status[k, z] == "zero change" else "at max_per_base",
                  "norm": 0.0 if status[k, z] == "zero change" else np.nan,
                  **{f"delta_{f}": 0.0 if status[k, z] == "zero change" else np.nan for f in cf_cfg["features"]},
                  "valid_directions": "", "at_bound": False, "at_floor": False, "solves": 0, "runtime_s": 0.0,
                  "time_limit_hits": 0} for z in sel[k] if status[k, z] != "search"]
        T = pd.concat([T, pd.DataFrame(extra)], ignore_index=True) if extra else T
        T = T.set_index("zipcode").loc[sel[k]].reset_index()
        T["tied"] = [tres[k, z]["tied"] for z in sel[k]]
        T.to_csv(d / "counterfactuals_mean_demand.csv", index=False)
        D.to_csv(d / "counterfactual_directions.csv", index=False)
        for r in T.to_dict("records"):
            summary.append({"period": st.period, "setting": st.label, **r})
        dsum = sum(inst.d().values())
        valid = T["norm"].notna()
        settings_rows.append({
            "period": st.period, "setting": st.label, "fleet": inst.fleet, "q": inst.q(),
            "expected_coverage": b["z"] / dsum, "z_opt": b["z"], "n_bases": len(sel[k]),
            "n_nontrivial": int((valid & (T["norm"] > 0)).sum()), "n_zero_change": int((T["norm"] == 0).sum()),
            "n_none": int((T["support"] == "none within bounds").sum()),
            "n_at_max": int((T["support"] == "at max_per_base").sum()),
            "best_rate": int((T["best_direction"] == "rate_per_hour").sum()),
            "best_lt_share": int((T["best_direction"] == "lt_share").sum()),
            "best_joint": int((T["best_direction"] == "joint").sum()),
            "n_at_bound": int(T["at_bound"].sum()), "n_tied": int(T["tied"].sum()),
            "median_norm_nontrivial": float(T.loc[valid & (T["norm"] > 0), "norm"].median()),
            "time_limit_hits": int(T["time_limit_hits"].sum())})
        if st.label == "main":
            alloc[st.period] = pd.Series(b["x"])
    pd.DataFrame(summary).to_csv(out_root / "mean_demand_counterfactuals.csv", index=False)
    SR = pd.DataFrame(settings_rows)
    SR.to_csv(out_root / "mean_demand_settings.csv", index=False)
    A = pd.DataFrame(alloc)[setting.PERIODS]
    A.index.name = "zipcode"
    A.loc["fleet"] = [insts[f"{p}/main"].fleet for p in setting.PERIODS]
    A.to_csv(out_root / "table_allocation_rho0.75.csv")
    with pd.option_context("display.width", 250, "display.precision", 3, "display.max_rows", 100):
        print(SR.to_string(index=False))
    print(f"\n  Marginal bases (main setting): " + "; ".join(f"{st.period}: {sel[st.key]}" for st in mains))
    print(f"  This job {runner.elapsed() / 60:.1f} min; Stage 6 real compute since resume "
          f"{(runner.previous_s + runner.elapsed()) / 60:.1f} min; pool restarts {runner.restarts}")
    runner.save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
