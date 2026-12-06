"""Stage 6 scenario runs for one main period: both target views and the three-state outcome.

Usage: stage6_scenarios.py --period weekday_night   (or weekday_peak, which reuses Stage 5 checkpoints)

Views (decision 2026-12-04):
- own:     target x*_s + 1 in each scenario (Stage 5 definition; robustness).
- planner: target x_bar + 1, x_bar = the mean-demand allocation (main). Where x*_s = x_bar the two
           views ask the same question and own-view results are reused; where x*_s > x_bar the
           condition holds with zero change; where x*_s < x_bar new solves are needed.
States per base x scenario: none, zero_change, nontrivial.
Exit codes: 0 finished, 3 job time used (rerun to resume), 4 Stage 6 total budget used.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import counterfactual as cf  # noqa: E402
from src import instability as ins  # noqa: E402
from src import load, parallel, scenarios, setting  # noqa: E402


def classify(trivial: bool, at_max: bool, combined: dict | None) -> str:
    if at_max:
        return "none"
    if trivial:
        return "zero_change"
    return "nontrivial" if combined and combined["norm"] is not None else "none"


def row_from(view, s, z, xs, xbar, state, c, tied, features, floor) -> dict:
    r = {"view": view, "scenario": s, "zipcode": z, "x_star_s": xs, "x_bar": xbar, "state": state, "tied": tied,
         "valid": state != "none"}
    if state == "zero_change":
        r.update({"best_direction": "zero change", "support": "{}", "norm": 0.0, "valid_directions": "zero change",
                  **{f"delta_{f}": 0.0 for f in features}, "at_bound": False, "at_floor": False})
    elif state == "nontrivial":
        best = next(d for d in c["directions"] if d["direction"] == c["best_direction"])
        r.update({"best_direction": c["best_direction"], "support": "{" + ", ".join(c["support"]) + "}",
                  "norm": c["norm"], "valid_directions": ", ".join(c["valid_directions"]),
                  **{f"delta_{f}": c["magnitude"].get(f, 0.0) for f in features},
                  "at_bound": bool(np.isclose(best["step"], 1.0)), "at_floor": bool(np.isclose(best["step"], floor))})
    else:
        r.update({"best_direction": None, "support": "none within bounds", "norm": np.nan, "valid_directions": "",
                  **{f"delta_{f}": np.nan for f in features}, "at_bound": False, "at_floor": False})
    r["time_limit_hits"] = int(c["time_limit_hits"]) if c else 0
    return r


def base_metrics(g: pd.DataFrame, features: list[str]) -> dict:
    v, nt = g[g["valid"]], g[g["state"] == "nontrivial"]
    st = g["state"].value_counts(normalize=True)
    dirs = Counter(d for x in nt["valid_directions"] for d in x.split(", ") if d)
    same = [h for x in v["transfer_same_alloc"] for h in json.loads(x)]
    dr = nt["delta_rate_per_hour"].astype(float)
    return {
        **{f"share_{s}": float(st.get(s, 0.0)) for s in ins.STATES},
        "explainable_share": float(g["valid"].mean()),
        "state_switch_rate": ins.state_switch_rate(list(g["state"])),
        "n_nontrivial": len(nt),
        "support_instability": ins.support_instability(list(nt["support"])),
        "magnitude_cv": ins.magnitude_cv(list(nt["norm"].astype(float))),
        "support_instability_incl_zero": ins.support_instability(list(v["support"])),
        "magnitude_cv_incl_zero": ins.magnitude_cv(list(v["norm"].astype(float))),
        "validity_transfer": float(v["transfer_share"].mean()) if len(v) else np.nan,
        "validity_transfer_same_alloc": float(np.mean(same)) if same else np.nan, "n_same_alloc": len(same),
        "tie_share": float(g["tied"].mean()),
        "demand_change_median": float(dr.median()) if len(nt) else np.nan,
        "demand_change_min": float(dr.min()) if len(nt) else np.nan,
        "demand_change_max": float(dr.max()) if len(nt) else np.nan,
        "norm_median": float(nt["norm"].median()) if len(nt) else np.nan,
        "most_common_direction": dirs.most_common(1)[0][0] if dirs else None,
        "most_common_direction_count": dirs.most_common(1)[0][1] if dirs else 0,
        "supports": "; ".join(f"{k} x{c}" for k, c in g["support"].value_counts().items()),
        "at_bound_count": int(nt["at_bound"].astype(bool).sum()), "at_floor_count": int(nt["at_floor"].astype(bool).sum()),
    }


def go_no_go(M: pd.DataFrame, label: str) -> dict:
    si, si0 = float(M["support_instability"].median()), float(M["support_instability_incl_zero"].median())
    vt = float(M["validity_transfer"].median())
    mid = M[(M["explainable_share"] >= 0.2) & (M["explainable_share"] <= 0.8)]["zipcode"].tolist()
    c1, c2, c3 = si > 0.2, vt < 0.8, bool(mid)
    print(f"\n== Go / no-go: {label} ==")
    print(f"  Median support_instability (nontrivial only, main) = {si:.3f} vs 0.2: {'ABOVE' if c1 else 'not above'}"
          f"   [secondary, incl. zero change: {si0:.3f}]")
    print(f"  Median validity_transfer = {vt:.3f} vs 0.8: {'BELOW' if c2 else 'not below'}")
    print(f"  explainable_share in [0.2, 0.8]: {mid or 'none'}")
    print(f"  -> {'support' if (c1 or c2 or c3) else 'no support'} "
          f"(conditions met: {sum([c1, c2, c3])} of 3)")
    return {"view": label, "median_support_instability": si, "median_support_instability_incl_zero": si0,
            "median_validity_transfer": vt, "bases_explainable_mid": ";".join(mid),
            "c_support_instability": c1, "c_validity_transfer": c2, "c_explainable_share": c3,
            "supported": c1 or c2 or c3}


def main(period: str) -> int:
    cfg = load.load_config()
    cf_cfg, s6 = cfg["counterfactual"], cfg["stage6"]
    tag, ns, k = cfg["coverage"]["output_tag"], setting.n_scenarios(cfg, period), cfg["scenarios"]["transfer_n"]
    alpha, mpb, gap = cf_cfg["alpha"], cfg["max_per_base"], cfg["solver"]["mip_gap"]
    features, names = cf_cfg["features"], list(cf.direction_vectors(cf_cfg["features"]))
    floor = 1 / 2 ** cf_cfg["bisection_steps"]
    out_root = load.ROOT / cfg["paths"]["outputs_dir"] / "stage6"
    out_dir = out_root / "scenarios" / period
    out_dir.mkdir(parents=True, exist_ok=True)
    ck = load.ROOT / cfg["paths"]["checkpoints_dir"] / (
        f"stage5_{tag}" if period == cfg["stage5"]["period"] else f"stage6_scen/{period}")
    ck.mkdir(parents=True, exist_ok=True)
    md = out_root / "mean_demand" / period / "main"
    L = pd.read_csv(md / "losses_all_bases.csv", dtype={"zipcode": str}).set_index("zipcode")
    T = pd.read_csv(md / "counterfactuals_mean_demand.csv", dtype={"zipcode": str}).set_index("zipcode")
    sel = list(T.index)
    if period == cfg["stage5"]["period"]:
        s4 = pd.read_csv(load.ROOT / cfg["paths"]["outputs_dir"] / f"stage4_{tag}" / "counterfactuals_mean_demand.csv",
                         dtype={"zipcode": str})
        if list(s4["zipcode"]) != sel:
            raise RuntimeError("weekday_peak selection differs from Stage 4; Stage 5 checkpoints cannot be reused")
    flags = {z: ("valid only at the bound under mean demand" if T.loc[z, "at_bound"] else "")
             if pd.notna(T.loc[z, "norm"]) else "none within bounds under mean demand" for z in sel}

    inst = setting.build_instance(cfg, setting.Setting(period))
    b0 = json.loads((load.ROOT / cfg["paths"]["checkpoints_dir"] / "stage6_md" / period / "main" / "baseline.json")
                    .read_text())
    inst.k_cap = int(b0["k_cap"])
    xbar = {z: int(b0["x"][z]) for z in sel}
    per = pd.read_csv(load.ROOT / cfg["paths"]["processed_dir"] / "periods.csv")
    sc = scenarios.scenario_set(load.read_rates(cfg, "train"), per, period, ns, cfg["scenarios"]["horizon_weeks"],
                                cfg["seed"])
    insts = {s: scenarios.apply_to_instance(inst, d) for s, d in sc.items()}
    tot = pd.Series({s: float(d["rate_per_hour"].sum()) for s, d in sc.items()})
    print(f"== Stage 6 scenarios: {period}, fleet {inst.fleet}, {ns} scenarios, bases {sel} ==")
    print(f"  x_bar: {xbar}; scenario calls/h {tot.min():.2f}-{tot.max():.2f} (mean demand {inst.rate.sum():.2f})",
          flush=True)
    runner = parallel.ChunkRunner(cfg, out_root / "runtime_state.json", out_root / "parallel_events.log",
                                  s6["resume_hard_stop_minutes"])
    targets = ins.pick_transfer_targets(ns, k, sel, cfg["scenarios"]["transfer_seed"])
    keys = [(s, z) for s in range(ns) for z in sel]
    try:
        # ---- own view (Stage 5 task names) ----
        base = runner.run("baselines", [(ck / f"base_s{s}.json", ins.baseline_task, (insts[s],)) for s in range(ns)])
        for s, b in enumerate(base):
            insts[s].k_cap = max(inst.k_cap, int(b["k_cap"]))
        xs = {s: {z: int(base[s]["x"][z]) for z in sel} for s in range(ns)}
        zs = {s: base[s]["z"] for s in range(ns)}
        zt = dict(zip(keys, runner.run("own zero+tie", [(ck / f"zt_s{s}_{z}.json", ins.zero_tie_task,
                                                         (insts[s], z, xs[s][z], zs[s], alpha, gap * zs[s], mpb))
                                                        for s, z in keys])))
        todo = [(s, z) for s, z in keys if not zt[s, z]["trivial"] and not zt[s, z]["at_max"]]
        dk = [(s, z, n) for s, z in todo for n in names]
        dres = dict(zip(dk, runner.run("own directions", [(ck / f"dir_s{s}_{z}_{n}.json", cf.timed_search,
                                                           (insts[s], z, xs[s][z], n, cf_cfg)) for s, z, n in dk])))
        own_c = {(s, z): cf.combine(z, xs[s][z], [dres[s, z, n] for n in names]) for s, z in todo}
        own_state = {(s, z): classify(zt[s, z]["trivial"], zt[s, z]["at_max"], own_c.get((s, z))) for s, z in keys}
        # ---- planner view: new solves only where x*_s < x_bar ----
        below = [(s, z) for s, z in keys if xs[s][z] < xbar[z]]
        pz = dict(zip(below, runner.run("planner zero", [(ck / f"plz_s{s}_{z}.json", ins.planner_zero_task,
                                                          (insts[s], z, xbar[z], zs[s], alpha)) for s, z in below])))
        pk = [(s, z, n) for s, z in below if not pz[s, z]["trivial"] for n in names]
        pres = dict(zip(pk, runner.run("planner directions", [(ck / f"pldir_s{s}_{z}_{n}.json", cf.timed_search,
                                                               (insts[s], z, xbar[z], n, cf_cfg))
                                                              for s, z, n in pk])))
        pl_state, pl_c = {}, {}
        for s, z in keys:
            if xs[s][z] == xbar[z]:
                pl_state[s, z], pl_c[s, z] = own_state[s, z], own_c.get((s, z))
            elif xs[s][z] > xbar[z]:
                pl_state[s, z], pl_c[s, z] = "zero_change", None
            elif pz[s, z]["trivial"]:
                pl_state[s, z], pl_c[s, z] = "zero_change", None
            else:
                pl_c[s, z] = cf.combine(z, xbar[z], [pres[s, z, n] for n in names])
                pl_state[s, z] = classify(False, False, pl_c[s, z])
        rows = []
        for view, stt, cc, tgt in (("own", own_state, own_c, lambda s, z: xs[s][z]),
                                   ("planner", pl_state, pl_c, lambda s, z: xbar[z])):
            for s, z in keys:
                rows.append(row_from(view, s, z, xs[s][z], xbar[z], stt[s, z], cc.get((s, z)), zt[s, z]["tied"],
                                     features, floor))
        S = pd.DataFrame(rows)
        # ---- validity transfer ----
        V = S[S["valid"]]
        own_t, pl_t, pl_new = {}, {}, []
        for r in V.itertuples():
            z, s = r.zipcode, int(r.scenario)
            delta = {f: float(getattr(r, f"delta_{f}")) for f in features}
            tg = targets[z, s]
            if r.view == "own":
                own_t[z, s] = (ck / f"tr_{z}_s{s}.json", ins.transfer_task,
                               ([insts[t] for t in tg], z, [xs[t][z] for t in tg], delta, alpha))
            elif r.state == "zero_change":
                pl_t[z, s] = [pl_state[t, z] == "zero_change" for t in tg]
            elif xs[s][z] == xbar[z] and all(xs[t][z] == xbar[z] for t in tg):
                pl_t[z, s] = ("own", (z, s))
            else:
                pl_new.append((z, s))
                pl_t[z, s] = (ck / f"pltr_{z}_s{s}.json", ins.transfer_task,
                              ([insts[t] for t in tg], z, [xbar[z]] * len(tg), delta, alpha))
        ok = list(own_t)
        own_tr = dict(zip(ok, runner.run("own transfer", [own_t[x] for x in ok])))
        pn = dict(zip(pl_new, runner.run("planner transfer", [pl_t[x] for x in pl_new])))
    except parallel.JobTimeUsed as e:
        print(f"\nJOB TIME USED during '{e}' after {runner.elapsed() / 60:.1f} min; rerun to resume.")
        return 3
    except parallel.TotalBudgetUsed as e:
        print(f"\nHARD STOP: real compute passed {s6['resume_hard_stop_minutes']} min during '{e}'.")
        return 4

    def held(view, z, s):
        if view == "own":
            return own_tr[z, s]["held"]
        v = pl_t[z, s]
        if isinstance(v, list):
            return v
        if v[0] == "own":
            return own_tr[v[1]]["held"]
        return pn[z, s]["held"]

    share, same, hits = [], [], []
    for r in S.itertuples():
        z, s = r.zipcode, int(r.scenario)
        if not r.valid:
            share.append(np.nan), same.append("[]"), hits.append(0)
            continue
        h = held(r.view, z, s)
        share.append(float(np.mean(h)))
        same.append(json.dumps([bool(x) for x, t in zip(h, targets[z, s]) if xs[t][z] == xs[s][z]]))
        hits.append(int(own_tr[z, s].get("time_limit_hits", 0)) if r.view == "own" else
                    (int(pn[z, s].get("time_limit_hits", 0)) if (z, s) in pn else 0))
    S["transfer_share"], S["transfer_same_alloc"], S["transfer_time_limit_hits"] = share, same, hits
    S.to_csv(out_dir / "scenario_counterfactuals.csv", index=False)

    rows = []
    for (view, z), g in S.groupby(["view", "zipcode"], sort=False):
        rows.append({"period": period, "view": view, "zipcode": z, "x_bar": xbar[z],
                     "x_star_range": f"{g['x_star_s'].min()}-{g['x_star_s'].max()}",
                     "share_x_star_differs": float((g["x_star_s"] != xbar[z]).mean()),
                     "loss_mean_demand": float(L.loc[z, "loss"]), "rate_per_hour": float(inst.rate[z]),
                     "lt_rate_per_hour": float(inst.d()[z]), "mean_demand_support": T.loc[z, "support"],
                     "mean_demand_norm": T.loc[z, "norm"], **base_metrics(g, features), "flag": flags[z]})
    M = pd.DataFrame(rows)
    M.to_csv(out_dir / "instability_by_base.csv", index=False)
    cols = ["zipcode", "x_bar", "x_star_range", "share_none", "share_zero_change", "share_nontrivial",
            "state_switch_rate", "support_instability", "magnitude_cv", "support_instability_incl_zero",
            "validity_transfer", "validity_transfer_same_alloc", "tie_share", "demand_change_median",
            "demand_change_min", "demand_change_max"]
    G = []
    for view in ("planner", "own"):
        with pd.option_context("display.width", 300, "display.precision", 3, "display.max_columns", 40):
            print(f"\n== {period}, {view} view ({'main' if view == 'planner' else 'robustness'}) ==")
            print(M[M["view"] == view][cols].to_string(index=False))
        G.append(go_no_go(M[M["view"] == view], view))
    pd.DataFrame(G).to_csv(out_dir / "go_no_go.csv", index=False)
    print("\n  Flags: " + "; ".join(f"{z}: {f}" for z, f in flags.items() if f))
    nh = int(S["time_limit_hits"].sum() + S["transfer_time_limit_hits"].sum())
    print(f"  Planner view new work: {len(below)} cases with x*_s < x_bar, {len(pl_new)} new transfer tasks; "
          f"time-limit hits {nh}")
    print(f"  This job {runner.elapsed() / 60:.1f} min; Stage 6 cumulative "
          f"{(runner.previous_s + runner.elapsed()) / 60:.1f} min; pool restarts {runner.restarts}")
    runner.save()
    return 0


if __name__ == "__main__":
    p = sys.argv[sys.argv.index("--period") + 1]
    sys.exit(main(p))
