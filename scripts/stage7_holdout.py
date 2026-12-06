"""Stage 7: hold-out test on 2025 demand (decision 2026-12-05).

For each main period at the main setting (rho 0.75, threshold 15, LT weight; training fleet kept):
- 2025 mean demand from rates_test_2025.csv; the 2025 optimal allocation against the training one.
- For each marginal base, with the planner-view target x_bar + 1 (x_bar = training mean allocation):
  zero change (does the base already gain the target in 2025?);
  (a) the training mean-demand counterfactual; (b) every valid single-scenario counterfactual
  (planner view, share valid); (c) the robust counterfactual where it exists.
- Validity against each ZIP's 2025 demand change (brooklyn_zip_summary_2023_2025.csv).
Prints the projection first and stops (exit 2) if it exceeds stage7.max_minutes.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import counterfactual as cf  # noqa: E402
from src import fleet, load, parallel, scenarios, setting  # noqa: E402
from src import instability as ins  # noqa: E402

BLUE, ORANGE, GREY, TEXT, TEXT2, GRID = "#257de0", "#f47230", "#c9c9c9", "#191919", "#666666", "#e6e6e6"


def style(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def delta_key(d: dict) -> tuple:
    return tuple(sorted((k, round(float(v), 9)) for k, v in d.items()))


def main() -> int:
    cfg = load.load_config()
    cf_cfg, s7 = cfg["counterfactual"], cfg["stage7"]
    feats, alpha = cf_cfg["features"], cf_cfg["alpha"]
    out = load.ROOT / cfg["paths"]["outputs_dir"] / "stage7"
    out.mkdir(parents=True, exist_ok=True)
    ck = load.ROOT / cfg["paths"]["checkpoints_dir"] / "stage7"
    s6 = load.ROOT / cfg["paths"]["outputs_dir"] / "stage6"
    per = pd.read_csv(load.ROOT / cfg["paths"]["processed_dir"] / "periods.csv")
    zr25 = fleet.zip_period_rates(load.read_rates(cfg, "test"), per)
    zsum = load.read_zip_summary(cfg).set_index("zipcode")
    change = zsum["change_2025_vs_pooled_pct"].astype(float)

    # ---- tasks ------------------------------------------------------------------------------
    insts, plan, tasks = {}, {}, []
    for p in cfg["main_periods"]:
        (ck / p).mkdir(parents=True, exist_ok=True)
        inst = setting.build_instance(cfg, setting.Setting(p))
        inst.k_cap = int(json.loads((load.ROOT / cfg["paths"]["checkpoints_dir"] / "stage6_md" / p / "main"
                                     / "baseline.json").read_text())["k_cap"])
        d25 = zr25[zr25["period"] == p].set_index("zipcode")[["rate_per_hour", "lt_rate_per_hour"]]
        insts[p] = scenarios.apply_to_instance(inst, d25)
        T = pd.read_csv(s6 / "mean_demand" / p / "main" / "counterfactuals_mean_demand.csv", dtype={"zipcode": str})
        S = pd.read_csv(s6 / "scenarios" / p / "scenario_counterfactuals.csv", dtype={"zipcode": str})
        S = S[(S["view"] == "planner") & S["valid"]]
        R = pd.read_csv(s6 / "scenarios" / p / "robust_counterfactuals.csv", dtype={"zipcode": str})
        tasks.append((ck / p / "baseline_2025.json", ins.baseline_task, (insts[p],)))
        for r in T.itertuples():
            z, xbar = r.zipcode, int(r.x_star)
            items = {"zero": {f: 0.0 for f in feats}}
            if pd.notna(r.norm):
                items["mean"] = {f: float(getattr(r, f"delta_{f}")) for f in feats}
            rb = R[(R["zipcode"] == z) & (R["result"].isin(["robust", "zero change"]))]
            if len(rb):
                rr = rb.iloc[0]
                items["robust"] = {f: float(rr.get(f"robust_delta_{f}", 0.0) if pd.notna(rr.get(f"robust_delta_{f}"))
                                            else 0.0) for f in feats}
            singles = S[S["zipcode"] == z]
            single_keys = [delta_key({f: float(getattr(x, f"delta_{f}")) for f in feats}) for x in singles.itertuples()]
            uniq = {k: dict(k) for k in single_keys}
            dkeys = {delta_key(v): v for v in items.values()} | uniq
            plan[p, z] = {"xbar": xbar, "items": {k: delta_key(v) for k, v in items.items()},
                          "singles": single_keys, "n_scen": setting.n_scenarios(cfg, p)}
            for k, v in sorted(dkeys.items()):
                plan[p, z].setdefault("files", {})[k] = ck / p / f"cond_{z}_{hashlib.md5(repr(k).encode()).hexdigest()[:12]}.json"
                tasks.append((plan[p, z]["files"][k], ins.condition_task, (insts[p], z, xbar, v, alpha)))

    # ---- projection -------------------------------------------------------------------------
    s6cfg = cfg["stage6"]
    t = pd.read_csv(s6 / "projection.csv").query("job == 'mean demand'").set_index("item")["solve_s"]
    n_cond = len(tasks) - len(cfg["main_periods"])
    minutes = sum((1.5 * sum(len(v["files"]) for (pp, _), v in plan.items() if pp == p) + 1)
                  / (s6cfg["stage5_rate_solves_per_s"] * s6cfg["stage5_median_solve_s"] / t[f"{p}/main"]) / 60
                  for p in cfg["main_periods"])
    print(f"== Stage 7 projection: {len(cfg['main_periods'])} baselines + {n_cond} condition checks "
          f"(about {1.5 * n_cond:.0f} solves) -> {minutes:.1f} min (limit {s7['max_minutes']} min) ==", flush=True)
    if minutes > s7["max_minutes"]:
        print("STOP: projection over the limit.")
        return 2
    runner = parallel.ChunkRunner(cfg, out / "runtime_state.json", out / "parallel_events.log", s7["max_minutes"])
    try:
        res = runner.run("2025 checks", tasks)
    except (parallel.JobTimeUsed, parallel.TotalBudgetUsed) as e:
        print(f"STOP during {e}; rerun to resume.")
        return 3
    by_file = {str(p): r for (p, _, _), r in zip(tasks, res)}

    # ---- allocation 2025 against training -------------------------------------------------------
    A = pd.read_csv(s6 / "table_allocation_rho0.75.csv", dtype={"zipcode": str}).set_index("zipcode").drop(index="fleet")
    arows, rows = [], []
    for p in cfg["main_periods"]:
        b25 = by_file[str(ck / p / "baseline_2025.json")]
        x25 = pd.Series(b25["x"]).reindex(A.index).astype(int)
        xtr = A[p].astype(int)
        moved = int((x25 - xtr).clip(lower=0).sum())
        arows.append({"period": p, "fleet": int(x25.sum()), "ambulances_moved": moved,
                      "bases_changed": int((x25 != xtr).sum()), "q_2025": b25["q"], "z_2025": b25["z"]})
        pd.DataFrame({"x_train": xtr, "x_2025": x25, "diff": x25 - xtr}).to_csv(out / f"allocation_2025_{p}.csv")
        print(f"\n{p}: 2025 allocation moves {moved} of {int(xtr.sum())} ambulances; {int((x25 != xtr).sum())} bases "
              f"change; changes: " + ", ".join(f"{z} {int(xtr[z])}->{int(x25[z])}" for z in A.index if x25[z] != xtr[z]))
        for (pp, z), v in plan.items():
            if pp != p:
                continue
            held = lambda key: by_file[str(v["files"][key])]["holds"]          # noqa: E731
            singles = [held(k) for k in v["singles"]]
            item = lambda name: held(v["items"][name]) if name in v["items"] else None   # noqa: E731
            rows.append({"period": p, "zipcode": z, "x_bar_train": v["xbar"], "x_2025": int(x25[z]),
                         "change_2025_pct": float(change.get(z, np.nan)),
                         "gains_with_no_change_2025": item("zero"),
                         "mean_cf_valid_2025": item("mean"),
                         "n_single_valid_train": len(singles), "n_scenarios": v["n_scen"],
                         "single_share_valid_2025": float(np.mean(singles)) if singles else np.nan,
                         "robust_exists": "robust" in v["items"], "robust_valid_2025": item("robust")})
    AL = pd.DataFrame(arows)
    AL.to_csv(out / "allocation_2025_summary.csv", index=False)
    H = pd.DataFrame(rows)
    H.to_csv(out / "table_holdout_2025.csv", index=False)
    with pd.option_context("display.width", 250, "display.precision", 3):
        print("\n== Hold-out on 2025 mean demand (planner target x_bar + 1) ==")
        print(H.to_string(index=False))
    for p in cfg["main_periods"]:
        h = H[H["period"] == p]
        m = h["mean_cf_valid_2025"].dropna()
        rb = h["robust_valid_2025"].dropna()
        print(f"  {p}: mean-demand CF valid {int(m.sum())}/{len(m)}; single-scenario share valid (median over bases) "
              f"{h['single_share_valid_2025'].median():.2f}; robust valid {int(rb.sum())}/{len(rb)}; "
              f"already gains with no change {int(h['gains_with_no_change_2025'].sum())}/{len(h)}")
    print(f"  Correlation of single-scenario share valid with 2025 change (bases with singles): "
          f"{H[['single_share_valid_2025', 'change_2025_pct']].dropna().corr().iloc[0, 1]:.2f}")

    # ---- figures ------------------------------------------------------------------------------
    H["label"] = H["period"].str.replace("_peak", "") + " " + H["zipcode"]
    Hp = H[H["n_single_valid_train"] > 0].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.6, 0.38 * len(Hp) + 1.4))
    y = np.arange(len(Hp))[::-1]
    ax.scatter(Hp["single_share_valid_2025"], y, s=50, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3,
               label="Single-scenario counterfactuals: share valid on 2025")
    rb = Hp["robust_exists"]
    ax.scatter(Hp.loc[rb, "robust_valid_2025"].astype(float), y[rb.to_numpy()], s=70, marker="D", color=ORANGE,
               edgecolor="white", linewidth=1.5, zorder=4, label="Robust counterfactual: valid (1) or not (0)")
    mv = Hp["mean_cf_valid_2025"].notna()
    ax.scatter(Hp.loc[mv, "mean_cf_valid_2025"].astype(float), y[mv.to_numpy()], s=60, marker="|", color=TEXT,
               linewidth=2, zorder=5, label="Mean-demand counterfactual: valid (1) or not (0)")
    ax.set_yticks(y, Hp["label"])
    ax.set_xlim(-0.05, 1.05)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title("Validity on 2025 mean demand, by base (planner target)", fontsize=10, color=TEXT, loc="left")
    style(ax)
    ax.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.12 - 0.3 / len(Hp)), ncol=1)
    fig.tight_layout()
    fig.savefig(out / "fig_2025_validity_single_vs_robust.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    for p, col in zip(cfg["main_periods"], (BLUE, ORANGE)):
        g = Hp[Hp["period"] == p]
        ax.scatter(g["change_2025_pct"], g["single_share_valid_2025"], s=50, color=col, edgecolor="white",
                   linewidth=1.5, label=p, zorder=3)
        for r in g.itertuples():
            ax.annotate(r.zipcode, (r.change_2025_pct, r.single_share_valid_2025), xytext=(4, 3),
                        textcoords="offset points", fontsize=7, color=TEXT2)
    ax.axvline(0, color=TEXT2, linewidth=1, linestyle="--")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("ZIP demand change, 2025 against 2023-2024 mean (%)", fontsize=9, color=TEXT2)
    ax.set_ylabel("Single-scenario counterfactuals valid on 2025", fontsize=9, color=TEXT2)
    ax.set_title("2025 validity against the ZIP's 2025 demand change", fontsize=10, color=TEXT, loc="left")
    style(ax)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig_2025_validity_vs_change.png", dpi=200)
    plt.close(fig)
    regression_with_change(cfg, s6, change, out)
    print(f"\n  Real compute {runner.elapsed() / 60:.1f} min; pool restarts {runner.restarts}; outputs in {out}")
    runner.save()
    return 0


def regression_with_change(cfg: dict, s6: Path, change: pd.Series, out: Path) -> None:
    """Section 4.5 regression with the 2025 change added (descriptive only, OLS with HC1 SE)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from stage6_report import ols_hc1
    M = pd.read_csv(s6 / "table_instability.csv", dtype={"zipcode": str})
    M = M[M["view"] == "planner"].dropna(subset=["support_instability"]).copy()
    M["change_2025_pct"] = M["zipcode"].map(change)
    X = np.column_stack([np.ones(len(M)), np.log10(M["loss_mean_demand"]), M["lt_rate_per_hour"], M["change_2025_pct"]])
    b, se = ols_hc1(M["support_instability"].to_numpy(), X)
    reg = pd.DataFrame({"term": ["intercept", "log10_loss", "lt_rate_per_hour", "change_2025_pct"], "coef": b,
                        "se_hc1": se, "n_obs": len(M), "periods": ";".join(cfg["main_periods"]),
                        "label": "descriptive only (OLS, HC1 robust SE; too few observations for inference)"})
    reg.to_csv(out / "regression_support_instability_with_2025_change.csv", index=False)
    print("\n== DESCRIPTIVE OLS (HC1): support_instability (planner, nontrivial) on loss, LT rate, 2025 change ==")
    print(reg[["term", "coef", "se_hc1", "n_obs"]].round(4).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
