"""Stage 7 add-on: size-matched control and the validity-size curve ("price of robustness").

For each base with a robust counterfactual (planner target x_bar + 1):
1. Size-matched control: the base's median single-scenario counterfactual (planner view, nontrivial,
   in its own direction) scaled to the robust counterfactual's norm. Tested on every training
   scenario and on 2025 mean demand, next to the robust counterfactual's validity. Scaling can push
   a change past the search bounds; such cases are flagged.
2. Validity-size curve: up to `n_sample` single-scenario counterfactuals per base (evenly spaced by
   norm) scaled by each multiplier, tested on 2025 mean demand and on the same 5 other training
   scenarios used for validity_transfer. Multiplier 1.0 reuses the Stage 6 transfer results and the
   Stage 7 2025 checks.
Outputs: outputs/stage7/size_control/. Prints the projection first; exit 2 if over the limit.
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

MULTIPLIERS = [1.0, 1.25, 1.5, 2.0, 2.5]
N_SAMPLE = 10
MAX_MINUTES = 10
# Reference palette (dataviz skill), categorical slots 1-6 in fixed order
COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def dkey(d: dict) -> tuple:
    return tuple(sorted((k, round(float(v), 9)) for k, v in d.items()))


def fname(*parts) -> str:
    return hashlib.md5(repr(parts).encode()).hexdigest()[:14] + ".json"


def style(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def main() -> int:
    cfg = load.load_config()
    cf_cfg = cfg["counterfactual"]
    feats, alpha, mc = cf_cfg["features"], cf_cfg["alpha"], cf_cfg["max_change"]
    out = load.ROOT / cfg["paths"]["outputs_dir"] / "stage7" / "size_control"
    out.mkdir(parents=True, exist_ok=True)
    ck = load.ROOT / cfg["paths"]["checkpoints_dir"] / "stage7_size_control"
    ck.mkdir(parents=True, exist_ok=True)
    ck7 = load.ROOT / cfg["paths"]["checkpoints_dir"] / "stage7"
    s6 = load.ROOT / cfg["paths"]["outputs_dir"] / "stage6"
    per = pd.read_csv(load.ROOT / cfg["paths"]["processed_dir"] / "periods.csv")
    zr25 = fleet.zip_period_rates(load.read_rates(cfg, "test"), per)
    tag = cfg["coverage"]["output_tag"]

    tasks, ctrl, curve = [], [], []
    for p in cfg["main_periods"]:
        ns = setting.n_scenarios(cfg, p)
        inst = setting.build_instance(cfg, setting.Setting(p))
        inst.k_cap = int(json.loads((load.ROOT / cfg["paths"]["checkpoints_dir"] / "stage6_md" / p / "main"
                                     / "baseline.json").read_text())["k_cap"])
        sdir = load.ROOT / cfg["paths"]["checkpoints_dir"] / (
            f"stage5_{tag}" if p == cfg["stage5"]["period"] else f"stage6_scen/{p}")
        sc = scenarios.scenario_set(load.read_rates(cfg, "train"), per, p, ns, cfg["scenarios"]["horizon_weeks"],
                                    cfg["seed"])
        insts = {s: scenarios.apply_to_instance(inst, d) for s, d in sc.items()}
        for s in range(ns):
            insts[s].k_cap = max(inst.k_cap, int(json.loads((sdir / f"base_s{s}.json").read_text())["k_cap"]))
        d25 = zr25[zr25["period"] == p].set_index("zipcode")[["rate_per_hour", "lt_rate_per_hour"]]
        inst25 = scenarios.apply_to_instance(inst, d25)
        S = pd.read_csv(s6 / "scenarios" / p / "scenario_counterfactuals.csv", dtype={"zipcode": str})
        S = S[(S["view"] == "planner") & (S["state"] == "nontrivial")]
        R = pd.read_csv(s6 / "scenarios" / p / "robust_counterfactuals.csv", dtype={"zipcode": str})
        R = R[R["result"] == "robust"]
        sel = list(pd.read_csv(s6 / "mean_demand" / p / "main" / "counterfactuals_mean_demand.csv",
                               dtype={"zipcode": str})["zipcode"])
        targets = ins.pick_transfer_targets(ns, cfg["scenarios"]["transfer_n"], sel, cfg["scenarios"]["transfer_seed"])
        for r in R.itertuples():
            z, xbar = r.zipcode, int(S[S["zipcode"] == r.zipcode]["x_bar"].iloc[0])
            g = S[S["zipcode"] == z].sort_values(["norm", "scenario"]).reset_index(drop=True)
            med = g.iloc[(len(g) - 1) // 2]
            base_d = {f: float(med[f"delta_{f}"]) for f in feats}
            fct = r.robust_norm / med["norm"]
            scaled = {f: v * fct for f, v in base_d.items()}
            beyond = any(scaled[f] > mc[f] + 1e-9 for f in feats)
            robust_d = {f: float(getattr(r, f"robust_delta_{f}")) for f in feats}
            item = {"period": p, "zipcode": z, "robust_norm": r.robust_norm, "robust_validity_train": r.validity,
                    "median_single_scenario": int(med["scenario"]), "median_single_direction": med["best_direction"],
                    "median_single_norm": med["norm"], "scale_factor": fct,
                    **{f"scaled_delta_{f}": v for f, v in scaled.items()}, "scaled_beyond_bounds": beyond,
                    "files_train": [], "file_2025": None,
                    "robust_2025_file": ck7 / p / f"cond_{z}_{hashlib.md5(repr(dkey(robust_d)).encode()).hexdigest()[:12]}.json"}
            for s in range(ns):
                fp = ck / p / f"ctrl_{z}_{fname(z, s, dkey(scaled))}"
                tasks.append((fp, ins.condition_task, (insts[s], z, xbar, scaled, alpha)))
                item["files_train"].append(fp)
            item["file_2025"] = ck / p / f"ctrl25_{z}_{fname(z, dkey(scaled))}"
            tasks.append((item["file_2025"], ins.condition_task, (inst25, z, xbar, scaled, alpha)))
            ctrl.append(item)
            idx = sorted(set(np.linspace(0, len(g) - 1, min(N_SAMPLE, len(g))).round().astype(int)))
            for i in idx:
                row = g.iloc[i]
                s0 = int(row["scenario"])
                d0 = {f: float(row[f"delta_{f}"]) for f in feats}
                for m in MULTIPLIERS:
                    dm = {f: v * m for f, v in d0.items()}
                    c = {"period": p, "zipcode": z, "scenario": s0, "norm": row["norm"], "direction": row["best_direction"],
                         "multiplier": m, "beyond_bounds": any(dm[f] > mc[f] + 1e-9 for f in feats)}
                    if m == 1.0:
                        c["train_share"] = float(row["transfer_share"])
                        c["file_2025"] = ck7 / p / f"cond_{z}_{hashlib.md5(repr(dkey(d0)).encode()).hexdigest()[:12]}.json"
                        c["files_train"] = []
                    else:
                        c["file_2025"] = ck / p / f"c25_{z}_{fname(z, dkey(dm))}"
                        tasks.append((c["file_2025"], ins.condition_task, (inst25, z, xbar, dm, alpha)))
                        c["files_train"] = []
                        for t in targets[z, s0]:
                            fp = ck / p / f"ctr_{z}_{fname(z, t, dkey(dm))}"
                            tasks.append((fp, ins.condition_task, (insts[t], z, xbar, dm, alpha)))
                            c["files_train"].append(fp)
                    curve.append(c)
        (ck / p).mkdir(parents=True, exist_ok=True)
    seen, uniq = set(), []
    for t in tasks:
        if str(t[0]) not in seen:
            seen.add(str(t[0]))
            uniq.append(t)
    rate = 193 / 48.0                                   # Stage 7 measured: condition checks per second
    todo = sum(not Path(t[0]).exists() for t in uniq)
    mins = todo / rate / 60
    print(f"== Size control projection: {len(ctrl)} bases; {todo} condition checks to run "
          f"(Stage 7 rate {rate:.1f}/s) -> {mins:.1f} min (limit {MAX_MINUTES}) ==", flush=True)
    if mins > MAX_MINUTES:
        print("STOP: projection over the limit.")
        return 2
    missing7 = [c for c in curve if c["multiplier"] == 1.0 and not Path(c["file_2025"]).exists()]
    if missing7:
        raise RuntimeError(f"{len(missing7)} Stage 7 checks missing for multiplier 1.0")
    runner = parallel.ChunkRunner(cfg, out / "runtime_state.json", out / "parallel_events.log", MAX_MINUTES * 1.5)
    try:
        runner.run("size control", uniq)
    except (parallel.JobTimeUsed, parallel.TotalBudgetUsed) as e:
        print(f"STOP during {e}; rerun to resume.")
        return 3
    held = lambda f: json.loads(Path(f).read_text())["holds"]          # noqa: E731

    C = pd.DataFrame([{k: v for k, v in c.items() if not k.startswith("file") and k != "robust_2025_file"}
                      | {"scaled_validity_train": float(np.mean([held(f) for f in c["files_train"]])),
                         "scaled_valid_2025": held(c["file_2025"]),
                         "robust_valid_2025": held(c["robust_2025_file"])} for c in ctrl])
    C.to_csv(out / "size_matched_control.csv", index=False)
    with pd.option_context("display.width", 250, "display.precision", 3):
        print("\n== Size-matched control (median single CF scaled to the robust norm) ==")
        print(C[["period", "zipcode", "median_single_direction", "median_single_norm", "robust_norm", "scale_factor",
                 "scaled_beyond_bounds", "scaled_validity_train", "robust_validity_train", "scaled_valid_2025",
                 "robust_valid_2025"]].to_string(index=False))

    rows = []
    for c in curve:
        tr = c.get("train_share") if c["multiplier"] == 1.0 else float(np.mean([held(f) for f in c["files_train"]]))
        rows.append({k: v for k, v in c.items() if not k.startswith("file")} | {"train_share": tr,
                                                                                "valid_2025": held(c["file_2025"])})
    V = pd.DataFrame(rows)
    V.to_csv(out / "validity_size_curve_detail.csv", index=False)
    G = V.groupby(["period", "zipcode", "multiplier"]).agg(n=("valid_2025", "size"),
                                                           validity_train=("train_share", "mean"),
                                                           validity_2025=("valid_2025", "mean"),
                                                           share_beyond_bounds=("beyond_bounds", "mean")).reset_index()
    G.to_csv(out / "validity_size_curve.csv", index=False)
    with pd.option_context("display.width", 200, "display.precision", 3, "display.max_rows", 100):
        print("\n== Validity-size curve (mean over sampled single-scenario CFs) ==")
        print(G.pivot_table(index=["period", "zipcode"], columns="multiplier",
                            values=["validity_train", "validity_2025"]).round(2).to_string())

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), sharey=True)
    keys = list(dict.fromkeys(zip(G["period"], G["zipcode"])))
    for ax, col, title in ((axes[0], "validity_train", "Training scenarios (5 other scenarios each)"),
                           (axes[1], "validity_2025", "2025 mean demand"),
                           (axes[2], "share_beyond_bounds", "Scaled change beyond the feature bounds")):
        for (p, z), colour in zip(keys, COLOURS):
            g = G[(G["period"] == p) & (G["zipcode"] == z)]
            lab = f"{p.replace('_peak', '')} {z}"
            ax.plot(g["multiplier"], g[col], color=colour, linewidth=2, marker="o", markersize=5, label=lab)
        if col != "share_beyond_bounds":
            ax.axhline(0.9, color=TEXT2, linewidth=1, linestyle="--")
            ax.text(1.0, 0.905, "90%", fontsize=7.5, color=TEXT2, va="bottom")
        ax.set_title(title, fontsize=10, color=TEXT, loc="left")
        ax.set_xlabel("Multiplier on the single-scenario counterfactual", fontsize=9, color=TEXT2)
        ax.set_xticks(MULTIPLIERS)
        ax.set_xlim(0.9, 2.6)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        style(ax)
    axes[0].set_ylabel("Share of scaled counterfactuals valid", fontsize=9, color=TEXT2)
    axes[2].set_ylabel("Share beyond bounds", fontsize=9, color=TEXT2)
    axes[2].yaxis.set_tick_params(labelleft=True)
    axes[0].legend(fontsize=7.5, frameon=False, loc="lower right")
    fig.suptitle("Price of robustness: validity against the size of the change", fontsize=11, color=TEXT,
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "fig_price_of_robustness.png", dpi=200)
    plt.close(fig)
    print(f"\n  Real compute {runner.elapsed() / 60:.1f} min; pool restarts {runner.restarts}; outputs in {out}")
    runner.save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
