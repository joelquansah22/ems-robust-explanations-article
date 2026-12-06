"""Stage 6 report: section 6 tables and figures, state-share chart, descriptive regression.

Reads the outputs of stage6_mean_demand.py, stage6_scenarios.py and stage6_robust.py.
Writes tables (CSV) and figures (PNG) to outputs/stage6/. No solves.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import load, setting  # noqa: E402

# Reference palette (dataviz skill, light mode): categorical slots 1-2 in fixed order, neutral grey for "none".
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#c9c9c9"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
STATE_COLOURS = {"nontrivial": BLUE, "zero_change": ORANGE, "none": GREY}
STATE_LABELS = {"nontrivial": "Non-trivial change", "zero_change": "Zero change", "none": "None within bounds"}
PERIOD_COLOURS = {"weekday_peak": BLUE, "weekend_peak": ORANGE, "weekday_night": ORANGE}


def style(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def ols_hc1(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS coefficients and HC1 robust standard errors."""
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    V = XtX_inv @ (X.T * e ** 2) @ X @ XtX_inv * n / (n - k)
    return b, np.sqrt(np.diag(V))


def main() -> None:
    cfg = load.load_config()
    out = load.ROOT / cfg["paths"]["outputs_dir"] / "stage6"
    proc = load.ROOT / cfg["paths"]["processed_dir"]
    periods = [p for p in cfg["main_periods"] if (out / "scenarios" / p / "instability_by_base.csv").exists()]
    print(f"Scenario periods with results: {periods}")

    # ---- tables ------------------------------------------------------------------
    P = pd.read_csv(load.ROOT / cfg["paths"]["outputs_dir"] / "stage1" / "periods_table.csv")
    tf = pd.read_csv(proc / "travel_factors.csv").set_index("period")
    sg = pd.read_csv(proc / "travel_sigma.csv").set_index("period")
    fl = pd.read_csv(proc / "fleet_by_period.csv")
    fl = fl[np.isclose(fl["rho"], cfg["rho"])].set_index("period")
    P["travel_offset_a_min"] = float(tf["a_min"].iloc[0])
    P["travel_factor_b"] = P["period"].map(tf["b"])
    P["sigma"] = P["period"].map(sg["sigma"])
    P["fleet_rho0.75"] = P["period"].map(fl["fleet"])
    P["q_rho0.75"] = P["period"].map(fl["q"])
    P.to_csv(out / "table_periods.csv", index=False)

    MD = pd.read_csv(out / "mean_demand_counterfactuals.csv", dtype={"zipcode": str})
    MD[MD["setting"] == "main"].to_csv(out / "table_marginal_bases_mean_demand.csv", index=False)

    M = pd.concat([pd.read_csv(out / "scenarios" / p / "instability_by_base.csv", dtype={"zipcode": str})
                   for p in periods])
    M.to_csv(out / "table_instability.csv", index=False)
    R = pd.concat([pd.read_csv(out / "scenarios" / p / "robust_counterfactuals.csv", dtype={"zipcode": str})
                   for p in periods if (out / "scenarios" / p / "robust_counterfactuals.csv").exists()])
    notes = {}
    for p_, g in R[R["eligible"].astype(bool)].groupby("period"):
        d = g["direction"].dropna()
        if len(d) and (d == "joint").all():
            notes[p_] = (f"The joint direction was the most common valid direction for all {len(d)} eligible bases; "
                         "it moves lt_share as well as demand, which inflates the robust-to-single norm ratios.")
        else:
            notes[p_] = "Most common valid directions: " + ", ".join(f"{z}: {x}" for z, x in zip(g["zipcode"], d))
    R["note"] = R["period"].map(notes)
    R.to_csv(out / "table_robust_vs_single.csv", index=False)
    for p_, n_ in notes.items():
        print(f"Robust table note ({p_}): {n_}")
    S = pd.concat([pd.read_csv(out / "scenarios" / p / "scenario_counterfactuals.csv", dtype={"zipcode": str})
                   .assign(period=p) for p in periods])

    # ---- descriptive regression (4.5): planner view, nontrivial-only support instability ---------
    Mp = M[M["view"] == "planner"].dropna(subset=["support_instability"])
    X = np.column_stack([np.ones(len(Mp)), np.log10(Mp["loss_mean_demand"]), Mp["lt_rate_per_hour"]])
    b, se = ols_hc1(Mp["support_instability"].to_numpy(), X)
    reg = pd.DataFrame({"term": ["intercept", "log10_loss", "lt_rate_per_hour"], "coef": b, "se_hc1": se,
                        "n_obs": len(Mp), "periods": ";".join(periods),
                        "label": "descriptive only (OLS, HC1 robust SE; too few observations for inference)"})
    reg.to_csv(out / "regression_support_instability.csv", index=False)
    print("== DESCRIPTIVE OLS (HC1), planner view, support_instability among nontrivial cases; not a test ==")
    print(reg.round(4).to_string(index=False))

    # ---- finding: saturated settings (no marginal bases) -------------------------------------------
    SR = pd.read_csv(out / "mean_demand_settings.csv")
    ckmd = load.ROOT / cfg["paths"]["checkpoints_dir"] / "stage6_md"
    rows = []
    for r in SR.itertuples():
        losses = [json.loads(f.read_text())["loss"] for f in (ckmd / r.period / r.setting).glob("loss_*.json")]
        fin = [x for x in losses if x is not None and np.isfinite(x)]
        rows.append({"period": r.period, "setting": r.setting, "fleet": r.fleet, "q": r.q,
                     "expected_coverage": r.expected_coverage, "largest_loss": max(fin) if fin else np.nan,
                     "n_losses_computed": len(losses),
                     "min_loss_for_selection": cfg["marginal"]["min_loss_factor"] * cfg["solver"]["mip_gap"] * r.z_opt,
                     "n_marginal_bases": r.n_bases, "saturated": r.n_bases == 0})
    F = pd.DataFrame(rows)
    F.to_csv(out / "finding_saturation.csv", index=False)
    print("== Finding: saturated settings (fleet sized to the peak hour; no base meets the 100 x tolerance rule) ==")
    with pd.option_context("display.width", 200, "display.precision", 6):
        print(F[F["saturated"]].to_string(index=False))

    # ---- figure: allocation maps -----------------------------------------------------------------
    C = load.read_centroids(cfg).set_index("zipcode")
    A = pd.read_csv(out / "table_allocation_rho0.75.csv", dtype={"zipcode": str}).set_index("zipcode")
    fleet = A.loc["fleet"]
    A = A.drop(index="fleet")
    fig, axes = plt.subplots(1, len(periods), figsize=(5.2 * len(periods), 5.6))
    for ax, p in zip(np.atleast_1d(axes), periods):
        x = A[p].reindex(C.index).fillna(0)
        ax.scatter(C["lon"], C["lat"], s=6, color=GREY, zorder=2)
        on = x > 0
        ax.scatter(C.loc[on, "lon"], C.loc[on, "lat"], s=x[on] * 28, color=BLUE, alpha=0.75,
                   edgecolor="white", linewidth=1.0, zorder=3)
        for z in C.index[on]:
            ax.annotate(str(int(x[z])), (C.loc[z, "lon"], C.loc[z, "lat"]), ha="center", va="center",
                        fontsize=7, color="white" if x[z] >= 4 else TEXT, zorder=4)
        ax.set_title(f"{p}, rho {cfg['rho']} (fleet {int(fleet[p])})", fontsize=10, color=TEXT, loc="left")
        ax.set_aspect(1 / np.cos(np.radians(40.65)))
        style(ax)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        ax.set_xlabel("Longitude", fontsize=9, color=TEXT2)
        ax.set_ylabel("Latitude", fontsize=9, color=TEXT2)
    fig.suptitle("Ambulances per base (area and label); grey dots: bases with none", fontsize=9,
                 color=TEXT2, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(out / "fig_allocation_map.png", dpi=200)
    plt.close(fig)

    # ---- figure: state shares per base (planner view) ---------------------------------------------
    fig, axes = plt.subplots(1, len(periods), figsize=(6.0 * len(periods), 3.8), sharex=True)
    for ax, p in zip(np.atleast_1d(axes), periods):
        g = M[(M["view"] == "planner") & (M["period"] == p)].iloc[::-1]
        left = np.zeros(len(g))
        for stt in ("nontrivial", "zero_change", "none"):
            v = g[f"share_{stt}"].to_numpy()
            ax.barh(g["zipcode"], v, left=left, height=0.62, color=STATE_COLOURS[stt], edgecolor="white",
                    linewidth=2, label=STATE_LABELS[stt])
            for yi, (l, w) in enumerate(zip(left, v)):
                if w >= 0.12:
                    ax.text(l + 0.01, yi, f"{w:.0%}", va="center", ha="left", fontsize=7.5,
                            color="white" if stt == "nontrivial" else TEXT)
            left += v
        ax.set_title(f"{p}: counterfactual state across {setting.n_scenarios(cfg, p)} scenarios (planner view)", fontsize=10, color=TEXT,
                     loc="left")
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        style(ax)
        ax.grid(axis="y", visible=False)
    np.atleast_1d(axes)[0].legend(loc="upper center", bbox_to_anchor=(1.05, -0.12), ncol=3, frameon=False,
                                  fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out / "fig_state_shares.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ---- figure: norm distribution across scenarios, 3 example bases ---------------------------------
    pk = cfg["stage5"]["period"]
    nt = S[(S["view"] == "planner") & (S["state"] == "nontrivial") & (S["period"] == pk)]
    ex = list(nt["zipcode"].value_counts().index[:3])
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    rng = np.random.default_rng(0)
    seen = set()
    for i, z in enumerate(ex):
        g = nt[nt["zipcode"] == z]
        for d, mk in (("rate_per_hour", "o"), ("joint", "s"), ("lt_share", "^")):
            v = g[g["best_direction"] == d]["norm"]
            if v.empty:
                continue
            ax.scatter(v, i + rng.uniform(-0.12, 0.12, len(v)), s=40, marker=mk, color=BLUE, alpha=0.8,
                       edgecolor="white", linewidth=1, label=d if d not in seen else None, zorder=3)
            seen.add(d)
        mn = M[(M["view"] == "planner") & (M["period"] == pk) & (M["zipcode"] == z)]["mean_demand_norm"]
        if len(mn) and pd.notna(mn.iloc[0]):
            ax.plot([mn.iloc[0]] * 2, [i - 0.3, i + 0.3], color=ORANGE, linewidth=2,
                    label="Mean-demand counterfactual" if i == 0 else None, zorder=4)
    ax.set_yticks(range(len(ex)), ex)
    ax.set_xlabel("Counterfactual norm (weighted L1, scaled by bounds)", fontsize=9, color=TEXT2)
    ax.set_title(f"{pk}: non-trivial counterfactual norms across scenarios (planner view)", fontsize=10,
                 color=TEXT, loc="left")
    style(ax)
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=4)
    fig.tight_layout()
    fig.savefig(out / "fig_norm_distribution.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ---- figure: support instability against distance to the margin ----------------------------------
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    for p in periods:
        g = M[(M["view"] == "planner") & (M["period"] == p)].dropna(subset=["support_instability"])
        ax.scatter(g["loss_mean_demand"], g["support_instability"], s=48, color=PERIOD_COLOURS[p],
                   edgecolor="white", linewidth=1.5, label=p, zorder=3)
        for r in g.itertuples():
            ax.annotate(r.zipcode, (r.loss_mean_demand, r.support_instability), xytext=(4, 3),
                        textcoords="offset points", fontsize=7, color=TEXT2)
    ax.axhline(0.2, color=TEXT2, linewidth=1, linestyle="--")
    ax.text(0.01, 0.2, "0.2 threshold", transform=ax.get_yaxis_transform(),
            ha="left", va="bottom", fontsize=7.5, color=TEXT2)
    ax.set_xscale("log")
    ax.set_xlabel("Distance to the margin: loss from one extra ambulance (mean demand)", fontsize=9, color=TEXT2)
    ax.set_ylabel("Support instability (non-trivial cases)", fontsize=9, color=TEXT2)
    ax.set_title("Support instability against distance to the margin (planner view)", fontsize=10, color=TEXT,
                 loc="left")
    style(ax)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig_support_instability_vs_margin.png", dpi=200)
    plt.close(fig)
    print("Tables and figures written to", out)


if __name__ == "__main__":
    main()
