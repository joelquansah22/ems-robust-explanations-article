"""Print versions of the five paper figures, as vector PDF in paper/figures/.

Reads saved results only (no solves):
  outputs/stage6/table_allocation_rho0.75.csv            -> fig1_allocation_map.pdf
  outputs/stage6/scenarios/<period>/instability_by_base.csv -> fig2_state_shares.pdf
  outputs/stage6/scenarios/<period>/scenario_counterfactuals.csv -> fig3_norm_distribution.pdf
  outputs/stage7/table_holdout_2025.csv                  -> fig4_holdout_2025.pdf
  outputs/stage7/size_control/validity_size_curve.csv    -> fig5_price_of_robustness.pdf

Print rules (review of 2026-12-05): no titles inside the plots (the captions carry
them); words instead of code labels; 9 pt text at the printed width (figures are drawn at the width they
are printed at in main.tex); readable in greyscale (marker, line style and hatching as well as colour);
British spelling.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mtick  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import load  # noqa: E402

TEXT_WIDTH_IN = 16.0 / 2.54          # A4 with 2.5 cm margins (main.tex geometry)
FONT_PT = 9
plt.rcParams.update({
    "font.size": FONT_PT, "axes.labelsize": FONT_PT, "xtick.labelsize": FONT_PT, "ytick.labelsize": FONT_PT,
    "legend.fontsize": FONT_PT, "pdf.fonttype": 42, "ps.fonttype": 42, "hatch.linewidth": 0.6,
})

# Colours chosen to differ in lightness as well as hue, so they separate in greyscale.
DARK, MID, LIGHT = "#1b3f73", "#f47230", "#d0d0d0"
TEXT, TEXT2, GRID = "#191919", "#555555", "#e2e2e2"
PERIOD_NAME = {"weekday_peak": "Weekday peak", "weekend_peak": "Weekend peak"}
DIRECTION_NAME = {"rate_per_hour": "Call rate per hour", "joint": "Joint (call rate and life-threatening share)",
                  "lt_share": "Life-threatening share"}
STATES = [("nontrivial", "Non-trivial change", DARK, None),
          ("zero_change", "Zero change", MID, "////"),
          ("none", "None within the bounds", LIGHT, None)]
LINES = [("-", "o"), ("--", "s"), (":", "^"), ("-.", "D"), ((0, (5, 1.5)), "v"), ((0, (1, 1.5, 4, 1.5)), "P")]
LINE_COLOURS = ["#1b3f73", "#f47230", "#2a9d8f", "#7a5195", "#8c8c8c", "#191919"]


def style(ax) -> None:
    """Recessive axes: no top or right spine, light grid behind the marks."""
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
        ax.spines[s].set_linewidth(0.6)
    ax.tick_params(colors=TEXT, width=0.6)
    ax.grid(color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


PREVIEW_DIR: Path | None = None   # set from the command line to also write PNG previews (for checking only)


def save(fig, path: Path) -> None:
    fig.savefig(path, format="pdf", bbox_inches="tight", pad_inches=0.02)
    if PREVIEW_DIR is not None:
        fig.savefig(PREVIEW_DIR / path.with_suffix(".png").name, dpi=150, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", path.name)


def fig_allocation_map(cfg, out6: Path, dest: Path, periods: list[str]) -> None:
    C = load.read_centroids(cfg).set_index("zipcode")
    A = pd.read_csv(out6 / "table_allocation_rho0.75.csv", dtype={"zipcode": str}).set_index("zipcode")
    A = A.drop(index="fleet")
    fig, axes = plt.subplots(1, len(periods), figsize=(TEXT_WIDTH_IN, 3.9), sharey=True)
    for ax, p in zip(axes, periods):
        x = A[p].reindex(C.index).fillna(0)
        on = x > 0
        ax.scatter(C.loc[~on, "lon"], C.loc[~on, "lat"], s=8, color="#9a9a9a", zorder=2)
        ax.scatter(C.loc[on, "lon"], C.loc[on, "lat"], s=x[on] * 30, color=DARK, alpha=0.85,
                   edgecolor="white", linewidth=0.8, zorder=3)
        for z in C.index[on]:
            big = x[z] >= 4
            ax.annotate(str(int(x[z])), (C.loc[z, "lon"], C.loc[z, "lat"]),
                        xytext=(0, 0) if big else (5, 4), textcoords="offset points",
                        ha="center" if big else "left", va="center" if big else "bottom",
                        fontsize=FONT_PT, color="white" if big else TEXT, zorder=4)
        ax.set_aspect(1 / np.cos(np.radians(40.65)))
        style(ax)
        ax.xaxis.set_major_locator(mtick.MaxNLocator(4))
        ax.set_xlabel("Longitude (degrees)")
    axes[0].set_ylabel("Latitude (degrees)")
    fig.tight_layout(w_pad=1.0)
    save(fig, dest / "fig1_allocation_map.pdf")


def fig_state_shares(M: pd.DataFrame, dest: Path, periods: list[str]) -> None:
    fig, axes = plt.subplots(1, len(periods), figsize=(TEXT_WIDTH_IN, 2.9), sharex=True)
    for ax, p in zip(axes, periods):
        g = M[(M["view"] == "planner") & (M["period"] == p)].iloc[::-1]
        left = np.zeros(len(g))
        for key, label, colour, hatch in STATES:
            v = g[f"share_{key}"].to_numpy()
            ax.barh(g["zipcode"], v, left=left, height=0.66, color=colour, edgecolor="white", linewidth=1.2,
                    hatch=hatch, label=label)
            left += v
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
        ax.set_xlabel("Share of scenarios")
        style(ax)
        ax.grid(axis="y", visible=False)
    axes[0].set_ylabel("Marginal base (ZIP code)")
    fig.tight_layout(w_pad=2.0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False)
    save(fig, dest / "fig2_state_shares.pdf")


def fig_norm_distribution(S: pd.DataFrame, M: pd.DataFrame, dest: Path, period: str) -> None:
    nt = S[(S["view"] == "planner") & (S["state"] == "nontrivial") & (S["period"] == period)]
    bases = list(nt["zipcode"].value_counts().index[:3])
    fig, ax = plt.subplots(figsize=(0.85 * TEXT_WIDTH_IN, 2.5))
    rng = np.random.default_rng(0)
    markers = {"rate_per_hour": ("o", DARK), "joint": ("s", MID), "lt_share": ("^", "#7a5195")}
    seen = set()
    for i, z in enumerate(bases):
        g = nt[nt["zipcode"] == z]
        for d, (mk, colour) in markers.items():
            v = g[g["best_direction"] == d]["norm"]
            if v.empty:
                continue
            ax.scatter(v, i + rng.uniform(-0.14, 0.14, len(v)), s=30, marker=mk, color=colour, alpha=0.9,
                       edgecolor="white", linewidth=0.7, label=DIRECTION_NAME[d] if d not in seen else None, zorder=3)
            seen.add(d)
        mn = M[(M["view"] == "planner") & (M["period"] == period) & (M["zipcode"] == z)]["mean_demand_norm"]
        if len(mn) and pd.notna(mn.iloc[0]):
            ax.plot([mn.iloc[0]] * 2, [i - 0.32, i + 0.32], color=TEXT, linewidth=2,
                    label="Explanation at mean demand" if i == 0 else None, zorder=4)
    ax.set_yticks(range(len(bases)), bases)
    ax.set_ylim(-0.5, len(bases) - 0.5)
    ax.set_ylabel("Base (ZIP code)")
    ax.set_xlabel("Norm of the change (weighted L1, each feature scaled by its bound)")
    style(ax)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.3), ncol=2)
    fig.tight_layout()
    save(fig, dest / "fig3_norm_distribution.pdf")


def fig_holdout(H: pd.DataFrame, dest: Path) -> None:
    Hp = H[H["n_single_valid_train"] > 0].reset_index(drop=True)
    labels = Hp["period"].map(PERIOD_NAME) + ", " + Hp["zipcode"]
    fig, ax = plt.subplots(figsize=(0.75 * TEXT_WIDTH_IN, 0.24 * len(Hp) + 1.3))
    y = np.arange(len(Hp))[::-1]
    ax.scatter(Hp["single_share_valid_2025"], y, s=34, color=DARK, edgecolor="white", linewidth=0.8, zorder=3,
               label="Single-scenario explanations: share valid")
    rb = Hp["robust_exists"].astype(bool).to_numpy()
    ax.scatter(Hp.loc[rb, "robust_valid_2025"].astype(float), y[rb], s=46, marker="D", facecolor="white",
               edgecolor=MID, linewidth=1.5, zorder=4, label="Robust counterfactual explanation: valid (1) or not (0)")
    mv = Hp["mean_cf_valid_2025"].notna().to_numpy()
    ax.scatter(Hp.loc[mv, "mean_cf_valid_2025"].astype(float), y[mv], s=70, marker="|", color=TEXT,
               linewidth=1.8, zorder=5, label="Explanation at mean demand: valid (1) or not (0)")
    ax.set_yticks(y, labels)
    ax.set_xlim(-0.05, 1.05)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Validity on 2025 mean demand")
    style(ax)
    fig.tight_layout()
    handles, labs = ax.get_legend_handles_labels()
    fig.legend(handles, labs, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=1)
    save(fig, dest / "fig4_holdout_2025.pdf")


def fig_price(G: pd.DataFrame, dest: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, 2.6), sharey=True)
    keys = list(dict.fromkeys(zip(G["period"], G["zipcode"])))
    for ax, col, ylabel in ((axes[0], "validity_train", "Share valid"),
                            (axes[1], "validity_2025", None),
                            (axes[2], "share_beyond_bounds", "Share beyond the bounds")):
        for k, (p, z) in enumerate(keys):
            g = G[(G["period"] == p) & (G["zipcode"] == z)]
            ls, mk = LINES[k]
            ax.plot(g["multiplier"], g[col], color=LINE_COLOURS[k], linestyle=ls, linewidth=1.3, marker=mk,
                    markersize=4, label=f"{PERIOD_NAME[p]}, {z}")
        if col != "share_beyond_bounds":
            ax.axhline(0.9, color=TEXT2, linewidth=0.8, linestyle=(0, (2, 2)))
        ax.set_xticks([1.0, 1.5, 2.0, 2.5])          # 1.25 is plotted but not labelled, to avoid overlap
        ax.set_xticks([1.25], minor=True)
        ax.xaxis.set_major_formatter(mtick.FormatStrFormatter("%g"))
        ax.set_xlim(0.9, 2.6)
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
        ax.set_xlabel("Multiplier on the change")
        if ylabel:
            ax.set_ylabel(ylabel)
        style(ax)
    axes[2].yaxis.set_tick_params(labelleft=True)
    fig.tight_layout(w_pad=1.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3)
    save(fig, dest / "fig5_price_of_robustness.pdf")


def main() -> None:
    global PREVIEW_DIR
    if len(sys.argv) > 1:
        PREVIEW_DIR = Path(sys.argv[1])
        PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load.load_config()
    outputs = load.ROOT / cfg["paths"]["outputs_dir"]
    out6 = outputs / "stage6"
    dest = load.ROOT / "paper" / "figures"
    periods = list(cfg["main_periods"])
    M = pd.concat([pd.read_csv(out6 / "scenarios" / p / "instability_by_base.csv", dtype={"zipcode": str})
                   for p in periods])
    S = pd.concat([pd.read_csv(out6 / "scenarios" / p / "scenario_counterfactuals.csv", dtype={"zipcode": str})
                   .assign(period=p) for p in periods])
    H = pd.read_csv(outputs / "stage7" / "table_holdout_2025.csv", dtype={"zipcode": str})
    G = pd.read_csv(outputs / "stage7" / "size_control" / "validity_size_curve.csv", dtype={"zipcode": str})
    fig_allocation_map(cfg, out6, dest, periods)
    fig_state_shares(M, dest, periods)
    fig_norm_distribution(S, M, dest, cfg["stage5"]["period"])
    fig_holdout(H, dest)
    fig_price(G, dest)


if __name__ == "__main__":
    main()
