"""Write LaTeX tables for the paper from the files in outputs/ and data/processed/.

Every number in a paper table comes from this script, so no value is typed by hand.
Output: paper/tables/*.tex. Rerun after any change to the outputs.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src import load  # noqa: E402

LABELS = {"weekday_night": "Weekday night", "weekday_peak": "Weekday peak", "weekday_shoulder": "Weekday shoulder",
          "weekend_night": "Weekend night", "weekend_shoulder": "Weekend shoulder", "weekend_peak": "Weekend peak"}


def hours_label(h: str) -> str:
    """'23-8' (first and last hour of day, inclusive) -> '23:00--09:00'."""
    first, last = (int(x) for x in h.split("-"))
    return f"{first:02d}:00--{(last + 1) % 24:02d}:00"


def table_periods(root: Path, cfg: dict) -> str:
    P = pd.read_csv(root / "outputs" / "stage6" / "table_periods.csv").set_index("period")
    F = pd.read_csv(root / cfg["paths"]["processed_dir"] / "fleet_by_period.csv")
    F = F[F["rho"] == cfg["rho"]].set_index("period")
    rows = []
    for p in LABELS:
        r, f = P.loc[p], F.loc[p]
        rows.append(f"{LABELS[p]} & {hours_label(r['hours'])} & {int(r['n_hours'])} & {r['mean_rate_train']:.1f} & "
                    f"{f['peak_hour_calls']:.1f} & {r['mean_lt_rate_train']:.1f} & {f['mean_travel_min']:.1f} & "
                    f"{r['travel_factor_b']:.2f} & {r['sigma']:.2f} & {int(r['fleet_rho0.75'])} & {r['q_rho0.75']:.3f} \\\\")
    a = P["travel_offset_a_min"].iloc[0]
    return "\n".join([
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{threeparttable}",
        r"\caption{Time periods, demand, calibrated travel-time parameters and fleets at target utilisation 0.75. "
        r"Demand is estimated from 2023--2024 calls.}",
        r"\label{tab:periods}",
        r"\begin{tabular}{llrrrrrrrrr}",
        r"\toprule",
        r"Period & Hours & $n_h$ & \multicolumn{3}{c}{Calls per hour} & Travel & $b_t$ & $\sigma_t$ & Fleet & $q_t$ \\"
        r"\cmidrule(lr){4-6}",
        r" & & & Mean & Peak & LT & (min) & & & $P_t$ & \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{tablenotes}\footnotesize",
        rf"\item $n_h$: hours in the period. Calls per hour across Brooklyn: Mean, the period mean; Peak, the highest "
        r"hourly mean in the period; LT, the period mean of life-threatening calls (final severity 1--3). "
        r"Travel: mean observed travel time of "
        rf"2023--2024 calls in the period. $b_t$: calibrated travel multiplier, with offset $a = {a:.2f}$ minutes shared "
        r"by all periods. $\sigma_t$: log-standard deviation of travel time. $q_t$: busy fraction.",
        r"\end{tablenotes}",
        r"\end{threeparttable}",
        r"\end{table}",
    ]) + "\n"


DIR = {"rate_per_hour": "Demand", "lt_share": "LT share", "joint": "Joint", "travel_factor_local": "Travel"}
SHORT = {"weekday_peak": "Weekday peak", "weekend_peak": "Weekend peak"}
MAIN = ["weekday_peak", "weekend_peak"]


def fmt(x, nd=2, dash="--") -> str:
    return dash if pd.isna(x) else f"{x:.{nd}f}"


def wrap(caption: str, label: str, colspec: str, header: str, rows: list[str], note: str, size: str = r"\small",
         sep: str = "4pt") -> str:
    return "\n".join([r"\begin{table}[htbp]", r"\centering", size, rf"\setlength{{\tabcolsep}}{{{sep}}}",
                      r"\begin{threeparttable}", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
                      rf"\begin{{tabular}}{{{colspec}}}", r"\toprule", header, r"\midrule", *rows, r"\bottomrule",
                      r"\end{tabular}", r"\begin{tablenotes}\footnotesize", rf"\item {note}", r"\end{tablenotes}",
                      r"\end{threeparttable}", r"\end{table}"]) + "\n"


def group(label: str, ncol: int, first: bool) -> list[str]:
    """A period heading spanning the table (in place of a period column, which made tables too wide)."""
    return ([] if first else [r"\addlinespace"]) + [rf"\multicolumn{{{ncol}}}{{l}}{{\emph{{{label}}}}} \\"]


def dirs(s) -> str:
    if not isinstance(s, str) or not s.strip():
        return "--"
    return ", ".join(DIR[d.strip()] for d in s.split(","))


def table_marginal(root: Path) -> str:
    T = pd.read_csv(root / "outputs" / "stage6" / "table_marginal_bases_mean_demand.csv", dtype={"zipcode": str})
    rows = []
    for k, p in enumerate(MAIN):
        g = T[(T["period"] == p) & (T["setting"] == "main")]
        rows += group(SHORT[p], 8, k == 0)
        for r in g.itertuples():
            none = r.support == "none within bounds"
            bound = r"$^\dagger$" if bool(r.at_bound) else ""
            rows.append(f"{r.zipcode} & {int(r.x_star)} & {r.loss * 1e4:.2f} & "
                        f"{'none' if none else DIR[r.best_direction]} & "
                        f"{'--' if none else f'+{100 * r.delta_rate_per_hour:.0f}'} & "
                        f"{'--' if none else f'+{100 * r.delta_lt_share:.0f}'} & "
                        f"{'--' if none else f'{r.norm:.3f}{bound}'} & {dirs(r.valid_directions)} \\\\")
    return wrap("Marginal bases and their counterfactual explanations at mean demand (main setting: utilisation 0.75, "
                "threshold 15 minutes, life-threatening demand weight; fleets 105 and 94).", "tab:marginal",
                "lrrlrrrl",
                r"Base & $\bar x_i$ & Loss & Best & \multicolumn{2}{c}{Change (\%)} & Norm & Valid \\"
                r"\cmidrule(lr){5-6}" "\n"
                r" & & ($\times 10^{4}$) & direction & Demand & LT share & & directions \\", rows,
                r"Bases in order of loss $L_i$, the smallest first. Change: change in the base ZIP's call rate "
                r"(Demand) and life-threatening share (LT share), in per cent of their values. none: no explanation "
                r"within the bounds. $^\dagger$Valid only at the far end of the demand bound. No base is tied at mean "
                r"demand.")


def table_coverage(root: Path) -> str:
    runs = [("stage4", "Binary, threshold 15 min", "Demand, LT share, travel"),
            ("stage4_probabilistic", "Probabilistic, hard 20-min radius", "Demand, LT share, travel"),
            ("stage4_probabilistic_taper", "Probabilistic, radius tapered 20--25 min", "Demand, LT share")]
    rows = []
    for folder, model, feats in runs:
        T = pd.read_csv(root / "outputs" / folder / "counterfactuals_mean_demand.csv", dtype={"zipcode": str})
        best = T["best_direction"].value_counts()
        valid = T["valid_directions"].fillna("").str.split(", ")
        nvalid = lambda d: int(sum(d in v for v in valid))  # noqa: E731
        rows.append(f"{model} & {feats} & {len(T)} & {int(best.get('travel_factor_local', 0))} & "
                    f"{int(best.get('rate_per_hour', 0))} & {int(best.get('lt_share', 0))} & "
                    f"{int(best.get('joint', 0))} & {int(T['best_direction'].isna().sum())} & "
                    f"{nvalid('rate_per_hour')} & {nvalid('lt_share')} \\\\")
    return wrap("Best explanation of the eight marginal bases at weekday peak under three model versions "
                "(fleet 105, mean demand). The versions differ in coverage model and feature set, and each selects "
                "its own marginal bases, so the rows are not a like-for-like comparison.", "tab:coverage",
                "p{3.4cm}p{2.5cm}rrrrrrrr",
                r"Coverage model & Features & Bases & \multicolumn{4}{c}{Best direction} & None & "
                r"\multicolumn{2}{c}{Valid alone} \\ \cmidrule(lr){4-7}\cmidrule(lr){9-10}"
                "\n" r" & & & Travel & Demand & LT & Joint & & Demand & LT \\", rows,
                r"Travel: a multiplier on travel times into the base ZIP (bound +50 per cent). Valid alone: number of "
                r"bases for which the single-feature direction finds a valid change within its bound.")


def table_stability(root: Path) -> str:
    I = pd.read_csv(root / "outputs" / "stage6" / "table_instability.csv", dtype={"zipcode": str})
    rows = []
    for k, p in enumerate(MAIN):
        g = I[(I["period"] == p) & (I["view"] == "planner")]
        rows += group(SHORT[p], 10, k == 0)
        for r in g.itertuples():
            ch = "--" if pd.isna(r.demand_change_median) else (
                f"{100 * r.demand_change_median:.0f} [{100 * r.demand_change_min:.0f}, {100 * r.demand_change_max:.0f}]")
            rows.append(f"{r.zipcode} & {int(r.x_bar)} & {r.explainable_share:.2f} & "
                        f"{r.state_switch_rate:.2f} & {int(r.n_nontrivial)} & {fmt(r.support_instability)} & "
                        f"{fmt(r.magnitude_cv)} & {fmt(r.validity_transfer)} & {r.tie_share:.2f} & {ch} \\\\")
        med = g[["explainable_share", "state_switch_rate", "support_instability", "magnitude_cv",
                 "validity_transfer", "tie_share"]].median()
        rows.append(rf"\emph{{Median}} & & {med.explainable_share:.2f} & {med.state_switch_rate:.2f} & & "
                    rf"{med.support_instability:.3f} & {med.magnitude_cv:.2f} & {med.validity_transfer:.3f} & "
                    rf"{med.tie_share:.2f} & \\")
    return wrap("Stability of counterfactual explanations across demand scenarios, planner view (target $\\bar x_i + 1$; "
                "30 scenarios at weekday peak, 20 at weekend peak; fleets 105 and 94; threshold 15 minutes).",
                "tab:stability", "lrrrrrrrrl",
                r"Base & $\bar x_i$ & Explainable & State & $n$ & Support & CV of & Validity & Tie & Demand change (\%) \\"
                "\n" r" & & share & switching & & instability & norm & transfer & share & median [range] \\", rows,
                r"$n$: number of scenarios with a non-trivial explanation. Support instability and CV of norm use "
                r"non-trivial explanations only; validity transfer uses all valid explanations. Medians are over bases "
                r"with a defined value. Pre-set conditions: median support instability above 0.2, median validity "
                r"transfer below 0.8, or an explainable share between 0.2 and 0.8, inclusive, for any base.", size=r"\footnotesize")


def table_holdout(root: Path) -> str:
    H = pd.read_csv(root / "outputs" / "stage7" / "table_holdout_2025.csv", dtype={"zipcode": str})
    yn = lambda v: "--" if pd.isna(v) else ("yes" if str(v) == "True" else "no")  # noqa: E731
    rows = []
    for k, p in enumerate(MAIN):
        g = H[H["period"] == p]
        rows += group(SHORT[p], 8, k == 0)
        for r in g.itertuples():
            rows.append(f"{r.zipcode} & {r.change_2025_pct:+.1f} & {int(r.x_bar_train)} & "
                        f"{int(r.x_2025)} & {yn(r.mean_cf_valid_2025)} & {int(r.n_single_valid_train)}/{int(r.n_scenarios)} & "
                        f"{fmt(r.single_share_valid_2025)} & {yn(r.robust_valid_2025)} \\\\")
    return wrap("Validity of explanations computed on 2023--2024 demand when applied to 2025 mean demand (planner "
                "target, training fleets 105 and 94, threshold 15 minutes).", "tab:holdout", "lrrrrrrr",
                r"Base & 2025 & $\bar x_i$ & $x_i^{2025}$ & Mean-demand & Single-scenario & "
                r"Share valid & Robust \\" "\n" r" & change (\%) & & & valid & valid in training & on 2025 & valid \\", rows,
                r"2025 change: ZIP call total in 2025 against the 2023--2024 annual mean. $x_i^{2025}$: allocation at "
                r"2025 mean demand. No base reaches its target on 2025 demand without a change. --: no explanation "
                r"of that kind exists.")


def table_size_control(root: Path) -> str:
    C = pd.read_csv(root / "outputs" / "stage7" / "size_control" / "size_matched_control.csv", dtype={"zipcode": str})
    yn = lambda v: "yes" if bool(v) else "no"  # noqa: E731
    rows = []
    last = None
    for r in C.itertuples():
        if r.period != last:
            rows += group(SHORT[r.period], 10, last is None)
            last = r.period
        rows.append(f"{r.zipcode} & {DIR[r.median_single_direction]} & {r.median_single_norm:.3f} & "
                    f"{r.robust_norm:.3f} & +{100 * r.scaled_delta_rate_per_hour:.0f} & {yn(not r.scaled_beyond_bounds)} & "
                    f"{r.scaled_validity_train:.3f} & {r.robust_validity_train:.3f} & {yn(r.scaled_valid_2025)} & "
                    f"{yn(r.robust_valid_2025)} \\\\")
    return wrap("Size-matched control: the lower-median single-scenario explanation of each base, scaled in its own "
                "direction to the norm of the robust counterfactual explanation (planner target; 30 and 20 training "
                "scenarios). With an even number of explanations it is the lower of the two middle ones, so its norm "
                "can sit below the median norm used for the 1.3 to 3.1 ratio in the text.",
                "tab:sizecontrol", "llrrrcrrcc",
                r"Base & Direction & \multicolumn{2}{c}{Norm} & Scaled demand & Within & "
                r"\multicolumn{2}{c}{Valid share, training} & \multicolumn{2}{c}{Valid on 2025} \\"
                r"\cmidrule(lr){3-4}\cmidrule(lr){7-8}\cmidrule(lr){9-10}" "\n"
                r" & & Single & Robust & change (\%) & bounds & Scaled & Robust & Scaled & Robust \\", rows,
                r"For the two joint-direction bases (11208 in both periods) the scaled change lies on the same ray as "
                r"the robust counterfactual explanation and, at the same norm, is the same change, so their agreement "
                r"carries no evidence. The other four scaled changes exceed the +100 per cent demand bound.",
                size=r"\footnotesize")


SETTING = {"main": "Main", "rho0.65": r"$\rho = 0.65$", "rho0.85": r"$\rho = 0.85$", "thr12": r"$T = 12$ min",
           "thr20": r"$T = 20$ min", "allcalls": "All calls as weight"}
SETTING_NOTE = (r"Settings: Main ($\rho = 0.75$, $T = 15$ minutes, life-threatening calls as weight); "
                r"$\rho = 0.65$ and $\rho = 0.85$ (target utilisation); $T = 12$ min and $T = 20$ min (coverage "
                r"threshold); All calls as weight (all calls instead of life-threatening calls as the demand weight). "
                r"Every other parameter is as in Main.")


def table_saturation(root: Path) -> str:
    S = pd.read_csv(root / "outputs" / "stage6" / "finding_saturation.csv")
    rows, last = [], None
    for r in S.itertuples():
        if r.period != last:
            rows += group(LABELS[r.period], 7, last is None)
            last = r.period
        rows.append(f"{SETTING[r.setting]} & {int(r.fleet)} & {r.q:.3f} & {r.expected_coverage:.4f} & "
                    f"{r.largest_loss:.2e} & {r.min_loss_for_selection:.2e} & {int(r.n_marginal_bases)} \\\\")
    return wrap("Saturation by period and setting at mean demand. A period is saturated when no base's loss reaches the "
                "selection floor of 100 times the solver tolerance.", "tab:saturation", "lrrrrrr",
                r"Setting & Fleet & $q_t$ & Expected & Largest & Selection & Marginal \\" "\n"
                r" & & & coverage & loss & floor & bases \\",
                rows, SETTING_NOTE + r" Variants were run for weekday night, weekday peak and weekend peak only. "
                r"Largest loss is over the bases whose loss was computed.", size=r"\footnotesize")


def table_sensitivity(root: Path) -> str:
    S = pd.read_csv(root / "outputs" / "stage6" / "mean_demand_settings.csv")
    S = S[S["period"].isin(MAIN)]
    rows = []
    for k, p in enumerate(MAIN):
        rows += group(SHORT[p], 9, k == 0)
        for r in S[S["period"] == p].itertuples():
            rows.append(f"{SETTING[r.setting]} & {int(r.fleet)} & {r.expected_coverage:.4f} & "
                        f"{int(r.n_nontrivial)} & {int(r.n_zero_change)} & {int(r.n_none)} & {int(r.best_rate)} & "
                        f"{int(r.best_joint)} & {fmt(r.median_norm_nontrivial, 3)} \\\\")
    return wrap("Explanations of the eight marginal bases at mean demand under sensitivity settings. Marginal bases "
                "are those of each period's main setting.", "tab:sensitivity", "lrrrrrrrr",
                r"Setting & Fleet & Coverage & \multicolumn{3}{c}{Bases by outcome} & \multicolumn{2}{c}{Best direction} "
                r"& Median \\ \cmidrule(lr){4-6}\cmidrule(lr){7-8}" "\n"
                r" & & & Non-trivial & Zero & None & Demand & Joint & norm \\", rows,
                r"Settings as in Table~\ref{tab:saturation}. Zero: the condition holds with no change. None: no "
                r"explanation within the bounds. No base's best direction is the life-threatening share alone in any "
                r"setting.", size=r"\footnotesize")


def table_regression(root: Path) -> str:
    """Descriptive OLS of support instability, without and with the 2025 demand change (supplement)."""
    A = pd.read_csv(root / "outputs" / "stage6" / "regression_support_instability.csv").set_index("term")
    B = pd.read_csv(root / "outputs" / "stage7" / "regression_support_instability_with_2025_change.csv").set_index("term")
    names = {"intercept": "Intercept", "log10_loss": r"$\log_{10}$ loss", "lt_rate_per_hour":
             "Life-threatening calls per hour", "change_2025_pct": r"2025 demand change (\%)"}
    cell = lambda T, k: "--" if k not in T.index else f"${T.at[k, 'coef']:.3f}$ (${T.at[k, 'se_hc1']:.3f}$)"  # noqa: E731
    rows = [f"{lab} & {cell(A, k)} & {cell(B, k)} \\\\" for k, lab in names.items()]
    rows.append(r"\addlinespace" "\n" f"Observations & {int(A['n_obs'].iloc[0])} & {int(B['n_obs'].iloc[0])} \\\\")
    return wrap("Descriptive regression of support instability over base--period pairs (weekday peak and weekend "
                "peak, planner view).", "tab:regression", "lrr",
                r"Term & Without 2025 change & With 2025 change \\", rows,
                r"Ordinary least squares; coefficient with heteroscedasticity-consistent (HC1) standard error in "
                r"brackets. Pairs with a defined support instability only. Too few observations for inference; "
                r"reported as description.")


def margin_share(root: Path) -> pd.DataFrame:
    """Loss of each marginal base as a percentage of the optimal objective, main setting, mean demand.
    Source of the 'per cent of the objective' figure in the text (derived, so written to outputs/paper/)."""
    s = pd.read_csv(root / "outputs" / "stage6" / "mean_demand_settings.csv")
    m = pd.read_csv(root / "outputs" / "stage6" / "table_marginal_bases_mean_demand.csv", dtype={"zipcode": str})
    s, m = s[s.setting == "main"][["period", "z_opt"]], m[m.setting == "main"]
    m = m.merge(s, on="period")
    m["loss_pct_of_objective"] = 100 * m["loss"] / m["z_opt"]
    return m.groupby("period").agg(z_opt=("z_opt", "first"), min_loss=("loss", "min"), max_loss=("loss", "max"),
                                   min_pct=("loss_pct_of_objective", "min"),
                                   max_pct=("loss_pct_of_objective", "max")).reset_index()


def main() -> int:
    cfg = load.load_config()
    root = load.ROOT
    derived = root / "outputs" / "paper"
    derived.mkdir(parents=True, exist_ok=True)
    margin_share(root).round(6).to_csv(derived / "margin_share_of_objective.csv", index=False)
    print("wrote", derived / "margin_share_of_objective.csv")
    out = root / "paper" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    tables = {"table1_periods": table_periods(root, cfg), "table2_marginal": table_marginal(root),
              "tableD_coverage": table_coverage(root), "table4_stability": table_stability(root),
              "table5_holdout": table_holdout(root), "table6_size_control": table_size_control(root),
              "tableA_saturation": table_saturation(root), "tableB_sensitivity": table_sensitivity(root),
              "tableC_regression": table_regression(root)}
    for name, tex in tables.items():
        (out / f"{name}.tex").write_text(tex, encoding="utf-8")
        print("wrote", out / f"{name}.tex")
    return 0


if __name__ == "__main__":
    sys.exit(main())
