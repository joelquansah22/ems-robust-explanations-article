# Outline: counterfactual explanations of ambulance allocations under demand uncertainty

Target: EJOR, Theory and Methodology (Decision Support). About 9,000 words of text.
Each bullet is the topic sentence of one paragraph. Square brackets give the output file each number comes from, and are not paper text.
Numbers are checked against `outputs/` (5 December 2026). Items marked **[CHECK]** are not yet in `outputs/` and must be recomputed or sourced before drafting.

Working title: *The price of robust explanations: counterfactual explanations of ambulance allocations under uncertain demand* (15 words).

---

## Decisions recorded (2026-12-05)

- **Contribution 3:** whenever travel time can change, every explanation is a coverage-edge effect (the time threshold under binary coverage, the dispatch radius under probabilistic coverage). With the edge smoothed and demand as the only feature, explanations turn on demand, and some bases have none within bounds. Table 3 has three rows, each stating its feature set; it is not presented as a like-for-like comparison.
- **Service time** was fixed at 60 minutes and not varied; this is a limitation.
- **Data checks** are in `outputs/data_checks/summary.csv`:
  - Poisson variance/mean median 1.05 (IQR 0.99–1.10);
  - 2025 change −7.8 to +12.5 per cent;
  - validity–change r = 0.51 (n = 13).
- **Highlights:** no "doubling" highlight. Where the doubling figure appears (abstract, 6.5), it carries the bounds qualifier.
- **Length:** 5 figures and 6 tables; text budget 9,000 words. If the PDF exceeds 30 pages, Table 3 moves to the appendix first.
- **Title:** the working title is kept.

---

## Front matter (about 250 words plus highlights; written last)

- Abstract order: planner's problem; gap; model, data and measures; results (validity transfer 0.19–0.41, 2025 validity 0.13–0.40, saturation, price of robustness); design rule; implication.
- Highlights: drafted last and counted to 85 characters each.
- Keywords: OR in health services (confirm on the EJOR list); Counterfactual explanations; Explainable optimisation; Ambulance location; Demand uncertainty.

---

## 1. Introduction (1,100 words, 7 paragraphs)

1. Emergency medical service planners decide how many ambulances to station at each base, and optimisation models now make that recommendation for them.
2. A planner who is told that one area gets no extra ambulance will ask what would have to change for it to get one, and a counterfactual explanation answers that question directly.
3. Counterfactual explanations now exist for linear, integer and contextual optimisation, and for facility location with relative explanations (Kurtz et al., 2025; Forel et al., 2023; Ramírez-Ayerbe & Frejinger, 2025).
4. These methods compute an explanation against a single estimate of the uncertain parameters, and whether that explanation survives error in the estimate has not been tested.
5. The question matters most for ambulance allocation: demand is the uncertain input the model is built to handle, and it moves between years (ZIP totals changed by −7.8 to +12.5 per cent from 2023–2024 to 2025) [data_checks/summary.csv].
6. To our knowledge, this is the first study to test whether counterfactual explanations of an optimisation model remain valid under the uncertainty that the model itself is built to handle; we make four contributions. (Numbered list: stability measures; real-data evidence with a hold-out year; structural finding on coverage edges and saturation, worded as in the recorded decision; price-of-robustness relationship.)
7. Section 2 reviews three strands of literature, Sections 3 to 5 set out the model, the explanation method and the data, Section 6 reports results, and Sections 7 and 8 discuss and conclude.

---

## 2. Related literature (1,300 words, 9 paragraphs)

### 2.1 Explaining optimisation decisions
1. Counterfactual explanations for optimisation ask which change in the inputs would make the model choose differently, and recent work has defined them for linear, integer and data-driven problems (Kurtz, Birbil & den Hertog, 2025; Forel, Parmentier & Vidal, 2023).
2. Ramírez-Ayerbe and Frejinger (2025) define relative explanations, which require the alternative decision to be near-optimal rather than optimal. They apply them to competitive facility location, treat the demand distribution as known and return one explanation per query.
3. Later work has made such explanations cheaper or more general: decision-tree surrogates for weak explanations (Goerigk, Kurtz & Merten, 2026), group explanations (Carrizosa, Ramírez-Ayerbe & Romero Morales, 2024) and interpretable optimisation (Lumbreras & Ciller, 2025; arXiv 2606.08675 **[VERIFY]**).
4. Ramírez-Ayerbe and Frejinger name robustness as a desirable property but do not evaluate it, and no study in this strand tests an explanation against error in the estimate it was computed from (context: Sadana et al., 2024).

### 2.2 Stability and multiplicity of explanations
5. In machine learning, explanations of a prediction are known to vary across equally accurate models and across reruns of the same method (Krishna et al., 2022; Hwang et al., 2026 **[VERIFY]**; arXiv 2603.15821 **[VERIFY]**).
6. Responses include consensus explanations across the Rashomon set (Laberge et al., 2023) and recourse that stays valid under model multiplicity (robust recourse paper **[VERIFY]**).
7. This work concerns predictions rather than decisions, and it varies the model rather than the input estimate. An optimisation model with uncertain inputs raises the second question, which this strand does not address.

### 2.3 Ambulance location under uncertainty
8. Ambulance location models have handled uncertainty in demand, travel time and availability since Daskin's (1983) maximum expected covering location model, and Grot (2024) extends it with time-dependent periods and a period-specific busy fraction (also Bélanger, Ruiz & Soriano, 2019; Nickel, Reuter-Oppermann & Saldanha-da-Gama, 2016; Gago-Carro et al., 2025; Ridler, Mason & Raith, 2021; Rautenstrauss & Schiffer, 2025; Liu et al., 2023; van den Berg et al., 2026).
9. Studies of planner use point to a gap between model output and adoption (van den Berg et al., 2019; Andersson et al., 2019). A 2025 review of artificial intelligence in prehospital care found no study with integrated explainability, and the one explainability study in emergency medical services explains dispatch rather than allocation (Yan et al., 2026).

---

## 3. Problem setting and model (1,400 words, 9 paragraphs)

1. We model one time period at a time: 38 candidate bases at ZIP centroids serve the same 38 ZIPs, and the decision is the integer number of ambulances at each base.
2. The objective is Daskin's expected coverage: each ZIP's life-threatening demand is weighted by the probability that at least one ambulance within reach is free, with the period's busy fraction q_t (equation block: objective, coverage constraint, fleet constraint).
3. Periods come from hierarchical clustering of the 2024 hourly call profile into three weekday and three weekend periods. Weekday peak is 9:00–15:00 at 64.9 calls per hour; weekend peak is 16:00–22:00 at 58.3 [stage6/table_periods.csv].
4. The fleet for period t is set from peak-hour workload at target utilisation 0.75, giving 105 ambulances at weekday peak and 94 at weekend peak, with busy fractions 0.727 and 0.723. Utilisation 0.65 and 0.85 are sensitivity cases [stage6/table_periods.csv; mean_demand_settings.csv].
5. Travel time from base i to ZIP j is tau_ij = a + b_t × OSRM_ij plus a 0.5-minute dispatch delay, with a = 5.06 minutes shared by all periods and b_t from 1.10 to 1.66 [stage6/table_periods.csv].
6. We calibrate a and b_t with a trace-driven replay of one month of 2024 calls, matching the simulated median and 75th percentile to the observed ones in every period. Medians are within 4.7 per cent and 75th percentiles within 2.7 per cent; the 90th percentile is 7–27 per cent short [stage2/calibration_table.csv].
7. Under binary coverage, a base covers a ZIP when tau_ij is at most 15 minutes. Under probabilistic coverage, travel time is lognormal with period spread sigma_t (0.52–0.71) and a base covers a ZIP with probability p_ij [stage6/table_periods.csv].
8. A dispatch radius sets p_ij to zero beyond 20 minutes' median travel, tapering linearly to 25 minutes. Without it, every base–ZIP pair had p_ij of at least 0.028 and expected coverage saturated at 0.9994. With it, 276 of 1,444 pairs lie in the taper zone.
9. In the probabilistic model, the coverage variables are continuous and the allocation stays integer; this is the expected-coverage approximation, and we discuss its limits in Section 7 (Gago-Carro et al., 2025).

---

## 4. Counterfactual explanations and stability measures (1,300 words, 9 paragraphs)

1. We call a change to ZIP i's features a counterfactual explanation for base i if, after the change, an allocation with at least one more ambulance at base i is within a factor alpha = 1 − 10⁻⁶ of optimal (relative definition, Ramírez-Ayerbe & Frejinger, 2025).
2. The features are the ZIP's call rate and its share of life-threatening calls, bounded at +100 and +30 per cent and measured by the weighted L1 distance. Travel time is excluded, with the reason given in Section 6.2.
3. We search three directions (demand alone, life-threatening share alone, and both together in equal scaled steps) by bisection to 1/64 of the bound. A check at nine points on two bases found no direction where the condition flips more than once [stage4 single_flip_check].
4. We explain only marginal bases: the eight bases with the smallest loss from forcing one extra ambulance, among losses of at least 100 times the solver tolerance. ZIP 11239 and bases at the 10-ambulance cap are excluded.
5. Each base and demand scenario has one of three states: no explanation within the bounds, zero change (the base already qualifies), or a non-trivial change with a direction and a norm.
6. Demand scenarios are Poisson draws of four weeks of calls per ZIP and hour from the 2023–2024 rates: 30 scenarios at weekday peak and 20 at weekend peak.
7. We define four stability measures:
   - validity transfer: the share of five other scenarios in which an explanation still holds;
   - explainable share;
   - state switching;
   - support instability among non-trivial cases.

   Thresholds set before the analysis: support instability above 0.2, validity transfer below 0.8, or an explainable share between 0.2 and 0.8 for any base, each count as instability.
8. In the planner view, the explanation target is fixed at the mean-demand allocation plus one in every scenario. The own-scenario view, where the target moves with each scenario's optimum, serves as a robustness check.
9. The robust counterfactual explanation is the smallest change along a base's most common valid direction that is valid in at least 90 per cent of scenarios. It is computed for bases with explainable share of at least 0.7, with four bisection steps.

---

## 5. Data and case study (700 words, 5 paragraphs)

1. The data are 1,326,871 New York City emergency medical service calls in Brooklyn from 2023 to 2025, cleaned to 38 ZIP codes with at least 100 calls in every year. Seven fringe ZIPs are removed.
2. Demand is the mean hourly call rate per ZIP, day type and hour, estimated from 2023–2024. Within each cell, the variance of hourly counts over their mean has median 1.05 (interquartile range 0.99–1.10), so Poisson demand is appropriate [data_checks/summary.csv].
3. Travel times come from OSRM road-network routing between ZIP internal points. One point (11239) snapped 501 metres from its centroid, and that base is excluded from the explained bases.
4. Calendar year 2025 is held out until the final test. ZIP totals correlate 0.995 with 2023–2024, and individual ZIPs changed by −7.8 to +12.5 per cent [data_checks/summary.csv].
5. Table 1 lists the six periods with their hours, mean demand, travel multiplier, spread and fleet [stage6/table_periods.csv].

---

## 6. Results (2,100 words, 17 paragraphs)

### 6.1 Allocations and saturation
1. At weekday peak, the model places 105 ambulances on 17 bases with expected coverage 0.987, and the high-demand ZIPs in dispatch area K4 receive the most (Figure 1) [stage3_probabilistic_taper/summary.csv; stage6/table_allocation_rho0.75.csv].
2. Explanations exist only where capacity binds.
   - At weekday night and weekend shoulder, expected coverage is at least 0.9997, and no base's loss reaches the selection floor. At weekday night the largest loss is 3.7 × 10⁻⁶, against a floor of 1.3 × 10⁻⁴.
   - Weekday night stays saturated at all three utilisation targets and both thresholds (appendix table) [stage6/finding_saturation.csv].
3. Even in periods that are not saturated, explanations are sparse.
   - Weekend night has eight marginal bases but no explanation within the bounds.
   - At the two peaks, 5 of 8 and 4 of 8 marginal bases are explained at mean demand (Table 2) [stage6/table_marginal_bases_mean_demand.csv].

### 6.2 The coverage model shapes the explanation
4. Whenever travel time can change, every explanation is a coverage-edge effect. The travel feature gives the smallest explanation for all eight marginal bases: at the 15-minute threshold under binary coverage, and at the 20-minute radius under probabilistic coverage (Table 3, rows 1–2, each with its feature set; not a like-for-like comparison) [stage4/, stage4_probabilistic/].
5. With the radius tapered and demand as the only feature, weekday-peak explanations turn on demand.
   - Four bases are explained by demand alone (+41 to +100 per cent) and one by the joint direction; three have none within the bounds.
   - The life-threatening share never suffices alone within its +30 per cent bound [stage6/table_marginal_bases_mean_demand.csv; mean_demand_settings.csv].
6. Modelling choices decide whether explanations exist at all. At a 20-minute threshold, no base at either peak has a non-trivial explanation; at 12 minutes, 7 and 6 of 8 do [stage6/mean_demand_settings.csv].

### 6.3 Stability under demand scenarios
7. At weekday peak in the planner view, validity transfer has a median of 0.41, and two bases have an explainable share between 0.2 and 0.8 (11238 at 0.50, 11211 at 0.20). Both conditions set in advance are met (Table 4) [stage6/scenarios/weekday_peak/go_no_go.csv; table_instability.csv].
8. The support-instability condition is not met at weekday peak: its median among non-trivial cases is 0.186, below the pre-set 0.2. This condition was set before the analysis, and the data do not meet it.
9. At weekend peak, all three conditions are met. Support instability has a median of 0.55, validity transfer a median of 0.19, and three bases have an explainable share between 0.2 and 0.8 [weekend_peak/go_no_go.csv].
10. The state of a base changes between scenarios: no explanation, zero change, or a non-trivial change (Figure 2, state shares; Figure 3, norm distributions for three bases, with ranges per base from table_instability.csv).
11. The own-scenario view gives the same weekday-peak medians for support instability (0.186) and close medians for validity transfer (0.46 against 0.41). The finding does not depend on how the target is defined [go_no_go.csv, own row].

### 6.4 The 2025 hold-out
12. The 2025 allocation moves 3 of 105 ambulances at weekday peak and 2 of 94 at weekend peak, and no marginal base reaches its target with zero change [stage7/allocation_2025_summary.csv; table_holdout_2025.csv].
13. Explanations computed on 2023–2024 demand often fail on 2025 demand, while robust counterfactual explanations hold.
    - Of the mean-demand explanations, 1 of 5 holds at weekday peak and 2 of 4 at weekend peak.
    - Of the single-scenario explanations, the median share valid is 0.40 and 0.13.
    - All six robust counterfactual explanations hold (Table 5, Figure 4) [table_holdout_2025.csv].\n14. Validity on 2025 tends to be higher where the ZIP's 2025 demand rose (correlation 0.51 across 13 base-periods with valid single explanations) [data_checks/summary.csv].

### 6.5 The price of robustness
15. Validity rises with the size of the change, but most enlarged changes leave the permitted feature bounds (75 per cent at twice the size).
    - Scaling single-scenario explanations by 1.0, 1.5 and 2.0 gives pooled validity on 2025 of 0.55, 0.83 and 0.95, and on the training scenarios of 0.51, 0.74 and 0.85 (Figure 5) [stage7/size_control/validity_size_curve.csv].
    - Each 2025 point rests on 10 checks per base.
16. Robust counterfactual explanations are 1.3 to 3.1 times the median single-scenario change, and their validity is 0.93 to 0.97 on training scenarios [stage6/table_robust_vs_single.csv].
17. The size-matched control shows that robust validity comes mainly from size (Table 6).
    - A median single explanation scaled to the robust norm is as valid or more valid in all six cases.
    - The two joint-direction bases carry no evidence: there the scaled and robust changes coincide.
    - In the other four, the scaled change exceeds the +100 per cent demand bound.

    What the robust search adds is a change of that size inside the permitted bounds [stage7/size_control/size_matched_control.csv].

---

## 7. Discussion and implications (900 words, 6 paragraphs)

1. For a planner, the implication is direct: an explanation computed on one demand estimate is a statement about that estimate, and at the margin it fails on ordinary year-to-year demand changes more often than it holds.
2. We turn this finding into a design rule: an explanation should carry a stated margin, about twice the computed change, and the margin has a measurable cost in the size of change the planner is asked to accept.
3. For method designers, the measure of an explanation is its validity across the uncertainty the model already represents. Scenario-robust search is one way to meet that measure within the feature bounds; the size-matched control shows it does no better than scaling where the bounds allow scaling.
4. Explanations sit at coverage edges whenever travel time may change, and they disappear when the fleet has spare capacity. An explanation tool should first report whether a period has any margin to explain.
5. Several limitations qualify these results, each with its likely effect:
   - one borough and 16 explained bases;
   - the short simulated slow tail, which overstates coverage for the slowest calls;
   - ZIP 11239;
   - saturation under the peak-hour fleet rule;
   - feature bounds that decide which explanations exist;
   - the expected-coverage approximation;
   - service time fixed at 60 minutes and not varied;
   - 30 and 20 scenarios under a compute budget.

   This makes eight limitations; the paragraph may need to split in two.
6. The evidence is consistent with a general mechanism: near the margin, the optimal allocation responds to demand at a scale comparable with ordinary estimation error. This is the one hedge in the paper.

---

## 8. Conclusion (300 words, 2 paragraphs)

1. Counterfactual explanations of ambulance allocations, computed on one demand estimate, mostly fail on other plausible demand and on the following year's demand, and a margin of about twice the computed change restores validity to around 90 per cent.
2. One direction for future work is to build the margin into the explanation problem itself, by defining validity over the demand distribution rather than over a point estimate.

---

## Appendices
- A. Saturation evidence by period and setting (coverage, largest loss, selection floor) [stage6/finding_saturation.csv].
- B. Sensitivity runs at mean demand (utilisation, threshold, all-call weighting) [stage6/mean_demand_settings.csv].
- C. One sentence on the descriptive regression: no term distinguishable from zero [stage6/regression_support_instability.csv; stage7 regression].

## Declarations (before the references)
Declaration of interest; CRediT; funding; data statement; Declaration of Generative AI and AI-assisted technologies in the writing process.

## Figures and tables (main text)
| No. | Item | Section | Source |
|---|---|---|---|
| Fig. 1 | Allocation map, weekday peak, 105 ambulances | 6.1 | stage6/fig_allocation_map.png |
| Fig. 2 | State shares by base, both peaks | 6.3 | stage6/fig_state_shares.png |
| Fig. 3 | Norm distributions, three bases | 6.3 | stage6/fig_norm_distribution.png |
| Fig. 4 | 2025 validity, single against robust | 6.4 | stage7/fig_2025_validity_single_vs_robust.png |
| Fig. 5 | Price of robustness, three panels | 6.5 | stage7/size_control/fig_price_of_robustness.png |
| Table 1 | Periods, fleets, travel multipliers | 5 | stage6/table_periods.csv |
| Table 2 | Marginal bases at mean demand | 6.1 | stage6/table_marginal_bases_mean_demand.csv |
| Table 3 | Explanation feature by coverage model | 6.2 | stage4*, counterfactuals_mean_demand.csv |
| Table 4 | Stability measures by base, both peaks | 6.3 | stage6/table_instability.csv |
| Table 5 | 2025 hold-out | 6.4 | stage7/table_holdout_2025.csv |
| Table 6 | Size-matched control | 6.5 | stage7/size_control/size_matched_control.csv |

Word budget: 1,100 + 1,300 + 1,400 + 1,300 + 700 + 2,100 + 900 + 300 = 9,100; 9,000 is the target (decision 2026-12-05), so trim about 100 words at drafting.
