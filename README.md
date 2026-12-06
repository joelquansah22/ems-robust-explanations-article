# The price of robust explanations: counterfactual explanations of ambulance allocations under uncertain demand

Code, derived data, results and LaTeX source for the paper of the same title (submitted to the *European Journal of Operational Research*). The paper tests whether counterfactual explanations of an ambulance allocation model survive ordinary uncertainty in demand. It uses 1.33 million emergency calls from Brooklyn, New York, for 2023–2025, with 2025 held out.

Repository: <https://github.com/joelquansah22/ems-robust-explanations-article>

## Contents

| Folder or file | What it holds |
| --- | --- |
| `src/` | Model code: input checks, time periods, travel-time calibration and simulation, demand scenarios, the allocation model (MEXCLP with probabilistic coverage), counterfactual search, stability measures, parallel runner |
| `scripts/` | One script per stage (see below), plus the scripts that build the paper's tables and figures |
| `tests/` | `pytest` tests |
| `config.yaml` | Every parameter and random seed. No numbers are hard-coded in the model code |
| `data/processed/` | Small derived inputs: periods, fleets, calibrated travel factors, travel-time spread, coverage tables |
| `outputs/` | All results by stage and the solver checkpoints (`outputs/checkpoints/`, JSON) |
| `paper/` | LaTeX source: `main.tex` (paper), `supplement.tex` (supplementary material), `highlights.txt`, `refs.bib`, generated `tables/` and `figures/`, and `paper_overleaf.zip` for Overleaf |
| Project root `*.csv`, `osrm_table.json` | Prepared inputs (described below). Only the cleaned call file is not included |

## Getting the data

Every input except the cleaned call records is in the repository. The cleaned calls file, `brooklyn_2023_2025_clean_calls.csv` (70 MB, 1,326,871 rows), is too large for GitHub. It is needed only by Stage 1 (input checks), Stage 2 (travel-time calibration) and `scripts/data_checks.py`. Stages 3 to 7 run from the committed files in `data/processed/` and `outputs/checkpoints/`.

**1. Emergency calls.** Download NYC Open Data, *EMS Incident Dispatch Data*, dataset `76xm-jjuj` (<https://data.cityofnewyork.us/d/76xm-jjuj>). Filter to `borough = 'BROOKLYN'` and `incident_datetime` from 1 January 2023 to 31 December 2025. Through the Socrata API, for example:

    https://data.cityofnewyork.us/resource/76xm-jjuj.csv?$where=borough='BROOKLYN' AND incident_datetime between '2023-01-01T00:00:00' and '2025-12-31T23:59:59'&$limit=2000000

Save the export files, named `76xm-jjuj*.csv`, in `data/raw/`; git ignores that folder. The download for the paper came as several exports; `scripts/log_derived_values.py` skips any export whose date range lies inside another's. The download used for the paper held 1,336,463 records: 441,703 for 2023, 447,693 for 2024 and 447,067 for 2025. Clean it in three steps:

1. Keep calls whose `incident_dispatch_area` is K1 to K7 (removes 1,360).
2. Drop calls with no `zipcode` (removes 8,000).
3. Drop the seven fringe ZIPs with fewer than 100 calls in at least one year: 11241, 11242, 11251, 11385, 11416, 11421 and 10004 (removes 232).

That leaves 1,326,871 calls in 38 ZIPs. Save them in the project root as `brooklyn_2023_2025_clean_calls.csv`, with these columns:

| Column | Meaning |
| --- | --- |
| `incident_datetime` | Time the call was created (local time) |
| `year` | 2023, 2024 or 2025 |
| `zipcode` | Five-digit ZIP, read as a string |
| `incident_dispatch_area` | K1 to K7 |
| `initial_severity_level_code`, `final_severity_level_code` | 1 (most severe) to 8 |
| `life_threat` | True when the final severity is 1, 2 or 3 |
| `dispatch_response_seconds_qy` | Seconds from call creation to first unit assigned |
| `incident_travel_tm_seconds_qy` | Seconds from first assignment to first unit on scene (about 4 per cent missing) |

The hourly rate tables in the root are already included, so the cleaned calls are not needed to rebuild them:

- `rates_train_2023_2024.csv`: mean calls and life-threatening calls per hour by ZIP, day type and hour, 2023–2024;
- `rates_test_2025.csv`: the same table for 2025, the hold-out year;
- `brooklyn_zip_summary_2023_2025.csv`, `brooklyn_2024_hourly_profile.csv` and `brooklyn_2024_hourly_demand_by_zip.csv`: summaries.

**2. Bases and demand points.** These come from the U.S. Census Bureau *2024 Gazetteer Files*, ZIP Code Tabulation Areas (`2024_Gaz_zcta_national.zip`, <https://www.census.gov/geographies/reference-files/time-series/geo/gazetteer-files.html>). The internal points (`INTPTLAT`, `INTPTLONG`) and land area (`ALAND_SQMI`) of the 38 ZIPs are in `brooklyn_zip_centroids.csv`.

**3. Travel times.** These come from an OSRM `table` request (driving profile, `annotations=duration,distance`) over the 38 internal points. The raw response is kept in `osrm_table.json`. The 38 × 38 matrices are in `brooklyn_osrm_travel_min.csv` and `brooklyn_osrm_distance_km.csv`, with rows as origins and columns as destinations. The diagonal is the estimated time within each ZIP.

## Environment

Python 3.12 (the results were produced with 3.12.10 on Windows 11). Install the pinned packages:

    python -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt          # Windows
    .venv/bin/python -m pip install -r requirements.txt              # Linux or macOS

The solver is HiGHS (`highspy`) through PuLP 4. Parallel solves use `joblib` with `n_jobs` from `config.yaml` (6 workers). Run every command from the project root. The examples below use the Windows path to the interpreter.

## Reproducing the results

Run the stages in this order. Results go to `outputs/` and derived inputs to `data/processed/`; the input files in the project root are never modified. Long stages checkpoint every solve to `outputs/checkpoints/` and resume from there when rerun. Exit code 3 means a job reached its time limit; rerun the same command to continue. The coverage tag `probabilistic_taper` comes from `coverage.output_tag` in `config.yaml`.

| Step | Command | Produces |
| --- | --- | --- |
| 1 | `python scripts/stage1_periods.py` | Input checks; time periods (`data/processed/periods.csv`) |
| 2 | `python scripts/stage2_calibrate.py` | Fleets per period and calibrated travel times (`data/processed/fleet_by_period.csv`, `travel_factors.csv`); calibration table |
| 3 | `python scripts/stage2b_travel_spread.py` | Travel-time spread per period (`data/processed/travel_sigma.csv`) |
| 4 | `python scripts/stage3_allocation.py --force` | Allocations at weekday peak, utilisation 0.65 / 0.75 / 0.85 |
| 5 | `python scripts/stage4_counterfactuals.py --force` | Losses, marginal bases and mean-demand counterfactuals |
| 6 | `python scripts/stage5_worker_tuning.py` | Worker timing (sets `n_jobs`) |
| 7 | `python scripts/stage5_instability.py` | Weekday-peak scenarios (30): counterfactuals, ties, validity transfer |
| 8 | `python scripts/stage5_diagnostics.py` | Same-allocation transfer and other diagnostics |
| 9 | `bash scripts/stage6_run_peak.sh` | Stage 6 for weekday peak: mean-demand settings, planner and own views, robust counterfactuals, report |
| 10 | `python scripts/stage6_projection_period.py --period weekend_peak` then `bash scripts/stage6_run_weekend_peak.sh` | The same for weekend peak (20 scenarios) |
| 11 | `python scripts/stage7_holdout.py` | 2025 hold-out test |
| 12 | `python scripts/stage7_size_control.py` | Size-matched control and validity–size curve |
| 13 | `python scripts/data_checks.py` | Poisson check, call counts, 2025 change range, OSRM checks |
| 14 | `python scripts/log_derived_values.py` | Values quoted in the paper that no stage writes elsewhere: raw record counts, cleaning removals, fringe ZIPs, calibration-month calls, base–zone pairs (`outputs/paper/log_derived_values.csv`). Needs the raw exports in `data/raw/` |

The individual Stage 6 steps run by the shell scripts are `stage6_projection.py`, `stage6_projection_resume.py`, `stage6_mean_demand.py`, `stage6_scenarios.py --period <period>`, `stage6_robust.py --period <period>` and `stage6_report.py`.

**Paper tables and figures.** Every table and figure in the paper and supplement is generated from `outputs/`; no number is typed by hand.

    python scripts/paper_tables.py          # paper/tables/*.tex
    python scripts/paper_figures.py         # paper/figures/*.pdf
    python scripts/paper_check.py           # word counts, style rules, abstract and highlights limits
    python scripts/paper_check.py --trace   # matches every number in the text against outputs/
    python scripts/paper_bundle.py          # static LaTeX checks, then paper/paper_overleaf.zip

Compile `paper/main.tex` and `paper/supplement.tex` (pdfLaTeX and BibTeX, for example on Overleaf) as two separate documents.

**Tests.**

    python -m pytest -q tests

## Expected run time

The times below are real compute on a Windows laptop with 6 parallel workers, at a relative MIP gap of 10⁻⁷ and a 30-second limit per solve. Stages 1 to 4 take a few minutes in all. Stage 5 takes about 37 minutes (5,605 solves; median solve 1.5 seconds), run as two jobs of under 60 minutes. Stage 6 takes about 23 minutes and Stage 7 about 7 minutes. That is about 75 minutes from scratch, and no single job runs longer than 60 minutes. With the committed checkpoints in `outputs/checkpoints/`, the stage scripts reuse finished solves, and the paper scripts run in seconds.

## Licence

MIT; see `LICENSE`. The call data are published by the City of New York through NYC Open Data and remain subject to its terms of use.
