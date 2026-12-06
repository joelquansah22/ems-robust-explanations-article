"""Stage 1: load and validate all inputs, then build time periods.

Run from the project root:  .venv/Scripts/python scripts/stage1_periods.py
Writes data/processed/periods.csv and outputs/stage1/*.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from src import load, periods  # noqa: E402


def validate(cfg: dict) -> list[str]:
    """Run every input check; return the list of problems found."""
    exp = cfg["expected"]
    n, hours, days = exp["n_zips"], exp["n_hours"], exp["day_types"]
    cent = load.read_centroids(cfg)
    ref = set(cent["zipcode"])
    problems = []
    if len(cent) != n or len(ref) != n:
        problems.append(f"centroids: {len(cent)} rows / {len(ref)} unique ZIPs, expected {n}")

    for which in ("time", "dist"):
        m = load.read_matrix(cfg, which)
        problems += load.check_matrix(m, n, f"osrm_{which}")
        problems += load.check_zip_set(m.index, ref, f"osrm_{which} rows")
        problems += load.check_zip_set(m.columns, ref, f"osrm_{which} columns")

    # The 2025 table is only checked for shape and ZIP coverage here; its values
    # are not used before Stage 7.
    for which in ("train", "test"):
        r = load.read_rates(cfg, which)
        problems += load.check_rates(r, n, days, hours, f"rates_{which}")
        problems += load.check_zip_set(r["zipcode"], ref, f"rates_{which}")

    problems += load.check_zip_set(load.read_zip_summary(cfg)["zipcode"], ref, "zip_summary")
    problems += load.check_zip_set(load.read_call_zips(cfg).unique(), ref, "calls")
    problems += load.check_profile(load.read_profile(cfg), hours, days)
    raw_json = load.ROOT / cfg["paths"]["raw_dir"] / cfg["paths"]["osrm_raw_json"]
    if not raw_json.exists():
        problems.append(f"raw OSRM response not found: {raw_json.name}")
    return problems


def main() -> None:
    cfg = load.load_config()
    out_dir = load.ROOT / cfg["paths"]["outputs_dir"] / "stage1"
    proc_dir = load.ROOT / cfg["paths"]["processed_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    print("== Input validation ==")
    problems = validate(cfg)
    if problems:
        for p in problems:
            print("  FAIL:", p)
        sys.exit("Input validation failed; stopping.")
    print("  All input checks passed (38 ZIPs everywhere, 38x38 OSRM matrices, 1,824-row rate tables).")

    print("\n== Time periods ==")
    per = periods.build_periods(load.read_profile(cfg), cfg)
    per.to_csv(proc_dir / "periods.csv", index=False)

    unassigned = per["period"].isna().sum()
    full = len(per) == cfg["expected"]["n_hours"] * len(cfg["expected"]["day_types"])
    print(f"  Every hour assigned: {full and unassigned == 0} ({len(per)} rows, {unassigned} unassigned)")

    contig = periods.contiguity_report(per, cfg["expected"]["n_hours"])
    rates = periods.period_rates(per, load.read_rates(cfg, "train"))
    table = contig.merge(rates, on="period")
    table.to_csv(out_dir / "periods_table.csv", index=False)
    with pd.option_context("display.width", 200, "display.precision", 2):
        print(table.to_string(index=False))

    split = table[table["blocks_circular"] > 1]
    wrap = table[(table["blocks_linear"] > 1) & (table["blocks_circular"] == 1)]
    if len(wrap):
        print(f"\n  Contiguous only across midnight (23 -> 0): {', '.join(wrap['period'])}")
    if len(split):
        print(f"  NOT contiguous even across midnight: {', '.join(split['period'])}")
    else:
        print("  All periods are contiguous blocks (allowing the midnight wrap).")

    old_path = out_dir / "periods_v1_linear_hour.csv"
    if old_path.exists():
        moved = periods.compare_periods(pd.read_csv(old_path), per)
        moved.to_csv(out_dir / "periods_moved_vs_v1.csv", index=False)
        print(f"\n  Hours that changed period against v1 (linear hour): {len(moved)}")
        if len(moved):
            print(moved.to_string(index=False))

    missing_main = set(cfg["main_periods"]) - set(per["period"])
    print(f"\n  main_periods present: {not missing_main} {sorted(missing_main) if missing_main else ''}")


if __name__ == "__main__":
    main()
