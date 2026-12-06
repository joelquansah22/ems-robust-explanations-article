"""Values quoted in the paper that no stage writes to a results file, recomputed from the data.

Writes outputs/paper/log_derived_values.csv (quantity, value, source, description), so that
`paper_check.py --trace` can trace every number in the paper to a published file.

Sources:
- The raw NYC Open Data downloads (dataset 76xm-jjuj, Brooklyn, 2023-2025), in --raw-dir
  (default data/raw/, which git ignores). The download came as several API exports with
  overlapping date ranges. There is no record identifier, so overlapping rows are not dropped
  one by one: a file whose date range lies inside another file's range is skipped, and the
  remaining files must not overlap. Raw counts, removals and fringe ZIPs are computed from them.
- brooklyn_2023_2025_clean_calls.csv: the calibration month's calls, and a check that the
  cleaning steps reproduce the clean file year by year.
- brooklyn_zip_centroids.csv: the number of base-zone pairs.

Usage: python scripts/log_derived_values.py [--raw-dir DIR]
The output holds no file paths. Exit code 1 if a check fails (nothing is written then).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import load  # noqa: E402

AREAS = [f"K{i}" for i in range(1, 8)]
YEARS = [2023, 2024, 2025]


def read_raw(raw_dir: Path) -> tuple[pd.DataFrame, int]:
    """The raw download as one table of non-overlapping exports. Returns the table and the number of files used."""
    files = sorted(raw_dir.glob("76xm-jjuj*.csv"))
    if not files:
        raise SystemExit(f"No 76xm-jjuj*.csv files in {raw_dir}")
    parts = []
    for f in files:
        d = pd.read_csv(f, dtype=str)
        d["_t"] = pd.to_datetime(d["incident_datetime"], format="mixed")
        parts.append((d["_t"].min(), d["_t"].max(), d))
    keep = []
    for i, (lo, hi, d) in enumerate(parts):
        inside = any(j != i and lo2 <= lo and hi <= hi2 and (lo2, hi2, len(d2)) != (lo, hi, len(d))
                     for j, (lo2, hi2, d2) in enumerate(parts))
        duplicate_of_earlier = any((lo2, hi2, len(d2)) == (lo, hi, len(d)) for lo2, hi2, d2 in parts[:i])
        if not inside and not duplicate_of_earlier:
            keep.append((lo, hi, d))
    keep.sort(key=lambda p: p[0])
    for (lo1, hi1, _), (lo2, hi2, _) in zip(keep, keep[1:]):
        if lo2 <= hi1:
            raise SystemExit(f"Kept exports overlap: {lo1}..{hi1} and {lo2}..{hi2}")
    raw = pd.concat([d for _, _, d in keep], ignore_index=True)
    return raw, len(keep)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=str(load.ROOT / "data" / "raw"))
    args = ap.parse_args()
    cfg = load.load_config()
    rows = []

    def add(quantity, value, source, description):
        rows.append({"quantity": quantity, "value": value, "source": source, "description": description})

    # ---- raw download and cleaning steps (Section 5) ----
    raw, nfiles = read_raw(Path(args.raw_dir))
    raw = raw[(raw["borough"] == "BROOKLYN") & raw["_t"].dt.year.isin(YEARS)]
    raw["year"] = raw["_t"].dt.year
    src_raw = "NYC Open Data 76xm-jjuj, Brooklyn, 2023-2025 (raw download)"
    add("raw_records_total", len(raw), src_raw, f"records in the download ({nfiles} non-overlapping exports)")
    for y in YEARS:
        add(f"raw_records_{y}", int((raw["year"] == y).sum()), src_raw, f"records in {y}")
    dups = int(raw.drop(columns="_t").duplicated().sum())
    add("raw_duplicate_rows", dups, src_raw, "rows identical in every column")

    step1 = raw[raw["incident_dispatch_area"].isin(AREAS)]
    add("removed_dispatch_area", len(raw) - len(step1), src_raw, "dispatch area not K1-K7")
    zip_ok = step1["zipcode"].notna() & (step1["zipcode"].str.strip() != "")
    step2 = step1[zip_ok].copy()
    add("removed_missing_zip", len(step1) - len(step2), src_raw, "no ZIP code")
    step2["zipcode"] = step2["zipcode"].str.strip().str.replace(r"\.0$", "", regex=True)
    per_year = step2.groupby(["zipcode", "year"]).size().unstack(fill_value=0).reindex(columns=YEARS, fill_value=0)
    fringe = sorted(per_year.index[(per_year < 100).any(axis=1)])
    step3 = step2[~step2["zipcode"].isin(fringe)]
    add("removed_fringe_zip_calls", len(step2) - len(step3), src_raw, "calls in ZIPs with fewer than 100 calls in a year")
    add("fringe_zip_count", len(fringe), src_raw, "ZIPs removed")
    for z in fringe:
        add(f"fringe_zip_{z}", int(z), src_raw, f"removed ZIP; calls per year {per_year.loc[z].tolist()}")
    add("clean_records_total", len(step3), src_raw, "after the three cleaning steps")
    add("clean_zip_count", step3["zipcode"].nunique(), src_raw, "ZIP code areas after cleaning")
    for y in YEARS:
        add(f"clean_records_{y}", int((step3["year"] == y).sum()), src_raw, f"clean records in {y}")

    # ---- check against the clean call file used by the analysis ----
    clean = pd.read_csv(load.raw_path("calls", cfg), usecols=["incident_datetime", "year", "zipcode"],
                        dtype={"zipcode": str})
    ok = len(clean) == len(step3) and all(int((clean["year"] == y).sum()) == int((step3["year"] == y).sum())
                                          for y in YEARS)
    if not ok:
        print("FAIL: cleaning steps do not reproduce brooklyn_2023_2025_clean_calls.csv year by year")
        return 1

    # ---- calibration month (Section 3.5) ----
    month = cfg["calibration"]["month"]
    t = pd.to_datetime(clean["incident_datetime"], format="mixed")
    start = pd.Timestamp(month + "-01")
    end = start + pd.offsets.MonthBegin(1)
    add("calibration_month_calls", int(((t >= start) & (t < end)).sum()), "brooklyn_2023_2025_clean_calls.csv",
        f"clean calls in the calibration month {month} (scored calls; warm-up excluded)")

    # ---- model size (Section 3.3) ----
    n = len(load.read_centroids(cfg))
    add("base_zone_pairs", n * n, "brooklyn_zip_centroids.csv", f"{n} bases x {n} demand zones")

    out = load.ROOT / "outputs" / "paper"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "log_derived_values.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print("wrote", out / "log_derived_values.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
