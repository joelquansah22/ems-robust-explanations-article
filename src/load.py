"""Read and validate the input files.

Every reader returns a pandas object with ZIP codes as strings. Validation
functions return a list of problem descriptions; an empty list means the check
passed. Nothing in this module writes to the raw data files.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent

FILES = {
    "calls": "brooklyn_2023_2025_clean_calls.csv",
    "rates_train": "rates_train_2023_2024.csv",
    "rates_test": "rates_test_2025.csv",
    "zip_summary": "brooklyn_zip_summary_2023_2025.csv",
    "centroids": "brooklyn_zip_centroids.csv",
    "osrm_time": "brooklyn_osrm_travel_min.csv",
    "osrm_dist": "brooklyn_osrm_distance_km.csv",
    "profile": "brooklyn_2024_hourly_profile.csv",
}


def load_config(path: str | Path = ROOT / "config.yaml") -> dict:
    """Load the project configuration."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def raw_path(key: str, cfg: dict) -> Path:
    """Absolute path of a raw input file."""
    return ROOT / cfg["paths"]["raw_dir"] / FILES[key]


def read_centroids(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(raw_path("centroids", cfg), dtype={"zipcode": str})


def read_zip_summary(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(raw_path("zip_summary", cfg), dtype={"zipcode": str})


def read_rates(cfg: dict, which: str = "train") -> pd.DataFrame:
    """Read a rate table. `which` is 'train' or 'test' (test only from Stage 7)."""
    return pd.read_csv(raw_path(f"rates_{which}", cfg), dtype={"zipcode": str})


def read_matrix(cfg: dict, which: str = "time") -> pd.DataFrame:
    """Read an OSRM matrix as a square DataFrame indexed by from-ZIP and to-ZIP."""
    m = pd.read_csv(raw_path(f"osrm_{which}", cfg), dtype={"from_zip": str})
    m = m.set_index("from_zip")
    m.columns = m.columns.astype(str)
    m.index.name = "from_zip"
    return m


def read_profile(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(raw_path("profile", cfg))


def read_call_zips(cfg: dict) -> pd.Series:
    """Read only the ZIP column of the calls file (cheap ZIP-set check)."""
    return pd.read_csv(raw_path("calls", cfg), usecols=["zipcode"], dtype={"zipcode": str})["zipcode"]


# ---------------------------------------------------------------- validation

def check_zip_set(zips, reference: set[str], name: str) -> list[str]:
    """Check that a collection of ZIPs equals the reference set."""
    got = set(map(str, zips))
    problems = []
    if missing := reference - got:
        problems.append(f"{name}: missing ZIPs {sorted(missing)}")
    if extra := got - reference:
        problems.append(f"{name}: unexpected ZIPs {sorted(extra)}")
    return problems


def check_matrix(m: pd.DataFrame, n: int, name: str) -> list[str]:
    """Check a matrix is n x n, has no missing or negative values and matching labels."""
    problems = []
    if m.shape != (n, n):
        problems.append(f"{name}: shape {m.shape}, expected ({n}, {n})")
    if m.isna().any().any():
        problems.append(f"{name}: {int(m.isna().sum().sum())} missing values")
    if (m.to_numpy(dtype=float) < 0).any():
        problems.append(f"{name}: negative values")
    if list(m.index) != list(m.columns):
        problems.append(f"{name}: row and column ZIP order differ")
    return problems


def check_rates(r: pd.DataFrame, n_zips: int, day_types: list[str], n_hours: int, name: str) -> list[str]:
    """Check a rate table's size, completeness and internal consistency."""
    problems = []
    expected = n_zips * len(day_types) * n_hours
    if len(r) != expected:
        problems.append(f"{name}: {len(r)} rows, expected {expected}")
    if r.duplicated(["zipcode", "day_type", "hour_of_day"]).any():
        problems.append(f"{name}: duplicate zipcode/day_type/hour rows")
    if set(r["day_type"]) != set(day_types):
        problems.append(f"{name}: day types {sorted(set(r['day_type']))}")
    if set(r["hour_of_day"]) != set(range(n_hours)):
        problems.append(f"{name}: hours not 0..{n_hours - 1}")
    if r[["rate_per_hour", "lt_rate_per_hour"]].isna().any().any():
        problems.append(f"{name}: missing rates")
    recomputed = r["calls"] / r["n_hours"]
    if not np.allclose(recomputed, r["rate_per_hour"], atol=1e-3):
        problems.append(f"{name}: rate_per_hour != calls / n_hours")
    if (r["life_threatening"] > r["calls"]).any():
        problems.append(f"{name}: life_threatening exceeds calls")
    return problems


def check_profile(p: pd.DataFrame, n_hours: int, day_types: list[str]) -> list[str]:
    problems = []
    if list(p["h"]) != list(range(n_hours)):
        problems.append("profile: hours are not 0..23 in order")
    for d in day_types:
        if d not in p.columns:
            problems.append(f"profile: missing column {d}")
        elif p[d].isna().any():
            problems.append(f"profile: missing values in {d}")
    return problems
