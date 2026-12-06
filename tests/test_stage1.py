"""Tests for loading, validation and period clustering."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import load, periods  # noqa: E402


def test_count_runs_linear_and_circular():
    assert periods.count_runs([0, 1, 2]) == 1
    assert periods.count_runs([0, 1, 5, 6]) == 2
    assert periods.count_runs([0, 1, 22, 23]) == 2
    assert periods.count_runs([0, 1, 22, 23], circular=True) == 1


def test_name_clusters_orders_by_mean():
    calls = np.array([1.0, 1.0, 9.0, 9.0, 5.0])
    labels = np.array([3, 3, 1, 1, 2])
    named = periods.name_clusters(calls, labels, ["night", "shoulder", "peak"])
    assert list(named) == ["night", "night", "peak", "peak", "shoulder"]


def test_cluster_hours_gives_requested_number():
    calls = np.concatenate([np.full(8, 10.0), np.full(8, 50.0), np.full(8, 30.0)])
    labels = periods.cluster_hours(calls, 3)
    assert len(np.unique(labels)) == 3


def test_check_matrix_flags_missing_and_shape():
    m = pd.DataFrame([[1.0, np.nan], [2.0, 0.0]], index=["a", "b"], columns=["a", "b"])
    assert any("missing" in p for p in load.check_matrix(m, 2, "m"))
    assert any("shape" in p for p in load.check_matrix(m, 3, "m"))


def test_check_zip_set():
    assert load.check_zip_set(["1", "2"], {"1", "2"}, "x") == []
    assert load.check_zip_set(["1"], {"1", "2"}, "x")


@pytest.fixture(scope="module")
def cfg():
    return load.load_config()


def test_real_periods_cover_every_hour(cfg):
    per = periods.build_periods(load.read_profile(cfg), cfg)
    assert len(per) == 48
    assert per["period"].notna().all()
    assert set(cfg["main_periods"]) <= set(per["period"])


def test_real_train_rates_valid(cfg):
    r = load.read_rates(cfg, "train")
    assert load.check_rates(r, 38, ["weekday", "weekend"], 24, "train") == []
    assert r["zipcode"].str.len().eq(5).all()


def test_hours_label_wraps_midnight():
    assert periods.hours_label([22, 23, 0, 1, 2]) == "22-2"
    assert periods.hours_label([9, 10, 11]) == "9-11"


def test_cyclic_features_make_23_and_0_neighbours():
    f = periods.hour_features(24, "cyclic")
    d = lambda a, b: np.linalg.norm(f[a] - f[b])
    assert np.isclose(d(23, 0), d(0, 1))


def test_compare_periods():
    old = pd.DataFrame({"day_type": ["w", "w"], "hour_of_day": [0, 1], "period": ["a", "a"]})
    new = pd.DataFrame({"day_type": ["w", "w"], "hour_of_day": [0, 1], "period": ["a", "b"]})
    assert len(periods.compare_periods(old, new)) == 1
