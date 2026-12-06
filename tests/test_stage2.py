"""Tests for fleet sizing, the replay simulation and travel calibration."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import fleet, simulate, travel  # noqa: E402


def test_proportional_allocation_sums_and_caps():
    a = simulate.proportional_allocation(np.array([10.0, 1.0, 1.0]), 12, 10)
    assert a.sum() == 12 and a.max() <= 10
    b = simulate.proportional_allocation(np.array([3.0, 2.0, 1.0]), 6, 10)
    assert list(b) == [3, 2, 1]


def test_fleet_table_ceil_and_q():
    t = fleet.fleet_table(pd.Series({"p": 60.0}), pd.Series({"p": 66.0}), pd.Series({"p": 10.0}), 50, [0.65])
    # peak workload = 66; fleet = ceil(66 / 0.65) = 102; q = mean workload 60 / 102
    assert t["fleet"].iloc[0] == 102 and np.isclose(t["q"].iloc[0], 60 / 102)
    assert not t["q_cap_binds"].iloc[0]


def _sim(t, z, alloc, osrm, a=0.0, b=2.0, service=10, shifts=None):
    times = np.array([0.0]) if shifts is None else shifts[0]
    targets = np.array([alloc]) if shifts is None else shifts[1]
    return simulate.simulate(np.asarray(t, float), np.asarray(z), np.zeros(len(t), int),
                             osrm, np.array([a]), np.array([b]), service, times, targets)


def test_simulate_closest_idle_and_queue():
    osrm = np.array([[1.0, 5.0], [5.0, 1.0]])       # base 0 near ZIP 0, base 1 near ZIP 1
    res = _sim([0, 1], [1, 0], [1, 0], osrm)
    assert res.travel_min[0] == 10 and res.wait_min[0] == 0   # 2 x 5
    assert np.isclose(res.wait_min[1], 19) and res.travel_min[1] == 2


def test_simulate_offset_applies():
    osrm = np.array([[1.0]])
    res = _sim([0], [0], [1], osrm, a=3.0, b=1.5)
    assert np.isclose(res.travel_min[0], 4.5) and res.osrm_min[0] == 1.0


def test_shift_change_adds_and_removes_ambulances():
    osrm = np.array([[1.0, 5.0], [5.0, 1.0]])
    # Only base 0 on duty until t = 5, then only base 1.
    shifts = (np.array([0.0, 5.0]), np.array([[1, 0], [0, 1]]))
    res = _sim([0, 6], [1, 1], [1, 0], osrm, shifts=shifts)
    assert res.base_idx[0] == 0 and res.base_idx[1] == 1 and res.wait_min[1] == 0


def test_shift_change_retires_busy_ambulance_after_call():
    osrm = np.array([[1.0]])
    shifts = (np.array([0.0, 1.0, 50.0]), np.array([[1], [0], [1]]))
    res = _sim([0, 2], [0, 0], [1], osrm, shifts=shifts)
    # The busy ambulance leaves after its call; call 1 waits for the t = 50 shift.
    assert np.isclose(res.wait_min[1], 48)


def test_fit_travel_recovers_parameters():
    osrm_q = np.array([[2.0, 6.0], [3.0, 9.0]])
    a_true, b_true = 2.5, np.array([1.5, 2.2])
    obs_q = a_true + b_true[:, None] * osrm_q
    a, b, _ = travel.fit_travel(osrm_q, obs_q, (0, 5), (1, 3))
    assert np.isclose(a, a_true) and np.allclose(b, b_true)


def test_peak_hour_calls():
    rates = pd.DataFrame({"zipcode": ["1", "2", "1", "2"], "day_type": ["weekday"] * 4,
                          "hour_of_day": [0, 0, 1, 1], "rate_per_hour": [1.0, 2.0, 4.0, 0.5]})
    per = pd.DataFrame({"day_type": ["weekday"] * 2, "hour_of_day": [0, 1], "period": ["p", "p"]})
    assert fleet.peak_hour_calls(rates, per)["p"] == 4.5


def test_simulation_is_deterministic():
    rng = np.random.default_rng(0)
    osrm = rng.uniform(1, 10, (4, 4))
    t = np.sort(rng.uniform(0, 300, 200))
    z = rng.integers(0, 4, 200)
    r1 = _sim(t, z, [2, 1, 1, 2], osrm)
    r2 = _sim(t, z, [2, 1, 1, 2], osrm)
    assert np.array_equal(r1.travel_min, r2.travel_min) and np.array_equal(r1.base_idx, r2.base_idx)


def test_on_bound():
    assert list(travel.on_bound(np.array([1.0, 1.5, 2.0]), (1, 2))) == [True, False, True]
