"""Tests for the MEXCLP model."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import model  # noqa: E402

CFG = {"k_cap": 2, "k_cap_step": 2, "k_cap_max": 10, "max_per_base": 5,
       "solver": {"time_limit_s": 10, "mip_gap": 0.001}}


def test_fleet_is_used_and_isolated_zip_gets_unit():
    d = {"A": 1.0, "B": 1.0}
    N = {"A": ["A"], "B": ["B"]}
    sol = model.solve_mexclp(d, N, ["A", "B"], 2, 0.5, 5, 4, 10, 0.001)
    assert sol.status == "Optimal" and sol.x == {"A": 1, "B": 1}


def test_more_demand_gets_more_units():
    d = {"A": 3.0, "B": 1.0}
    N = {"A": ["A"], "B": ["B"]}
    sol = model.solve_mexclp(d, N, ["A", "B"], 4, 0.5, 5, 4, 10, 0.001)
    assert sol.x["A"] > sol.x["B"] and sum(sol.x.values()) == 4


def test_min_alloc_constraint_and_loss():
    d = {"A": 3.0, "B": 1.0}
    N = {"A": ["A"], "B": ["B"]}
    free = model.solve_mexclp(d, N, ["A", "B"], 4, 0.5, 5, 4, 10, 0.001)
    forced = model.solve_mexclp(d, N, ["A", "B"], 4, 0.5, 5, 4, 10, 0.001, min_alloc={"B": free.x["B"] + 1})
    assert forced.x["B"] == free.x["B"] + 1 and forced.objective <= free.objective + 1e-9


def test_k_cap_raised_until_not_binding():
    d = {"A": 1.0}
    N = {"A": ["A"]}
    sol, tried = model.solve_with_k_cap(d, N, ["A"], 5, 0.5, CFG)
    assert not sol.cap_binds() and tried == [2, 4, 6] and sol.k_cap == 6


def test_continuous_y_interpolates_fractional_capacity():
    # One ZIP reached with weight 0.5 from one base holding 3 units: capacity 1.5.
    d = {"A": 1.0}
    N = {"A": {"A": 0.5}}
    q = 0.5
    sol = model.solve_mexclp(d, N, ["A"], 3, q, 5, 4, 10, 1e-7, continuous_y=True)
    # Level 1 full (0.5) plus half of level 2 (0.5 x 0.25) = 0.625
    assert abs(sol.objective - 0.625) < 1e-6 and not sol.cap_binds()


def test_binary_weights_unchanged_without_ordering():
    d = {"A": 3.0, "B": 1.0}
    N = {"A": ["A"], "B": ["B"]}
    sol = model.solve_mexclp(d, N, ["A", "B"], 4, 0.5, 5, 4, 10, 1e-7)
    assert sol.x["A"] > sol.x["B"]
