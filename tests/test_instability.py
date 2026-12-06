import math

from src import instability as ins


def test_support_instability():
    assert ins.support_instability(["a", "a", "a"]) == 0.0
    assert ins.support_instability(["a", "b"]) == 1.0
    assert abs(ins.support_instability(["a", "a", "b"]) - 2 / 3) < 1e-12
    assert math.isnan(ins.support_instability(["a"]))


def test_magnitude_cv():
    assert ins.magnitude_cv([1.0, 1.0]) == 0.0
    assert abs(ins.magnitude_cv([1.0, 3.0]) - (2 ** 0.5) / 2) < 1e-12
    assert math.isnan(ins.magnitude_cv([2.0]))


def test_transfer_targets_fixed_and_exclude_self():
    a = ins.pick_transfer_targets(30, 5, ["x", "y"], 1)
    b = ins.pick_transfer_targets(30, 5, ["x", "y"], 1)
    assert a == b
    assert all(s not in t and len(set(t)) == 5 for (_, s), t in a.items())


def test_state_switch_rate():
    assert ins.state_switch_rate(["none", "none"]) == 0.0
    assert abs(ins.state_switch_rate(["none", "zero_change", "nontrivial"]) - 1.0) < 1e-12
