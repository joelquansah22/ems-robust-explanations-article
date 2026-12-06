import numpy as np
import pandas as pd

from src import scenarios


def _toy():
    rates = pd.DataFrame({"zipcode": ["A", "A", "B", "B"], "day_type": ["weekday"] * 4,
                          "hour_of_day": [9, 10, 9, 10], "rate_per_hour": [2.0, 4.0, 1.0, 1.0],
                          "lt_rate_per_hour": [0.5, 0.5, 0.2, 0.2]})
    periods = pd.DataFrame({"day_type": ["weekday", "weekday"], "hour_of_day": [9, 10], "period": ["p", "p"]})
    return rates, periods


def test_reproducible_and_seeded():
    r, p = _toy()
    a = scenarios.scenario_set(r, p, "p", 3, 4, 7)
    b = scenarios.scenario_set(r, p, "p", 3, 4, 7)
    assert all(a[s].equals(b[s]) for s in a)
    assert not a[0].equals(a[1])


def test_mean_matches_period_rate():
    r, p = _toy()
    sc = scenarios.scenario_set(r, p, "p", 400, 4, 1)
    mean_a = np.mean([s.loc["A", "rate_per_hour"] for s in sc.values()])
    assert abs(mean_a - 3.0) < 0.05          # period mean of 2 and 4
    # 4 weeks x 5 weekdays x 2 hours = 40 hours: sd of the scenario rate is sqrt(3 / 40)
    sd_a = np.std([s.loc["A", "rate_per_hour"] for s in sc.values()])
    assert abs(sd_a - np.sqrt(3 / 40)) < 0.03
