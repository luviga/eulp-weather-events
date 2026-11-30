"""No event-day load enters any fit: the leak assertion fires on crafted leaks, in every rule."""
import numpy as np
import pandas as pd
import pytest

from eulp_weather_events import meta as meta_mod
from eulp_weather_events.rules import LEAK, Batch, LeakError, rule_b, rule_c, rule_d4, rule_e

import synth


def _batch(idx, n=2, exclude=()):
    T = np.column_stack([synth.temp(idx, k) for k in range(n)])
    m = meta_mod.res_meta(synth.res_meta_rows(n, "er")).reset_index(drop=True)
    m["sp_heat_f"], m["sp_cool_f"] = 68.0, 75.0
    S = {k: np.ones((len(idx), n)) for k in ["heat", "cool", "fans", "dl_heat", "dl_cool", "heating", "heating_hp_bkup",
                                              "heating_hp_bkup_fa", "heating_fans_pumps", "cooling",
                                              "cooling_fans_pumps", "fuel_bkup"]}
    W = {"heat": np.ones((len(idx), n), bool), "cool": np.ones((len(idx), n), bool)}
    return Batch(idx, T, S, W, m, 2018, exclude), T


CALLS = {
    "B": lambda f, T: rule_b(f, f.idx[:3], T[:3], "com"),
    "C": lambda f, T: rule_c(f, f.idx[:3], T[:3]),
    "D4": lambda f, T: rule_d4(f, f.idx[:3], T[:3], []),
    "E": lambda f, T: rule_e(f, {"heat": f.S["heat"], "cool": f.S["cool"]}, {"heat": f.S["heat"][:3],
                                                                           "cool": f.S["cool"][:3]}, f.idx[:3], T[:3], []),
}


@pytest.mark.parametrize("rule", list(CALLS))
def test_event_year_hours_in_a_fit_fire(rule):
    idx = synth.hours().append(pd.date_range("2021-02-15 01:00", periods=24, freq="h"))  # event-day rows appended
    fit, T = _batch(idx)
    with pytest.raises(LeakError, match="outside base year"):
        CALLS[rule](fit, T)


@pytest.mark.parametrize("rule", list(CALLS))
def test_excluded_days_in_a_fit_fire(rule):
    idx = synth.hours()
    fit, T = _batch(idx, exclude=["2018-01-17"])  # a hold-out date left in the fit hours
    with pytest.raises(LeakError, match="excluded days"):
        CALLS[rule](fit, T)


def test_clean_fit_is_counted():
    idx = synth.hours()
    keep = ~((idx - pd.Timedelta(hours=1)).normalize() == pd.Timestamp("2018-01-17"))
    fit, T = _batch(idx[keep], exclude=["2018-01-17"])
    n0 = LEAK["fits_checked"]
    CALLS["B"](fit, T)
    assert LEAK["fits_checked"] == n0 + 1
