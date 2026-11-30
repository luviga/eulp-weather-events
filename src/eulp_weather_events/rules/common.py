"""Shared pieces of the rules: the batch of buildings, calendar helpers and the leak check.

Hour labels are EST hour ends (the hour 00:00 to 01:00 carries the label 01:00), as in the NREL building files.
The 168 hour-of-week constants and the 24 hours of a day are calendar facts, not parameters.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import _params

LEAK = {"fits_checked": 0}


class LeakError(AssertionError):
    """A fit would use load that it must not see."""


def day_of(idx) -> pd.DatetimeIndex:
    """EST date of an hour-end label."""
    return (pd.DatetimeIndex(idx) - pd.Timedelta(hours=1)).normalize()


def how_of(idx) -> np.ndarray:
    """Hour of week, 0 to 167, from Monday 00:00 by the hour start."""
    s = pd.DatetimeIndex(idx) - pd.Timedelta(hours=1)
    return np.asarray(s.day_of_week * 24 + s.hour)


class Batch:
    """Buildings fitted together: idx = base-year hour labels; T = rule temperature (h x n); S = {series: (h x n) kW};
    W = {'heat': bool (h x n), 'cool': bool (h x n)} hours that may enter the fit; meta = one row per building.
    base_year: every fit hour must lie in it. exclude_days: dates no fit hour may lie on (event days, hold-out days)."""

    def __init__(self, idx, T, S, W, meta, base_year: int, exclude_days=()):
        self.idx = pd.DatetimeIndex(idx)
        self.T = np.asarray(T, float)
        self.S = {k: np.asarray(v, float) for k, v in S.items()}
        self.W = W
        self.meta = meta.reset_index(drop=True)
        self.n = self.T.shape[1]
        self.base_year = int(base_year)
        self.exclude_days = pd.DatetimeIndex(pd.to_datetime(list(exclude_days))).normalize()


def check_no_leak(fit: Batch, what: str = "") -> None:
    """Raise LeakError if a fit hour lies outside the base year or on an excluded day; count the fit."""
    fd = day_of(fit.idx)
    years = set(fd.year)
    if years != {fit.base_year}:
        raise LeakError(f"fit {what}: hours outside base year {fit.base_year} (years {sorted(years)})")
    if len(fit.exclude_days) and fd.isin(fit.exclude_days).any():
        bad = sorted(set(fd[fd.isin(fit.exclude_days)].date))
        raise LeakError(f"fit {what}: hours on excluded days {bad[:5]}")
    for k, v in fit.S.items():
        if v.shape[0] != len(fit.idx):
            raise LeakError(f"fit {what}: series {k} has {v.shape[0]} rows for {len(fit.idx)} fit hours")
    LEAK["fits_checked"] += 1


def grid(side: str) -> np.ndarray:
    """Balance temperature search grid on whole deg F (params model.csv)."""
    if side == "h":
        a, b = _params.integer("model", "towt.heat_balance_min_f"), _params.integer("model", "towt.heat_balance_max_f")
    else:
        a, b = _params.integer("model", "towt.cool_balance_min_f"), _params.integer("model", "towt.cool_balance_max_f")
    return np.arange(a, b + 1)


def gmeans(how, Y, W):
    """Weighted hour-of-week means (168 x n) and counts."""
    n = Y.shape[1]
    num = np.zeros((168, n))
    den = np.zeros((168, n))
    np.add.at(num, how, Y * W)
    np.add.at(den, how, W)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.where(den > 0, num / den, np.nan)
    return m, den


def sample_rows(nrows: int, cap: int) -> np.ndarray:
    """Row sample of a forest: all rows up to cap, else cap rows without replacement (seed from params)."""
    if nrows <= cap:
        return np.arange(nrows)
    seed = _params.integer("model", "forest.sample_seed")
    return np.sort(np.random.default_rng(seed).choice(nrows, cap, replace=False))


def forest():
    from sklearn.ensemble import RandomForestRegressor
    return RandomForestRegressor(n_estimators=_params.integer("model", "forest.n_estimators"),
                                 random_state=_params.integer("model", "forest.random_state"),
                                 n_jobs=_params.integer("model", "forest.n_jobs"))


def rows_cap() -> int:
    return _params.integer("model", "forest.rows_cap")
