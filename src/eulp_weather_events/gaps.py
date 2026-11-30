"""Gap settings for station temperatures in an event window.

none: a missing station hour stays missing; the building keeps its base-year heating and cooling in that hour.
interpolate_then_nearest: runs of missing hours no longer than params temperature.csv gap_interpolate_max_hours are
filled by a straight line between the hours on each side; every hour still missing takes the nearest station that
reports in that hour, shifted by the mean difference between the two stations at the same hour of day over the
gap_offset_days days before the window.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import _params

OPTIONS = ("none", "interpolate_then_nearest")


@dataclass
class GapReport:
    station: str
    hours_in_window: int = 0
    hours_missing_raw: int = 0
    hours_interpolated: int = 0
    hours_from_neighbour: int = 0
    hours_still_missing: int = 0
    neighbours: list = field(default_factory=list)  # dicts: neighbour, hours, offset_mean_f, offsets_by_hour_f


def short_runs(missing: np.ndarray, max_len: int) -> np.ndarray:
    """True for missing hours that sit in a run of at most max_len missing hours with a value on both sides."""
    out = np.zeros_like(missing, dtype=bool)
    n = len(missing)
    k = 0
    while k < n:
        if not missing[k]:
            k += 1
            continue
        j = k
        while j < n and missing[j]:
            j += 1
        if k > 0 and j < n and (j - k) <= max_len:
            out[k:j] = True
        k = j
    return out


def interpolate_short(s: pd.Series, max_len: int) -> tuple[pd.Series, np.ndarray]:
    """Straight-line fill of short inside runs only; longer runs stay missing in full."""
    miss = s.isna().to_numpy()
    ok = short_runs(miss, max_len)
    full = s.interpolate(limit_area="inside")
    out = s.copy()
    out[ok] = full[ok]
    return out, ok


def hour_offsets(own: pd.Series, nb: pd.Series, start, days: int):
    """Mean of own minus neighbour at each hour of day (0 to 23, by the hour-start of the EST label) over the days
    before start, on hours where both report. Returns (dict hour -> offset, mean over all paired hours or None)."""
    a = pd.Timestamp(start) - pd.Timedelta(days=days)
    sel = (own.index > a) & (own.index <= pd.Timestamp(start))
    d = (own[sel] - nb.reindex(own.index)[sel]).dropna()
    if len(d) == 0:
        return {}, None
    hod = (d.index - pd.Timedelta(hours=1)).hour
    return d.groupby(hod).mean().to_dict(), float(d.mean())


def fill(own: pd.Series, window_idx: pd.DatetimeIndex, option: str, neighbours=None, station: str = ""):
    """Temperatures of one station on the window hours (EST hour-end labels) after the gap setting.

    own: the station's hourly series (EST labels) covering the window and, for interpolate_then_nearest, the
    gap_offset_days before it plus a few hours after it. neighbours: list of (station id, series) from nearest to
    farthest, raw values with the same labels. Returns (series on window_idx, GapReport)."""
    if option not in OPTIONS:
        raise ValueError(f"unknown gap_fill option {option!r}; known: {', '.join(OPTIONS)}")
    rep = GapReport(station, hours_in_window=len(window_idx))
    raw_w = own.reindex(window_idx)
    rep.hours_missing_raw = int(raw_w.isna().sum())
    if option == "none" or rep.hours_missing_raw == 0:
        rep.hours_still_missing = rep.hours_missing_raw
        return raw_w, rep
    max_len = _params.integer("temperature", "gap_interpolate_max_hours")
    days = _params.integer("temperature", "gap_offset_days")
    s, ok = interpolate_short(own, max_len)
    w = s.reindex(window_idx).copy()
    rep.hours_interpolated = int(pd.Series(ok, index=own.index).reindex(window_idx).fillna(False).astype(bool).sum())
    start = window_idx[0] - pd.Timedelta(hours=1)
    hod = np.asarray((window_idx - pd.Timedelta(hours=1)).hour)
    for nid, nb in (neighbours or []):
        miss = w.isna().to_numpy()
        if not miss.any():
            break
        offs, mean_off = hour_offsets(own, nb, start, days)
        if mean_off is None:
            continue  # no hour in common before the window: the next neighbour is tried
        v = nb.reindex(window_idx).to_numpy()
        take = miss & np.isfinite(v)
        if not take.any():
            continue
        add = np.array([offs.get(h, mean_off) for h in hod])
        vals = w.to_numpy().copy()
        vals[take] = v[take] + add[take]
        w = pd.Series(vals, index=window_idx)
        used = sorted(set(hod[take]))
        rep.hours_from_neighbour += int(take.sum())
        rep.neighbours.append({"neighbour": nid, "hours": int(take.sum()),
                               "offset_mean_f": float(np.mean(add[take])),
                               "offsets_by_hour_f": {int(h): float(offs.get(h, mean_off)) for h in used}})
    rep.hours_still_missing = int(w.isna().sum())
    return w, rep
