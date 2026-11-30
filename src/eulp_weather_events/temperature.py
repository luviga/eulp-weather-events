"""Temperature forms of the rules and the event temperatures of each building.

Homes use the mean of the same hour and the hours before it (params temperature.csv home_mean_hours); businesses use
the same hour. Base year: homes read the in-file outdoor temperature; businesses read their county weather file, the
row labelled H plus business_county_shift_hours joined to the building hour labelled H. Event: the building's NOAA
station (params stations_map.csv), UTC moved to EST, placed on the base-year days of the same month and day.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import _params, gaps, stations
from .events import Window, place_same_dates


def rule_form(T: np.ndarray, sector: str) -> np.ndarray:
    """Rule temperature from the raw hourly temperature (rows are consecutive hours)."""
    if sector == "res":
        n = _params.integer("temperature", "home_mean_hours")
        return pd.DataFrame(T).rolling(n, min_periods=1).mean().to_numpy()
    return np.asarray(T, float)


def business_base_temperature(county_csv, hours: pd.DatetimeIndex) -> np.ndarray:
    """Base-year business temperature (deg F) for the building hour labels `hours`, from a NREL county weather file
    with columns date_time and 'Dry Bulb Temperature [°C]'."""
    w = pd.read_csv(county_csv)
    k, b = _params.num("temperature", "c_to_f_scale"), _params.num("temperature", "c_to_f_offset")
    s = pd.Series((w["Dry Bulb Temperature [°C]"] * k + b).to_numpy(), index=pd.to_datetime(w["date_time"]))
    shift = pd.Timedelta(hours=_params.num("temperature", "business_county_shift_hours"))
    v = s.reindex(pd.DatetimeIndex(hours) + shift)
    lim = _params.integer("temperature", "business_base_backfill_hours")
    return v.bfill(limit=lim).to_numpy(float)


@dataclass
class EventTemperatures:
    idx_base: pd.DatetimeIndex  # base-year hour labels of the event hours
    idx_event: pd.DatetimeIndex  # the event's own EST hour labels
    raw: np.ndarray  # same-hour station temperature after the gap setting (h x n), NaN = gap
    rule: np.ndarray  # rule temperature form, NaN where raw is NaN
    station_of: list  # station used per building
    stand_in: list  # True where the mapped station had no record and the nearest one stood in
    reports: dict = field(default_factory=dict)  # station id -> GapReport


def event_hours(window: Window, base_year: int):
    """(event labels, base labels) of the window under same_dates placement; hour-end labels, 24 per day."""
    pairs = place_same_dates(window.days(), base_year)
    ev, bs = [], []
    for d_ev, d_b in pairs:
        for h in range(1, 25):
            ev.append(pd.Timestamp(d_ev) + pd.Timedelta(hours=h))
            bs.append(pd.Timestamp(d_b) + pd.Timedelta(hours=h))
    return pd.DatetimeIndex(ev), pd.DatetimeIndex(bs)


def event_temperatures(counties, sector: str, window: Window, base_year: int, store: stations.StationStore,
                       gap_fill: str = "none", candidates=None) -> EventTemperatures:
    """Station temperature of every building (by county) on the event hours, placed on the base year.

    A building whose mapped station has no record in a year of the window takes, for the whole window, the nearest
    station of `candidates` (default: every station of the map) that has one. With interpolate_then_nearest, the
    neighbours of a station are the other candidates with a record, nearest first."""
    idx_ev, idx_b = event_hours(window, base_year)
    years = sorted(set((idx_ev - pd.Timedelta(hours=1)).year))
    allst = sorted(stations.station_coords()) if candidates is None else sorted(candidates)
    with_rec = [f for f in allst if all(store.has_record(f, y) for y in years)]
    lag = _params.integer("temperature", "gap_offset_days")
    nh = _params.integer("temperature", "home_mean_hours")
    pad = _params.integer("temperature", "gap_interpolate_max_hours") + 1
    a = idx_ev[0] - pd.Timedelta(days=lag) - pd.Timedelta(hours=nh)
    z = idx_ev[-1] + pd.Timedelta(hours=pad)
    full_idx = pd.date_range(a, z, freq="h")
    cache = {}

    def ser(f):
        if f not in cache:
            cache[f] = store.est(f, a, z)
        return cache[f]

    use, stand = {}, {}
    for c in sorted(set(counties)):
        f = stations.county_station(c, sector)
        if f is None:
            raise KeyError(f"county {c} has no {sector} station in params/stations_map.csv")
        if f in with_rec:
            use[c], stand[c] = f, False
        else:
            near = stations.by_distance(f, with_rec)
            if not near:
                raise ValueError(f"no station of the map has a record in {years} for county {c}")
            use[c], stand[c] = near[0], True
    # the window plus the hours before it that the home mean reaches back to
    widx = pd.DatetimeIndex(full_idx[(full_idx > idx_ev[0] - pd.Timedelta(hours=nh)) & (full_idx <= idx_ev[-1])])
    raw_of, rule_of, reports = {}, {}, {}
    for f in sorted(set(use.values())):
        own = ser(f).reindex(full_idx)
        nbs = [(g, ser(g).reindex(full_idx)) for g in stations.by_distance(f, with_rec)] if gap_fill != "none" else []
        w, _ = gaps.fill(own, widx, gap_fill, nbs, station=f)
        _, reports[f] = gaps.fill(own, idx_ev, gap_fill, nbs, station=f)  # counts on the window hours only
        raw_of[f] = w.reindex(idx_ev).to_numpy(float)
        rule_of[f] = pd.Series(rule_form(w.to_numpy(float)[:, None], sector)[:, 0], index=widx).reindex(idx_ev).to_numpy(float)
    raw = np.column_stack([raw_of[use[c]] for c in counties])
    rule = np.column_stack([rule_of[use[c]] for c in counties])
    rule = np.where(np.isnan(raw), np.nan, rule)
    return EventTemperatures(idx_b, idx_ev, raw, rule, [use[c] for c in counties], [stand[c] for c in counties],
                             reports)
