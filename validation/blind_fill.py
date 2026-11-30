"""Blind test of the gap fill rule on station hours that were reported.

For each named event the script builds the hour index and the candidate stations as temperature.event_temperatures
does: the window's EST hour labels, the gap_offset_days days before it and a few hours after it, and every station of
params/stations_map.csv with a record in the event year.

Test A, the neighbour rule: for every candidate station that reports at least one window hour, every window hour is
set to missing in a copy of its series and filled by gaps.fill with interpolate_then_nearest and the neighbours in the
package's order (stations.by_distance). The filled value is compared with the reported one on every hour the station
did report.

Test B, the straight line: for every candidate station, pairs of hours at window positions 2 and 3, 5 and 6, 8 and 9
and so on (counted from 0) are hidden where the pair and the hour on each side all reported, filled by
gaps.interpolate_short and compared.

Error = filled minus reported, deg F. It needs only NOAA Global Hourly files
(https://www.ncei.noaa.gov/data/global-hourly/access/) and the package.

Usage: python blind_fill.py <config.yaml>. Keys used: noaa_dirs (list of folders holding <year>/<station>.csv) and
out (folder; tables go to <out>/tables).
Outputs: b1f_blind_summary.csv (per event, test and subset), b1f_blind_a_stations.csv, b1f_blind_b_stations.csv,
b1f_blind_a_top10.csv, b1f_blind_a_named.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from eulp_weather_events import _params, gaps, stations
from eulp_weather_events.events import named_events
from eulp_weather_events.stations import StationStore
from eulp_weather_events.temperature import event_hours

# Report settings of this check, not rule values: the base year the hour index is placed on (as in events_run.py),
# the band counted as close, the number of extreme hours per station, the split of the mean usual difference, the
# length of the table of worst stations and the stations reported one by one.
BASE_YEAR = 2018
WITHIN_F = 3.0
EXTREME_HOURS = 12
USUAL_DIFF_SPLIT_F = 3.0
TOP_N = 10
NAMED_STATIONS = ["72264093035", "72261022010", "72261522001", "72252612947"]
FILL = "interpolate_then_nearest"


def read_config(path):
    with open(path, encoding="utf-8") as h:
        c = yaml.safe_load(h)
    out = Path(c["out"])
    (out / "tables").mkdir(parents=True, exist_ok=True)
    return out, [Path(x) for x in c["noaa_dirs"]]


def event_setup(window, store, candidates=None):
    """Hour labels and station series of one window, built as temperature.event_temperatures builds them.

    Returns (idx_ev: window EST hour-end labels, widx: the window plus the hours before it that the home mean reaches
    back to, full_idx: every hour from the gap_offset_days days before the window to the pad after it, with_rec:
    candidate stations with a record in every year of the window, series: station -> series on full_idx)."""
    idx_ev, _ = event_hours(window, BASE_YEAR)
    years = sorted(set((idx_ev - pd.Timedelta(hours=1)).year))
    allst = sorted(stations.station_coords()) if candidates is None else sorted(candidates)
    with_rec = [f for f in allst if all(store.has_record(f, y) for y in years)]
    lag = _params.integer("temperature", "gap_offset_days")
    nh = _params.integer("temperature", "home_mean_hours")
    pad = _params.integer("temperature", "gap_interpolate_max_hours") + 1
    a = idx_ev[0] - pd.Timedelta(days=lag) - pd.Timedelta(hours=nh)
    z = idx_ev[-1] + pd.Timedelta(hours=pad)
    full_idx = pd.date_range(a, z, freq="h")
    widx = pd.DatetimeIndex(full_idx[(full_idx > idx_ev[0] - pd.Timedelta(hours=nh)) & (full_idx <= idx_ev[-1])])
    series = {f: store.est(f, a, z).reindex(full_idx) for f in with_rec}
    return idx_ev, widx, full_idx, with_rec, series


def neighbours_of(f, with_rec, series):
    return [(g, series[g]) for g in stations.by_distance(f, with_rec)]


def errors(filled: pd.Series, reported: pd.Series) -> pd.Series:
    """Filled minus reported on the hours where both have a value."""
    d = filled.reindex(reported.index) - reported
    return d[np.isfinite(d)]


def summary(err) -> dict:
    """Count, mean, mean absolute, RMS, 5th and 95th percentile of errors, and the share within WITHIN_F deg F."""
    e = np.asarray(err, float)
    e = e[np.isfinite(e)]
    if len(e) == 0:
        return {"hours": 0, "mean_f": np.nan, "mae_f": np.nan, "rms_f": np.nan, "p5_f": np.nan, "p95_f": np.nan,
                "share_within_3f": np.nan}
    return {"hours": int(len(e)), "mean_f": float(e.mean()), "mae_f": float(np.abs(e).mean()),
            "rms_f": float(np.sqrt((e ** 2).mean())), "p5_f": float(np.percentile(e, 5)),
            "p95_f": float(np.percentile(e, 95)), "share_within_3f": float((np.abs(e) <= WITHIN_F).mean())}


def test_a_station(f, idx_ev, with_rec, series):
    """Hide every window hour of station f, fill it with the neighbour rule, compare. None if f reports no hour."""
    own = series[f]
    rep_w = own.reindex(idx_ev)
    if rep_w.notna().sum() == 0:
        return None
    masked = own.copy()
    masked[idx_ev] = np.nan
    w, rep = gaps.fill(masked, idx_ev, FILL, neighbours_of(f, with_rec, series), station=f)
    err = errors(w, rep_w)
    nb_hours = sum(n["hours"] for n in rep.neighbours)
    usual = (sum(n["offset_mean_f"] * n["hours"] for n in rep.neighbours) / nb_hours) if nb_hours else np.nan
    main = max(rep.neighbours, key=lambda n: n["hours"]) if rep.neighbours else None
    return {"station": f, "hours_reported": int(rep_w.notna().sum()), "hours_interpolated": rep.hours_interpolated,
            "hours_from_neighbour": rep.hours_from_neighbour, "hours_left_missing": rep.hours_still_missing,
            "neighbours_used": len(rep.neighbours), "main_neighbour": main["neighbour"] if main else "",
            "main_neighbour_hours": main["hours"] if main else 0,
            "main_neighbour_usual_diff_f": main["offset_mean_f"] if main else np.nan,
            "mean_usual_diff_f": usual}, err, rep_w


def test_b_station(f, idx_ev, series):
    """Hide reported pairs at window positions 3k+2 and 3k+3 that have a reported hour on each side, fill, compare."""
    own = series[f]
    full = own.index
    pos0 = full.get_indexer(idx_ev)
    v = own.to_numpy(float)
    hide = []
    for p in range(2, len(idx_ev) - 1, 3):
        i = pos0[p]
        if i + 2 < len(v) and np.isfinite(v[[i - 1, i, i + 1, i + 2]]).all():
            hide += [i, i + 1]
    if not hide:
        return None
    masked = own.copy()
    masked.iloc[hide] = np.nan
    filled, ok = gaps.interpolate_short(masked, _params.integer("temperature", "gap_interpolate_max_hours"))
    if not ok[hide].all():
        raise AssertionError(f"station {f}: a hidden pair was not filled by the straight line")
    err = errors(filled.iloc[hide], own.iloc[hide])
    return {"station": f, "pairs_hidden": len(hide) // 2}, err


def run_event(name, window, store):
    idx_ev, _, _, with_rec, series = event_setup(window, store)
    cold = window.kind == "cold"
    a_rows, b_rows, sums = [], [], []
    pool = {"all": [], "extreme12": [], "usual_diff_le3": [], "usual_diff_gt3": []}
    nst = {k: 0 for k in pool}
    for f in with_rec:
        r = test_a_station(f, idx_ev, with_rec, series)
        if r is None:
            continue
        row, err, rep_w = r
        ext = rep_w[err.index].sort_values(ascending=cold).index[:EXTREME_HOURS]
        row.update({f"all_{k}": v for k, v in summary(err).items()})
        row.update({f"extreme12_{k}": v for k, v in summary(err[ext]).items()})
        a_rows.append({"event": name, **row})
        if len(err) == 0:
            continue
        grp = "usual_diff_le3" if abs(row["mean_usual_diff_f"]) <= USUAL_DIFF_SPLIT_F else "usual_diff_gt3"
        for k, e in (("all", err), ("extreme12", err[ext]), (grp, err)):
            pool[k].append(e.to_numpy())
            nst[k] += 1
    for k, es in pool.items():
        sums.append({"event": name, "test": "A_neighbour", "subset": k, "stations": nst[k],
                     **summary(np.concatenate(es) if es else [])})
    pool_b, nb = [], 0
    for f in with_rec:
        r = test_b_station(f, idx_ev, series)
        if r is None:
            continue
        row, err = r
        b_rows.append({"event": name, **row, **summary(err)})
        pool_b.append(err.to_numpy())
        nb += 1
    sums.append({"event": name, "test": "B_straight_line", "subset": "all", "stations": nb,
                 **summary(np.concatenate(pool_b) if pool_b else [])})
    print(name, "candidates", len(with_rec), "A stations", nst["all"], "B stations", nb, flush=True)
    return a_rows, b_rows, sums


def main(argv):
    if len(argv) < 2:
        raise SystemExit("usage: python blind_fill.py <config.yaml>")
    out, noaa_dirs = read_config(argv[1])
    store = StationStore(noaa_dirs)
    A, B, S = [], [], []
    for name, window in sorted(named_events().items()):
        a, b, s = run_event(name, window, store)
        A += a
        B += b
        S += s
    T = out / "tables"
    A = pd.DataFrame(A)
    pd.DataFrame(S).to_csv(T / "b1f_blind_summary.csv", index=False)
    A.to_csv(T / "b1f_blind_a_stations.csv", index=False)
    pd.DataFrame(B).to_csv(T / "b1f_blind_b_stations.csv", index=False)
    top = A.sort_values("all_rms_f", ascending=False).groupby("event", sort=True).head(TOP_N)
    top.sort_values(["event", "all_rms_f"], ascending=[True, False]).to_csv(T / "b1f_blind_a_top10.csv", index=False)
    A[A.station.isin(NAMED_STATIONS)].to_csv(T / "b1f_blind_a_named.csv", index=False)


if __name__ == "__main__":
    main(sys.argv)
