"""Acceptance check 2 (steps 7.2 and 7.3): event values per event, file set and gap setting, and station coverage.

Per event, file set and gap setting: the weighted sum of heating (cold events) or cooling (heat events) of homes, of
businesses and of both, after injection; its peak hour (the event's own EST hour-end label) and value; the ratio to
the 2018 maximum of the same weighted sum in the base-year files of the same buildings; the gap counts. The two gap
settings side by side with their difference in percent.
Station coverage of the two NERC events: stations of the county map with a record in the year, hours present in the
window (before any gap filling), buildings whose own station has no record (nearest station with a record stands in
for the whole window), and the weighted share of buildings on their own station.
Inputs: <out>/tables/b1_s7_*.parquet, *.csv, *.json (events_run.py); the WX1 hourly tables (2018 sums of homes plus
businesses); NOAA station files (noaa_dirs).
Outputs: <out>/tables/b1_s7_events.csv, b1_s7_gap_compare.csv, b1_s7_coverage.csv, b1_s7_coverage_stations.csv.
Usage: python events_summarize.py <config.yaml>
"""
import json

import numpy as np
import pandas as pd

from eulp_weather_events import columns, stations
from eulp_weather_events.events import named_events
from eulp_weather_events.temperature import event_hours
from vcommon import Recipe, config

cfg = config()
T = cfg["out"] / "tables"
EV = named_events()
SETS = ["baseline", "un", "dm"]
rows = []
both_ref = {}
for fs in SETS:
    tot = {}
    for sec in ("res", "com"):
        R = Recipe(cfg, sec, fs)
        w = R.weights()
        for s in ("heat", "cool"):
            v = sum(R.load(p) for p in columns.parts(sec)[s]) @ w
            tot[s] = tot.get(s, 0) + v
    both_ref[fs] = {s: float(v.max()) for s, v in tot.items()}
for fs in SETS:
    sums, ref, gp = {}, {}, {}
    for sec in ("res", "com"):
        f = T / f"b1_s7_sums_{sec}_{fs}.parquet"
        if not f.exists():
            print("missing", sec, fs)
            continue
        sums[sec] = pd.read_parquet(f)
        ref[sec] = json.loads((T / f"b1_s7_ref_{sec}_{fs}.json").read_text(encoding="utf-8"))
        gp[sec] = pd.read_csv(T / f"b1_s7_gaps_{sec}_{fs}.csv")
    if len(sums) < 2:
        continue
    for e, win in EV.items():
        s = "heat" if win.kind == "cold" else "cool"
        for g in ("none", "interpolate_then_nearest"):
            parts = {}
            for sec in ("res", "com"):
                d = sums[sec][(sums[sec].event == e) & (sums[sec].gap_fill == g)].set_index("hour_event")
                parts[sec] = d
            both = parts["res"][f"{s}_kw"] + parts["com"][f"{s}_kw"]
            rec = {"event": e, "file_set": fs, "gap_fill": g, "series": s, "hours": len(both)}
            for name, v, r in (("homes", parts["res"][f"{s}_kw"], ref["res"][f"max_2018_{s}_kw"]),
                               ("businesses", parts["com"][f"{s}_kw"], ref["com"][f"max_2018_{s}_kw"]),
                               ("both", both, both_ref[fs][s])):
                rec[f"{name}_peak_mw"] = v.max() / 1000
                rec[f"{name}_peak_hour"] = v.idxmax()
                rec[f"{name}_max_2018_mw"] = r / 1000
                rec[f"{name}_ratio_to_2018_max"] = v.max() / r
                rec[f"{name}_base_files_peak_mw"] = parts["res" if name == "homes" else "com"][f"{s}_base_kw"].max() / 1000 \
                    if name != "both" else (parts["res"][f"{s}_base_kw"] + parts["com"][f"{s}_base_kw"]).max() / 1000
            for sec, lab in (("res", "homes"), ("com", "businesses")):
                q = gp[sec][(gp[sec].event == e) & (gp[sec].gap_fill == g)].iloc[0]
                for c in ("building_hours", "building_hours_kept_base_year", "station_hours_missing_raw",
                          "station_hours_interpolated", "station_hours_from_neighbour", "buildings_on_stand_in_station",
                          "weight_share_own_station", "weight_share_kept_building_hours"):
                    rec[f"{lab}_{c}"] = q[c]
            rows.append(rec)
E = pd.DataFrame(rows)
E.to_csv(T / "b1_s7_events.csv", index=False)
cmp = []
for (e, fs), g in E.groupby(["event", "file_set"], sort=False):
    a = g[g.gap_fill == "none"].iloc[0]
    b = g[g.gap_fill == "interpolate_then_nearest"].iloc[0]
    for name in ("homes", "businesses", "both"):
        cmp.append({"event": e, "file_set": fs, "sector": name, "series": a.series,
                    "peak_mw_none": a[f"{name}_peak_mw"], "peak_mw_interpolate_then_nearest": b[f"{name}_peak_mw"],
                    "difference_pct": (b[f"{name}_peak_mw"] / a[f"{name}_peak_mw"] - 1) * 100,
                    "ratio_none": a[f"{name}_ratio_to_2018_max"], "ratio_interpolate_then_nearest": b[f"{name}_ratio_to_2018_max"],
                    "peak_hour_none": a[f"{name}_peak_hour"], "peak_hour_interpolate_then_nearest": b[f"{name}_peak_hour"]})
pd.DataFrame(cmp).to_csv(T / "b1_s7_gap_compare.csv", index=False)

# station coverage of the NERC events
store = stations.StationStore(cfg["noaa_dirs"])
allst = sorted(stations.station_coords())
cov, cst = [], []
for e in ("ercot_cold_1989", "ercot_heat_2012"):
    win = EV[e]
    idx_ev, _ = event_hours(win, 2018)
    y = win.start.year
    rec_st = [f for f in allst if store.has_record(f, y)]
    for f in allst:
        s = store.est(f, idx_ev[0], idx_ev[-1]).reindex(idx_ev)
        cst.append({"event": e, "station": f, "has_record_in_year": f in rec_st,
                    "hours_present_in_window": int(s.notna().sum()), "hours_in_window": len(idx_ev),
                    "file_on_disk": store.path(f, y) is not None})
    row = {"event": e, "year": y, "stations_in_map": len(allst), "stations_with_record": len(rec_st),
           "stations_with_all_window_hours": int(sum(1 for r in cst if r["event"] == e and r["hours_present_in_window"] == len(idx_ev)))}
    for sec, lab in (("res", "homes"), ("com", "businesses")):
        q = pd.read_csv(T / f"b1_s7_gaps_{sec}_baseline.csv")
        q = q[(q.event == e) & (q.gap_fill == "none")].iloc[0]
        row[f"{lab}_buildings"] = int(q.buildings)
        row[f"{lab}_on_stand_in_station"] = int(q.buildings_on_stand_in_station)
        row[f"{lab}_weight_share_own_station"] = float(q.weight_share_own_station)
    cov.append(row)
pd.DataFrame(cov).to_csv(T / "b1_s7_coverage.csv", index=False)
pd.DataFrame(cst).to_csv(T / "b1_s7_coverage_stations.csv", index=False)
print(E.round(3).to_string())
print(pd.DataFrame(cmp).round(3).to_string())
print(pd.DataFrame(cov).to_string())
