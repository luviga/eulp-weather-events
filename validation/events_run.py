"""Acceptance check 2 (step 7.1): inject the recipe set for every named event, with gap_fill none and
interpolate_then_nearest, rules fitted on all of 2018 (one fit per sector and file set, inject_many).

File sets: baseline (homes and businesses upgrade 0); un (homes upgrade 1, businesses upgrade 1); dm (homes upgrade 4,
homes with in.heating_fuel Electricity upgrade 1; businesses upgrade 2).
Outputs (<out>/tables): b1_s7_sums_<sector>_<set>.parquet (weighted hourly sums on the event hours of each event and gap
setting, after injection and in the base-year files), b1_s7_ref_<sector>_<set>.json (2018 maxima of the same weighted
sums in the base-year files), b1_s7_gaps_<sector>_<set>.csv, b1_s7_neighbours_<sector>_<set>.csv,
b1_s7_stations_<sector>_<set>.csv, b1_s7_leak_<sector>_<set>.json.
Usage: python events_run.py <config.yaml> res|com baseline|un|dm
"""
import sys
import time

import numpy as np
import pandas as pd

from eulp_weather_events import columns, from_dict
from eulp_weather_events.events import named_events
from eulp_weather_events.inject import inject_many
from eulp_weather_events.stations import StationStore
from vcommon import Recipe, config, leak_count, write_json

cfg = config()
SECTOR, FSET = sys.argv[2], sys.argv[3]
T = cfg["out"] / "tables"
t0 = time.time()
R = Recipe(cfg, SECTOR, FSET)
S = R.series()
w = R.weights()
EV = sorted(named_events())
GAPS = ["none", "interpolate_then_nearest"]
combos = [(e, g) for e in EV for g in GAPS]
settings = [from_dict({"event": e, "gap_fill": g}) for e, g in combos]
print(SECTOR, FSET, "buildings", len(R.ids), "settings", len(settings), flush=True)
res = inject_many(SECTOR, R.idx, S, R.t_raw(), R.meta, R.counties, settings, StationStore(cfg["noaa_dirs"]), 2018)
P = columns.parts(SECTOR)
base_series = {s: sum(S[p] for p in ps) for s, ps in P.items()}
ref = {}
for s, v in base_series.items():
    tot = v @ w
    ref[f"max_2018_{s}_kw"] = float(tot.max())
    ref[f"hour_2018_{s}_max"] = str(R.idx[int(np.argmax(tot))])
ref["weight_total"] = float(w.sum())
write_json(T / f"b1_s7_ref_{SECTOR}_{FSET}.json", ref)
frames, gaps_rows, nb_rows, st_rows = [], [], [], []
for (e, g), r in zip(combos, res):
    d = pd.DataFrame(index=r.idx_base)
    d.index.name = "hour_base"
    d["event"], d["gap_fill"] = e, g
    d["hour_event"] = r.temps.idx_event
    for s, ps in P.items():
        new = sum(r.new_parts[p] for p in ps)
        pos = R.idx.get_indexer(r.idx_base)
        d[f"{s}_kw"] = new @ w
        d[f"{s}_base_kw"] = base_series[s][pos] @ w
    d["weight_kept_base_year"] = r.kept_base @ w
    d["buildings_kept_base_year"] = r.kept_base.sum(1)
    frames.append(d.reset_index())
    gc = r.gap_counts()
    own = ~np.asarray(r.temps.stand_in)
    gaps_rows.append({"event": e, "gap_fill": g, **gc, "buildings": len(R.ids),
                      "weight_share_own_station": float(w[own].sum() / w.sum()),
                      "weight_share_kept_building_hours": float((r.kept_base * w).sum() / (w.sum() * r.kept_base.shape[0]))})
    for f, rep in r.temps.reports.items():
        for nb in rep.neighbours:
            nb_rows.append({"event": e, "gap_fill": g, "station": f, "neighbour": nb["neighbour"], "hours": nb["hours"],
                            "offset_mean_f": nb["offset_mean_f"],
                            "offsets_by_hour_f": " ".join(f"{h}:{v:.2f}" for h, v in nb["offsets_by_hour_f"].items())})
        st_rows.append({"event": e, "gap_fill": g, "station": f, "hours_in_window": rep.hours_in_window,
                        "hours_missing_raw": rep.hours_missing_raw, "hours_interpolated": rep.hours_interpolated,
                        "hours_from_neighbour": rep.hours_from_neighbour, "hours_still_missing": rep.hours_still_missing,
                        "buildings": int(sum(1 for x in r.temps.station_of if x == f)),
                        "weight": float(sum(w[k] for k, x in enumerate(r.temps.station_of) if x == f)),
                        "stand_in_for_buildings": int(sum(1 for k, x in enumerate(r.temps.station_of)
                                                          if x == f and r.temps.stand_in[k]))})
pd.concat(frames, ignore_index=True).to_parquet(T / f"b1_s7_sums_{SECTOR}_{FSET}.parquet")
pd.DataFrame(gaps_rows).to_csv(T / f"b1_s7_gaps_{SECTOR}_{FSET}.csv", index=False)
pd.DataFrame(nb_rows, columns=["event", "gap_fill", "station", "neighbour", "hours", "offset_mean_f",
                               "offsets_by_hour_f"]).to_csv(T / f"b1_s7_neighbours_{SECTOR}_{FSET}.csv", index=False)
pd.DataFrame(st_rows).to_csv(T / f"b1_s7_stations_{SECTOR}_{FSET}.csv", index=False)
info = res[0].info
for i in info:
    for k in [k for k in i if k.startswith("params_")]:
        i.pop(k)
write_json(T / f"b1_s7_leak_{SECTOR}_{FSET}.json", {"sector": SECTOR, "file_set": FSET, "fits_checked": leak_count(),
                                                    "failures": 0, "classes": info, "seconds": round(time.time() - t0)})
print("done", SECTOR, FSET, leak_count(), f"{time.time() - t0:.0f}s", flush=True)
