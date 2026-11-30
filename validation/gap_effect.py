"""Where the gap effect comes from: homes, file set baseline, events february_2021 and december_2022, one fit on all of
2018 through inject_many and both gap settings (none and interpolate_then_nearest).

Heating is the weighted sum over homes of heating + heating_hp_bkup + heating_hp_bkup_fa + heating_fans_pumps. A home
is in a gap at an hour when, with gap_fill none, it keeps its base-year value there (InjectionResult.kept_base).

Outputs (<out>/tables):
  b1f_gap_peaks.csv: the weighted heating peak of each event and gap setting, with its hour.
  b1f_gap_split.csv: at the peak hour with fill and at the peak hour with no fill, homes in a gap and not, with their
    weighted heating under both settings, and the check that the difference of the totals is the sum of the parts.
  b1f_gap_stations.csv: every station at the peak hour with fill: homes, weight share, window hours missing, the
    source of its value at that hour (interpolated or the neighbour used), the usual difference at that hour, the
    filled temperature, and the weighted heating of its homes under both settings. Sorted by what its homes add to the
    difference of the totals.
Usage: python gap_effect.py <config.yaml> (the same file as events_run.py).
"""
import time

import numpy as np
import pandas as pd

from eulp_weather_events import _params, columns, from_dict, gaps
from eulp_weather_events.events import named_events
from eulp_weather_events.inject import inject_many
from eulp_weather_events.stations import StationStore
from blind_fill import event_setup, neighbours_of
from vcommon import Recipe, config

EVENTS = ["february_2021", "december_2022"]
GAPS = ["none", "interpolate_then_nearest"]
FILL = "interpolate_then_nearest"


def source_at(f, h_label, window, store):
    """How station f got its value at event hour h_label under the fill rule, replayed with the package's own
    gaps.fill on the same series and index as temperature.event_temperatures: (source, neighbour, usual difference at
    that hour, value). source is reported, interpolated, neighbour or missing."""
    idx_ev, widx, full_idx, with_rec, series = event_setup(window, store)
    own = series[f]
    if np.isfinite(own.get(h_label, np.nan)):
        return "reported", "", np.nan, float(own[h_label])
    max_len = _params.integer("temperature", "gap_interpolate_max_hours")
    s, ok = gaps.interpolate_short(own, max_len)
    if bool(pd.Series(ok, index=own.index)[h_label]):
        return "interpolated", "", np.nan, float(s[h_label])
    nbs = neighbours_of(f, with_rec, series)
    days = _params.integer("temperature", "gap_offset_days")
    start = widx[0] - pd.Timedelta(hours=1)
    hod = (h_label - pd.Timedelta(hours=1)).hour
    for k in range(1, len(nbs) + 1):
        w, _ = gaps.fill(own, widx, FILL, nbs[:k], station=f)
        if np.isfinite(w[h_label]):
            nid, nb = nbs[k - 1]
            offs, mean_off = gaps.hour_offsets(own, nb, start, days)
            return "neighbour", nid, float(offs.get(hod, mean_off)), float(w[h_label])
    return "missing", "", np.nan, np.nan


def main():
    cfg = config()
    T = cfg["out"] / "tables"
    t0 = time.time()
    R = Recipe(cfg, "res", "baseline")
    S = R.series()
    w = R.weights()
    W = w.sum()
    store = StationStore(cfg["noaa_dirs"])
    combos = [(e, g) for e in EVENTS for g in GAPS]
    settings = [from_dict({"event": e, "gap_fill": g}) for e, g in combos]
    print("res baseline buildings", len(R.ids), "settings", len(settings), flush=True)
    res = dict(zip(combos, inject_many("res", R.idx, S, R.t_raw(), R.meta, R.counties, settings, store, 2018)))
    print("injected", f"{time.time() - t0:.0f}s", flush=True)
    heat = columns.parts("res")["heat"]
    base_heat = sum(S[p] for p in heat)
    peaks, split, st_rows = [], [], []
    for e in EVENTS:
        rn, rf = res[(e, "none")], res[(e, FILL)]
        Hn = sum(rn.new_parts[p] for p in heat)
        Hf = sum(rf.new_parts[p] for p in heat)
        tn, tf = Hn @ w, Hf @ w
        hn, hf = int(np.argmax(tn)), int(np.argmax(tf))
        ev_idx = rn.temps.idx_event
        for g, tot, h in (("none", tn, hn), (FILL, tf, hf)):
            peaks.append({"event": e, "gap_fill": g, "peak_mw": tot[h] / 1000, "hour_event": ev_idx[h],
                          "hour_base": rn.idx_base[h]})
        pos = R.idx.get_indexer(rn.idx_base)
        gap = rn.kept_base
        for at, h in (("peak_with_fill", hf), ("peak_with_no_fill", hn)):
            g = gap[h]
            ng = ~g
            row = {"event": e, "at": at, "hour_event": ev_idx[h], "homes": len(w), "homes_in_gap": int(g.sum()),
                   "weight_share_in_gap": float(w[g].sum() / W),
                   "homes_in_gap_with_fill": int(rf.kept_base[h].sum()),
                   "gap_homes_fill_mw": Hf[h, g] @ w[g] / 1000, "gap_homes_none_mw": Hn[h, g] @ w[g] / 1000,
                   "gap_homes_2018_mw": base_heat[pos[h], g] @ w[g] / 1000,
                   "other_homes_fill_mw": Hf[h, ng] @ w[ng] / 1000, "other_homes_none_mw": Hn[h, ng] @ w[ng] / 1000,
                   "total_fill_mw": tf[h] / 1000, "total_none_mw": tn[h] / 1000}
            row["total_difference_mw"] = row["total_fill_mw"] - row["total_none_mw"]
            row["gap_homes_difference_mw"] = row["gap_homes_fill_mw"] - row["gap_homes_none_mw"]
            row["other_homes_difference_mw"] = row["other_homes_fill_mw"] - row["other_homes_none_mw"]
            row["check_residual_mw"] = (row["total_difference_mw"] - row["gap_homes_difference_mw"]
                                        - row["other_homes_difference_mw"])
            row["gap_homes_none_minus_2018_max_kwh"] = float(np.abs(Hn[h, g] - base_heat[pos[h], g]).max()) if g.any() else 0.0
            split.append(row)
        # stations at the peak hour with fill
        st = np.asarray(rf.temps.station_of)
        d = (Hf[hf] - Hn[hf]) * w
        window = named_events()[e]
        h_label = ev_idx[hf]
        order = sorted(set(st), key=lambda f: -d[st == f].sum())
        for rank, f in enumerate(order, 1):
            m = st == f
            rep = rf.temps.reports[f]
            col = int(np.flatnonzero(m)[0])
            src = source_at(f, h_label, window, store) if rank <= 10 or f == "72264093035" else ("", "", np.nan, np.nan)
            st_rows.append({"event": e, "rank": rank, "station": f, "hour_event": h_label, "homes": int(m.sum()),
                            "homes_in_gap_at_hour": int(gap[hf, m].sum()), "weight_share": float(w[m].sum() / W),
                            "hours_missing_in_window": rep.hours_missing_raw, "source_at_hour": src[0],
                            "neighbour_used": src[1], "usual_difference_f": src[2], "replayed_temp_f": src[3],
                            "filled_temp_f": float(rf.temps.raw[hf, col]), "rule_temp_fill_f": float(rf.temps.rule[hf, col]),
                            "rule_temp_none_f": float(rn.temps.rule[hf, col]),
                            "homes_fill_mw": Hf[hf, m] @ w[m] / 1000, "homes_none_mw": Hn[hf, m] @ w[m] / 1000,
                            "adds_to_difference_mw": float(d[m].sum() / 1000)})
        print(e, "done", f"{time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(peaks).to_csv(T / "b1f_gap_peaks.csv", index=False)
    pd.DataFrame(split).to_csv(T / "b1f_gap_split.csv", index=False)
    pd.DataFrame(st_rows).to_csv(T / "b1f_gap_stations.csv", index=False)
    print("done", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
