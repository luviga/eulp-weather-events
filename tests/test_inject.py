"""Injection on synthetic building files: event none returns files unchanged; outside the window nothing changes;
inside it only the heating and cooling series and their parts change; gaps keep base-year values and are counted."""
import numpy as np
import pandas as pd
import pytest

from eulp_weather_events import from_dict, inject_building, inject_folder
from eulp_weather_events.columns import hour_labels

import synth

N = 4


@pytest.fixture(scope="module")
def homes(tmp_path_factory):
    d = tmp_path_factory.mktemp("homes")
    idx, T, S = synth.res_hourly(N)
    base = synth.res_meta_rows(N, "er")
    src = d / "in"
    src.mkdir()
    for j, b in enumerate(base.index):
        f = synth.res_file(idx, T, S, j)
        f.index = pd.Index(np.full(len(f), b), name="bldg_id")  # NREL files carry bldg_id as their index
        f.to_parquet(src / f"{b}-0.parquet")
    # NOAA file of the mapped station: cold days in mid-February 2021, a 5-hour gap on 14 February
    utc = pd.date_range("2020-12-31 00:00", "2022-01-01 00:00", freq="h")
    t = np.full(len(utc), 45.0)
    cold = (utc >= "2021-02-13") & (utc < "2021-02-17")
    t[cold] = 12.0
    gap = (utc >= "2021-02-14 10:00") & (utc < "2021-02-14 15:00")  # UTC; EST labels 05:00 to 09:00
    t[gap] = np.nan
    synth.noaa_file(d / "noaa" / "2021" / f"{synth.STATION}.csv", utc, t)
    return d, base


def test_event_none_returns_files_byte_for_byte(homes):
    d, base = homes
    out = d / "out_none"
    rep = inject_folder(d / "in", out, "res", from_dict({"event": "none"}), base, d / "noaa")
    assert rep.files == N and not rep.changed
    for b in base.index:
        assert (out / f"{b}-0.parquet").read_bytes() == (d / "in" / f"{b}-0.parquet").read_bytes()


def test_inject_folder_changes_only_heating_and_cooling_in_window(homes):
    d, base = homes
    s = from_dict({"event": "none", "window": {"start": "2021-02-14", "end": "2021-02-15"}, "gap_fill": "none"})
    out = d / "out_win"
    rep = inject_folder(d / "in", out, "res", s, base, d / "noaa")
    assert rep.changed
    # 5 station hours missing x 4 homes keep base-year values
    assert rep.gap_counts["building_hours_kept_base_year"] == 5 * N
    assert rep.gap_counts["station_hours_missing_raw"] == 5
    weather = [c for c in synth.RES_FILE_COLS.values()]
    weather += [c + "_intensity" for c in weather]
    for b in base.index:
        a = pd.read_parquet(d / "in" / f"{b}-0.parquet")
        z = pd.read_parquet(out / f"{b}-0.parquet")
        lab = hour_labels(a["timestamp"])
        inside = (lab > pd.Timestamp("2018-02-14 00:00")) & (lab <= pd.Timestamp("2018-02-16 00:00"))
        gap_rows = (lab > pd.Timestamp("2018-02-14 04:00")) & (lab <= pd.Timestamp("2018-02-14 09:00"))
        for c in a.columns:
            if c in weather:
                pd.testing.assert_series_equal(a.loc[~inside, c], z.loc[~inside, c])
                pd.testing.assert_series_equal(a.loc[gap_rows, c], z.loc[gap_rows, c])
            else:
                pd.testing.assert_series_equal(a[c], z[c])  # every other column, every hour
        assert a.index.equals(z.index) and a.index.name == "bldg_id"
        heat_in = z.loc[inside & ~gap_rows, synth.RES_FILE_COLS["heating"]].sum()
        heat_base = a.loc[inside & ~gap_rows, synth.RES_FILE_COLS["heating"]].sum()
        assert heat_in > 1.5 * heat_base  # the 12 deg F event days need far more heat than mild February 2018
        ci = synth.RES_FILE_COLS["heating"]
        np.testing.assert_allclose(z.loc[inside, ci + "_intensity"], z.loc[inside, ci] / 1500.0, rtol=1e-5)


def test_inject_building_spreads_hourly_values():
    idx, T, S = synth.res_hourly(1)
    f = synth.res_file(idx, T, S, 0)
    h = pd.DatetimeIndex(["2018-03-01 05:00", "2018-03-01 06:00"])
    z = inject_building(f, {"heating": pd.Series([8.0, 0.0], index=h)}, "res")
    lab = hour_labels(f["timestamp"])
    c = synth.RES_FILE_COLS["heating"]
    assert z.loc[lab == h[0], c].sum() == pytest.approx(8.0, rel=1e-6)
    assert z.loc[lab == h[1], c].sum() == 0.0
    other = ~lab.isin(h)
    pd.testing.assert_series_equal(f.loc[other, c], z.loc[other, c])
    assert z.drop(columns=[c, c + "_intensity"]).equals(f.drop(columns=[c, c + "_intensity"]))


def test_inject_many_equals_separate_calls(homes):
    from eulp_weather_events import columns, inject_hourly, meta as meta_mod
    from eulp_weather_events.inject import inject_many
    from eulp_weather_events.stations import StationStore
    d, base = homes
    idx, T, S = synth.res_hourly(N)
    m = meta_mod.res_meta(base)
    store = StationStore(d / "noaa")
    s1 = from_dict({"event": "none", "window": {"start": "2021-02-14", "end": "2021-02-14"}, "gap_fill": "none"})
    s2 = from_dict({"event": "none", "window": {"start": "2021-02-15", "end": "2021-02-16"},
                    "gap_fill": "interpolate_then_nearest"})
    both = inject_many("res", idx, S, T, m, [synth.COUNTY] * N, [s1, s2], store)
    for st, r in zip([s1, s2], both):
        one = inject_hourly("res", idx, S, T, m, [synth.COUNTY] * N, st, store)
        for p in columns.parts("res")["heat"]:
            np.testing.assert_allclose(r.new_parts[p], one.new_parts[p], rtol=1e-10, atol=1e-12)


def test_inject_building_keeps_column_types():
    idx, T, S = synth.res_hourly(1)
    f = synth.res_file(idx, T, S, 0)
    c = synth.RES_FILE_COLS["heating"]
    f[c + "_intensity"] = f[c + "_intensity"].astype("double[pyarrow]")  # as in NREL files read by pandas 3
    h = pd.DatetimeIndex(["2018-03-01 05:00"])
    z = inject_building(f, {"heating": pd.Series([8.0], index=h)}, "res")
    assert (z.dtypes == f.dtypes).all()


def test_default_fills_and_explicit_none_keeps_base_year(homes, tmp_path):
    """Default settings fill the 5-hour gap from a neighbour; an explicit none keeps and counts base-year values."""
    import shutil

    from eulp_weather_events import stations

    d, base = homes
    noaa = tmp_path / "noaa"
    shutil.copytree(d / "noaa", noaa)
    nb = stations.by_distance(synth.STATION, stations.station_coords())[0]
    utc = pd.date_range("2020-12-31 00:00", "2022-01-01 00:00", freq="h")
    synth.noaa_file(noaa / "2021" / f"{nb}.csv", utc, np.full(len(utc), 40.0))
    win = {"start": "2021-02-14", "end": "2021-02-15"}
    rep_d = inject_folder(d / "in", tmp_path / "out_default", "res", from_dict({"event": "none", "window": win}),
                          base, noaa)
    assert rep_d.gap_counts["building_hours_kept_base_year"] == 0
    assert rep_d.gap_counts["station_hours_from_neighbour"] == 5
    rep_n = inject_folder(d / "in", tmp_path / "out_none", "res",
                          from_dict({"event": "none", "window": win, "gap_fill": "none"}), base, noaa)
    assert rep_n.gap_counts["building_hours_kept_base_year"] == 5 * N
    c = synth.RES_FILE_COLS["heating"]
    for b in base.index:
        a = pd.read_parquet(d / "in" / f"{b}-0.parquet")
        z = pd.read_parquet(tmp_path / "out_none" / f"{b}-0.parquet")
        lab = hour_labels(a["timestamp"])
        gap_rows = (lab > pd.Timestamp("2018-02-14 04:00")) & (lab <= pd.Timestamp("2018-02-14 09:00"))
        pd.testing.assert_series_equal(a.loc[gap_rows, c], z.loc[gap_rows, c])
