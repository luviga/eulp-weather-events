"""Injection on synthetic building files: event none returns files unchanged; outside the window nothing changes;
inside it the heating and cooling series and their parts change and the totals that hold them move by the same change;
gaps keep base-year values and are counted."""
import numpy as np
import pandas as pd
import pytest

from eulp_weather_events import from_dict, inject_building, inject_folder
from eulp_weather_events.columns import hour_labels
from eulp_weather_events.inject import _intensity_factor

import synth

N = 4
RES_PARTS = list(synth.RES_FILE_COLS.values())
COM_PARTS = list(synth.COM_FILE_COLS.values())


def _eps(f, c):
    return np.finfo(f[c].to_numpy().dtype).eps


def assert_totals_hold_parts(a, z, parts, totals):
    """In every row, each total minus the sum of the parts it holds equals the same difference in the base file, within
    the precision of the column type."""
    for t in totals:
        da = a[t].to_numpy(float) - a[parts].to_numpy(float).sum(1)
        dz = z[t].to_numpy(float) - z[parts].to_numpy(float).sum(1)
        mag = np.abs(z[t].to_numpy(float)) + np.abs(z[parts].to_numpy(float)).sum(1) + np.abs(a[t].to_numpy(float))
        tol = (len(parts) + 2) * max(_eps(a, t), *(_eps(a, c) for c in parts)) * mag
        assert (np.abs(dz - da) <= tol).all(), t


def part_change(a, z, parts):
    return (z[parts].to_numpy(float) - a[parts].to_numpy(float)).sum(1)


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


def test_inject_folder_changes_heating_cooling_and_their_totals_in_window(homes):
    d, base = homes
    s = from_dict({"event": "none", "window": {"start": "2021-02-14", "end": "2021-02-15"}, "gap_fill": "none"})
    out = d / "out_win"
    rep = inject_folder(d / "in", out, "res", s, base, d / "noaa")
    assert rep.changed
    # 5 station hours missing x 4 homes keep base-year values
    assert rep.gap_counts["building_hours_kept_base_year"] == 5 * N
    assert rep.gap_counts["station_hours_missing_raw"] == 5
    weather = RES_PARTS + synth.RES_TOTAL_COLS
    weather += [c + "_intensity" for c in weather]
    for b in base.index:
        a = pd.read_parquet(d / "in" / f"{b}-0.parquet")
        z = pd.read_parquet(out / f"{b}-0.parquet")
        lab = hour_labels(a["timestamp"])
        inside = (lab > pd.Timestamp("2018-02-14 00:00")) & (lab <= pd.Timestamp("2018-02-16 00:00"))
        gap_rows = (lab > pd.Timestamp("2018-02-14 04:00")) & (lab <= pd.Timestamp("2018-02-14 09:00"))
        assert set(synth.RES_TOTAL_COLS) <= set(a.columns)
        for c in a.columns:
            if c in weather:
                pd.testing.assert_series_equal(a.loc[~inside, c], z.loc[~inside, c], check_exact=True)
                pd.testing.assert_series_equal(a.loc[gap_rows, c], z.loc[gap_rows, c])
            else:
                pd.testing.assert_series_equal(a[c], z[c], check_exact=True)  # every other column, every hour
        assert_totals_hold_parts(a, z, RES_PARTS, synth.RES_TOTAL_COLS)  # the totals move with their parts
        tot = "out.electricity.total.energy_consumption"
        assert z.loc[inside & ~gap_rows, tot].sum() > a.loc[inside & ~gap_rows, tot].sum()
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
    moved = [c, c + "_intensity"] + synth.RES_TOTAL_COLS + [t + "_intensity" for t in synth.RES_TOTAL_COLS]
    assert z.drop(columns=moved).equals(f.drop(columns=moved))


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
    for x in [c] + synth.RES_TOTAL_COLS:
        f[x + "_intensity"] = f[x + "_intensity"].astype("double[pyarrow]")  # as in NREL files read by pandas 3
    tot = "out.electricity.total.energy_consumption"
    f[tot] = f[tot].astype(np.float64)
    h = pd.DatetimeIndex(["2018-03-01 05:00"])
    z = inject_building(f, {"heating": pd.Series([8.0], index=h)}, "res")
    assert (z.dtypes == f.dtypes).all()
    assert not z[tot].equals(f[tot])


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


NEW_HOURS = pd.DatetimeIndex(["2018-03-01 05:00", "2018-03-01 06:00", "2018-07-01 15:00"])
RES_NEW = {"heating": pd.Series([8.0, 3.0, 0.0], index=NEW_HOURS),
           "heating_fans_pumps": pd.Series([0.4, 0.2, 0.0], index=NEW_HOURS),
           "cooling": pd.Series([0.0, 0.0, 2.5], index=NEW_HOURS)}


def test_file_without_totals_is_injected_as_before():
    """With no total column the parts are replaced exactly as in a file with totals, and nothing else changes."""
    idx, T, S = synth.res_hourly(1)
    f = synth.res_file(idx, T, S, 0)
    tot = synth.RES_TOTAL_COLS + [t + "_intensity" for t in synth.RES_TOTAL_COLS]
    g = f.drop(columns=tot)
    zg = inject_building(g, RES_NEW, "res")
    zf = inject_building(f, RES_NEW, "res")
    assert list(zg.columns) == list(g.columns)
    pd.testing.assert_frame_equal(zg, zf.drop(columns=tot), check_exact=True)
    changed = [synth.RES_FILE_COLS[p] for p in RES_NEW]
    changed += [c + "_intensity" for c in changed]
    pd.testing.assert_frame_equal(zg.drop(columns=changed), g.drop(columns=changed), check_exact=True)


def test_rows_outside_event_hours_keep_every_total():
    idx, T, S = synth.res_hourly(1)
    f = synth.res_file(idx, T, S, 0)
    z = inject_building(f, RES_NEW, "res")
    lab = hour_labels(f["timestamp"])
    out = ~lab.isin(NEW_HOURS)
    for t in synth.RES_TOTAL_COLS:
        for c in (t, t + "_intensity"):
            pd.testing.assert_series_equal(f.loc[out, c], z.loc[out, c], check_exact=True)
        assert (z.loc[lab == NEW_HOURS[0], t] != f.loc[lab == NEW_HOURS[0], t]).all()  # inside, the totals moved
    pd.testing.assert_frame_equal(f.loc[out], z.loc[out], check_exact=True)


def test_moving_totals_and_twins_move_by_the_change():
    """Each moving total moves by the sum of the part changes, and its intensity twin by that change times the file
    factor the parts use."""
    idx, T, S = synth.res_hourly(1)
    f = synth.res_file(idx, T, S, 0)
    z = inject_building(f, RES_NEW, "res")
    k = _intensity_factor(f)
    ch = part_change(f, z, RES_PARTS)
    assert np.abs(ch).sum() > 1.0
    for t in synth.RES_TOTAL_COLS:
        ti = t + "_intensity"
        d = z[t].to_numpy(float) - f[t].to_numpy(float)
        mag = np.abs(z[t].to_numpy(float)) + np.abs(ch)
        assert (np.abs(d - ch) <= 4 * _eps(f, t) * mag).all(), t
        di = z[ti].to_numpy(float) - f[ti].to_numpy(float)
        magi = np.abs(z[ti].to_numpy(float)) + np.abs(ch * k)
        assert (np.abs(di - ch * k) <= 4 * _eps(f, ti) * magi).all(), ti
    assert_totals_hold_parts(f, z, RES_PARTS, synth.RES_TOTAL_COLS)
    gas = "out.natural_gas.total.energy_consumption"
    for c in (gas, gas + "_intensity", synth.RES_PV):
        pd.testing.assert_series_equal(f[c], z[c], check_exact=True)  # fuel totals and PV do not move


def test_business_file_moves_its_totals():
    idx, T, S = synth.res_hourly(1)
    f = synth.com_file(idx, T)
    h = NEW_HOURS
    new = {"heating": pd.Series([5.0, 4.0, 0.0], index=h), "cooling": pd.Series([0.0, 0.0, 3.0], index=h),
           "heat_rejection": pd.Series([0.0, 0.0, 0.3], index=h), "fans": pd.Series([1.0, 1.0, 1.2], index=h),
           "pumps": pd.Series([0.3, 0.2, 0.1], index=h), "heat_recovery": pd.Series([0.1, 0.1, 0.1], index=h)}
    z = inject_building(f, new, "com")
    assert (z.dtypes == f.dtypes).all()
    lab = hour_labels(f["timestamp"])
    inside = lab.isin(h)
    ch = part_change(f, z, COM_PARTS)
    assert np.abs(ch[inside]).sum() > 1.0
    k = _intensity_factor(f)
    assert k == pytest.approx(1 / synth.COM_SQFT)
    for t in synth.COM_TOTAL_COLS:
        np.testing.assert_allclose(z[t].to_numpy() - f[t].to_numpy(), ch, rtol=0, atol=1e-12)
        np.testing.assert_allclose(z[t + "_intensity"].to_numpy() - f[t + "_intensity"].to_numpy(), ch * k,
                                   rtol=0, atol=1e-15)
    assert_totals_hold_parts(f, z, COM_PARTS, synth.COM_TOTAL_COLS)
    moved = COM_PARTS + synth.COM_TOTAL_COLS
    moved += [c + "_intensity" for c in moved]
    pd.testing.assert_frame_equal(z.drop(columns=moved), f.drop(columns=moved), check_exact=True)
    pd.testing.assert_frame_equal(z.loc[~inside], f.loc[~inside], check_exact=True)
