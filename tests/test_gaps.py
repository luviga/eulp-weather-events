"""Gap settings: short gaps interpolated, long gaps from the neighbour with its offset, none keeps and counts."""
import numpy as np
import pandas as pd

from eulp_weather_events import gaps


def _series():
    idx = pd.date_range("2021-01-01 01:00", "2021-02-18 00:00", freq="h")
    hod = np.asarray((idx - pd.Timedelta(hours=1)).hour, float)
    own = pd.Series(40 + 10 * np.sin(2 * np.pi * hod / 24) + 0.01 * np.arange(len(idx)), index=idx)
    # neighbour: colder by an offset that depends on the hour of day
    off = 3.0 + 0.1 * hod
    nb = own - off
    return idx, own, nb, off


WIN = pd.date_range("2021-02-14 01:00", "2021-02-16 00:00", freq="h")


def test_two_hour_gap_interpolated():
    idx, own, nb, _ = _series()
    s = own.copy()
    gap = WIN[5:7]
    s[gap] = np.nan
    w, rep = gaps.fill(s, WIN, "interpolate_then_nearest", [("nb", nb)])
    a, b = s[WIN[4]], s[WIN[7]]
    np.testing.assert_allclose(w[gap].to_numpy(), [a + (b - a) / 3, a + 2 * (b - a) / 3])
    assert rep.hours_interpolated == 2 and rep.hours_from_neighbour == 0 and rep.hours_still_missing == 0


def test_six_hour_gap_from_neighbour_with_offset():
    idx, own, nb, off = _series()
    s = own.copy()
    gap = WIN[10:16]
    s[gap] = np.nan
    w, rep = gaps.fill(s, WIN, "interpolate_then_nearest", [("far", nb * np.nan), ("nb", nb)])
    # offset = mean of own minus neighbour at the same hour of day over the 30 days before the window = off
    np.testing.assert_allclose(w[gap].to_numpy(), own[gap].to_numpy(), atol=1e-9)
    assert rep.hours_interpolated == 0 and rep.hours_from_neighbour == 6 and rep.hours_still_missing == 0
    assert rep.neighbours[0]["neighbour"] == "nb"
    hod = (gap - pd.Timedelta(hours=1)).hour
    for h in hod:
        np.testing.assert_allclose(rep.neighbours[0]["offsets_by_hour_f"][int(h)], 3.0 + 0.1 * h, atol=1e-9)


def test_offset_uses_only_the_30_days_before():
    idx, own, nb, _ = _series()
    nb2 = nb.copy()
    early = nb2.index < pd.Timestamp("2021-01-15")  # more than 30 days before 14 February
    nb2[early] = nb2[early] - 100  # would spoil the offset if those days were used
    s = own.copy()
    s[WIN[10:16]] = np.nan
    w, _ = gaps.fill(s, WIN, "interpolate_then_nearest", [("nb", nb2)])
    np.testing.assert_allclose(w[WIN[10:16]].to_numpy(), own[WIN[10:16]].to_numpy(), atol=1e-9)


def test_none_keeps_gaps_and_counts():
    idx, own, nb, _ = _series()
    s = own.copy()
    s[WIN[5:7]] = np.nan
    s[WIN[10:16]] = np.nan
    w, rep = gaps.fill(s, WIN, "none", [("nb", nb)])
    assert int(w.isna().sum()) == 8 and rep.hours_missing_raw == 8 and rep.hours_still_missing == 8
    assert rep.hours_interpolated == 0 and rep.hours_from_neighbour == 0


def test_short_runs_only_inside():
    m = np.array([True, False, True, True, False, True, True, True, False, True])
    np.testing.assert_array_equal(gaps.short_runs(m, 2),
                                  [False, False, True, True, False, False, False, False, False, False])
