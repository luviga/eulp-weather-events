import datetime as dt
import warnings

import pytest

from eulp_weather_events import Settings, SettingsError, _params, from_dict, load
from eulp_weather_events.events import named_events, place_same_dates


def test_named_event_and_defaults():
    s = from_dict({"weather_injection": {"event": "february_2021"}})
    assert s.active and s.window.start == dt.date(2021, 2, 14) and s.window.end == dt.date(2021, 2, 17)
    assert s.gap_fill == "interpolate_then_nearest" and s.placement == "same_dates"


def test_none_is_inactive():
    assert not from_dict({"weather_injection": {"event": "none", "window": None}}).active
    assert not from_dict({"weather_injection": {"event": None}}).active


def test_custom_window():
    s = from_dict({"event": "none", "window": {"start": "2021-01-01", "end": "2021-01-03"},
                   "gap_fill": "interpolate_then_nearest"})
    assert len(s.window.days()) == 3 and s.gap_fill == "interpolate_then_nearest"


def test_unknown_event_name():
    with pytest.raises(SettingsError, match="unknown event name 'feb_2021'"):
        from_dict({"event": "feb_2021"})


@pytest.mark.parametrize("win, msg", [
    ({"start": "2021-02-17", "end": "2021-02-14"}, "before window start"),
    ({"start": "2021-02-30", "end": "2021-03-02"}, "not a date"),
    ({"start": "2021-02-14"}, "exactly the keys start and end"),
    ("2021-02-14 to 2021-02-17", "exactly the keys start and end"),
    ({"start": "2020-01-01", "end": "2021-06-01"}, "same month and day twice"),
])
def test_bad_window(win, msg):
    with pytest.raises(SettingsError, match=msg):
        from_dict({"event": "none", "window": win})


def test_event_and_window_together():
    with pytest.raises(SettingsError, match="not both"):
        from_dict({"event": "february_2021", "window": {"start": "2021-02-14", "end": "2021-02-15"}})


def test_unknown_gap_option():
    with pytest.raises(SettingsError, match="unknown gap_fill option 'linear'"):
        from_dict({"event": "february_2021", "gap_fill": "linear"})


def test_unknown_key_and_placement():
    with pytest.raises(SettingsError, match="unknown settings key"):
        from_dict({"event": "february_2021", "gapfill": "none"})
    with pytest.raises(SettingsError, match="unknown placement"):
        from_dict({"event": "february_2021", "placement": "shift_weekdays"})


def test_load_yaml(tmp_path):
    p = tmp_path / "s.yaml"
    p.write_text("weather_injection:\n  event: ercot_cold_1989\n  gap_fill: none\n", encoding="utf-8")
    s = load(p)
    assert s.window.days() == [dt.date(1989, 12, 24), dt.date(1989, 12, 25), dt.date(1989, 12, 26)]


def test_named_events_complete():
    ev = named_events()
    assert set(ev) == {"february_2021", "december_2022", "august_2023", "ercot_cold_1989", "ercot_heat_2012"}
    assert ev["ercot_heat_2012"].days() == [dt.date(2012, 6, 25), dt.date(2012, 6, 26), dt.date(2012, 6, 27)]


def test_29_february_dropped():
    days = [dt.date(2020, 2, 28), dt.date(2020, 2, 29), dt.date(2020, 3, 1)]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        pairs = place_same_dates(days, 2018)
    assert [b for _, b in pairs] == [dt.date(2018, 2, 28), dt.date(2018, 3, 1)]
    assert any("2020-02-29" in str(x.message) for x in w)


def test_gap_fill_default_is_fill():
    assert from_dict({"event": "february_2021"}).gap_fill == "interpolate_then_nearest"
    assert Settings(None, None).gap_fill == "interpolate_then_nearest"


@pytest.mark.parametrize("v", ["none", None, False])
def test_explicit_none_means_no_fill(v):
    assert from_dict({"event": "february_2021", "gap_fill": v}).gap_fill == "none"


def test_gap_fill_default_row():
    r = _params.table("temperature")["gap_fill_default"]
    assert r["value"] == "interpolate_then_nearest" and r["unit"] == "gap option"
    assert r["source_or_assumption"].startswith("ASSUMPTION:") and "http" in r["source_or_assumption"]
