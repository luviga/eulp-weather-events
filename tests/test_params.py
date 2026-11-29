import csv
from importlib import resources

import pytest

from eulp_weather_events import _params, stations
from eulp_weather_events.rules.equipment import retention, retention_params


@pytest.mark.parametrize("name", _params.TABLES)
def test_tables_have_sources(name):
    t = _params.table(name)
    assert t
    for k, r in t.items():
        s = r["source_or_assumption"]
        assert s.strip(), k
        assert ("http" in s) or ("ASSUMPTION" in s) or s.startswith("See ") or "same" in s or "row" in s, k


def test_no_em_dash_in_tables():
    for name in _params.TABLES:
        p = resources.files("eulp_weather_events") / "params" / f"{name}.csv"
        assert chr(0x2014) not in p.read_text(encoding="utf-8")


def test_retention_lines_of_the_decision():
    u1 = retention_params("upgrade_1")
    assert (u1["a"], u1["b"]) == (0.4930, 0.004914)
    assert retention(5.0, **{k: u1[k] for k in ("a", "b", "floor", "cap")}) == pytest.approx(0.51757)
    u2 = retention_params("upgrade_2")
    assert retention(5.0, **{k: u2[k] for k in ("a", "b", "floor", "cap")}) == pytest.approx(0.90)
    assert retention(47.0, **{k: u2[k] for k in ("a", "b", "floor", "cap")}) == pytest.approx(1.0)
    ex = retention_params("existing")
    assert retention(5.0, **{k: ex[k] for k in ("a", "b", "floor", "cap")}) == pytest.approx(0.50)
    assert retention_params("upgrade_4") == u1


def test_station_map_complete():
    coords = stations.station_coords()
    t = _params.table("stations_map")
    counties = [k for k in t if k.startswith("county.")]
    assert len(counties) > 300
    for k in counties:
        assert t[k]["value"] in coords, k


def test_header_is_exact():
    for name in _params.TABLES:
        p = resources.files("eulp_weather_events") / "params" / f"{name}.csv"
        with p.open(encoding="utf-8") as h:
            assert next(csv.reader(h)) == _params.COLUMNS
