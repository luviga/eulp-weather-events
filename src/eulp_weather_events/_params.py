"""Read the parameter tables in params/.

Every number the rules use lives in a table with columns name, value, unit, source_or_assumption. Code asks for a value
by table and name and never holds such a number itself.
"""
from __future__ import annotations

import csv
from functools import lru_cache
from importlib import resources

TABLES = ("events", "retention", "equipment", "model", "temperature", "stations_map")
COLUMNS = ["name", "value", "unit", "source_or_assumption"]


@lru_cache(maxsize=None)
def table(name: str) -> dict[str, dict[str, str]]:
    """Rows of params/<name>.csv keyed by the name column."""
    if name not in TABLES:
        raise KeyError(f"unknown parameter table {name!r}; known: {', '.join(TABLES)}")
    path = resources.files("eulp_weather_events") / "params" / f"{name}.csv"
    with path.open("r", encoding="utf-8", newline="") as h:
        reader = csv.DictReader(h)
        if reader.fieldnames != COLUMNS:
            raise ValueError(f"params/{name}.csv must have columns {COLUMNS}, found {reader.fieldnames}")
        rows = {}
        for r in reader:
            if r["name"] in rows:
                raise ValueError(f"params/{name}.csv repeats the name {r['name']!r}")
            if not r["source_or_assumption"].strip():
                raise ValueError(f"params/{name}.csv row {r['name']!r} has no source or ASSUMPTION")
            rows[r["name"]] = r
    return rows


def text(tab: str, name: str) -> str:
    try:
        return table(tab)[name]["value"]
    except KeyError:
        raise KeyError(f"params/{tab}.csv has no row {name!r}") from None


def num(tab: str, name: str) -> float:
    return float(text(tab, name))


def integer(tab: str, name: str) -> int:
    v = num(tab, name)
    if v != int(v):
        raise ValueError(f"params/{tab}.csv row {name!r} must be a whole number, found {v}")
    return int(v)
