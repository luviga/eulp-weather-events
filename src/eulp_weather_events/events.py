"""Named event windows (params/events.csv) and the placement of event days on the base year."""
from __future__ import annotations

import datetime as dt
import warnings
from dataclasses import dataclass

from . import _params


@dataclass(frozen=True)
class Window:
    name: str
    start: dt.date
    end: dt.date
    kind: str | None = None  # cold, heat, or None for a custom window

    def days(self) -> list[dt.date]:
        n = (self.end - self.start).days
        return [self.start + dt.timedelta(days=k) for k in range(n + 1)]


def named_events() -> dict[str, Window]:
    """Every event of params/events.csv, by name."""
    t = _params.table("events")
    names = sorted({k.split(".")[0] for k in t if k.endswith(".start")})
    out = {}
    for n in names:
        out[n] = Window(n, dt.date.fromisoformat(t[f"{n}.start"]["value"]),
                        dt.date.fromisoformat(t[f"{n}.end"]["value"]), t.get(f"{n}.kind", {}).get("value"))
    return out


def place_same_dates(days: list[dt.date], base_year: int) -> list[tuple[dt.date, dt.date]]:
    """Pairs (event day, base-year day with the same month and day). A 29 February has no day in a base year that is
    not a leap year; it is dropped with a warning."""
    pairs = []
    for d in days:
        try:
            pairs.append((d, d.replace(year=base_year)))
        except ValueError:
            warnings.warn(f"event day {d} has no day in base year {base_year} and is dropped (same_dates placement)",
                          stacklevel=2)
    return pairs
