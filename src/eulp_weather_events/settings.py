"""Read and check the weather_injection settings block.

    weather_injection:
      event: february_2021          # a name from params/events.csv, or none
      window: null                  # or {start: YYYY-MM-DD, end: YYYY-MM-DD} to use any other window
      placement: same_dates
      temperature_source: noaa_stations
      gap_fill: interpolate_then_nearest   # or none; the default is params temperature.csv gap_fill_default

event none with window null leaves every file unchanged. event none with a window uses that window. A named event
together with a window is refused, because it is not clear which one is meant. Without a gap_fill key the option is
the value of params temperature.csv gap_fill_default; an explicit none, null or false means no fill.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from . import _params
from .events import Window, named_events

PLACEMENTS = ("same_dates",)
SOURCES = ("noaa_stations",)
GAP_OPTIONS = ("none", "interpolate_then_nearest")
KEYS = {"event", "window", "placement", "temperature_source", "gap_fill"}


class SettingsError(ValueError):
    """A settings block that cannot be used, with the reason in plain words."""


def default_gap_fill() -> str:
    """The gap option used when the settings have no gap_fill key (params temperature.csv gap_fill_default)."""
    v = _params.text("temperature", "gap_fill_default")
    if v not in GAP_OPTIONS:
        raise ValueError(f"params/temperature.csv gap_fill_default {v!r} is not one of {', '.join(GAP_OPTIONS)}")
    return v


@dataclass(frozen=True)
class Settings:
    event: str | None
    window: Window | None
    placement: str = "same_dates"
    temperature_source: str = "noaa_stations"
    gap_fill: str = field(default_factory=default_gap_fill)

    @property
    def active(self) -> bool:
        return self.window is not None


def _date(v, what):
    if isinstance(v, dt.datetime):
        return v.date()
    if isinstance(v, dt.date):
        return v
    try:
        return dt.date.fromisoformat(str(v))
    except ValueError:
        raise SettingsError(f"window {what} {v!r} is not a date in the form YYYY-MM-DD") from None


def from_dict(block: dict) -> Settings:
    """Check a settings mapping (the content of weather_injection, or a mapping holding that key)."""
    if not isinstance(block, dict):
        raise SettingsError("the settings must be a mapping with the key weather_injection")
    if "weather_injection" in block:
        block = block["weather_injection"]
        if not isinstance(block, dict):
            raise SettingsError("weather_injection must be a mapping")
    extra = set(block) - KEYS
    if extra:
        raise SettingsError(f"unknown settings key(s): {', '.join(sorted(extra))}; known: {', '.join(sorted(KEYS))}")
    ev = block.get("event", "none")
    ev = "none" if ev is None or ev is False else str(ev)
    placement = str(block.get("placement", "same_dates"))
    if placement not in PLACEMENTS:
        raise SettingsError(f"unknown placement {placement!r}; known: {', '.join(PLACEMENTS)}")
    source = str(block.get("temperature_source", "noaa_stations"))
    if source not in SOURCES:
        raise SettingsError(f"unknown temperature_source {source!r}; known: {', '.join(SOURCES)}")
    gap = block.get("gap_fill", default_gap_fill())
    gap = "none" if gap is None or gap is False else str(gap)
    if gap not in GAP_OPTIONS:
        raise SettingsError(f"unknown gap_fill option {gap!r}; known: {', '.join(GAP_OPTIONS)}")
    win = block.get("window")
    known = named_events()
    if ev != "none" and ev not in known:
        raise SettingsError(f"unknown event name {ev!r}; known: none, {', '.join(sorted(known))}")
    if ev != "none" and win is not None:
        raise SettingsError(f"give either a named event ({ev!r}) or a window, not both")
    window = None
    if ev != "none":
        window = known[ev]
    elif win is not None:
        if not isinstance(win, dict) or set(win) != {"start", "end"}:
            raise SettingsError("window must be null or a mapping with exactly the keys start and end")
        a, b = _date(win["start"], "start"), _date(win["end"], "end")
        if b < a:
            raise SettingsError(f"window end {b} is before window start {a}")
        window = Window(f"window_{a}_{b}", a, b, None)
        md = [(d.month, d.day) for d in window.days()]
        if len(md) != len(set(md)):
            raise SettingsError(f"window from {a} to {b} holds the same month and day twice, so same_dates placement "
                                "would put two event days on one base-year day")
    return Settings(None if ev == "none" else ev, window, placement, source, gap)


def load(path: str | Path) -> Settings:
    """Read a YAML file holding a weather_injection block."""
    with open(path, encoding="utf-8") as h:
        return from_dict(yaml.safe_load(h) or {})
