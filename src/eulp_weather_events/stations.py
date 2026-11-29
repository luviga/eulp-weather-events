"""County to NOAA station map (params/stations_map.csv) and NOAA Global Hourly station files.

Station files are the CSV files of https://www.ncei.noaa.gov/data/global-hourly/access/<year>/<USAF><WBAN>.csv, kept on
disk as <folder>/<year>/<USAF><WBAN>.csv. Several folders may be given; the first that holds a file is used.
"""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import pandas as pd

from . import _params


def county_station(county: str, sector: str) -> str | None:
    """Station id mapped to a county for homes (sector 'res') or businesses ('com'); None when the county is unmapped."""
    row = _params.table("stations_map").get(f"county.{county}.{sector}")
    return row["value"] if row else None


def station_coords() -> dict[str, tuple[float, float]]:
    t = _params.table("stations_map")
    out = {}
    for k, r in t.items():
        if k.startswith("station.") and k.endswith(".lat"):
            fid = k.split(".")[1]
            out[fid] = (float(r["value"]), float(t[f"station.{fid}.lon"]["value"]))
    return out


def central_angle(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Great-circle angle between two points (degrees in, radians out); orders stations by distance."""
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * math.asin(math.sqrt(min(h, 1.0)))


def by_distance(fid: str, candidates) -> list[str]:
    """Candidate station ids ordered from nearest to farthest from station fid (fid itself left out)."""
    c = station_coords()
    if fid not in c:
        raise KeyError(f"station {fid} has no coordinates in params/stations_map.csv")
    return sorted((x for x in candidates if x != fid and x in c), key=lambda x: (central_angle(c[fid], c[x]), x))


def read_global_hourly(path: str | Path) -> pd.Series:
    """Hourly air temperature (deg F) of one NOAA Global Hourly file, indexed by UTC hour.

    Only the routine hourly report types of params temperature.csv noaa.report_types are read; missing values and rejected quality codes are dropped; each report is moved to the
    nearest whole UTC hour and several reports in one hour are averaged."""
    rtypes = _params.text("temperature", "noaa.report_types").split()
    miss = _params.num("temperature", "noaa.missing_value")
    scale = _params.num("temperature", "noaa.scale")
    bad = _params.text("temperature", "noaa.reject_quality_codes").split()
    k, b = _params.num("temperature", "c_to_f_scale"), _params.num("temperature", "c_to_f_offset")
    d = pd.read_csv(path, usecols=["DATE", "REPORT_TYPE", "TMP"], dtype=str)
    d = d[d.REPORT_TYPE.str.strip().isin(rtypes)]
    if len(d) == 0:
        return pd.Series(dtype=float, name="temp_f", index=pd.DatetimeIndex([]))
    v = d.TMP.str.split(",", expand=True)
    t = pd.to_numeric(v[0], errors="coerce")
    ok = t.notna() & (t.abs() != miss) & ~v[1].isin(bad)
    s = pd.DataFrame({"utc": pd.to_datetime(d.DATE[ok]).dt.round("h"), "c": t[ok] / scale})
    out = s.groupby("utc").c.mean() * k + b
    out.name = "temp_f"
    return out


class StationStore:
    """Hourly station series from NOAA Global Hourly files on disk, cached per station and year."""

    def __init__(self, folders):
        if isinstance(folders, (str, Path)):
            folders = [folders]
        self.folders = [Path(f) for f in folders]

    def path(self, fid: str, year: int) -> Path | None:
        for f in self.folders:
            p = f / str(year) / f"{fid}.csv"
            if p.exists():
                return p
        return None

    def year(self, fid: str, year: int) -> pd.Series:
        return _year_cached(tuple(str(f) for f in self.folders), fid, int(year))

    def has_record(self, fid: str, year: int) -> bool:
        s = self.year(fid, year).dropna()
        return bool((s.index.year == year).any())

    def utc(self, fid: str, start, end) -> pd.Series:
        """Hourly series in UTC from start to end (inclusive), NaN where the station reported nothing."""
        idx = pd.date_range(start, end, freq="h")
        parts = [self.year(fid, y) for y in range(idx[0].year, idx[-1].year + 1)]
        parts = [p for p in parts if len(p)]
        s = pd.concat(parts) if parts else pd.Series(dtype=float)
        s = s[~s.index.duplicated()]
        return s.reindex(idx)

    def est(self, fid: str, start_est, end_est) -> pd.Series:
        """Hourly series labelled in EST (UTC moved by params temperature.csv utc_to_est_hours)."""
        off = pd.Timedelta(hours=_params.num("temperature", "utc_to_est_hours"))
        s = self.utc(fid, pd.Timestamp(start_est) - off, pd.Timestamp(end_est) - off)
        s.index = s.index + off
        return s


@lru_cache(maxsize=4096)
def _year_cached(folders: tuple, fid: str, year: int) -> pd.Series:
    for f in folders:
        p = Path(f) / str(year) / f"{fid}.csv"
        if p.exists():
            return read_global_hourly(p)
    return pd.Series(dtype=float, name="temp_f", index=pd.DatetimeIndex([]))
