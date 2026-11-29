"""Download the NOAA Global Hourly station-year files that the named events need and that are not on disk yet.

Stations: every station of params/stations_map.csv. Years: the years of the named events (params/events.csv). A file
already present in any folder of noaa_dirs is skipped. Source: https://www.ncei.noaa.gov/data/global-hourly/access/,
which answers every file request with 301 Moved Permanently to NOAA's open-data copy
https://noaa-global-hourly-pds.s3.amazonaws.com/; files are fetched from that copy, <year>/<station>.csv.
Each request is logged (url, path, bytes, HTTP status, UTC time) to <out>/tables/b1_downloads_log.csv. A station-year
that NOAA does not publish answers 404 and is logged as such.
Usage: python fetch_noaa.py <config.yaml>
"""
import csv
import datetime as dt
from concurrent.futures import ThreadPoolExecutor

import requests

from eulp_weather_events import events, stations
from vcommon import config

NCEI = "https://www.ncei.noaa.gov/data/global-hourly/access"
BASE = "https://noaa-global-hourly-pds.s3.amazonaws.com"
cfg = config()
LOG = cfg["out"] / "tables" / "b1_downloads_log.csv"
dest_root = cfg["noaa_download_dir"]
years = sorted({y for w in events.named_events().values() for y in range(w.start.year, w.end.year + 1)})
fids = sorted(stations.station_coords())


def on_disk(fid, y):
    return any((d / str(y) / f"{fid}.csv").exists() for d in cfg["noaa_dirs"])


def get(job):
    fid, y = job
    url = f"{BASE}/{y}/{fid}.csv"
    dest = dest_root / str(y) / f"{fid}.csv"
    status, n = "", 0
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=300, headers={"User-Agent": "research-client/1.0"}, allow_redirects=False)
            status = r.status_code
            if r.status_code == 200:
                if r.content[:200].lstrip().lower().startswith((b"<!doctype html", b"<html")):
                    status = "HTML_NOT_DATA"
                    break
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_suffix(".part")
                tmp.write_bytes(r.content)
                tmp.replace(dest)
                n = len(r.content)
            break
        except requests.RequestException as e:
            status = f"ERROR {type(e).__name__}"
    return [url, str(dest) if n else "", n, status, dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")]


jobs = [(f, y) for y in years for f in fids if not on_disk(f, y)]
print("years", years, "stations", len(fids), "to fetch", len(jobs), flush=True)
new = not LOG.exists()
with LOG.open("a", newline="", encoding="utf-8") as h, ThreadPoolExecutor(max_workers=4) as pool:
    w = csv.writer(h)
    if new:
        w.writerow(["url", "path", "bytes", "status", "retrieved_utc"])
    for row in pool.map(get, jobs):
        w.writerow(row)
        h.flush()
        print(row[0], row[3], row[2], flush=True)
print("done", flush=True)
