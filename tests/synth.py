"""Small synthetic inputs for the tests: hourly base-year series with known parameters, building files, NOAA files."""
from __future__ import annotations

import numpy as np
import pandas as pd

from eulp_weather_events.rules.common import how_of

YEAR = 2018
COUNTY = "G4800010"  # mapped to station 72244753903 in params/stations_map.csv (homes and businesses)
STATION = "72244753903"


def hours(year=YEAR):
    return pd.date_range(f"{year}-01-01 01:00", f"{year + 1}-01-01 00:00", freq="h")


def temp(idx, seed=0, mean=68.0, amp=20.0, day=8.0):
    """Outdoor temperature (deg F): season, day cycle and noise."""
    r = np.random.default_rng(seed)
    doy = np.asarray(idx.day_of_year, float)
    hod = np.asarray(idx.hour, float)
    return mean - amp * np.cos(2 * np.pi * (doy - 20) / 365) - day * np.cos(2 * np.pi * (hod - 4) / 24) + r.normal(0, 2, len(idx))


def consts(n, seed=1, base=0.3):
    r = np.random.default_rng(seed)
    return base + 0.2 * r.random((168, n))


def towt_series(idx, T, c, th=None, bh=0.0, tc=None, bc=0.0):
    how = how_of(idx)
    y = c[how]
    if th is not None:
        y = y + bh * np.maximum(th - T, 0)
    if tc is not None:
        y = y + bc * np.maximum(T - tc, 0)
    return y


def res_meta_rows(n, kind="er"):
    """ResStock-like metadata of n homes, indexed by bldg_id."""
    ht = {"er": "Electricity Baseboard", "hp": "Electricity ASHP", "fuel": "Natural Gas Fuel Furnace"}[kind]
    fuel = "Natural Gas" if kind == "fuel" else "Electricity"
    eff = {"er": "Electric Baseboard, 100% Efficiency", "hp": "ASHP, SEER 13, 7.7 HSPF",
           "fuel": "Fuel Furnace, 80% AFUE"}[kind]
    return pd.DataFrame({
        "in.hvac_heating_type_and_fuel": ht, "in.heating_fuel": fuel, "in.hvac_cooling_type": "Central AC",
        "out.params.size_heating_system_primary_k_btu_h": 60.0, "out.params.size_cooling_system_primary_k_btu_h": 36.0,
        "in.hvac_heating_efficiency": eff, "in.heating_setpoint": "68F", "in.cooling_setpoint": "75F",
        "in.county": COUNTY, "in.sqft": np.linspace(1200, 2400, n), "in.vintage": "1980s", "in.usage_level": "Medium",
    }, index=pd.Index(np.arange(100, 100 + n), name="bldg_id"))


def com_meta_rows(n):
    return pd.DataFrame({
        "in.hvac_heat_type": "Electric Resistance", "in.tstat_htg_sp_f..f": 68.0, "in.tstat_clg_sp_f..f": 75.0,
        "in.nhgis_county_gisjoin": COUNTY, "in.sqft": np.linspace(5000, 20000, n), "in.year_built": 1990,
    }, index=pd.Index(np.arange(500, 500 + n), name="bldg_id"))


def res_hourly(n, seed=0, th=55.0, bh=0.15, tc=72.0, bc=0.12, eff=1.0, fan=0.05):
    """Hourly parts of resistance-heated homes with known delivered-load lines; returns idx, T (raw), S."""
    idx = hours()
    T = np.column_stack([temp(idx, seed + k) for k in range(n)])
    T3 = pd.DataFrame(T).rolling(3, min_periods=1).mean().to_numpy()
    dlh = towt_series(idx, T3, consts(n, seed + 1, 0.1), th=th, bh=bh)
    dlc = towt_series(idx, T3, consts(n, seed + 2, 0.1), tc=tc, bc=bc)
    cop_c = 3.0
    S = {"dl_heat": dlh, "dl_cool": dlc, "heating": dlh / eff, "heating_hp_bkup": np.zeros_like(dlh),
         "heating_hp_bkup_fa": np.zeros_like(dlh), "heating_fans_pumps": fan * dlh, "cooling": dlc / cop_c,
         "cooling_fans_pumps": fan * dlc, "ng_bkup": np.zeros_like(dlh), "pr_bkup": np.zeros_like(dlh),
         "fo_bkup": np.zeros_like(dlh)}
    return idx, T, S


RES_FILE_COLS = {"heating": "out.electricity.heating.energy_consumption",
                 "heating_hp_bkup": "out.electricity.heating_hp_bkup.energy_consumption",
                 "heating_hp_bkup_fa": "out.electricity.heating_hp_bkup_fa.energy_consumption",
                 "heating_fans_pumps": "out.electricity.heating_fans_pumps.energy_consumption",
                 "cooling": "out.electricity.cooling.energy_consumption",
                 "cooling_fans_pumps": "out.electricity.cooling_fans_pumps.energy_consumption"}


def res_file(idx, T, S, j, quarter=True):
    """A ResStock-like building file of home j: 15-minute rows (period-ending timestamps) or hourly rows."""
    if quarter:
        ts = pd.date_range(idx[0] - pd.Timedelta(minutes=45), idx[-1], freq="15min")
        lab = ts.ceil("h")
        rep = idx.get_indexer(lab)
        k = 4.0
    else:
        ts, rep, k = idx, np.arange(len(idx)), 1.0
    d = {"timestamp": ts}
    for p, c in RES_FILE_COLS.items():
        d[c] = (S[p][rep, j] / k).astype(np.float32)
        d[c + "_intensity"] = (d[c] / 1500.0).astype(np.float32)
    d["out.load.heating.energy_delivered.kbtu"] = (S["dl_heat"][rep, j] / k / 0.29307107).astype(np.float32)
    d["out.load.cooling.energy_delivered.kbtu"] = (S["dl_cool"][rep, j] / k / 0.29307107).astype(np.float32)
    d["out.outdoor_air_dryblub_temp.c"] = ((T[rep, j] - 32) / 1.8).astype(np.float32)
    d["out.electricity.plug_loads.energy_consumption"] = np.full(len(ts), 0.1, np.float32)
    d["out.electricity.total.energy_consumption"] = sum(d[c] for c in RES_FILE_COLS.values()) + d[
        "out.electricity.plug_loads.energy_consumption"]
    # PV, net, natural gas and site energy columns, so every kind of total of the NREL files is exercised
    hod = np.asarray(ts.hour, float) + np.asarray(ts.minute, float) / 60
    d[RES_PV] = (0.05 / k * np.maximum(np.sin(np.pi * (hod - 6) / 12), 0)).astype(np.float32)
    d["out.electricity.net.energy_consumption"] = d["out.electricity.total.energy_consumption"] - d[RES_PV]
    d["out.natural_gas.hot_water.energy_consumption"] = np.full(len(ts), 0.2 / k, np.float32)
    d["out.natural_gas.total.energy_consumption"] = d["out.natural_gas.hot_water.energy_consumption"].copy()
    d["out.site_energy.total.energy_consumption"] = (d["out.electricity.total.energy_consumption"]
                                                    + d["out.natural_gas.total.energy_consumption"])
    d["out.site_energy.net.energy_consumption"] = d["out.site_energy.total.energy_consumption"] - d[RES_PV]
    for c in RES_TOTAL_COLS + ["out.natural_gas.total.energy_consumption"]:
        d[c + "_intensity"] = (d[c] / 1500.0).astype(np.float32)
    return pd.DataFrame(d)


RES_PV = "out.electricity.pv.energy_consumption"
# totals of a homes file that hold every part of RES_FILE_COLS
RES_TOTAL_COLS = ["out.electricity.total.energy_consumption", "out.electricity.net.energy_consumption",
                  "out.site_energy.total.energy_consumption", "out.site_energy.net.energy_consumption"]

COM_FILE_COLS = {p: f"out.electricity.{p}.energy_consumption"
                 for p in ("heating", "cooling", "heat_rejection", "fans", "pumps", "heat_recovery")}
# totals of a businesses file that hold every part of COM_FILE_COLS
COM_TOTAL_COLS = ["out.electricity.total.energy_consumption", "out.site_energy.total.energy_consumption"]
COM_SQFT = 10000.0


def com_file(idx, T, j=0, quarter=True):
    """A ComStock-like building file of business j (float64 columns, intensity twins after the energy columns)."""
    if quarter:
        ts = pd.date_range(idx[0] - pd.Timedelta(minutes=45), idx[-1], freq="15min")
        rep, k = idx.get_indexer(ts.ceil("h")), 4.0
    else:
        ts, rep, k = idx, np.arange(len(idx)), 1.0
    t = T[rep, j]
    heat = 0.4 * np.maximum(55 - t, 0) / k
    cool = 0.3 * np.maximum(t - 72, 0) / k
    e = {"heating": heat, "cooling": cool, "heat_rejection": 0.1 * cool, "fans": np.full(len(ts), 0.5 / k),
         "pumps": 0.05 * (heat + cool), "heat_recovery": np.full(len(ts), 0.02 / k),
         "interior_lighting": np.full(len(ts), 1.0 / k)}
    d = {"timestamp": ts}
    for p, v in e.items():
        d[f"out.electricity.{p}.energy_consumption"] = v
    d["out.natural_gas.water_systems.energy_consumption"] = np.full(len(ts), 0.3 / k)
    d["out.natural_gas.total.energy_consumption"] = d["out.natural_gas.water_systems.energy_consumption"].copy()
    d["out.electricity.total.energy_consumption"] = sum(e.values())
    d["out.site_energy.total.energy_consumption"] = (d["out.electricity.total.energy_consumption"]
                                                    + d["out.natural_gas.total.energy_consumption"])
    for c in [c for c in d if c != "timestamp"]:
        d[c + "_intensity"] = d[c] / COM_SQFT
    return pd.DataFrame(d)


def noaa_file(path, utc_hours, temps_f):
    """A NOAA Global Hourly CSV with FM-15 reports at the given UTC hours (NaN = no report)."""
    rows = []
    for h, t in zip(utc_hours, temps_f):
        if not np.isfinite(t):
            continue
        c = int(round((t - 32) / 1.8 * 10))
        rows.append({"STATION": STATION, "DATE": h.strftime("%Y-%m-%dT%H:%M:%S"), "REPORT_TYPE": "FM-15",
                     "TMP": f"{c:+05d},1"})
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["STATION", "DATE", "REPORT_TYPE", "TMP"]).to_csv(path, index=False)
