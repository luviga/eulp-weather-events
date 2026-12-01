"""Column names of the NREL building files (ResStock 2024 Release 2, ComStock 2024 Release 1) and the hourly reader.

Rule series (heat, cool, and for businesses fans) are sums of these columns:
  homes heat = heating + heating_hp_bkup + heating_hp_bkup_fa + heating_fans_pumps; cool = cooling + cooling_fans_pumps
  businesses heat = heating; cool = cooling + heat_rejection; fans = fans + pumps + heat_recovery
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import _params

RES_PARTS = {"heat": ["heating", "heating_hp_bkup", "heating_hp_bkup_fa", "heating_fans_pumps"],
             "cool": ["cooling", "cooling_fans_pumps"]}
COM_PARTS = {"heat": ["heating"], "cool": ["cooling", "heat_rejection"], "fans": ["fans", "pumps", "heat_recovery"]}


def parts(sector: str) -> dict[str, list[str]]:
    return RES_PARTS if sector == "res" else COM_PARTS


# Totals that hold the electricity parts, each with the sign of a part's change in the total. In the ResStock 2024
# Release 2 and ComStock 2024 Release 1 files these totals are sums, row by row, that include every electricity end
# use, in kWh like the parts, so no unit factor is needed. The net columns add the parts before PV is taken off.
# Fuel totals (natural gas, propane, fuel oil, district heating and cooling, other fuel) hold no electricity part.
RES_TOTALS = {"out.electricity.total.energy_consumption": 1, "out.electricity.net.energy_consumption": 1,
              "out.site_energy.total.energy_consumption": 1, "out.site_energy.net.energy_consumption": 1}
COM_TOTALS = {"out.electricity.total.energy_consumption": 1, "out.site_energy.total.energy_consumption": 1}


def totals(sector: str) -> dict[str, int]:
    """Total column -> sign of the change of the parts in it."""
    return RES_TOTALS if sector == "res" else COM_TOTALS


def elec(name: str) -> str:
    return f"out.electricity.{name}.energy_consumption"


RES_EXTRA = {"dl_heat": "out.load.heating.energy_delivered.kbtu", "dl_cool": "out.load.cooling.energy_delivered.kbtu",
             "t_out_c": "out.outdoor_air_dryblub_temp.c",
             "ng_bkup": "out.natural_gas.heating_hp_bkup.energy_consumption",
             "pr_bkup": "out.propane.heating_hp_bkup.energy_consumption",
             "fo_bkup": "out.fuel_oil.heating_hp_bkup.energy_consumption"}
MEAN_COLS = {"t_out_c"}
KBTU_COLS = {"dl_heat", "dl_cool"}


def colmap(sector: str) -> dict[str, str]:
    """Logical name -> column of a building file."""
    m = {p: elec(p) for ps in parts(sector).values() for p in ps}
    if sector == "res":
        m.update(RES_EXTRA)
    return m


def hour_labels(ts) -> pd.DatetimeIndex:
    """Hour-end label of each period-ending timestamp (00:15 to 01:00 -> 01:00)."""
    return pd.DatetimeIndex(pd.to_datetime(ts)).ceil("h")


def hourly(frame: pd.DataFrame, sector: str) -> pd.DataFrame:
    """Hourly frame of a building file: energy columns summed to kWh per hour (= mean kW); delivered loads in kBtu
    turned into kWh; outdoor temperature averaged over the hour and given in deg F (column t_out_f)."""
    cmap = colmap(sector)
    lab = hour_labels(frame["timestamp"])
    sel = {k: c for k, c in cmap.items() if c in frame.columns}
    g = frame[list(sel.values())].groupby(lab.values)
    sm, mn = g.sum(), g.mean()
    out = pd.DataFrame(index=pd.DatetimeIndex(sm.index, name="hour"))
    kbtu = _params.num("equipment", "kbtu_to_kwh")
    k, b = _params.num("temperature", "c_to_f_scale"), _params.num("temperature", "c_to_f_offset")
    for name, c in sel.items():
        if name in MEAN_COLS:
            out[name[:-2] + "_f"] = mn[c].to_numpy() * k + b
        elif name in KBTU_COLS:
            out[name] = sm[c].to_numpy() * kbtu
        else:
            out[name] = sm[c].to_numpy()
    for name in cmap:
        if name not in sel and name not in MEAN_COLS:
            out[name] = np.nan if name in ("ng_bkup", "pr_bkup", "fo_bkup") else 0.0
    return out
