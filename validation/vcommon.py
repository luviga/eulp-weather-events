"""Shared helpers of the validation scripts (acceptance checks of steps 6 and 7).

Every path comes from a YAML file given as the first argument, for example (values are placeholders):

    out: <folder for tables, charts and logs>
    wx1_tables: <tables folder of the WX1 measuring job>
    wx2_tables: <tables folder of the WX2 measuring job>
    scout_tables: <tables folder of the scout job>
    res_meta: <ResStock 2024 Release 2 Texas baseline metadata CSV>
    com_meta: <ComStock 2024 Release 1 Texas baseline metadata CSV>
    res_upgrade_meta_dir: <folder with TX_upgrade0<u>_metadata_and_annual_results.parquet>
    noaa_dirs: [<folder with <year>/<station>.csv>, ...]
    noaa_download_dir: <folder for NOAA files downloaded by fetch_noaa.py>

The recipe set is the scout's 2,349 homes and 592 businesses, with hourly series extracted once by the WX1 job (one
parquet per sector, upgrade and variable; one column per building; 8,760 EST hour-end labels of 2018).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from eulp_weather_events import _params
from eulp_weather_events import meta as meta_mod
from eulp_weather_events import rules as rules_mod

RES_VARS = ["heating", "heating_hp_bkup", "heating_hp_bkup_fa", "heating_fans_pumps", "cooling", "cooling_fans_pumps",
            "dl_heat", "dl_cool", "ng_bkup", "pr_bkup", "fo_bkup"]
COM_VARS = ["heating", "cooling", "heat_rejection", "fans", "pumps", "heat_recovery"]


def config():
    if len(sys.argv) < 2:
        raise SystemExit("usage: python <script> <config.yaml> [arguments]")
    with open(sys.argv[1], encoding="utf-8") as h:
        c = yaml.safe_load(h)
    for k, v in list(c.items()):
        if isinstance(v, str):
            c[k] = Path(v)
        elif isinstance(v, list):
            c[k] = [Path(x) for x in v]
    (c["out"] / "tables").mkdir(parents=True, exist_ok=True)
    return c


class Recipe:
    """Recipe buildings of one sector and file set, with metadata and loaders of the WX1 hourly tables."""

    def __init__(self, cfg, sector, fset, holdout_applicable=False):
        self.cfg, self.sector, self.fset = cfg, sector, fset
        H = cfg["wx1_tables"] / "hourly"
        self.H = H
        rb = pd.read_csv(cfg["scout_tables"] / "s2_recipe_buildings.csv", keep_default_na=False)
        ids = sorted(rb[rb.sector == sector].bldg_id.astype(int).unique())
        if sector == "res":
            base = pd.read_csv(cfg["res_meta"], keep_default_na=False, low_memory=False).set_index("bldg_id").loc[ids]
            ups = {u: pd.read_parquet(cfg["res_upgrade_meta_dir"] / f"TX_upgrade0{u}_metadata_and_annual_results.parquet")
                   for u in (1, 2, 4)}
            if fset in ("dm",):
                uof = pd.Series(np.where(base["in.heating_fuel"].astype(str) == "Electricity", 1, 4), index=base.index)
            else:
                u = {"baseline": 0, "un": 1}.get(fset, None)
                u = int(fset[1]) if u is None else u
                if u and holdout_applicable:  # hold-out file sets u1, u2, u4: homes the upgrade applies to
                    ap = ups[u].applicability.reindex(ids).fillna(False).astype(bool)
                    ids = [b for b in ids if ap[b]]
                    base = base.loc[ids]
                uof = pd.Series(u, index=base.index)
            self.meta = meta_mod.res_meta(base, ups, uof)
            self.counties = base["in.county"].astype(str).tolist()
        else:
            base = pd.read_csv(cfg["com_meta"], keep_default_na=False, low_memory=False).set_index("bldg_id").loc[ids]
            u = {"baseline": 0, "un": 1, "dm": 2}.get(fset, None)
            u = int(fset[1]) if u is None else u
            uof = pd.Series(u, index=base.index)
            self.meta = meta_mod.com_meta(base)
            self.counties = base["in.nhgis_county_gisjoin"].astype(str).tolist()
        self.base = base
        self.uof = uof
        self.ids = [str(b) for b in base.index]
        self.meta.index = self.ids
        self.idx = pd.read_parquet(H / f"{sector}_u{int(uof.iloc[0])}_heating.parquet", columns=[]).index

    def load(self, var):
        out = {}
        for u in sorted(set(self.uof)):
            cols = [str(b) for b in self.uof.index[self.uof == u]]
            out.update(pd.read_parquet(self.H / f"{self.sector}_u{u}_{var}.parquet", columns=cols).to_dict("series"))
        return pd.DataFrame(out)[self.ids].to_numpy(float)

    def series(self):
        return {v: self.load(v) for v in (RES_VARS if self.sector == "res" else COM_VARS)}

    def t_raw(self):
        if self.sector == "res":
            return self.load("t_out_f")
        lim = _params.integer("temperature", "business_base_backfill_hours")
        return pd.read_parquet(self.H / "com_temp_f.parquet", columns=self.ids).bfill(limit=lim).to_numpy(float)

    def weights(self):
        wb = pd.read_csv(self.cfg["wx1_tables"] / "s5_weights_by_building.csv")
        wb = wb[wb.sector == self.sector].set_index("bldg_id").w
        return wb.reindex([int(b) for b in self.ids]).fillna(0).to_numpy(float)


def holdout_dates(cfg):
    d = pd.read_csv(cfg["wx2_tables"] / "s1_holdout_days.csv", parse_dates=["date"])
    return pd.DatetimeIndex(d[d.kind == "cold"].date), pd.DatetimeIndex(d[d.kind == "hot"].date)


def leak_count():
    return rules_mod.LEAK["fits_checked"]


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")
