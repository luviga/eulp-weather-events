"""Acceptance check 1 (step 6.1): the WX2 hold-out test with the package's rules.

Fit on 2018 without the 14 WX2 hold-out dates, predict those dates. Homes: upgrades 0, 1, 2, 4 (u1, u2 and u4 only the
homes the upgrade applies to) and the dm mix, rule E with the package's retention lines. Businesses: upgrades 0, 1, 2,
rule D4 for heating and rule B for cooling and fans. Every fit asserts that no fit hour lies on a hold-out date.
Outputs (under <out>/tables/pred_holdout_b1): <sector>_<set>_<series>_pred.parquet, _actual.parquet, _temp.parquet,
<sector>_<set>_buildings.csv; <out>/tables/b1_holdout_leak_<sector>_<set>.json.
Usage: python holdout_run.py <config.yaml> res|com u0|u1|u2|u4|dm
"""
import sys
import time

import numpy as np
import pandas as pd

from eulp_weather_events import fit_predict, temperature
from eulp_weather_events.rules.common import day_of
from vcommon import Recipe, config, holdout_dates, leak_count, write_json

cfg = config()
SECTOR, FSET = sys.argv[2], sys.argv[3]
OUT = cfg["out"] / "tables" / "pred_holdout_b1"
OUT.mkdir(parents=True, exist_ok=True)
t0 = time.time()
R = Recipe(cfg, SECTOR, FSET, holdout_applicable=True)
cold, hot = holdout_dates(cfg)
dd = day_of(R.idx)
cm, hm = np.asarray(dd.isin(cold)), np.asarray(dd.isin(hot))
fm = np.asarray(dd.year == 2018) & ~cm & ~hm
tm = cm | hm
S = R.series()
Tr = temperature.rule_form(R.t_raw(), SECTOR)
print(SECTOR, FSET, "buildings", len(R.ids), "fit hours", fm.sum(), "hold-out hours", tm.sum(), flush=True)
tot, _, info = fit_predict(SECTOR, R.idx[fm], Tr[fm], {k: v[fm] for k, v in S.items()}, R.meta, R.idx[tm], Tr[tm],
                           2018, exclude_days=cold.append(hot))
from eulp_weather_events.inject import rule_series  # noqa: E402

A = rule_series(SECTOR, S)
for s, v in tot.items():
    pd.DataFrame(v.astype(np.float32), index=R.idx[tm], columns=R.ids).to_parquet(OUT / f"{SECTOR}_{FSET}_{s}_pred.parquet")
    pd.DataFrame(A[s][tm].astype(np.float32), index=R.idx[tm], columns=R.ids).to_parquet(
        OUT / f"{SECTOR}_{FSET}_{s}_actual.parquet")
pd.DataFrame(Tr[tm].astype(np.float32), index=R.idx[tm], columns=R.ids).to_parquet(OUT / f"{SECTOR}_{FSET}_temp.parquet")
pd.DataFrame({"bldg_id": R.ids, "cls": R.meta.cls.to_numpy(), "upgrade_file": R.uof.to_numpy(),
              "ret_line": R.meta.get("ret_line", pd.Series("", index=R.ids)).to_numpy()}).to_csv(
    OUT / f"{SECTOR}_{FSET}_buildings.csv", index=False)
for i in info:
    for k in [k for k in i if k.startswith("params_")]:
        i.pop(k).to_csv(OUT / f"{SECTOR}_{FSET}_{i['cls']}_{k}.csv", index=False)
write_json(cfg["out"] / "tables" / f"b1_holdout_leak_{SECTOR}_{FSET}.json",
           {"sector": SECTOR, "file_set": FSET, "fits_checked": leak_count(), "failures": 0,
            "excluded_days": [str(d.date()) for d in cold.append(hot)], "classes": info,
            "seconds": round(time.time() - t0)})
print("done", SECTOR, FSET, leak_count(), f"{time.time() - t0:.0f}s", flush=True)
