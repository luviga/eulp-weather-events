"""Acceptance check 1 (step 6.4): recompute the upgrade 1 at-capacity retention line from the recipe upgrade 1 files on
the fit hours (2018 without the 14 WX2 hold-out dates) with the package function rules.equipment.capacity_line, and
compare it with the line of params retention.csv (within 1%).

Inputs: recipe homes the 2024 upgrade 1 applies to; their hourly delivered heat, heating_hp_bkup electricity and
in-file outdoor temperature (three-hour mean); rated capacity out.params.size_heating_system_primary_k_btu_h of the
upgrade 1 metadata. Outputs: <out>/tables/b1_s6_retention_bins.csv, b1_s6_retention_line.csv.
Usage: python retention_check.py <config.yaml>
"""
import numpy as np
import pandas as pd

from eulp_weather_events import _params, temperature
from eulp_weather_events.rules.common import day_of
from eulp_weather_events.rules.equipment import capacity_line
from vcommon import Recipe, config, holdout_dates

cfg = config()
R = Recipe(cfg, "res", "u1", holdout_applicable=True)
cold, hot = holdout_dates(cfg)
dd = day_of(R.idx)
fit = np.asarray(dd.year == 2018) & ~np.asarray(dd.isin(cold.append(hot)))
assert not np.asarray(dd[fit].isin(cold.append(hot))).any(), "hold-out hour in the retention measurement"
T = temperature.rule_form(R.t_raw(), "res")
dl = R.load("dl_heat")
bk = R.load("heating_hp_bkup") * _params.num("equipment", "backup_cop")
up = pd.read_parquet(cfg["res_upgrade_meta_dir"] / "TX_upgrade01_metadata_and_annual_results.parquet",
                     columns=["out.params.size_heating_system_primary_k_btu_h"])
rated = pd.to_numeric(up["out.params.size_heating_system_primary_k_btu_h"].reindex([int(b) for b in R.ids]),
                      errors="coerce").to_numpy(float) * _params.num("equipment", "kbtu_to_kwh")
r = capacity_line(T, dl, bk, rated, fit)
bins = r["bins"].copy()
bins["used"] = bins.bin_lo_f.isin(r["bins_used"].bin_lo_f)
bins.to_csv(cfg["out"] / "tables" / "b1_s6_retention_bins.csv", index=False)
a0, b0 = _params.num("retention", "upgrade_1.a"), _params.num("retention", "upgrade_1.b")
row = {"homes": len(R.ids), "fit_hours": int(fit.sum()), "bins_used": " ".join(f"{x:g}" for x in r["bins_used"].bin_lo_f),
       "a_recomputed": r["a"], "b_recomputed": r["b"], "a_params": a0, "b_params": b0,
       "a_rel_diff": r["a"] / a0 - 1, "b_rel_diff": r["b"] / b0 - 1,
       "at_5f_recomputed": r["a"] + 5 * r["b"], "at_5f_params": a0 + 5 * b0,
       "within_1pct": bool(abs(r["a"] / a0 - 1) <= 0.01 and abs(r["b"] / b0 - 1) <= 0.01),
       "holdout_assertion_checked": 1}
pd.DataFrame([row]).to_csv(cfg["out"] / "tables" / "b1_s6_retention_line.csv", index=False)
print(bins.to_string())
print(row)
