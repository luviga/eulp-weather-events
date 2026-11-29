"""Per-building metadata for the rules, from NREL metadata (ResStock 2024 Release 2, ComStock 2024 Release 1).

Heating classes (forests are pooled per class):
  homes: elec_resistance, heat_pump, fuel_heat_elec_cool, other (from in.hvac_heating_type_and_fuel, in.heating_fuel,
  in.hvac_cooling_type); businesses: furnace, elec_resistance, other (from in.hvac_heat_type).
Rule C equipment kind (homes): 'er', 'hp_elec', 'hp_fuel' (2024 upgrade 4 where it applies), 'fuel'.
Retention line (homes with a heat pump): upgrade 1 or 4 where it applies -> upgrade_1 line; upgrade 2 -> upgrade_2
line; heat pump homes whose upgrade does not apply, or upgrade 0 -> existing line (params retention.csv).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import _params
from .rules.equipment import retention_params

RES_ER = ["Electricity Electric Furnace", "Electricity Baseboard", "Electricity Electric Wall Furnace",
          "Electricity Electric Boiler"]
RES_HP = ["Electricity ASHP", "Electricity MSHP"]
FUELS = ["Natural Gas", "Propane", "Fuel Oil", "Other Fuel"]
UPGRADES = (0, 1, 2, 4)
LINE_OF = {1: "upgrade_1", 2: "upgrade_2", 4: "upgrade_4"}


def res_class(meta: pd.DataFrame) -> pd.Series:
    ht = meta["in.hvac_heating_type_and_fuel"].astype(str)
    out = pd.Series("other", index=meta.index)
    out[ht.isin(RES_ER)] = "elec_resistance"
    out[ht.isin(RES_HP)] = "heat_pump"
    fuel = meta["in.heating_fuel"].astype(str).isin(FUELS) & (meta["in.hvac_cooling_type"].astype(str) != "None")
    out[fuel & (out == "other")] = "fuel_heat_elec_cool"
    return out


def com_class(meta: pd.DataFrame) -> pd.Series:
    h = meta["in.hvac_heat_type"].astype(str)
    out = pd.Series("other", index=meta.index)
    out[h.str.contains("Furnace", case=False)] = "furnace"
    out[h.str.contains("Electric Resistance", case=False)] = "elec_resistance"
    return out


def first(df, names):
    for n in names:
        if n in df.columns:
            return n
    return None


def num(s):
    return pd.to_numeric(s, errors="coerce")


def parse_setpoint(s):
    """'68F' -> 68.0; anything else NaN."""
    try:
        return float(str(s).strip().rstrip("F"))
    except ValueError:
        return np.nan


def parse_eff(s):
    """'Electric Baseboard, 100% Efficiency' -> 1.0 (fraction); HSPF strings -> HSPF / hspf_per_cop."""
    s = str(s)
    m = re.search(r"(\d+(?:\.\d+)?)%", s)
    if m:
        return float(m.group(1)) / 100
    m = re.search(r"(\d+(?:\.\d+)?)\s*HSPF", s)
    if m:
        return float(m.group(1)) / _params.num("equipment", "hspf_per_cop")
    return np.nan


def parse_vintage(s):
    s = str(s)
    if s.startswith("<"):
        m = re.search(r"(\d{4})", s)
        return float(m.group(1)) - _params.num("equipment", "vintage_open_lower_offset_years") if m else np.nan
    m = re.search(r"(\d{4})", s)
    return float(m.group(1)) if m else np.nan


def parse_occ(s):
    m = re.search(r"(\d+)", str(s))
    return float(m.group(1)) if m else np.nan


def parse_usage(s):
    s = str(s)
    for word in ("Low", "Medium", "High"):
        if word in s:
            return _params.num("equipment", f"usage_level_{word.lower()}")
    return np.nan


def parse_duct(s):
    m = re.search(r"(\d+)%", str(s))
    return float(m.group(1)) if m else _params.num("equipment", "duct_leakage_missing")


def parse_wwr(s):
    m = re.search(r"(\d+(?:\.\d+)?)", str(s))
    return float(m.group(1)) if m else np.nan


# D4 and E features: EPEC set-4 feature -> candidate columns (first found is used), and parser
RES_FEATURES = {
    "sqft": (["in.sqft..ft2", "in.sqft"], num),
    "representative_income": (["in.representative_income"], num),
    "occupants": (["in.occupants"], lambda s: s.map(parse_occ)),
    "usage_level": (["in.usage_level"], lambda s: s.map(parse_usage)),
    "rmb_heating_primary": (["out.params.size_heating_system_primary..kbtu_per_hr",
                             "out.params.size_heating_system_primary_k_btu_h"], num),
    "rmb_heatpump_backup": (["out.params.size_heat_pump_backup_primary..kbtu_per_hr",
                             "out.params.size_heat_pump_backup_primary_k_btu_h"], num),
    "vintage": (["in.vintage"], lambda s: s.map(parse_vintage)),
    "rmb_window_area": (["out.params.window_area..ft2", "out.params.window_area_ft_2"], num),
    "duct_leakage_and_insulation": (["in.duct_leakage_and_insulation"], lambda s: s.map(parse_duct)),
    "heating_setpoint": (["in.heating_setpoint"], lambda s: s.map(parse_setpoint)),
    "hvac_heating_efficiency": (["in.hvac_heating_efficiency"], lambda s: s.map(parse_eff))}
COM_FEATURES = {
    "sqft": (["in.sqft..ft2", "in.sqft"], num),
    "vintage": (["in.year_built", "in.vintage"], lambda s: s.map(parse_vintage)),
    "rmb_window_area": (["in.window_to_wall_ratio_category", "in.window_wall_ratio"], lambda s: s.map(parse_wwr)),
    "heating_setpoint": (["in.tstat_htg_sp_f..f"], num)}


def features(meta: pd.DataFrame, sector: str) -> pd.DataFrame:
    spec = RES_FEATURES if sector == "res" else COM_FEATURES
    out = pd.DataFrame(index=meta.index)
    for f, (cands, parser) in spec.items():
        col = first(meta, cands)
        if col is not None:
            out["f_" + f] = parser(meta[col]).astype(float).to_numpy()
    return out


def _res_one(base: pd.DataFrame, upg: pd.DataFrame | None, upgrade: int) -> pd.DataFrame:
    kbtu = _params.num("equipment", "kbtu_to_kwh")
    m = pd.DataFrame(index=base.index)
    m["cls"] = res_class(base.reset_index()).to_numpy()
    src = upg if upg is not None else base
    m["applies"] = True if upg is None else src["applicability"].reindex(base.index).fillna(False).astype(bool)
    hs = first(src, ["out.params.size_heating_system_primary..kbtu_per_hr", "out.params.size_heating_system_primary_k_btu_h"])
    cs = first(src, ["out.params.size_cooling_system_primary..kbtu_per_hr", "out.params.size_cooling_system_primary_k_btu_h"])
    hs0 = first(base, ["out.params.size_heating_system_primary..kbtu_per_hr", "out.params.size_heating_system_primary_k_btu_h"])
    cs0 = first(base, ["out.params.size_cooling_system_primary..kbtu_per_hr", "out.params.size_cooling_system_primary_k_btu_h"])
    m["heat_size_kw"] = np.where(m.applies, num(src[hs].reindex(base.index)), num(base[hs0])) * kbtu
    m["cool_size_kw"] = np.where(m.applies, num(src[cs].reindex(base.index)), num(base[cs0])) * kbtu
    m["eff"] = base["in.hvac_heating_efficiency"].map(parse_eff).to_numpy()
    fuel = base["in.heating_fuel"].astype(str)
    kind = np.where(m.cls == "elec_resistance", "er", np.where(m.cls == "heat_pump", "hp_elec",
                    np.where(fuel == "Electricity", "er", "fuel")))
    m["eff"] = np.where((kind == "er") & ~(m.eff > 0), _params.num("equipment", "resistance_efficiency_default"), m.eff)
    line = np.where(m.cls == "heat_pump", "existing", "")
    if upgrade:
        k = "hp_fuel" if upgrade == 4 else "hp_elec"
        kind = np.where(m.applies, k, kind)
        line = np.where(m.applies, LINE_OF[upgrade], line)
    m["c_kind"] = kind
    m["rated_kw"] = m.heat_size_kw
    for c in ("ret_line", "ret_a", "ret_b", "ret_floor", "ret_cap"):
        m[c] = np.nan if c != "ret_line" else ""
    for ln in sorted(set(line) - {""}):
        p = retention_params(ln)
        sel = line == ln
        m.loc[sel, "ret_line"] = p["line"]
        for c in ("a", "b", "floor", "cap"):
            m.loc[sel, "ret_" + c] = p[c]
    m["sp_heat_f"] = base["in.heating_setpoint"].map(parse_setpoint).to_numpy()
    m["sp_cool_f"] = base["in.cooling_setpoint"].map(parse_setpoint).to_numpy()
    f = features(src.reindex(base.index) if upg is not None else base, "res")
    if upg is not None:  # in. columns may be missing from the upgrade metadata; take them from the baseline
        fb = features(base, "res")
        for c in f.columns:
            f[c] = f[c].fillna(fb[c])
        for c in fb.columns:
            if c not in f:
                f[c] = fb[c]
    m = m.join(f)
    m["upgrade"] = upgrade
    return m


def res_meta(base: pd.DataFrame, upgrade_meta: dict | None = None, upgrade_of=0) -> pd.DataFrame:
    """Homes. base: baseline (upgrade 0) metadata indexed by bldg_id; upgrade_meta: {upgrade: metadata indexed by
    bldg_id, with an applicability column}; upgrade_of: one upgrade for every home, or a Series by bldg_id (for
    example the dm mix: upgrade 1 for in.heating_fuel Electricity, else 4)."""
    upgrade_meta = upgrade_meta or {}
    uof = upgrade_of if isinstance(upgrade_of, pd.Series) else pd.Series(int(upgrade_of), index=base.index)
    uof = uof.reindex(base.index)
    out = None
    for u in sorted(set(uof.astype(int))):
        if u not in UPGRADES:
            raise ValueError(f"upgrade {u} is not supported for homes; supported: {UPGRADES}")
        if u and u not in upgrade_meta:
            raise ValueError(f"homes on upgrade {u} need its metadata in upgrade_meta")
        mu = _res_one(base, upgrade_meta.get(u) if u else None, u)
        if out is None:
            out = mu.copy()
        sel = (uof == u).to_numpy()
        out.loc[sel] = mu.loc[sel]
    return out


def com_meta(base: pd.DataFrame) -> pd.DataFrame:
    m = pd.DataFrame(index=base.index)
    m["cls"] = com_class(base.reset_index()).to_numpy()
    m["sp_heat_f"] = num(base["in.tstat_htg_sp_f..f"]).to_numpy()
    m["sp_cool_f"] = num(base["in.tstat_clg_sp_f..f"]).to_numpy()
    return m.join(features(base, "com"))


def feature_columns(m: pd.DataFrame) -> list[str]:
    """Feature columns with at least one value in this batch (as WX2)."""
    return [c for c in m.columns if c.startswith("f_") and m[c].notna().any()]
