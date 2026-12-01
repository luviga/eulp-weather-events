"""Injection: recompute heating and cooling of the event days and move the totals that hold them by the same change;
keep every other column as in the base year.

Assembly (decision of 26 November 2026): homes take rule E for every weather series; businesses take rule D4 for the
heating series and rule B for the cooling series and the fans and pumps series. The forests of D4 and E are trained
on all buildings of one heating class passed in one call, so a call with few buildings trains a weaker forest.

Three levels:
  fit_predict   rules on arrays: fit on the base year, predict the target hours.
  inject_hourly arrays of a set of buildings: event temperatures, prediction, new values of every part column on the
                event hours, base-year values kept where the station has no temperature.
  inject_building / inject_folder   NREL building files (15-minute or hourly parquet): parts replaced, totals that
                hold them moved by their change.
"""
from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import columns, meta as meta_mod, temperature
from .rules import COOL_PARTS, HEAT_PARTS, Batch, rule_b, rule_c, rule_d4, rule_e
from .rules.common import day_of
from .settings import Settings
from .stations import StationStore


# ------------------------------------------------------------------ rule series from part columns
def rule_series(sector: str, S: dict) -> dict:
    """Add the rule series (heat, cool, fans) and, for homes, fuel_bkup to a dict of part arrays (h x n)."""
    S = dict(S)
    for s, ps in columns.parts(sector).items():
        S[s] = sum(np.asarray(S[p], float) for p in ps)
    if sector == "res":
        S["fuel_bkup"] = sum(np.nan_to_num(np.asarray(S[k], float)) if k in S else 0.0
                             for k in ("ng_bkup", "pr_bkup", "fo_bkup"))
        if not isinstance(S["fuel_bkup"], np.ndarray):
            S["fuel_bkup"] = np.zeros_like(S["heat"])
    return S


def base_year_of(idx) -> int:
    y = pd.Series(day_of(idx).year).mode()
    return int(y.iloc[0])


# ------------------------------------------------------------------ rules on arrays
def fit_predict(sector, idx_fit, T_fit, S_fit, meta, idx_t, T_t, base_year, exclude_days=(), W=None):
    """Fit the package's rules on the base-year hours idx_fit and predict the hours idx_t.

    T_fit, T_t: rule temperature (h x n); S_fit: part arrays and, for homes, dl_heat, dl_cool and fuel backup; meta:
    one row per building in column order (res_meta or com_meta), with a cls column. Returns
    (totals {series: h_t x n}, c_parts {part: h_t x n} for homes or None, info list of dicts)."""
    S_fit = rule_series(sector, S_fit)
    n = T_fit.shape[1]
    ht = len(idx_t)
    names = ["heat", "cool"] + (["fans"] if sector == "com" else [])
    tot = {s: np.zeros((ht, n)) for s in names}
    cparts = {p: np.zeros((ht, n)) for p in HEAT_PARTS + COOL_PARTS} if sector == "res" else None
    info = []
    cls_of = meta["cls"].to_numpy()
    for cls in sorted(set(cls_of)):
        j = np.flatnonzero(cls_of == cls)
        m = meta.iloc[j]
        S = {k: v[:, j] for k, v in S_fit.items()}
        if W is None:
            Wc = {"heat": np.ones((len(idx_fit), len(j)), bool), "cool": np.ones((len(idx_fit), len(j)), bool)}
        else:
            Wc = {k: v[:, j] for k, v in W.items()}
        fit = Batch(idx_fit, T_fit[:, j], S, Wc, m, base_year, exclude_days)
        Tt = T_t[:, j]
        feats = meta_mod.feature_columns(m)
        if sector == "res":
            c_t, pc = rule_c(fit, idx_t, Tt)
            c_in, _ = rule_c(fit, fit.idx, fit.T)
            e, ie = rule_e(fit, c_in, c_t, idx_t, Tt, feats)
            tot["heat"][:, j], tot["cool"][:, j] = e["heat"], e["cool"]
            for p in cparts:
                cparts[p][:, j] = c_t["parts"][p]
            info.append({"cls": cls, "buildings": len(j), "rule_heat": "E", "rule_cool": "E", **ie,
                         "params_c": pc.assign(bldg_id=list(m.index))})
        else:
            d, i4 = rule_d4(fit, idx_t, Tt, feats, series=("heat",))
            b, pb = rule_b(fit, idx_t, Tt, "com", series=("cool", "fans"))
            tot["heat"][:, j], tot["cool"][:, j], tot["fans"][:, j] = d["heat"], b["cool"], b["fans"]
            info.append({"cls": cls, "buildings": len(j), "rule_heat": "D4", "rule_cool": "B", "rule_fans": "B", **i4,
                         "params_b": pb.assign(bldg_id=list(m.index))})
    return tot, cparts, info


def allocate(sector, totals, c_parts, base_t, base_year_sum):
    """Share each predicted total among its part columns.

    Homes: in proportion to rule C's parts at the same hour (the physical split at the event temperature). Where
    those are all zero, and for businesses: in proportion to the base-year parts of the same hour; where those are all
    zero, in proportion to the building's base-year sums of the parts; where those are zero too, all to the first part."""
    out = {}
    for s, ps in columns.parts(sector).items():
        tot = totals[s]
        if len(ps) == 1:
            out[ps[0]] = tot.copy()
            continue
        levels = []
        if sector == "res":
            levels.append(np.stack([c_parts[p] for p in ps]))
        levels.append(np.stack([base_t[p] for p in ps]))
        levels.append(np.broadcast_to(np.stack([base_year_sum[p] for p in ps])[:, None, :], (len(ps),) + tot.shape))
        first = np.zeros((len(ps),) + tot.shape)
        first[0] = 1.0
        levels.append(first)
        share = np.full((len(ps),) + tot.shape, np.nan)
        for L in levels:
            L = np.maximum(np.asarray(L, float), 0)
            sm = L.sum(0)
            todo = np.isnan(share[0]) & (sm > 0)
            with np.errstate(invalid="ignore", divide="ignore"):
                share[:, todo] = (L / np.where(sm > 0, sm, 1))[:, todo]
        for k, p in enumerate(ps):
            out[p] = tot * share[k]
    return out


# ------------------------------------------------------------------ arrays of a set of buildings
@dataclass
class InjectionResult:
    idx_base: pd.DatetimeIndex  # base-year hour labels of the event hours
    new_parts: dict  # part -> (h_t x n) kWh per hour on idx_base
    kept_base: np.ndarray  # (h_t x n) True where the base-year value was kept (no station temperature)
    temps: temperature.EventTemperatures
    totals: dict = field(default_factory=dict)  # rule totals (h_t x n), NaN where kept
    info: list = field(default_factory=list)

    def gap_counts(self) -> dict:
        reps = self.temps.reports.values()
        return {"building_hours": int(self.kept_base.size),
                "building_hours_kept_base_year": int(self.kept_base.sum()),
                "station_hours_missing_raw": int(sum(r.hours_missing_raw for r in reps)),
                "station_hours_interpolated": int(sum(r.hours_interpolated for r in reps)),
                "station_hours_from_neighbour": int(sum(r.hours_from_neighbour for r in reps)),
                "buildings_on_stand_in_station": int(sum(self.temps.stand_in))}


def inject_hourly(sector, idx, S, T_raw, meta, counties, settings: Settings, store: StationStore,
                  base_year=None, exclude_days=None) -> InjectionResult | None:
    """New hourly values of every part column on the event hours, for buildings in columns.

    idx: base-year hour labels (h); S: {part: h x n} hourly kWh, plus dl_heat, dl_cool and fuel backup columns for
    homes; T_raw: base-year raw temperature (h x n, deg F: homes in-file outdoor, businesses county file at the shift);
    meta: res_meta or com_meta rows in column order; counties: county per building. Returns None when the settings
    name no event. The result holds part values only; the totals that hold the parts are moved by inject_building."""
    if not settings.active:
        return None
    return inject_many(sector, idx, S, T_raw, meta, counties, [settings], store, base_year, exclude_days)[0]


def inject_many(sector, idx, S, T_raw, meta, counties, settings_list, store: StationStore, base_year=None,
                exclude_days=None) -> list:
    """inject_hourly for several settings with one fit: the rules are fitted once on the base year (without the days
    of every event, should one lie in the base year) and predict the hours of every setting together. Each prediction
    hour depends only on its own temperature and hour of week, so the result for each setting equals a call of its
    own with the same fit. Returns one InjectionResult (or None for a setting with no event) per setting, with part
    values only; the totals that hold the parts are moved by inject_building."""
    idx = pd.DatetimeIndex(idx)
    base_year = base_year_of(idx) if base_year is None else int(base_year)
    T_rule = temperature.rule_form(np.asarray(T_raw, float), sector)
    evs, days = [], set(pd.to_datetime(list(exclude_days))) if exclude_days is not None else set()
    for st in settings_list:
        if not st.active:
            evs.append(None)
            continue
        ev = temperature.event_temperatures(list(counties), sector, st.window, base_year, store, st.gap_fill)
        evs.append(ev)
        days |= set(day_of(ev.idx_event))
    act = [k for k, ev in enumerate(evs) if ev is not None]
    if not act:
        return [None] * len(settings_list)
    pos_l, kept_l, Tt_l = [], [], []
    for k in act:
        ev = evs[k]
        pos = idx.get_indexer(ev.idx_base)
        if (pos < 0).any():
            raise ValueError("event hours placed on the base year are missing from the base-year hours")
        kept = np.isnan(ev.rule)
        pos_l.append(pos)
        kept_l.append(kept)
        Tt_l.append(np.where(kept, T_rule[pos], ev.rule))  # kept hours are overwritten below; arrays stay finite
    days = sorted(days)
    fm = ~np.asarray(day_of(idx).isin(pd.DatetimeIndex(days)))  # a window inside the base year leaves the fit
    S_fit = {k: np.asarray(v, float)[fm] for k, v in S.items()}
    idx_t = pd.DatetimeIndex(np.concatenate([evs[k].idx_base.to_numpy() for k in act]))
    tot_all, cp_all, info = fit_predict(sector, idx[fm], T_rule[fm], S_fit, meta, idx_t, np.vstack(Tt_l), base_year, days)
    out = [None] * len(settings_list)
    r0 = 0
    for k, pos, kept in zip(act, pos_l, kept_l):
        r1 = r0 + len(pos)
        tot = {s: v[r0:r1] for s, v in tot_all.items()}
        cparts = {p: v[r0:r1] for p, v in cp_all.items()} if cp_all is not None else None
        base_t = {p: np.asarray(S[p], float)[pos] for ps in columns.parts(sector).values() for p in ps}
        base_sum = {p: np.asarray(S[p], float).sum(0) for p in base_t}
        new = allocate(sector, tot, cparts, base_t, base_sum)
        new = {p: np.where(kept, base_t[p], v) for p, v in new.items()}
        totals = {s: np.where(kept, np.nan, v) for s, v in tot.items()}
        out[k] = InjectionResult(evs[k].idx_base, new, kept, evs[k], totals, info)
        r0 = r1
    return out


# ------------------------------------------------------------------ building files
def _intensity_factor(frame: pd.DataFrame) -> float | None:
    """Intensity per unit of energy of a file (1 / floor area), from the first energy column with an intensity twin."""
    for c in frame.columns:
        ci = c + "_intensity"
        if c.endswith(".energy_consumption") and ci in frame.columns:
            e = frame[c].to_numpy(float)
            if np.abs(e).sum() > 0:
                return float(frame[ci].to_numpy(float).sum() / e.sum())
    return None


def _set_rows(out: pd.DataFrame, c: str, rows: np.ndarray, values: np.ndarray, dtype) -> None:
    col = out[c].to_numpy(copy=True)
    col[rows] = values.astype(col.dtype)
    out[c] = pd.Series(col, index=out.index).astype(dtype)  # keep the column type (numpy or pyarrow)


def inject_building(frame: pd.DataFrame, new_hourly: dict, sector: str) -> pd.DataFrame:
    """A copy of one building file with the part columns replaced on the event hours and the totals that hold them
    moved by their change.

    new_hourly: {part: Series of kWh per hour indexed by hour-end label}. Within an hour the new energy is shared
    among the file's rows in proportion to their base-year values of that column, evenly where those are all zero.
    A column's _intensity twin, where present, is rescaled with it. On each changed row, the sum of the parts' changes
    (new value minus base-year value, as stored) is added to every total of columns.totals(sector) present in the
    file, times its sign, and to the total's _intensity twin through the same file factor. Every other column and
    every other hour is left as it is."""
    out = frame.copy()
    lab = columns.hour_labels(frame["timestamp"])
    k_int = _intensity_factor(frame)
    change = np.zeros(len(frame))
    for p, s in new_hourly.items():
        c = columns.elec(p)
        if c not in out.columns:
            if np.allclose(np.asarray(s, float), 0):
                continue
            raise KeyError(f"building file has no column {c} for nonzero new values")
        rows = np.flatnonzero(lab.isin(s.index))
        if len(rows) == 0:
            continue
        lr = lab[rows]
        base = frame[c].to_numpy(float)[rows]
        g = pd.DataFrame({"h": lr, "b": base})
        hs = g.groupby("h").b.transform("sum").to_numpy()
        cnt = g.groupby("h").b.transform("size").to_numpy()
        share = np.where(hs > 0, base / np.where(hs > 0, hs, 1), 1.0 / cnt)
        val = s.reindex(lr).to_numpy(float) * share
        _set_rows(out, c, rows, val, frame[c].dtype)
        change[rows] += out[c].to_numpy(float)[rows] - base
        ci = c + "_intensity"
        if ci in out.columns and k_int is not None:
            _set_rows(out, ci, rows, val * k_int, frame[ci].dtype)
    rows = np.flatnonzero(change != 0)
    if len(rows) == 0:
        return out
    for c, sign in columns.totals(sector).items():
        if c not in out.columns:
            continue
        _set_rows(out, c, rows, frame[c].to_numpy(float)[rows] + sign * change[rows], frame[c].dtype)
        ci = c + "_intensity"
        if ci in out.columns and k_int is not None:
            _set_rows(out, ci, rows, frame[ci].to_numpy(float)[rows] + sign * change[rows] * k_int, frame[ci].dtype)
    return out


@dataclass
class FolderReport:
    files: int
    changed: bool
    gap_counts: dict = field(default_factory=dict)
    stations: pd.DataFrame | None = None


def inject_folder(in_dir, out_dir, sector: str, settings: Settings, base_meta: pd.DataFrame, noaa_dirs,
                  upgrade_of=0, upgrade_meta: dict | None = None, county_weather_dir=None,
                  base_year: int = 2018) -> FolderReport:
    """Inject every building of base_meta (index bldg_id) from in_dir/<bldg_id>-<upgrade>.parquet to out_dir.

    sector 'res' (ResStock 2024 Release 2) or 'com' (ComStock 2024 Release 1). upgrade_of: one upgrade for all, or a
    Series by bldg_id. upgrade_meta: {upgrade: metadata by bldg_id} for homes on an upgrade. county_weather_dir:
    businesses only, folder of NREL county weather files <county>_<base_year>.csv. noaa_dirs: folder(s) of NOAA Global
    Hourly files <year>/<station>.csv. With no event in the settings every file is copied unchanged."""
    in_dir, out_dir = Path(in_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = list(base_meta.index)
    uof = upgrade_of if isinstance(upgrade_of, pd.Series) else pd.Series(int(upgrade_of), index=base_meta.index)
    paths = {b: in_dir / f"{b}-{int(uof[b])}.parquet" for b in ids}
    if not settings.active:
        for b, p in paths.items():
            shutil.copyfile(p, out_dir / p.name)
        return FolderReport(len(paths), False)
    frames, H = {}, {}
    for b, p in paths.items():
        frames[b] = pd.read_parquet(p)
        H[b] = columns.hourly(frames[b], sector)
    idx = H[ids[0]].index
    for b in ids:
        if not H[b].index.equals(idx):
            raise ValueError(f"building {b} has other hour labels than building {ids[0]}")
    names = [n for n in H[ids[0]].columns if n != "t_out_f"]
    S = {k: np.column_stack([H[b][k].to_numpy(float) for b in ids]) for k in names}
    if sector == "res":
        T_raw = np.column_stack([H[b]["t_out_f"].to_numpy(float) for b in ids])
        meta = meta_mod.res_meta(base_meta, upgrade_meta, uof)
        counties = base_meta["in.county"].astype(str).tolist()
    else:
        if county_weather_dir is None:
            raise ValueError("businesses need county_weather_dir (NREL county weather files)")
        counties = base_meta["in.nhgis_county_gisjoin"].astype(str).tolist()
        T_raw = np.column_stack([temperature.business_base_temperature(
            Path(county_weather_dir) / f"{c}_{base_year}.csv", idx) for c in counties])
        meta = meta_mod.com_meta(base_meta)
    res = inject_hourly(sector, idx, S, T_raw, meta, counties, settings, StationStore(noaa_dirs), base_year)
    for k, b in enumerate(ids):
        new = {p: pd.Series(v[:, k], index=res.idx_base) for p, v in res.new_parts.items()}
        inject_building(frames[b], new, sector).to_parquet(out_dir / paths[b].name)  # keeps the file's own index
    st = pd.DataFrame({"bldg_id": ids, "county": counties, "station": res.temps.station_of,
                       "stand_in": res.temps.stand_in, "hours_kept_base_year": res.kept_base.sum(0)})
    return FolderReport(len(ids), True, res.gap_counts(), st)
