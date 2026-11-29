"""Equipment rules of rule E (and its first step, rule C): heat pump capacity retention, COP lines, fan and pump
ratios, and the function that measures the at-capacity retention line from building files.

Retention lines (params retention.csv) are all of the form r(T) = a + b T, floored and capped, T the rule temperature
of homes in deg F:
  upgrade_1: a and b given (the measured at-capacity line of 2024 upgrade 1); upgrade 4 takes the same line.
  upgrade_2 and existing: a straight line through r_low at low_point_f and r_high at rated_temperature_f.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import _params

LINES = ("upgrade_1", "upgrade_2", "existing")


def retention_params(line: str) -> dict:
    """a, b, floor and cap of a retention line of params retention.csv."""
    p = "retention"
    if line == "upgrade_4":
        line = _params.text(p, "upgrade_4.line")
    if line not in LINES:
        raise KeyError(f"unknown retention line {line!r}; known: {', '.join(LINES)}, upgrade_4")
    if line == "upgrade_1":
        a, b = _params.num(p, "upgrade_1.a"), _params.num(p, "upgrade_1.b")
    else:
        t0, t1 = _params.num(p, "low_point_f"), _params.num(p, "rated_temperature_f")
        r0, r1 = _params.num(p, f"{line}.r_low"), _params.num(p, f"{line}.r_high")
        b = (r1 - r0) / (t1 - t0)
        a = r0 - b * t0
    return {"line": line, "a": a, "b": b, "floor": _params.num(p, f"{line}.floor"), "cap": _params.num(p, f"{line}.cap")}


def retention(T, a, b, floor, cap):
    """Capacity retention a + b T, floored and capped."""
    return np.minimum(np.maximum(a + b * np.asarray(T, float), floor), cap)


# ------------------------------------------------------------------ COP lines through temperature bins
def _line(xc, y, w):
    """Weighted straight line y = a + b x through bin values; falls back to the weighted mean."""
    ok = np.isfinite(y) & (w > 0)
    if ok.sum() >= 2 and np.ptp(xc[ok]) > 0:
        b, a = np.polyfit(xc[ok], y[ok], 1, w=np.sqrt(w[ok]))
        return a, b, int(ok.sum())
    if ok.sum() >= 1:
        return float(np.average(y[ok], weights=w[ok])), 0.0, int(ok.sum())
    return np.nan, 0.0, 0


def bin_line(T, num, den, mask):
    """Per temperature bin ratio sum(num)/sum(den) over masked hours; straight line in T (bin centres), weights = den.
    Bin width and the smallest bin denominator come from params equipment.csv."""
    width = _params.num("equipment", "cop_bin_width_f")
    min_den = _params.num("equipment", "cop_bin_min_kwh")
    b = np.floor(T[mask] / width) * width
    g = pd.DataFrame({"b": b, "n": num[mask], "d": den[mask]}).groupby("b").sum()
    g = g[g.d >= min_den]
    if len(g) == 0:
        return np.nan, 0.0, 0
    return _line(g.index.to_numpy() + width / 2, (g.n / g.d).to_numpy(), g.d.to_numpy())


def cop_line(Tt, a, b, fallback):
    """COP at the target temperature: the bin line, or the fallback constant when there is no line; floored."""
    floor = _params.num("equipment", "cop_floor")
    return np.maximum(np.nan_to_num(a, nan=fallback) + b * Tt, floor)


# ------------------------------------------------------------------ fan and pump ratios
def fan_ratio(fans, delivered, mask):
    """Base-year fan and pump electricity per unit of delivered load (rule C and E)."""
    return fans[mask].sum() / max(delivered[mask].sum(), 1e-9)



# ------------------------------------------------------------------ at-capacity retention line from building files
def at_capacity_ratios(T, delivered, backup_heat, rated_kw, fit_mask):
    """Per building and temperature bin: median of compressor heat over rated capacity in at-capacity hours.

    T: rule temperature of homes (h x n, deg F); delivered: delivered heat (h x n, kW); backup_heat: backup heat
    (h x n, kW; for ResStock 2024 files the heating_hp_bkup electricity times params equipment.csv backup_cop);
    rated_kw: rated heating capacity (n); fit_mask: hours that may enter the measurement (h,).
    An hour is at capacity when delivered heat is above zero and backup heat is at least params retention.csv
    measure.backup_share of it. Returns a frame: building (column position), bin_lo_f, ratio_median, hours."""
    share = _params.num("retention", "measure.backup_share")
    width = _params.num("retention", "measure.bin_width_f")
    T, dl, bk = (np.asarray(x, float) for x in (T, delivered, backup_heat))
    comp = dl - bk
    atcap = (dl > 0) & (bk >= share * dl) & np.asarray(fit_mask, bool)[:, None]
    rows = []
    for j in range(T.shape[1]):
        a = atcap[:, j]
        if not a.any() or not (rated_kw[j] > 0):
            continue
        d = pd.DataFrame({"bin": np.floor(T[a, j] / width) * width, "r": comp[a, j] / rated_kw[j]})
        g = d.groupby("bin").r.agg(["median", "size"])
        for b_, r in g.iterrows():
            rows.append({"building": j, "bin_lo_f": float(b_), "ratio_median": float(r["median"]), "hours": int(r["size"])})
    return pd.DataFrame(rows, columns=["building", "bin_lo_f", "ratio_median", "hours"])


def capacity_line(T, delivered, backup_heat, rated_kw, fit_mask):
    """Straight line a + b T through the at-capacity bins (bin medians over buildings of each building's median ratio,
    at bin centres, weights = square root of the buildings in the bin). Only bins whose upper edge is at or below
    params retention.csv measure.max_bin_hi_f and that hold at least measure.min_buildings_per_bin buildings enter.
    Returns dict with a, b, the bins used and the bin table."""
    width = _params.num("retention", "measure.bin_width_f")
    top = _params.num("retention", "measure.max_bin_hi_f")
    nmin = _params.integer("retention", "measure.min_buildings_per_bin")
    r = at_capacity_ratios(T, delivered, backup_heat, rated_kw, fit_mask)
    bins = r.groupby("bin_lo_f").agg(buildings=("ratio_median", "size"), building_hours=("hours", "sum"),
                                     median=("ratio_median", "median")).reset_index()
    use = bins[(bins.bin_lo_f + width <= top) & (bins.buildings >= nmin)]
    out = {"bins": bins, "bins_used": use, "a": np.nan, "b": np.nan}
    if len(use) >= 2:
        b, a = np.polyfit(use.bin_lo_f + width / 2, use["median"], 1, w=np.sqrt(use.buildings))
        out.update(a=float(a), b=float(b))
    return out
