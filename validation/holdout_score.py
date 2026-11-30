"""Acceptance check 1 (steps 6.2 and 6.3): scores of the hold-out test in the form of WX2's step 4 summary table, and
the match checks against WX2.

Formulas as WX2 s4h_score.py: heating scored on the 7 cold hold-out dates, cooling on the 7 hot dates.
NMBE = sum(p - a) / (N mean(a)) pooled over building-hours; parts: inside the remaining range (remaining minimum <= T
<= remaining maximum, rule temperature form, ties within 0.0001 deg F count as inside), below the remaining minimum
(heating), above the remaining maximum (cooling). Weighted sum: buildings x WX1 step 5.1 weight; its largest hold-out
hour predicted against actual, in percent.
Package rules: homes E (heat and cool); businesses D4 (heat) and B (cool).
Inputs: <out>/tables/pred_holdout_b1 (holdout_run.py); WX2 tables s1_range_by_building.csv, s1_holdout_days.csv,
s4h_summary.csv, s4h_sum_peaks.csv, s4h_scores.csv; WX1 tables s5_weights_by_building.csv.
Outputs: <out>/tables/b1_s6_scores.csv, b1_s6_sum_peaks.csv, b1_s6_summary.csv, b1_s6_compare.csv.
Usage: python holdout_score.py <config.yaml>
"""
import numpy as np
import pandas as pd

from vcommon import config, holdout_dates

cfg = config()
T2 = cfg["wx2_tables"]
PH = cfg["out"] / "tables" / "pred_holdout_b1"
cold_d, hot_d = holdout_dates(cfg)
RNG = pd.read_csv(T2 / "s1_range_by_building.csv")
WB = pd.read_csv(cfg["wx1_tables"] / "s5_weights_by_building.csv")
SETS = [("res", f) for f in ("u0", "u1", "u2", "u4", "dm")] + [("com", f) for f in ("u0", "u1", "u2")]
RULE = {("res", "heat"): "E", ("res", "cool"): "E", ("com", "heat"): "D4", ("com", "cool"): "B"}
TOL = 1e-4


def cvn(p, a):
    ok = np.isfinite(p) & np.isfinite(a)
    p, a = p[ok], a[ok]
    if len(a) == 0 or a.mean() == 0:
        return np.nan, np.nan, int(len(a))
    return float(np.sqrt(np.mean((p - a) ** 2)) / a.mean()), float((p - a).sum() / (len(a) * a.mean())), int(len(a))


scores, sums = [], []
for sec, fs in SETS:
    bf = PH / f"{sec}_{fs}_buildings.csv"
    if not bf.exists():
        print("missing", sec, fs)
        continue
    B = pd.read_csv(bf, dtype={"bldg_id": str})
    ids = list(B.bldg_id)
    Tt = pd.read_parquet(PH / f"{sec}_{fs}_temp.parquet")
    idx = Tt.index
    dd = (idx - pd.Timedelta(hours=1)).normalize()
    rows_s = {"heat": np.asarray(dd.isin(cold_d)), "cool": np.asarray(dd.isin(hot_d))}
    rg = RNG[(RNG.sector == sec) & (RNG.file_set == fs)].set_index("bldg_id").reindex([int(b) for b in ids])
    lo, hi = rg.remaining_min_f.to_numpy(), rg.remaining_max_f.to_numpy()
    T = Tt[ids].to_numpy(float)
    w = WB[WB.sector == sec].set_index("bldg_id").w.reindex([int(b) for b in ids]).fillna(0).to_numpy(float)
    cls = B.cls.to_numpy()
    for s in ("heat", "cool"):
        r = rows_s[s]
        A = pd.read_parquet(PH / f"{sec}_{fs}_{s}_actual.parquet")[ids].to_numpy(float)[r]
        P = pd.read_parquet(PH / f"{sec}_{fs}_{s}_pred.parquet")[ids].to_numpy(float)[r]
        Ts = T[r]
        inside = (Ts >= lo - TOL) & (Ts <= hi + TOL)
        outside = (Ts < lo - TOL) if s == "heat" else (Ts > hi + TOL)
        rule = RULE[(sec, s)]
        for cname, cm in [("all", np.ones(len(ids), bool))] + [(c, cls == c) for c in sorted(set(cls))]:
            key = dict(rule=rule, sector=sec, file_set=fs, cls=cname, series=s)
            for part, sel in (("all", np.ones_like(inside)), ("inside", inside),
                              ("below_min" if s == "heat" else "above_max", outside)):
                m2 = sel & cm[None, :]
                cv, nm, n = cvn(P[m2], A[m2])
                scores.append({**key, "hours": part, "building_hours": n, "cv_rmse": cv, "nmbe": nm})
        sa, sp = A @ w, np.nansum(P * w, axis=1)
        ia, ip = int(np.argmax(sa)), int(np.argmax(sp))
        sums.append({"rule": rule, "sector": sec, "file_set": fs, "series": s, "buildings": len(ids),
                     "sum_peak_actual_mw": sa[ia] / 1000, "sum_peak_pred_mw": sp[ip] / 1000,
                     "sum_peak_err_pct": (sp[ip] - sa[ia]) / sa[ia] * 100,
                     "hour_actual": idx[r][ia], "hour_pred": idx[r][ip]})
S = pd.DataFrame(scores)
S.to_csv(cfg["out"] / "tables" / "b1_s6_scores.csv", index=False)
SP = pd.DataFrame(sums)
SP.to_csv(cfg["out"] / "tables" / "b1_s6_sum_peaks.csv", index=False)


def g(sec, fs, ser, part, src=S):
    x = src[(src.sector == sec) & (src.file_set == fs) & (src.cls == "all") & (src.series == ser) & (src.hours == part)]
    return x.nmbe.iloc[0] if len(x) else np.nan


def sp(sec, fs, ser, src=SP):
    x = src[(src.sector == sec) & (src.file_set == fs) & (src.series == ser)]
    return x.sum_peak_err_pct.iloc[0] if len(x) else np.nan


COLS = ["heat_nmbe_below_min_homes", "heat_nmbe_below_min_businesses", "heat_nmbe_inside_cold_dates_homes",
        "heat_nmbe_inside_cold_dates_businesses", "sum_heat_peak_err_pct_homes", "sum_heat_peak_err_pct_businesses",
        "cool_nmbe_above_max_homes", "cool_nmbe_above_max_businesses", "sum_cool_peak_err_pct_homes",
        "sum_cool_peak_err_pct_businesses"]
rows = []
for fs in ("u0", "u1", "u2", "u4", "dm"):
    rows.append({"rule": "package (homes E; businesses D4 heat, B cool)", "file_set": fs,
                 "heat_nmbe_below_min_homes": g("res", fs, "heat", "below_min"),
                 "heat_nmbe_below_min_businesses": g("com", fs, "heat", "below_min"),
                 "heat_nmbe_inside_cold_dates_homes": g("res", fs, "heat", "inside"),
                 "heat_nmbe_inside_cold_dates_businesses": g("com", fs, "heat", "inside"),
                 "sum_heat_peak_err_pct_homes": sp("res", fs, "heat"),
                 "sum_heat_peak_err_pct_businesses": sp("com", fs, "heat"),
                 "cool_nmbe_above_max_homes": g("res", fs, "cool", "above_max"),
                 "cool_nmbe_above_max_businesses": g("com", fs, "cool", "above_max"),
                 "sum_cool_peak_err_pct_homes": sp("res", fs, "cool"),
                 "sum_cool_peak_err_pct_businesses": sp("com", fs, "cool")})
SUM = pd.DataFrame(rows)
SUM.to_csv(cfg["out"] / "tables" / "b1_s6_summary.csv", index=False)

# match checks: every summary cell beside the WX2 cell of the rule it comes from
W = pd.read_csv(T2 / "s4h_summary.csv")
SRC = {c: ("E" if c.endswith("_homes") else ("D4" if c.startswith(("heat", "sum_heat")) else "B")) for c in COLS}
cmp = []
for _, r in SUM.iterrows():
    for c in COLS:
        wr = W[(W.rule == SRC[c]) & (W.file_set == r.file_set)]
        wv = wr[c].iloc[0] if len(wr) else np.nan
        pv = r[c]
        if not (np.isfinite(pv) or np.isfinite(wv)):
            continue
        rel = (pv - wv) / abs(wv) if np.isfinite(wv) and wv != 0 else np.nan
        sector = "homes" if c.endswith("_homes") else "businesses"
        cmp.append({"file_set": r.file_set, "cell": c, "sector": sector, "wx2_rule": SRC[c], "package": pv, "wx2": wv,
                    "difference": pv - wv, "relative_difference": rel,
                    "within_0_5pct": (bool(abs(rel) <= 0.005) if np.isfinite(rel) else bool(pv == wv))
                    if sector == "businesses" else ""})
C = pd.DataFrame(cmp)
C.to_csv(cfg["out"] / "tables" / "b1_s6_compare.csv", index=False)
print(SUM.round(3).to_string())
print(C[C.sector == "businesses"].round(5).to_string())
print(C[C.sector == "homes"].round(4).to_string())
