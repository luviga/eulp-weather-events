"""Rule B: time-of-week and temperature line on electricity per building, capped at the building's largest base-year
value (Mathieu et al. 2011, https://doi.org/10.1109/TSG.2011.2145010). The package uses it for the business cooling
series and the business fans and pumps series; homes take rule E.

The time-of-week and temperature fit (towt_fit) is also the delivered-load line of rule C.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import _params
from .common import Batch, check_no_leak, gmeans, grid, how_of


def towt_fit(idx, T, Y, W, side):
    """168 constants + one change-point term (side 'h' or 'c'), slope >= 0, balance on the whole-deg-F grid.
    Returns dict of arrays (n): bal, slope, r2, and consts (168 x n)."""
    how = how_of(idx)
    Wf = W.astype(float)
    Y0 = np.where(W, Y, 0.0)
    my, _ = gmeans(how, Y0, Wf)
    gm = np.nanmean(np.where(np.isnan(my), np.nan, my), axis=0)
    my = np.where(np.isnan(my), gm, my)
    Yt = (Y0 - my[how]) * Wf
    tot = Wf.sum(0)
    ybar = (Y0 * Wf).sum(0) / np.maximum(tot, 1)
    sst = (((Y0 - ybar) * Wf) ** 2).sum(0)
    syy = (Yt ** 2).sum(0)
    best = syy.copy()
    out = {"bal": np.full(Y.shape[1], np.nan), "slope": np.zeros(Y.shape[1])}
    g = grid(side)
    for b in g:
        X = np.maximum(b - T, 0) if side == "h" else np.maximum(T - b, 0)
        mx, _ = gmeans(how, X * Wf, Wf)
        mx = np.where(np.isnan(mx), 0, mx)
        Xt = (X - mx[how]) * Wf
        sxx = (Xt ** 2).sum(0)
        sxy = (Xt * Yt).sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            s = np.where(sxx > 0, sxy / sxx, 0)
        s = np.maximum(s, 0)
        sse = syy - s * sxy
        better = (sse < best - 1e-12) & (s > 0)
        best = np.where(better, sse, best)
        out["bal"] = np.where(better, b, out["bal"])
        out["slope"] = np.where(better, s, out["slope"])
    # constants given the chosen term
    bal = np.where(np.isnan(out["bal"]), g[0], out["bal"])
    X = np.maximum(bal - T, 0) if side == "h" else np.maximum(T - bal, 0)
    X = np.where(np.isnan(out["bal"]), 0, X)
    c, _ = gmeans(how, (Y0 - out["slope"] * X) * Wf, Wf)
    gm = np.nanmean(c, axis=0)
    out["consts"] = np.where(np.isnan(c), gm, c)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["r2"] = np.where(sst > 0, 1 - best / sst, np.nan)
    return out


def towt_predict(par, idx_t, T_t, side):
    how = how_of(idx_t)
    bal = np.where(np.isnan(par["bal"]), 0, par["bal"])
    X = np.maximum(bal - T_t, 0) if side == "h" else np.maximum(T_t - bal, 0)
    X = np.where(np.isnan(par["bal"]), 0, X)
    return par["consts"][how[:, None], np.arange(T_t.shape[1])[None, :]] + par["slope"] * X


def towt2_fit(idx, T, Y, W):
    """168 constants + heating term + cooling term (Th <= Tc), both slopes >= 0 (business fans and pumps)."""
    how = how_of(idx)
    Wf = W.astype(float)
    Y0 = np.where(W, Y, 0.0)
    my, _ = gmeans(how, Y0, Wf)
    my = np.where(np.isnan(my), np.nanmean(my, axis=0), my)
    Yt = (Y0 - my[how]) * Wf
    tot = Wf.sum(0)
    ybar = (Y0 * Wf).sum(0) / np.maximum(tot, 1)
    sst = (((Y0 - ybar) * Wf) ** 2).sum(0)
    syy = (Yt ** 2).sum(0)
    hgrid, cgrid = grid("h"), grid("c")

    def tilde(X):
        mx, _ = gmeans(how, X * Wf, Wf)
        mx = np.where(np.isnan(mx), 0, mx)
        return (X - mx[how]) * Wf

    XC = {b: tilde(np.maximum(T - b, 0)) for b in cgrid}
    SC = {b: ((XC[b] ** 2).sum(0), (XC[b] * Yt).sum(0)) for b in cgrid}
    n = Y.shape[1]
    best = syy.copy()
    o = {k: np.full(n, np.nan) for k in ["th", "tc"]}
    o.update({"bh": np.zeros(n), "bc": np.zeros(n)})
    for th in hgrid:
        Xh = tilde(np.maximum(th - T, 0))
        shh = (Xh ** 2).sum(0)
        shy = (Xh * Yt).sum(0)
        for tc in cgrid[cgrid >= th]:
            scc, scy = SC[tc]
            shc = (Xh * XC[tc]).sum(0)
            det = shh * scc - shc ** 2
            with np.errstate(invalid="ignore", divide="ignore"):
                bh = np.where(det > 0, (scc * shy - shc * scy) / det, 0)
                bc = np.where(det > 0, (shh * scy - shc * shy) / det, 0)
            ok = (bh >= 0) & (bc >= 0) & (det > 0)
            sse = syy - bh * shy - bc * scy
            better = ok & (sse < best - 1e-12)
            best = np.where(better, sse, best)
            for k, v in (("th", th), ("tc", tc), ("bh", bh), ("bc", bc)):
                o[k] = np.where(better, v, o[k])
    th, tc = _off(o)
    X = o["bh"] * np.maximum(th - T, 0) + o["bc"] * np.maximum(T - tc, 0)
    c, _ = gmeans(how, (Y0 - X) * Wf, Wf)
    o["consts"] = np.where(np.isnan(c), np.nanmean(c, axis=0), c)
    with np.errstate(invalid="ignore", divide="ignore"):
        o["r2"] = np.where(sst > 0, 1 - best / sst, np.nan)
    return o


def _off(o):
    """Balances with the inactive values of params model.csv where no term was found."""
    th = np.where(np.isnan(o["th"]), _params.num("model", "towt.fans_no_heat_balance_f"), o["th"])
    tc = np.where(np.isnan(o["tc"]), _params.num("model", "towt.fans_no_cool_balance_f"), o["tc"])
    return th, tc


def towt2_predict(o, idx_t, T_t):
    how = how_of(idx_t)
    th, tc = _off(o)
    return (o["consts"][how[:, None], np.arange(T_t.shape[1])[None, :]] + o["bh"] * np.maximum(th - T_t, 0)
            + o["bc"] * np.maximum(T_t - tc, 0))


def rule_b(fit: Batch, idx_t, T_t, sector, series=None):
    """Capped TOWT on electricity. series: which of 'heat', 'cool', 'fans' (businesses) to fit; default all.
    Returns capped predictions (h_t x n per series) and a parameter table (one row per building)."""
    check_no_leak(fit, "B")
    if series is None:
        series = ("heat", "cool") + (("fans",) if sector == "com" else ())
    out, par = {}, {"rule": "B"}
    for s, side in (("heat", "h"), ("cool", "c")):
        if s not in series:
            continue
        W = fit.W[s]
        p = towt_fit(fit.idx, fit.T, fit.S[s], W, side)
        cap = np.nanmax(np.where(W, fit.S[s], np.nan), axis=0)
        y = towt_predict(p, idx_t, T_t, side)
        out[s] = np.clip(y, 0, cap)
        par.update({f"{s}_balance_f": p["bal"], f"{s}_slope_kw_per_f": p["slope"], f"{s}_r2": p["r2"], f"{s}_cap_kw": cap})
    if sector == "com" and "fans" in series:
        W = fit.W["heat"] & fit.W["cool"]
        o = towt2_fit(fit.idx, fit.T, fit.S["fans"], W)
        cap = np.nanmax(np.where(W, fit.S["fans"], np.nan), axis=0)
        y = towt2_predict(o, idx_t, T_t)
        out["fans"] = np.clip(y, 0, cap)
        par.update({"fans_heat_balance_f": o["th"], "fans_heat_slope": o["bh"], "fans_cool_balance_f": o["tc"],
                    "fans_cool_slope": o["bc"], "fans_r2": o["r2"], "fans_cap_kw": cap})
    return out, pd.DataFrame(par)
