"""Rule C, kept only as the first step of rule E (homes).

Delivered heat and cooling of each home follow a time-of-week and temperature line (no cap, floored at zero). NREL's
equipment rules then turn delivered load into electricity: heat pump capacity = rated size x retention line, the
compressor at its COP line, backup at params equipment.csv backup_cop, resistance at its efficiency, fans and pumps
as a base-year ratio of delivered load.

Equipment kind per home (meta column c_kind): 'er' resistance, 'hp_elec' heat pump with electric backup, 'hp_fuel'
heat pump with fuel backup (2024 upgrade 4), 'fuel' fuel heat (fans and pumps only).
Needs meta columns eff, heat_size_kw, cool_size_kw, rated_kw, ret_a, ret_b, ret_floor, ret_cap.

Besides the heating and cooling totals, the rule returns the parts of each total (compressor or resistance heat,
backup heat, fans and pumps), used to share rule E's totals among the columns of the building files.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import _params
from .b import towt_fit, towt_predict
from .common import Batch, check_no_leak
from .equipment import bin_line, cop_line, fan_ratio, retention

HEAT_PARTS = ["heating", "heating_hp_bkup", "heating_fans_pumps", "heating_hp_bkup_fa"]
COOL_PARTS = ["cooling", "cooling_fans_pumps"]


def rule_c(fit: Batch, idx_t, T_t):
    check_no_leak(fit, "C")
    P = "equipment"
    cop_h0, cop_c0 = _params.num(P, "heat_cop_fallback"), _params.num(P, "cool_cop_fallback")
    bk_cop = _params.num(P, "backup_cop")
    lockout = _params.num(P, "hp_fuel_compressor_lockout_f")
    fuel_below = _params.num(P, "hp_fuel_backup_below_f")
    fuel_zero = _params.num(P, "fuel_backup_zero_kwh")
    n = fit.n
    Wh, Wc = fit.W["heat"], fit.W["cool"]
    ph = towt_fit(fit.idx, fit.T, fit.S["dl_heat"], Wh, "h")
    pc = towt_fit(fit.idx, fit.T, fit.S["dl_cool"], Wc, "c")
    dh = np.maximum(towt_predict(ph, idx_t, T_t, "h"), 0)
    dc = np.maximum(towt_predict(pc, idx_t, T_t, "c"), 0)
    m = fit.meta
    heat = np.zeros_like(dh)
    cool = np.zeros_like(dc)
    unmet_h = np.zeros_like(dh)
    unmet_c = np.zeros_like(dc)
    parts = {k: np.zeros_like(dh) for k in HEAT_PARTS + COOL_PARTS}
    rows = []
    for j in range(n):
        k = m.loc[j, "c_kind"]
        Tf, Tt = fit.T[:, j], T_t[:, j]
        r = {"rule": "C", "c_kind": k, "dl_heat_balance_f": ph["bal"][j], "dl_heat_slope": ph["slope"][j],
             "dl_heat_r2": ph["r2"][j], "dl_cool_balance_f": pc["bal"][j], "dl_cool_slope": pc["slope"][j],
             "dl_cool_r2": pc["r2"][j]}
        S = {s: fit.S[s][:, j] for s in fit.S}
        dlh_f, dlc_f = S["dl_heat"], S["dl_cool"]
        whj, wcj = Wh[:, j], Wc[:, j]
        # fan and pump ratios (base year); the heating fans are shared between the two fan columns by their base-year sums
        fans_h = S["heating_fans_pumps"] + S["heating_hp_bkup_fa"]
        fh = fan_ratio(fans_h, dlh_f, whj)
        fcr = fan_ratio(S["cooling_fans_pumps"], dlc_f, wcj)
        tot_fa = fans_h[whj].sum()
        fa_share = S["heating_hp_bkup_fa"][whj].sum() / tot_fa if tot_fa > 0 else 0.0
        # cooling
        csz = m.loc[j, "cool_size_kw"]
        csz_src = "metadata size"
        if not np.isfinite(csz) or csz <= 0:
            csz = float(np.nanmax(dlc_f[wcj])) if wcj.any() else 0.0
            csz_src = "ASSUMPTION: largest base-year delivered cooling"
        a, b, nb = bin_line(Tf, dlc_f, S["cooling"], wcj & (S["cooling"] > 0))
        cop_c = cop_line(Tt, a, b, cop_c0)
        served = np.minimum(dc[:, j], csz)
        unmet_c[:, j] = dc[:, j] - served
        cool[:, j] = served / cop_c + fcr * served
        parts["cooling"][:, j] = served / cop_c
        parts["cooling_fans_pumps"][:, j] = fcr * served
        r.update({"cool_cop_a": a, "cool_cop_b": b, "cool_cop_bins": nb, "cool_size_kw": csz, "cool_size_source": csz_src,
                  "fan_ratio_heat": fh, "fan_ratio_cool": fcr})
        # heating
        dhj = dh[:, j]
        if k == "er":
            eff = m.loc[j, "eff"]
            hsz = m.loc[j, "heat_size_kw"]
            src = "metadata size"
            if not np.isfinite(hsz) or hsz <= 0:
                hsz = float(np.nanmax(dlh_f[whj]))
                src = "ASSUMPTION: largest base-year delivered heat"
            served = np.minimum(dhj, hsz)
            unmet_h[:, j] = dhj - served
            heat[:, j] = served / eff + fh * served
            parts["heating"][:, j] = served / eff
            fan = fh * served
            r.update({"eff": eff, "heat_size_kw": hsz, "heat_size_source": src})
        elif k in ("hp_elec", "hp_fuel"):
            bk = S["heating_hp_bkup"]
            fuel = S.get("fuel_bkup", np.zeros_like(bk))
            if k == "hp_elec":
                comp = dlh_f - bk * bk_cop
                mk = whj & (S["heating"] > 0)
            else:
                comp = dlh_f
                mk = whj & (S["heating"] > 0) & (fuel <= fuel_zero)
            a, b, nb = bin_line(Tf, comp, S["heating"], mk)
            cop_h = cop_line(Tt, a, b, cop_h0)
            ret = retention(Tt, m.loc[j, "ret_a"], m.loc[j, "ret_b"], m.loc[j, "ret_floor"], m.loc[j, "ret_cap"])
            cap = m.loc[j, "rated_kw"] * ret
            if k == "hp_elec":
                compq = np.minimum(dhj, cap)
                back = dhj - compq
                heat[:, j] = compq / cop_h + back / bk_cop + fh * dhj
                parts["heating"][:, j] = compq / cop_h
                parts["heating_hp_bkup"][:, j] = back / bk_cop
                fan = fh * dhj
            else:
                compq = np.where(Tt < lockout, 0.0, np.minimum(dhj, cap))
                rest = dhj - compq
                unmet_h[:, j] = np.where(Tt >= fuel_below, rest, 0.0)
                fan = fh * (compq + np.where(Tt < fuel_below, rest, 0.0))
                heat[:, j] = compq / cop_h + fan
                parts["heating"][:, j] = compq / cop_h
            r.update({"heat_cop_a": a, "heat_cop_b": b, "heat_cop_bins": nb, "rated_kw": m.loc[j, "rated_kw"],
                      "ret_line": m.loc[j, "ret_line"], "ret_a": m.loc[j, "ret_a"], "ret_b": m.loc[j, "ret_b"],
                      "ret_floor": m.loc[j, "ret_floor"], "ret_cap": m.loc[j, "ret_cap"]})
        else:  # fuel-heated: fans and pumps only
            fan = fh * dhj
            heat[:, j] = fan
        parts["heating_fans_pumps"][:, j] = fan * (1 - fa_share)
        parts["heating_hp_bkup_fa"][:, j] = fan * fa_share
        rows.append(r)
    out = {"heat": heat, "cool": cool, "unmet_heat": unmet_h, "unmet_cool": unmet_c, "dl_heat": dh, "dl_cool": dc,
           "parts": parts}
    return out, pd.DataFrame(rows)
