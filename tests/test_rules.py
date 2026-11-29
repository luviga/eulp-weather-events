"""Each rule recovers known parameters of synthetic buildings."""
import numpy as np
import pandas as pd

from eulp_weather_events import meta as meta_mod
from eulp_weather_events.inject import fit_predict
from eulp_weather_events.rules import Batch, rule_b, rule_c, rule_d4, rule_e, towt_fit
from eulp_weather_events.rules.b import towt2_fit
from eulp_weather_events.rules.equipment import capacity_line, retention, retention_params
from eulp_weather_events.temperature import rule_form

import synth


def ones(h, n):
    return {"heat": np.ones((h, n), bool), "cool": np.ones((h, n), bool)}


def test_towt_recovers_balance_and_slope():
    idx = synth.hours()
    T = np.column_stack([synth.temp(idx, k) for k in range(3)])
    c = synth.consts(3)
    Y = synth.towt_series(idx, T, c, th=55, bh=0.4)
    p = towt_fit(idx, T, Y, np.ones_like(Y, bool), "h")
    assert np.all(p["bal"] == 55)
    np.testing.assert_allclose(p["slope"], 0.4, rtol=1e-9)
    np.testing.assert_allclose(p["consts"], c, atol=1e-9)
    Yc = synth.towt_series(idx, T, c, tc=78, bc=0.7)
    pc = towt_fit(idx, T, Yc, np.ones_like(Y, bool), "c")
    assert np.all(pc["bal"] == 78)
    np.testing.assert_allclose(pc["slope"], 0.7, rtol=1e-9)


def test_rule_b_cap_and_fans_terms():
    idx = synth.hours()
    n = 2
    T = np.column_stack([synth.temp(idx, k) for k in range(n)])
    c = synth.consts(n)
    S = {"heat": synth.towt_series(idx, T, c, th=50, bh=0.3), "cool": synth.towt_series(idx, T, c, tc=75, bc=0.5),
         "fans": synth.towt_series(idx, T, c, th=45, bh=0.1, tc=80, bc=0.2)}
    fit = Batch(idx, T, S, ones(len(idx), n), pd.DataFrame(index=range(n)), 2018)
    o = towt2_fit(idx, T, S["fans"], np.ones_like(T, bool))
    assert np.all(o["th"] == 45) and np.all(o["tc"] == 80)
    np.testing.assert_allclose(o["bh"], 0.1, rtol=1e-6)
    np.testing.assert_allclose(o["bc"], 0.2, rtol=1e-6)
    Tt = np.full((24, n), -20.0)  # far colder than the base year
    out, par = rule_b(fit, idx[:24], Tt, "com")
    np.testing.assert_allclose(out["heat"].max(0), S["heat"].max(0))  # capped at the largest base-year value
    assert (par["heat_balance_f"] == 50).all()


def _er_homes(n=4):
    idx, T, S = synth.res_hourly(n)
    base = synth.res_meta_rows(n, "er")
    m = meta_mod.res_meta(base)
    m.index = [str(b) for b in m.index]
    return idx, T, S, m


def test_rule_c_resistance_home():
    idx, T, S, m = _er_homes()
    T3 = rule_form(T, "res")
    fit = Batch(idx, T3, S, ones(len(idx), 4), m, 2018)
    Tt = np.full((48, 4), 20.0)
    out, par = rule_c(fit, idx[:48], Tt)
    assert (par["dl_heat_balance_f"] == 55).all()
    np.testing.assert_allclose(par["dl_heat_slope"], 0.15, rtol=1e-6)
    # delivered heat at 20 deg F = constants + 0.15 x 35; electricity = delivered (efficiency 1) + 5% fans,
    # capped at the 60 kBtu/h heater
    c = synth.consts(4, 1, 0.1)
    from eulp_weather_events.rules.common import how_of
    dl = c[how_of(idx[:48])] + 0.15 * 35
    np.testing.assert_allclose(out["heat"], np.minimum(dl, 60 * 0.29307107) * 1.05, rtol=1e-6)
    np.testing.assert_allclose(sum(out["parts"][p] for p in
                                   ["heating", "heating_hp_bkup", "heating_fans_pumps", "heating_hp_bkup_fa"]),
                               out["heat"], rtol=1e-12)


def test_rule_c_heat_pump_backup_from_retention():
    n = 3
    idx, T, S = synth.res_hourly(n, bh=0.6)
    T3 = rule_form(T, "res")
    # heat pump with COP 2.5 and no backup in the base year
    S = dict(S)
    S["heating"] = S["dl_heat"] / 2.5
    base = synth.res_meta_rows(n, "hp")
    m = meta_mod.res_meta(base)  # existing heat pump line
    assert (m.ret_line == "existing").all()
    fit = Batch(idx, T3, S, ones(len(idx), n), m.reset_index(drop=True), 2018)
    Tt = np.full((24, n), 5.0)
    out, par = rule_c(fit, idx[:24], Tt)
    p = retention_params("existing")
    cap = 60 * 0.29307107 * retention(5.0, p["a"], p["b"], p["floor"], p["cap"])
    np.testing.assert_allclose(retention(5.0, p["a"], p["b"], p["floor"], p["cap"]), 0.50, rtol=1e-12)
    dl = out["dl_heat"]
    np.testing.assert_allclose(out["parts"]["heating_hp_bkup"], np.maximum(dl - cap, 0), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(par["heat_cop_a"] + par["heat_cop_b"] * 30, 2.5, rtol=1e-6)


def test_rule_e_adds_nothing_when_c_is_exact():
    idx, T, S, m = _er_homes()
    T3 = rule_form(T, "res")
    S2 = dict(S)
    S2["heat"] = S["heating"] + S["heating_fans_pumps"]
    S2["cool"] = S["cooling"] + S["cooling_fans_pumps"]
    S2["fuel_bkup"] = np.zeros_like(S["heating"])
    fit = Batch(idx, T3, S2, ones(len(idx), 4), m.reset_index(drop=True), 2018)
    Tt = T3[:200] - 15
    c_t, _ = rule_c(fit, idx[:200], Tt)
    c_in, _ = rule_c(fit, idx, T3)
    e, _ = rule_e(fit, c_in, c_t, idx[:200], Tt, meta_mod.feature_columns(m))
    np.testing.assert_allclose(e["heat"], c_t["heat"], atol=0.02 * c_t["heat"].mean())


def test_rule_d4_learns_heating_inside_range():
    idx = synth.hours()
    n = 6
    T = np.column_stack([synth.temp(idx, k) for k in range(n)])
    base = synth.com_meta_rows(n)
    m = meta_mod.com_meta(base).reset_index(drop=True)
    k = np.linspace(0.5, 1.0, n)
    S = {"heat": k * np.maximum(68 - T, 0)}
    fit = Batch(idx, T, S, ones(len(idx), n), m, 2018)
    Tt = np.full((10, n), 40.0)
    out, info = rule_d4(fit, idx[:10], Tt, meta_mod.feature_columns(m))
    np.testing.assert_allclose(out["heat"].mean(0), k * 28, rtol=0.05)


def test_capacity_line_recovers_line():
    rng = np.random.default_rng(3)
    h, n = 2000, 40
    T = rng.uniform(5, 30, (h, n))
    rated = np.full(n, 10.0)
    a, b = 0.45, 0.006
    dl = np.full((h, n), 12.0)
    comp = rated * (a + b * (np.floor(T / 5) * 5 + 2.5))  # compressor heat at the bin centre
    bk = dl - comp
    r = capacity_line(T, dl, bk, rated, np.ones(h, bool))
    assert list(r["bins_used"].bin_lo_f) == [5.0, 10.0, 15.0, 20.0]  # upper edges at or below 25 deg F
    np.testing.assert_allclose([r["a"], r["b"]], [a, b], rtol=1e-6)


def test_fit_predict_business_assembly():
    idx = synth.hours()
    n = 4
    T = np.column_stack([synth.temp(idx, k) for k in range(n)])
    base = synth.com_meta_rows(n)
    m = meta_mod.com_meta(base)
    c = synth.consts(n)
    S = {"heating": np.maximum(68 - T, 0) * 0.5, "cooling": synth.towt_series(idx, T, c, tc=75, bc=0.4),
         "heat_rejection": np.zeros_like(T), "fans": synth.towt_series(idx, T, c, tc=80, bc=0.1),
         "pumps": np.zeros_like(T), "heat_recovery": np.zeros_like(T)}
    tot, cp, info = fit_predict("com", idx, T, S, m, idx[:24], T[:24], 2018)
    assert cp is None and set(tot) == {"heat", "cool", "fans"}
    assert info[0]["rule_heat"] == "D4" and info[0]["rule_cool"] == "B"
