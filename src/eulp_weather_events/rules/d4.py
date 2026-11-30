"""Rule D4: the random forest of Victor-Gallardo et al. 2025 (https://doi.org/10.1109/EPEC65543.2025.11230441, code
https://github.com/DeltaE/c-ml-demand-eulp/tree/63cb8c0116b9a6399e23ce9a42bc2b821af4281d) on the indoor-outdoor
temperature difference (heating setpoint minus outdoor temperature; outdoor temperature minus cooling setpoint) with
building features, pooled over the buildings of one call (one heating class).

The package uses it for the business heating series. The home form of the rule, and with it the fan and pump ratio
fix that only the home form needs, is not part of the package: homes take rule E, and business fans are a series of
their own (rule B).
"""
from __future__ import annotations

import numpy as np

from .common import Batch, check_no_leak, forest, rows_cap, sample_rows


def rule_d4(fit: Batch, idx_t, T_t, featcols, series=("heat",), cap_rows=None):
    """Businesses. series: any of 'heat', 'cool', 'fans' (one forest each). Returns predictions and an info dict."""
    check_no_leak(fit, "D4")
    cap_rows = rows_cap() if cap_rows is None else cap_rows
    h, n = fit.T.shape
    ht = T_t.shape[0]
    m = fit.meta
    sph = m["sp_heat_f"].to_numpy(float)
    spc = m["sp_cool_f"].to_numpy(float)
    dh_f = (sph[None, :] - fit.T)
    dc_f = (fit.T - spc[None, :])
    dh_t = (sph[None, :] - T_t)
    dc_t = (T_t - spc[None, :])
    F = m[featcols].to_numpy(float) if featcols else np.zeros((n, 0))

    def stack(diff, extra=None, H=h):
        cols = [diff.reshape(-1, order="F")]
        if extra is not None:
            cols.append(extra.reshape(-1, order="F"))
        for k in range(F.shape[1]):
            cols.append(np.repeat(F[:, k], H))
        return np.column_stack(cols)

    def flat(a):
        return a.reshape(-1, order="F")

    out = {}
    info = {"rule": "D4", "features": "diff" + ("" if not featcols else " + " + " ".join(featcols)), "rows_cap": cap_rows}
    Wh, Wc = flat(fit.W["heat"]), flat(fit.W["cool"])
    for s, diff_f, diff_t, W in (("heat", dh_f, dh_t, Wh), ("cool", dc_f, dc_t, Wc)):
        if s not in series:
            continue
        sel = np.flatnonzero(W)[sample_rows(W.sum(), cap_rows)]
        rf = forest().fit(stack(diff_f)[sel], flat(fit.S[s])[sel])
        out[s] = np.maximum(rf.predict(stack(diff_t, H=ht)).reshape(ht, n, order="F"), 0)
        del rf
        info[f"rows_{s}"] = len(sel)
    if "fans" in series:
        W = Wh & Wc
        sel = np.flatnonzero(W)[sample_rows(W.sum(), cap_rows)]
        rf = forest().fit(stack(dh_f, dc_f)[sel], flat(fit.S["fans"])[sel])
        out["fans"] = np.maximum(rf.predict(stack(dh_t, dc_t, H=ht)).reshape(ht, n, order="F"), 0)
        del rf
        info["rows_fans"] = len(sel)
    return out, info
