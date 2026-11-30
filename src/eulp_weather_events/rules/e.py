"""Rule E (homes): rule C plus a random forest, pooled over the homes of one call (one heating class), that learns
C's base-year residual. Its features are hour of day, day type, building features and the temperature clipped to the
building's base-year range, so the forest only learns inside the fitted temperature range; outside it, the change
comes from rule C's line and equipment step. One forest per series (heat, cool)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import Batch, check_no_leak, forest, rows_cap, sample_rows


def rule_e(fit: Batch, c_fit_pred, c_tgt_pred, idx_t, T_t, featcols, cap_rows=None):
    check_no_leak(fit, "E")
    cap_rows = rows_cap() if cap_rows is None else cap_rows
    h, n = fit.T.shape
    ht = T_t.shape[0]
    F = fit.meta[featcols].to_numpy(float) if featcols else np.zeros((n, 0))
    lo, hi = np.nanmin(fit.T, axis=0), np.nanmax(fit.T, axis=0)

    def feats(idx, T, H):
        s = pd.DatetimeIndex(idx) - pd.Timedelta(hours=1)
        hr = np.tile(np.asarray(s.hour), n)
        wk = np.tile(np.asarray(s.day_of_week >= 5).astype(int), n)
        tc = np.clip(T, lo, hi).reshape(-1, order="F")
        cols = [hr, wk, tc] + [np.repeat(F[:, k], H) for k in range(F.shape[1])]
        return np.column_stack(cols)

    Xf = feats(fit.idx, fit.T, h)
    Xt = feats(idx_t, T_t, ht)
    out = {}
    for s in ("heat", "cool"):
        W = fit.W[s].reshape(-1, order="F")
        res = (fit.S[s] - c_fit_pred[s]).reshape(-1, order="F")
        ok = W & np.isfinite(res)
        sel = np.flatnonzero(ok)[sample_rows(ok.sum(), cap_rows)]
        rf = forest().fit(Xf[sel], res[sel])
        out[s] = np.maximum(c_tgt_pred[s] + rf.predict(Xt).reshape(ht, n, order="F"), 0)
        del rf
    return out, {"rule": "E", "features": "hour, day type, clipped temperature"
                 + ("" if not featcols else " + " + " ".join(featcols))}
