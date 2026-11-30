"""Error function of validation/blind_fill.py on synthetic series."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "validation"))
import blind_fill  # noqa: E402


def test_errors_are_filled_minus_reported_on_shared_hours():
    idx = pd.date_range("2021-02-14 01:00", periods=6, freq="h")
    reported = pd.Series([10.0, np.nan, 12.0, 13.0, 14.0, 15.0], index=idx)
    filled = pd.Series([11.0, 20.0, np.nan, 10.0, 14.0, 19.0], index=idx)
    e = blind_fill.errors(filled, reported)
    assert list(e.index) == [idx[0], idx[3], idx[4], idx[5]]
    np.testing.assert_allclose(e.to_numpy(), [1.0, -3.0, 0.0, 4.0])


def test_summary_figures():
    s = blind_fill.summary([1.0, -3.0, 0.0, 4.0])
    assert s["hours"] == 4
    assert s["mean_f"] == pytest.approx(0.5)
    assert s["mae_f"] == pytest.approx(2.0)
    assert s["rms_f"] == pytest.approx(np.sqrt(26 / 4))
    assert s["p5_f"] == pytest.approx(np.percentile([1, -3, 0, 4], 5))
    assert s["p95_f"] == pytest.approx(np.percentile([1, -3, 0, 4], 95))
    assert s["share_within_3f"] == pytest.approx(0.75)


def test_summary_of_nothing():
    s = blind_fill.summary([])
    assert s["hours"] == 0 and np.isnan(s["rms_f"])


def test_straight_line_pair_is_exact_on_a_line():
    """Test B hides reported pairs at window positions 2 and 3, 5 and 6, ...; on a straight line the error is 0."""
    full = pd.date_range("2021-02-13 20:00", periods=40, freq="h")
    s = pd.Series(np.arange(40, dtype=float), index=full)
    idx_ev = full[5:29]
    row, err = blind_fill.test_b_station("x", idx_ev, {"x": s})
    assert row["pairs_hidden"] == 7
    assert len(err) == 14 and np.allclose(err.to_numpy(), 0.0)
