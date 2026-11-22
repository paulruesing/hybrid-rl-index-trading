"""
Toy tests for `src/pipeline/market_indices.py`: tz-aware yfinance index -> exchange-local dates, duplicate
removal, and the coverage stats (first real H/L, gaps, spikes). No network or database.
Run with `python tests/test_market_indices.py`.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline import market_indices as mi


def test_normalise_and_coverage():
    idx = pd.DatetimeIndex(pd.bdate_range("1994-12-26", periods=30)).tz_localize("America/New_York")
    c = 100 * np.exp(np.cumsum(np.full(30, 0.001)))
    d = pd.DataFrame({"Open": c, "High": c * 1.01, "Low": c * 0.99, "Close": c, "Volume": 0.0}, index=idx)
    d.iloc[:3, [1, 2]] = np.c_[c[:3], c[:3]]                 # first 3 days without a range
    d = pd.concat([d, d.iloc[[5]]])                          # a duplicate date
    d = d.drop(d.index[[10, 11, 12, 13, 14, 15, 16]])        # a 8-business-day hole
    d.iloc[20, d.columns.get_loc("Close")] *= 1.3            # a spike
    n = mi.normalise(d)
    assert n.index.tz is None and not n.index.duplicated().any() and n.index[0] == pd.Timestamp("1994-12-26")
    cov = mi.coverage("^GSPC", n)
    assert cov["first_real_HL"] == "1994-12-29"
    assert cov["gaps_gt5bd"] == 1 and cov["abs_1d_logret_gt15pct"] == 2   # into and out of the spike
    assert cov["covers_L_1996"] and cov["return_type"] == "price"


if __name__ == "__main__":
    test_normalise_and_coverage()
    print("1 passed")
