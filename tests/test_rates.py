"""
Pinned tests for `src/pipeline/rates.py` (PHASE1_PLAN.md Amendment 1 item 7, block E2a).

What is pinned: (1) a monthly average for month M is not usable before the first business day of M+2;
(2) a daily fixing for day d is not usable on d itself; (3) the splice windows are respected;
(4) parsing of both source formats. No network, no database.

Run with `python tests/test_rates.py`.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline import rates


def _sources():
    cm = pd.Series([3.0, 3.5, 4.0, 2.9, 2.8, 2.7],
                   index=pd.to_datetime(["1998-10-01", "1998-11-01", "1998-12-01",
                                         "1999-01-01", "1999-02-01", "1999-03-01"]), name="de_callmoney_m")
    eo_idx = pd.bdate_range("1999-01-04", "2019-10-10")
    eo = pd.Series(1.0, index=eo_idx, name="eonia_d")
    es_idx = pd.bdate_range("2019-10-01", "2019-10-31")
    es = pd.Series(-0.5, index=es_idx, name="estr_d")
    return {"de_callmoney_m": cm, "eonia_d": eo, "estr_d": es}


def test_monthly_publication_lag():
    a = rates.available_from(pd.to_datetime(["1998-12-01", "1999-01-01"]), "M")
    assert list(a) == [pd.Timestamp("1999-02-01"), pd.Timestamp("1999-03-01")]
    # 1998-11 average usable from 1999-01-01 is a holiday-ish Friday -> business-day roll: 1999-01-01 is a Fri
    a2 = rates.available_from(pd.to_datetime(["1998-11-01"]), "M")
    assert a2[0] == pd.Timestamp("1999-01-01")
    # a month whose M+2 first day is a weekend rolls forward
    a3 = rates.available_from(pd.to_datetime(["2020-06-01"]), "M")   # -> 2020-08-01 is a Saturday
    assert a3[0] == pd.Timestamp("2020-08-03")


def test_daily_not_usable_same_day():
    a = rates.available_from(pd.to_datetime(["2020-01-03"]), "D")   # Friday
    assert a[0] == pd.Timestamp("2020-01-06")


def test_asof_uses_only_available_rows_and_splice():
    src = _sources()
    t = pd.to_datetime(["1998-12-15", "1999-01-04", "1999-01-05", "2019-09-30", "2019-10-02", "2019-10-15"])
    pit = rates.cash_rate_asof(t, src)
    # 1998-12-15: Oct-98 average (usable from 1998-12-01); the Nov/Dec averages are not yet usable
    assert pit.loc["1998-12-15", "rate_pct"] == 3.0
    # 1999-01-04: Nov-98 average usable from 1999-01-01; EONIA 01-04 only from 01-05
    assert pit.loc["1999-01-04", "series_id"] == "de_callmoney_m" and pit.loc["1999-01-04", "rate_pct"] == 3.5
    assert pit.loc["1999-01-05", "series_id"] == "eonia_d"
    # 1999 monthly OECD rows are outside the splice window and never used
    assert "1999" not in str(pit.loc[pit["series_id"] == "de_callmoney_m", "obs_date"].max())[:4] or \
        pit.loc[pit["series_id"] == "de_callmoney_m", "obs_date"].max() <= pd.Timestamp("1998-12-31")
    # EONIA until 2019-09-30, €STR afterwards (with its own one-day lag)
    assert pit.loc["2019-09-30", "series_id"] == "eonia_d"
    assert pit.loc["2019-10-02", "series_id"] == "estr_d"
    assert pit.loc["2019-10-02", "obs_date"] == pd.Timestamp("2019-10-01")
    assert pit.loc["2019-10-15", "rate_pct"] == -0.5
    assert (pit["obs_date"] < pit.index).all()


def test_realised_accessor_no_lag_and_splice():
    src = _sources()
    d = pd.to_datetime(["1998-12-15", "1999-01-04", "1999-01-09", "2019-09-30", "2019-10-01"])
    r = rates.cash_rate_realised(d, src)
    assert r.loc["1998-12-15", "rate_pct"] == 4.0                      # Dec-98's own average (no lag)
    assert r.loc["1999-01-04", "series_id"] == "eonia_d" and r.loc["1999-01-04", "obs_date"] == pd.Timestamp("1999-01-04")
    assert r.loc["1999-01-09", "obs_date"] == pd.Timestamp("1999-01-08")  # Saturday -> last fixing
    assert r.loc["2019-09-30", "series_id"] == "eonia_d"
    assert r.loc["2019-10-01", "series_id"] == "estr_d" and r.loc["2019-10-01", "rate_pct"] == -0.5
    # differs from the as-of accessor exactly by the lag
    a = rates.cash_rate_asof(d, src)
    assert a.loc["1998-12-15", "rate_pct"] == 3.0 and a.loc["2019-10-01", "series_id"] == "eonia_d"


def test_single_series_accessors():
    s = pd.Series([1.0, 2.0, 3.0], index=pd.to_datetime(["2020-01-01", "2020-02-01", "2020-03-01"]))
    d = pd.to_datetime(["2020-02-14", "2020-03-02", "2020-04-15"])
    a = rates.single_series_asof(d, s, "M")
    assert np.isnan(a.iloc[0]) and a.iloc[1] == 1.0 and a.iloc[2] == 2.0      # Jan usable from Mar 2
    r = rates.single_series_realised(d, s, "M")
    assert list(r.values) == [2.0, 3.0, 3.0]                                 # own month; April ffilled


def test_parse_formats():
    fred = "observation_date,IRSTCI01DEM156N\n1987-12-01,3.5\n1988-01-01,\n1988-02-01,3.3\n"
    s = rates.parse_source("de_callmoney_m", fred)
    assert list(s.values) == [3.5, 3.3] and s.index[0] == pd.Timestamp("1987-12-01")
    ecb = "KEY,FREQ,TIME_PERIOD,OBS_VALUE\nX,D,2019-10-01,-0.549\nX,D,2019-10-02,-0.55\n"
    e = rates.parse_source("estr_d", ecb)
    assert np.isclose(e.iloc[0], -0.549) and len(e) == 2


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} passed")
