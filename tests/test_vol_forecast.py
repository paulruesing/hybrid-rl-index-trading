"""
Pinned tests for `src/pipeline/vol_forecast.py` (PHASE1_PLAN.md Amendment 1 items 5-7, block E2).

What is pinned:
(1) look-ahead: perturbing rv on/after decision day t never changes the forecast for t;
(2) the refit drops the last `horizon` feature rows (targets not yet realised), and every training
    target ends at or before refit-1;
(3) coefficients change only on the first trading day of a month;
(4) Parkinson starts at the first H != L day, applies the range floor, and is unbiased on a
    simulated Brownian path; HAR recovers a known persistent process (sanity, not a gate).

Pure numpy/pandas, no pytest dependency: run with `python tests/test_vol_forecast.py`.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline import vol_forecast as vf


def _rv(n=900, seed=0):
    """ Persistent log-variance AR(1) process on business days. """
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = 0.97 * x[i - 1] + 0.25 * rng.standard_normal()
    return pd.Series(1e-4 * np.exp(x), index=pd.bdate_range("2000-01-03", periods=n), name="rv")


def test_no_lookahead_perturbation():
    rv = _rv()
    base = vf.har_forecast(rv, min_train=200)
    checked = 0
    for t in (400, 431, 600, 899):
        bumped = rv.copy()
        bumped.iloc[t:] *= 50.0          # change everything on/after t
        f = vf.har_forecast(bumped, min_train=200)
        a, b = base["var_fcst"].iloc[t], f["var_fcst"].iloc[t]
        assert np.isfinite(a) and a == b, (t, a, b)
        assert base["info_date"].iloc[t] == rv.index[t - 1]
        checked += 1
    assert checked == 4


def test_refit_drops_last_horizon_rows():
    rv = _rv()
    h = 5
    d = vf.har_design(rv, horizon=h)
    R = 500
    rows = vf.training_rows(d, R)
    assert rows["target_end_pos"].max() <= R - 1
    assert rows["pos"].max() == R - 1 - h                  # exactly the last h rows before R dropped
    # those h rows do have (partially) computable targets in the full series -> they are excluded on purpose
    assert d.loc[d["pos"].between(R - h, R - 1), "target"].notna().all()
    # a target realised only through R itself must not be in the set
    assert not (rows["target_end_pos"] == R).any()


def test_refit_only_at_month_start():
    rv = _rv()
    f = vf.har_forecast(rv, min_train=200).dropna(subset=["var_fcst"])
    refits = pd.DatetimeIndex(f["refit_date"].unique())
    prev_day = pd.Series(rv.index[:-1], index=rv.index[1:])
    for r in refits:
        p = prev_day.get(r)
        assert p is None or p.month != r.month, r     # each refit date is the month's first trading day
    # refit date never after the decision day
    assert (pd.to_datetime(f["refit_date"]) <= f.index).all()


def test_parkinson_start_floor_and_bias():
    idx = pd.bdate_range("1993-12-01", periods=6000)
    rng = np.random.default_rng(1)
    sigma_d = 0.012
    n_sub = 390
    o, h, l, c = [], [], [], []
    p = 100.0
    for _ in idx:
        path = p * np.exp(np.cumsum(sigma_d / np.sqrt(n_sub) * rng.standard_normal(n_sub)))
        o.append(p); h.append(max(p, path.max())); l.append(min(p, path.min())); c.append(path[-1])
        p = path[-1]
    df = pd.DataFrame({"Open": o, "High": h, "Low": l, "Close": c}, index=idx)
    # first 9 days: no range (O=H=L=C, as in ^GDAXI before 1993-12-14)
    df.iloc[:9] = df.iloc[:9][["Close"]].values
    # one inconsistent day and one too-narrow day
    df.iloc[100, df.columns.get_loc("High")] = df.iloc[100]["Close"] * 0.99
    df.iloc[200, [1, 2]] = [df.iloc[200]["Close"] * (1 + 2e-5), df.iloc[200]["Close"]]
    rv = vf.parkinson_rv(df)
    assert rv.index[0] == idx[9]
    assert np.isnan(rv.loc[idx[100]]) and np.isnan(rv.loc[idx[200]])
    ann = np.sqrt(vf.TRADING_DAYS * rv.mean())
    # discrete monitoring biases the range down slightly; within 8% of the true vol
    assert abs(ann / (sigma_d * np.sqrt(vf.TRADING_DAYS)) - 1) < 0.08, ann


def test_hourly_rv_excludes_overnight():
    idx = pd.to_datetime(["2020-01-02 09:00", "2020-01-02 10:00", "2020-01-03 09:00", "2020-01-03 10:00"])
    s = pd.Series([100.0, 101.0, 120.0, 120.0], index=idx)
    r = vf.hourly_rv(s)
    assert np.isclose(r.loc["2020-01-02"], np.log(1.01) ** 2)
    assert r.loc["2020-01-03"] == 0.0                # the 101 -> 120 overnight jump is not counted


def test_close_to_close_rv():
    c = pd.Series([100.0, 110.0, 99.0], index=pd.bdate_range("2020-01-01", periods=3))
    r = vf.close_to_close_rv(c)
    assert len(r) == 2 and np.isclose(r.iloc[0], np.log(1.1) ** 2) and np.isclose(r.iloc[1], np.log(0.9) ** 2)


def test_har_tracks_persistent_process():
    rv = _rv(n=2500, seed=3)
    f = vf.har_forecast(rv, min_train=250)
    target = rv[::-1].rolling(5).mean()[::-1]         # mean rv[t..t+4], what the forecast at t targets
    j = pd.concat([np.log(f["var_fcst"]), np.log(target)], axis=1).dropna()
    r2 = 1 - ((j.iloc[:, 1] - j.iloc[:, 0]) ** 2).sum() / ((j.iloc[:, 1] - j.iloc[:, 1].mean()) ** 2).sum()
    assert r2 > 0.4, r2


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} passed")
