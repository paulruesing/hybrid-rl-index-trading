"""
Pinned tests for `src/pipeline/phase2_basket.py` (PHASE2_PLAN §3, P2-A1, P2-A2; reviewer R7b notes a-c).

What is pinned:
- Fills move forward on local holidays and never use a stale close.
- FX is the last fixing on or before the date, never a later one.
- Information dates are strictly before k.
- The French dividend accrual compounds to the monthly figure.
- Inverse-vol weights at m ignore windows m−1 and m.
- The cost, band and drift accounting.
- EUR conversion and the hedged formula.
- **Look-ahead perturbation per B0 signal:** changing data dated ≥ k leaves the signal at k unchanged, and
  changing data dated k−1 changes it.
- B2's newest month is m−3.
- The B0 bootstrap draws whole months once per replicate (joint across indices).

No network, no database. Run with `python tests/test_phase2_basket.py`.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline import phase2_basket as pb


def _bdays(a, b):
    return pd.bdate_range(a, b)


def test_fill_moves_forward_and_nat_before_start():
    k = pd.Series(pd.to_datetime(["2019-12-02", "2020-01-02", "2020-02-03"]),
                  index=pd.PeriodIndex(["2019-12", "2020-01", "2020-02"], freq="M"))
    local = _bdays("2019-12-10", "2020-03-01").drop(pd.Timestamp("2020-01-02"))  # holiday on k
    f = pb.fill_dates(local, k)
    assert pd.isna(f.iloc[0])                         # k before the series starts: no fill
    assert f.iloc[1] == pd.Timestamp("2020-01-03")    # forward, not 2019-12-31
    assert f.iloc[2] == pd.Timestamp("2020-02-03")


def test_fill_gap_raises():
    k = pd.Series(pd.to_datetime(["2020-01-02"]), index=pd.PeriodIndex(["2020-01"], freq="M"))
    local = pd.DatetimeIndex(["2019-12-01", "2020-01-20"])
    try:
        pb.fill_dates(local, k)
    except ValueError:
        return
    raise AssertionError("a 18-day gap was accepted")


def test_fx_asof_last_on_or_before():
    fx = pd.Series([1.0, 1.2], index=pd.to_datetime(["2020-01-02", "2020-01-06"]))
    v = pb.fx_asof(fx, pd.to_datetime(["2020-01-01", "2020-01-03", "2020-01-06", "2020-01-07"]))
    assert np.isnan(v.iloc[0]) and v.iloc[1] == 1.0 and v.iloc[2] == 1.2 and v.iloc[3] == 1.2


def test_info_dates_strictly_before_k():
    k = pd.Series(pd.to_datetime(["2020-01-02", "2020-02-03"]), index=pd.PeriodIndex(["2020-01", "2020-02"], freq="M"))
    d = pb.info_dates(_bdays("2019-12-01", "2020-03-01"), k)
    # bdate_range has no holidays, so 2020-01-01 is a "session" here: the newest session strictly before k
    assert d.iloc[0] == pd.Timestamp("2020-01-01") and d.iloc[1] == pd.Timestamp("2020-01-31")


def test_tr_dividend_accrual():
    p = pd.Series(100.0, index=_bdays("2020-01-01", "2020-03-31"), name="X")
    d = pd.Series([1.2, 1.2, 1.2], index=pd.to_datetime(["2020-01-01", "2020-02-01", "2020-03-01"]))
    tr = pb.tr_from_price(p, div_monthly_pct=d)
    feb = tr.loc["2020-02"]
    jan_last = tr.loc["2020-01"].iloc[-1]
    assert np.isclose(feb.iloc[-1] / jan_last, 1.012), feb.iloc[-1] / jan_last
    # months after the dividend series end use the mean of its last 12 observations
    p2 = pd.Series(100.0, index=_bdays("2020-01-01", "2020-04-30"), name="X")
    tr2 = pb.tr_from_price(p2, div_monthly_pct=d)
    assert np.isclose(tr2.loc["2020-04"].iloc[-1] / tr2.loc["2020-03"].iloc[-1], 1.012)
    # +1 pp p.a. shift
    tr3 = pb.tr_from_price(p, div_monthly_pct=d, shift_pp=1.2)
    assert np.isclose(tr3.loc["2020-02"].iloc[-1] / tr3.loc["2020-01"].iloc[-1], 1.013)


def test_weights_ignore_windows_m_minus_1_and_m():
    idx = pd.period_range("2000-01", periods=60, freq="M")
    rng = np.random.default_rng(1)
    r = pd.DataFrame(rng.normal(0, 0.04, (60, 4)), index=idx, columns=list(pb.U4))
    w = pb.target_weights("A_ER", r)
    m = idx[50]
    for lag in (0, 1):
        r2 = r.copy()
        r2.loc[idx[50 - lag], "FTSE"] = 0.9
        assert np.allclose(pb.target_weights("A_ER", r2).loc[m].values, w.loc[m].values), f"lag {lag} leaked"
    r3 = r.copy()
    r3.loc[idx[48], "FTSE"] = 0.9
    assert not np.allclose(pb.target_weights("A_ER", r3).loc[m].values, w.loc[m].values)
    assert w.loc[idx[36]].isna().any() and not w.loc[idx[37]].isna().any()   # windows 0..35 = m−37..m−2 at m = 37
    assert np.isclose(w.loc[m].sum(), 1.0)


def test_simulate_costs_band_drift():
    idx = pd.period_range("2000-01", periods=3, freq="M")
    r = pd.DataFrame({"A": [0.10, 0.0, 0.0], "B": [0.0, 0.0, 0.0]}, index=idx)
    t = pd.DataFrame(0.5, index=idx, columns=["A", "B"])
    cash = pd.Series(0.0, index=idx)
    res = pb.simulate(t, r, cash, {"A": 0.0, "B": 0.0}, idx, band=0.02, commission=0.001, half_spread=0.0005)
    # month 1: buy 100% → cost 0.0015; gross 5%
    assert np.isclose(res.returns.iloc[0], 0.05 - 0.0015)
    # after drift A = 0.55/1.05 = 0.5238 → |Δ| 2.38 pp > band → rebalance both: turnover 2*0.0238
    assert np.isclose(res.turnover.iloc[1], 2 * (0.55 / 1.05 - 0.5))
    # within band: no trade
    t2 = t.copy()
    t2.loc[idx[2]] = [0.51, 0.49]
    res2 = pb.simulate(t2, r, cash, {"A": 0.0, "B": 0.0}, idx)
    assert res2.turnover.iloc[2] == 0.0
    # TER and wrapper fee accrue monthly
    res3 = pb.simulate(t, r * 0, cash, {"A": 0.012, "B": 0.0}, idx, commission=0, half_spread=0, wrapper_fee_pa=0.012)
    assert np.isclose(res3.returns.iloc[1], -0.5 * 0.001 - 0.001)


def _toy_market(n_months=150, seed=0, fx_jump_day=None):
    rng = np.random.default_rng(seed)
    days = _bdays("1990-01-01", "1990-01-01") if False else _bdays("1985-01-01", pd.Timestamp("1985-01-01") + pd.DateOffset(months=n_months))
    def walk():
        return pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, len(days)))), index=days)
    price = {i: walk() for i in pb.U4}
    tr = dict(price)
    fx = {c: pd.Series(np.exp(np.cumsum(rng.normal(0, 0.005, len(days)))), index=days) for c in ("USD", "GBP", "JPY")}
    cal = pd.date_range(days[0] - pd.Timedelta(days=60), days[-1] + pd.Timedelta(days=60), freq="D")
    eur_cash = pd.Series(3.0, index=cal)
    ms = pd.date_range("1980-01-01", days[-1] + pd.Timedelta(days=60), freq="MS")
    local = {c: pd.Series(4 + np.cumsum(rng.normal(0, 0.1, len(ms))), index=ms) for c in ("de", "us", "gb", "jp")}
    longr = {c: local[c] + 1 + rng.normal(0, 0.2, len(ms)) for c in local}
    hl = pd.DataFrame({"close": price["SPX"]})
    hl["high"] = hl["close"] * np.exp(np.abs(rng.normal(0, 0.006, len(days))))
    hl["low"] = hl["close"] * np.exp(-np.abs(rng.normal(0, 0.006, len(days))))
    hl["open"] = hl["close"]
    vix = pd.Series(20 + rng.normal(0, 3, len(days)), index=days).clip(lower=8)
    return pb.Market(tr=tr, price=price, fx=fx, eur_cash_daily=eur_cash, local_cash_m=local, long_m=longr,
                     xetra_dates=days, spx_ohlc=hl, vix=vix)


def test_eur_conversion_and_hedged():
    days = _bdays("2000-01-01", "2000-04-30")
    flat = pd.Series(100.0, index=days)
    fx = pd.Series(1.0, index=days)
    fx[fx.index >= "2000-02-01"] = 1.1          # USD per EUR rises: USD asset loses in EUR
    cal = pd.date_range("1999-11-01", "2000-06-30", freq="D")
    ms = pd.date_range("1999-01-01", "2000-12-01", freq="MS")
    mk = pb.Market(tr={"SPX": flat, "DAX": flat}, price={"SPX": flat, "DAX": flat}, fx={"USD": fx},
                   eur_cash_daily=pd.Series(0.0, index=cal), local_cash_m={"us": pd.Series(3.65, index=ms)},
                   long_m={}, xetra_dates=days)
    out = pb.monthly_index_returns(mk, indices=("DAX", "SPX"))
    jan = pd.Period("2000-01", "M")
    assert np.isclose(out["eur"].loc[jan, "SPX"], 1 / 1.1 - 1) and out["eur"].loc[jan, "DAX"] == 0.0
    h = pb.monthly_index_returns(mk, indices=("DAX", "SPX"), hedged=True)
    # hedged: local 0 − US cash over Jan window (3.65% p.a.) + EUR cash 0
    f = h["fill"]["SPX"]
    days_jan = (f.iloc[1] - f.iloc[0]).days
    assert np.isclose(h["eur"].loc[jan, "SPX"], -((1 + 3.65 / 36500) ** days_jan - 1))


def _perturb_from(series, date, factor=1.5):
    s = series.copy()
    s[s.index >= date] = s[s.index >= date] * factor
    return s


def test_vrp_lookahead():
    mk = _toy_market()
    k = pb.decision_days(mk.xetra_dates)
    m = k.index[-20]
    kd = k.loc[m]
    base = pb.signal_vrp(mk, k).loc[m]
    assert np.isfinite(base), base
    mk2 = _toy_market()
    mk2.spx_ohlc = mk2.spx_ohlc.copy()
    for c in ("high", "low", "close", "open"):
        mk2.spx_ohlc[c] = _perturb_from(mk2.spx_ohlc[c], kd, 1.0)
    mk2.spx_ohlc.loc[mk2.spx_ohlc.index >= kd, "high"] *= 1.05   # wider ranges from k on
    mk2.vix = _perturb_from(mk2.vix, kd, 2.0)
    assert np.isclose(pb.signal_vrp(mk2, k).loc[m], base), "data dated >= k changed B1 at k"
    mk3 = _toy_market()
    prev = mk3.vix.index[mk3.vix.index < kd][-1]
    mk3.vix = mk3.vix.copy()
    mk3.vix.loc[prev] *= 2.0
    assert not np.isclose(pb.signal_vrp(mk3, k).loc[m], base), "B1 ignores VIX at k−1"
    assert np.isclose(pb.signal_vrp(mk3, k, vix_only=True).loc[m], (mk3.vix.loc[prev] / 100) ** 2)


def test_rates_signal_newest_month_is_m_minus_3():
    mk = _toy_market()
    k = pb.decision_days(mk.xetra_dates)
    m = k.index[-10]
    base = pb.monthly_rate_signals(mk.local_cash_m["de"], mk.long_m["de"], k, mk.xetra_dates).loc[m]
    for back, should_change in ((2, False), (1, False), (0, False), (3, True)):
        obs = (m - back).to_timestamp()
        ln = mk.long_m["de"].copy()
        ln.loc[obs] += 5.0
        x = pb.monthly_rate_signals(mk.local_cash_m["de"], ln, k, mk.xetra_dates).loc[m]
        assert (not np.isclose(x["TS"], base["TS"])) == should_change, f"month m-{back}"


def test_prior_month_excess_lookahead():
    mk = _toy_market()
    k = pb.decision_days(mk.xetra_dates)
    m = k.index[-15]
    kd = k.loc[m]
    base = pb.prior_month_excess(mk.price["FTSE"], mk.local_cash_m["gb"], k, mk.xetra_dates).loc[m]
    p2 = _perturb_from(mk.price["FTSE"], kd, 1.3)
    assert np.isclose(pb.prior_month_excess(p2, mk.local_cash_m["gb"], k, mk.xetra_dates).loc[m], base)
    p3 = mk.price["FTSE"].copy()
    p3.loc[p3.index[p3.index < kd][-1]] *= 1.1
    assert not np.isclose(pb.prior_month_excess(p3, mk.local_cash_m["gb"], k, mk.xetra_dates).loc[m], base)
    # signal frames: B3 excludes SPX; C3 uses own index
    b3 = pb.signal_us_lead(mk, k)
    assert "SPX" not in b3.columns and np.allclose(b3["FTSE"].dropna(), b3["N225"].dropna())


def test_pooled_ic_joint_month_bootstrap():
    idx = pd.period_range("1995-01", periods=120, freq="M")
    rng = np.random.default_rng(3)
    p = pd.DataFrame(rng.uniform(0, 1, (120, 3)), index=idx, columns=["A", "B", "C"])
    x = (p - 0.5) * 0.1
    calls = []
    orig = pb._boot_index
    pb._boot_index = lambda n, block, rng: (calls.append(n), orig(n, block, rng))[1]
    try:
        r = pb.pooled_ic(p, x, idx, n_boot=50)
    finally:
        pb._boot_index = orig
    assert len(calls) == 50 and set(calls) == {120}       # one draw of months per replicate, shared by all indices
    assert np.isclose(r["spearman"], 1.0) and r["lo"] > 0.99 and r["excludes_0_pre_registered_side"]
    assert r["n_pairs"] == 360
    o = pb.pooled_oos_r2(p, x, idx[70:])
    assert o["oos_r2"] > 0.99


def test_rate_query_holiday_first_still_m_minus_3():
    # Xetra closed 2020-12-31 and 2021-01-01; k = 2021-01-04 -> query 2020-12-30 -> newest usable = Oct (m-3).
    # A weekday rule (k - BDay(1) = 2021-01-01, the first business day of January) would give Nov (m-2).
    xetra = pd.bdate_range("2020-05-01", "2021-01-31").drop(pd.to_datetime(["2020-12-31", "2021-01-01"]))
    k = pd.Series(pd.to_datetime(["2020-06-01", "2021-01-04"]), index=pd.PeriodIndex(["2020-06", "2021-01"], freq="M"))
    q = pb.rate_query_dates(k, xetra)
    assert q[0] == pd.Timestamp("2020-05-29") and q[1] == pd.Timestamp("2020-12-30"), q
    ms = pd.date_range("2019-01-01", "2020-12-01", freq="MS")
    s = pd.Series(np.arange(len(ms), dtype=float), index=ms)
    from src.pipeline import rates
    v = rates.single_series_asof(q, s, "M")
    assert v.iloc[0] == s.loc["2020-03-01"] and v.iloc[1] == s.loc["2020-10-01"], v
    assert rates.single_series_asof(pd.DatetimeIndex(["2021-01-01"]), s, "M").iloc[0] == s.loc["2020-11-01"]


def test_vol_matched_target_ex_ante():
    idx = pd.period_range("2000-01", periods=60, freq="M")
    rng = np.random.default_rng(5)
    r = pd.DataFrame(rng.normal(0, 0.04, (60, 4)), index=idx, columns=list(pb.U4))
    r["DAX"] *= 2.0                                  # DAX twice as volatile -> k < 1
    tw = pb.target_weights("A_EW", r)
    vm = pb.vol_matched_target(tw, r)
    m = idx[50]
    assert 0 < vm.loc[m, "DAX"] < 1 and vm.loc[m].drop("DAX").eq(0).all()
    assert vm.loc[idx[36]].isna().all() and vm.loc[idx[37]].notna().all()
    r2 = r.copy()
    r2.loc[idx[49]:idx[50], "FTSE"] = 0.9            # windows m-1 and m must not matter
    assert np.isclose(pb.vol_matched_target(pb.target_weights("A_EW", r2), r2).loc[m, "DAX"], vm.loc[m, "DAX"])


def test_expanding_percentile_no_lookahead():
    rng = np.random.default_rng(7)
    s = pd.Series(rng.normal(size=200))
    base = pb.expanding_percentile(s, 60)
    for j in (120, 150, 199):
        s2 = s.copy()
        s2.iloc[j:] = s2.iloc[j:] * 10 + 5           # alter every value from j on
        p2 = pb.expanding_percentile(s2, 60)
        assert np.allclose(p2.iloc[:j].values, base.iloc[:j].values, equal_nan=True), j
    assert base.iloc[:60].isna().all() and base.iloc[60:].notna().all()


def test_oos_forecast_ignores_months_from_m_minus_1():
    idx = pd.period_range("1990-01", periods=140, freq="M")
    rng = np.random.default_rng(8)
    p = pd.DataFrame(rng.uniform(0, 1, (140, 3)), index=idx, columns=["A", "B", "C"])
    x = (p - 0.5) * 0.05 + rng.normal(0, 0.03, (140, 3))
    j = 110
    m = idx[j]
    f = pb.oos_forecasts(p, x, [m]).set_index("index")["forecast"]
    x2, p2 = x.copy(), p.copy()
    x2.iloc[j - 1:] = x2.iloc[j - 1:] + 0.5          # realised returns of months >= m-1 (incl. m) altered
    p2.iloc[j - 1] = 0.99                            # signal of month m-1 altered
    p2.iloc[j + 1:] = 0.01                           # later signals altered
    f2 = pb.oos_forecasts(p2, x2, [m]).set_index("index")["forecast"]
    assert np.allclose(f.values, f2.values), (f, f2)
    x3 = x.copy()
    x3.iloc[j - 2] = x3.iloc[j - 2] + 0.5            # month m-2 is training data: must matter
    f3 = pb.oos_forecasts(p, x3, [m]).set_index("index")["forecast"]
    assert not np.allclose(f.values, f3.values)


if __name__ == "__main__":
    fns = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for f in fns:
        f()
        print("PASS", f.__name__)
    print(f"{len(fns)} passed")
