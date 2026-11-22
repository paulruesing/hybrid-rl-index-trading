"""
Toy-series tests for `src/pipeline/phase1_backtest.py` (block E3). No real L/S data is used.

Pinned: V's target leverage equals σ*/σ under constant vol (exact, and approximately on a GBM);
exposure = bucket × equity at the fill; KO on an intraweek daily low (lowhigh) but not on closes;
absorbing short KO on the High; realised-rate accrual (not as-of) on the flat leg; financing cost on the
base; no look-ahead in the targets; the no-trade band; round-half-down; the A-KO step-down; ruin at 1%;
the gate and choice logic on synthetic monthly returns.

Run with `python tests/test_phase1_backtest.py`.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline import phase1_backtest as pb


def _market(close, low=None, high=None, r_asof=0.0, r_real=0.0):
    idx = close.index
    low = close if low is None else low
    high = close if high is None else high
    ra = r_asof if isinstance(r_asof, pd.Series) else pd.Series(r_asof, idx)
    rr = r_real if isinstance(r_real, pd.Series) else pd.Series(r_real, idx)
    return pb.Market(close, low, high, ra, rr)


def _gbm(n=3000, sigma=0.20, mu=0.0, seed=0, sub=200):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("1990-01-01", periods=n)
    o, h, l, c = [], [], [], []
    p = 100.0
    sd = sigma / np.sqrt(pb.TD)
    for _ in idx:
        path = p * np.exp(np.cumsum((mu / pb.TD - 0.5 * sd ** 2) / sub + sd / np.sqrt(sub) * rng.standard_normal(sub)))
        o.append(p); h.append(max(p, path.max())); l.append(min(p, path.min())); c.append(path[-1]); p = path[-1]
    return pd.DataFrame({"Open": o, "High": h, "Low": l, "Close": c}, index=idx)


def test_round_half_down_and_bucketize():
    assert [pb.bucketize(x) for x in (0.5, 0.51, 1.5, 1.51, 2.49, 7.0, -1.5, -0.4, np.nan)] == [0, 1, 1, 2, 2, 5, -1, 0, 0]


def test_V_leverage_equals_sigma_ratio_constant_vol_exact():
    idx = pd.bdate_range("2000-01-03", periods=900)
    sigma = 0.10
    rv = pd.Series(sigma ** 2 / pb.TD, idx)
    m = _market(pd.Series(100.0, idx))
    tg = pb.arm_targets(m, rv, sigma_star=0.1409, arms=("V",))
    v = tg["V"].dropna()
    assert len(v) > 300 and np.allclose(v.values, 0.1409 / sigma, rtol=1e-6), v.describe()


def test_V_leverage_on_gbm():
    df = _gbm(sigma=0.07, seed=1)              # σ*_P / σ ≈ 2 (Parkinson reads ~sub-step-biased low)
    rv = pb.vf.parkinson_rv(df)
    m = _market(df["Close"], df["Low"], df["High"])
    tg = pb.arm_targets(m, rv, sigma_star=0.14, arms=("V",))["V"].dropna()
    ratio_true = 0.14 / 0.07
    assert abs(np.median(tg) / ratio_true - 1) < 0.08, np.median(tg)
    reb = pb.weekly_rebalance_mask(m.close.index)
    b = [pb.bucketize(x) for x in tg[reb[np.isin(m.close.index, tg.index)]]]
    assert np.mean(np.array(b) == 2) > 0.9


def test_exposure_equals_bucket_at_fill_and_no_trade_band():
    idx = pd.bdate_range("2020-01-06", periods=30)
    c = pd.Series(100.0, idx)
    m = _market(c)
    target = pd.Series(3.2, idx)
    r = pb.simulate_arm("x", m, target, idx[0], ako=False)
    first_reb = np.flatnonzero(pb.weekly_rebalance_mask(idx))[0]
    assert np.isclose(r.leverage.iloc[first_reb], 3.0)
    assert r.trades == 1                       # flat price: bucket never changes -> no further rolls


def test_roll_costs_both_sides():
    idx = pd.bdate_range("2020-01-06", periods=10)
    m = _market(pd.Series(100.0, idx))
    tgt = pd.Series(2.0, idx); tgt.iloc[5:] = 3.0          # roll 2x -> 3x at the second Friday
    r = pb.simulate_arm("c", m, tgt, idx[0], ako=False, commission=0.001, trade_cost=lambda b: 0.002, spread_pa=0.0)
    assert r.trades == 2
    assert np.isclose(r.equity.iloc[-1], (1 - 0.003) * (1 - 0.001) * (1 - 0.003))


def test_signal_lag_one_day():
    idx = pd.bdate_range("2020-01-06", periods=10)      # Fridays at positions 4 and 9
    m = _market(pd.Series(100.0, idx))
    tgt = pd.Series(0.0, idx); tgt.iloc[4] = 3.0        # signal only on the first Friday's close
    r0 = pb.simulate_arm("l0", m, tgt, idx[0], ako=False, signal_lag_days=0)
    r1 = pb.simulate_arm("l1", m, tgt, idx[0], ako=False, signal_lag_days=1)
    assert r0.target_bucket.iloc[4] == 3
    assert r1.target_bucket.iloc[4] == 0                 # lag 1: the Friday decision sees Thursday's target
    tgt2 = pd.Series(0.0, idx); tgt2.iloc[3] = 3.0      # Thursday's signal is what lag 1 fills on Friday
    r2 = pb.simulate_arm("l2", m, tgt2, idx[0], ako=False, signal_lag_days=1)
    assert r2.target_bucket.iloc[4] == 3


def test_decision_weekday_shift():
    idx = pd.bdate_range("2020-01-06", periods=10).drop(pd.Timestamp("2020-01-15"))   # a Wednesday holiday
    m2 = pb.weekly_rebalance_mask(idx, 2)
    assert list(idx[m2]) == [pd.Timestamp("2020-01-08"), pd.Timestamp("2020-01-14")]   # holiday -> previous day
    assert list(idx[pb.weekly_rebalance_mask(idx, 4)]) == [pd.Timestamp("2020-01-10"), pd.Timestamp("2020-01-17")]


def test_ko_on_intraweek_low_not_on_close():
    idx = pd.bdate_range("2020-01-06", periods=10)       # Mon .. Fri next week
    c = pd.Series(100.0, idx)
    low = c.copy()
    low.iloc[7] = 74.0                                  # Wed of week 2: low pierces 2x base (50)? no -> use 4x
    low.iloc[7] = 74.0
    m = _market(c, low=low)
    tgt = pd.Series(4.0, idx)                           # base 75 at the first Friday
    r_lh = pb.simulate_arm("lh", m, tgt, idx[0], barrier="lowhigh", ako=False)
    r_cl = pb.simulate_arm("cl", m, tgt, idx[0], barrier="close", ako=False)
    assert len(r_lh.ko_events) == 1 and r_lh.ko_events[0] == idx[7]
    assert len(r_cl.ko_events) == 0
    assert np.isclose(r_lh.equity.iloc[7], 0.0) and r_lh.ruin


def test_short_ko_absorbing_on_high():
    idx = pd.bdate_range("2020-01-06", periods=12)
    c = pd.Series(100.0, idx)
    high = c.copy(); high.iloc[6] = 126.0               # short 4x: base 125
    c2 = c.copy(); c2.iloc[8:] = 90.0                   # price falls afterwards: must NOT resurrect
    m = _market(c2, high=high)
    r = pb.simulate_arm("s", m, pd.Series(-4.0, idx), idx[0], ako=False)
    assert r.ko_events == [idx[6]]
    assert np.isclose(r.equity.iloc[-1], 0.0)


def test_flat_leg_accrues_realised_not_asof():
    idx = pd.bdate_range("2020-01-01", periods=253)
    m = _market(pd.Series(100.0, idx), r_asof=pd.Series(10.0, idx), r_real=pd.Series(2.0, idx))
    r = pb.simulate_arm("flat", m, pd.Series(0.0, idx), idx[0], ako=False)
    assert np.isclose(r.equity.iloc[-1], (1 + 0.02 / pb.TD) ** 252)


def test_financing_on_base():
    idx = pd.bdate_range("2020-01-06", periods=254)
    m = _market(pd.Series(100.0, idx), r_real=pd.Series(1.0, idx))
    r = pb.simulate_arm("L2", m, pd.Series(2.0, idx), idx[0], spread_pa=0.025, ako=False)
    # equity 1 at the first Friday, base 50 for qty 0.02 -> yearly cost ≈ (r+s)*base*qty = 0.035*1.0
    k = np.flatnonzero(pb.weekly_rebalance_mask(idx))[0]
    yrs = (len(idx) - 1 - k) / pb.TD
    expected = 1 - ((1 + 0.035 / pb.TD) ** (len(idx) - 1 - k) - 1) * 1.0
    assert np.isclose(r.equity.iloc[-1], expected, rtol=1e-3), (r.equity.iloc[-1], expected, yrs)


def test_targets_no_lookahead():
    df = _gbm(n=1500, sigma=0.2, seed=2)
    rv = pb.vf.parkinson_rv(df)
    m = _market(df["Close"], df["Low"], df["High"], r_asof=1.0)
    base = pb.arm_targets(m, rv, 0.14)
    k = 1200
    df2 = df.copy(); df2.iloc[k + 1:] *= 1.7; df2.iloc[k + 1:, df2.columns.get_loc("High")] *= 1.05
    rv2 = pb.vf.parkinson_rv(df2)
    m2 = _market(df2["Close"], df2["Low"], df2["High"], r_asof=1.0)
    alt = pb.arm_targets(m2, rv2, 0.14)
    pd.testing.assert_series_equal(base.iloc[k], alt.iloc[k], check_names=False)


def test_trend_vote_simple():
    idx = pd.bdate_range("2000-01-03", periods=300)
    up = pd.Series(np.exp(np.linspace(0, 0.3, 300)), idx)
    v = pb.trend_vote(up, pd.Series(0.0, idx))
    assert np.isnan(v.iloc[250]) and v.iloc[260] == 1.0
    v2 = pb.trend_vote(up, pd.Series(50.0, idx))         # 50% cash rate beats the drift on every lookback
    assert v2.iloc[260] == 0.0


def test_ako_steps_down():
    assert pb.apply_ako(5, 0.15) == 5 or pb.p_ko_brownian(0.15, 5) >= 0.05
    # very high vol: 5x long KO distance 20% within a week is likely -> must step down
    b = pb.apply_ako(5, 1.5)
    assert b < 5 and (b == 0 or pb.p_ko_brownian(1.5, b) < 0.05)
    assert pb.apply_ako(1, 5.0) == 1                     # 1x long has no KO
    assert pb.apply_ako(-1, 5.0) in (0, -1)


def test_ruin_threshold_stops_trading():
    idx = pd.bdate_range("2020-01-06", periods=15)
    c = pd.Series(100.0, idx); c.iloc[6:] = 80.5        # 5x long, base 80 -> equity ~2.5% ... then down
    c.iloc[8:] = 80.05                                  # equity ~0.25% < 1%
    m = _market(c)
    r = pb.simulate_arm("r", m, pd.Series(5.0, idx), idx[0], ako=False)
    assert r.ruin and r.ruin_date == idx[8]
    assert r.trades == 1 and np.isclose(r.equity.iloc[-1], r.equity.iloc[8])


def test_gate_and_choice_logic():
    months = pd.period_range("2000-01", periods=120, freq="M")
    rng = np.random.default_rng(0)
    base = rng.normal(0.006, 0.05, 120)

    def fake(m):
        eq = pd.Series(np.cumprod(1 + np.r_[0, m]), index=pd.DatetimeIndex(
            [months[0].to_timestamp() - pd.Timedelta(days=1)] + [p.to_timestamp(how="end").normalize() for p in months]))
        return pb.ArmResult("f", eq, pd.Series(0.0, eq.index), pd.Series(np.nan, eq.index), 0)

    d1 = fake(base)
    safer = fake(np.clip(base, -0.02, None) * 0.9 + 0.0005)   # lifts the left tail, keeps the mean
    same = fake(base)
    L = {"D1": d1, "D5": same, "T": safer, "V": safer, "VT": safer}
    cash = pd.Series(0.0, months)
    g = pb.evaluate_gates(L, L, cash, cash, months, months, n_boot=500)
    assert not g["D5"]["G1"]                            # identical to D1: no improvement
    assert g["T"]["G1"] and g["T"]["G2"] and g["T"]["pass"]
    assert not g["VT"]["G3"]                            # VT identical to V/T: does not beat them on CVaR
    assert pb.choose(g, {}) == "T"
    assert pb.choose(g, {"T": True}) == "V"
    assert pb.choose({k: dict(v, **{"pass": False}) for k, v in g.items()}, {}) == "D4_cap (status quo, ADR-0014)"
    pg = pb.provisional_flags(g, {"V": {"pass": False}, "T": {"pass": False}})
    assert pg["V"] and not pg["T"]                      # T is not an RV arm, so it is never provisional


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} passed")
