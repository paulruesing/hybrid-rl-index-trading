"""
Pinned tests for the as-of daily-close c/d definition and the feed-staleness gate (FINDINGS_LEDGER.md #65/#66).

What is pinned: (1) a row stamped D 16:00 never holds a value settled on/after D (no look-ahead);
(2) holidays are not rows and nothing is interpolated; (3) the weekly grid ends at its anchor and
holiday grid points take the latest settled value; (4) unsettled same-day yfinance rows are dropped;
(5) the staleness counter would have flagged #62's frozen archive.

Pure pandas, no pytest dependency (rl_env has none): run with `python tests/test_daily_asof.py`.
"""
import sys
from pathlib import Path
from unittest import mock

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline import preprocessing as pp


def _closes():
    # Mon 2026-10-05 .. Fri 2026-10-16, with Wed 10-07 a "holiday" (no row)
    days = pd.bdate_range('2026-10-05', '2026-10-16').drop(pd.Timestamp('2026-10-07'))
    return pd.Series(range(100, 100 + len(days)), index=days, dtype=float, name='close')


def test_asof_daily_no_lookahead_and_no_holiday_rows():
    s = _closes()
    a = pp.build_asof_daily_series(s)
    assert (a.index.hour == 16).all()
    assert pd.Timestamp('2026-10-07 16:00') not in a.index          # holiday: no row, nothing invented
    for ts, v in a.items():
        src_date = s.index[s.to_numpy() == v][0]
        assert src_date < ts.normalize(), (ts, src_date)              # value settled strictly before D
    assert a.loc['2026-10-08 16:00'] == s.loc['2026-10-06']          # day after holiday -> last settled
    assert len(a) == len(s) - 1


def test_asof_daily_extra_session_row():
    s = _closes()
    a = pp.build_asof_daily_series(s, extra_session=pd.Timestamp('2026-10-19'))
    assert a.index[-1] == pd.Timestamp('2026-10-19 16:00')
    assert a.iloc[-1] == s.iloc[-1]
    b = pp.build_asof_daily_series(s, extra_session=pd.Timestamp('2026-10-16'))  # already settled -> ignored
    assert b.index[-1] == pd.Timestamp('2026-10-16 16:00')


def test_asof_weekly_anchor_and_holiday_point():
    s = _closes()
    w = pp.build_asof_weekly_series(s, anchor=pd.Timestamp('2026-10-14 16:00'))
    assert w.index[-1] == pd.Timestamp('2026-10-14 16:00')
    assert (pd.Series(w.index).diff().dropna() == pd.Timedelta(days=7)).all()
    assert w.loc['2026-10-14 16:00'] == s.loc['2026-10-13']
    assert w.loc['2026-10-07 16:00'] == s.loc['2026-10-06']          # holiday grid point -> latest settled


def test_daily_yahoo_drops_unsettled_today():
    idx = pd.DatetimeIndex(['2026-10-22', '2026-10-23', '2026-10-26'])
    raw = pd.DataFrame({'Open': 1.0, 'High': 1.0, 'Low': 1.0, 'Close': [1.0, 2.0, 3.0], 'Volume': 5}, index=idx)
    with mock.patch.object(pp.yf, 'download', return_value=raw.copy()):
        before = pp.get_daily_data_from_yahoo(now=pd.Timestamp('2026-10-26 16:59'))
        after = pp.get_daily_data_from_yahoo(now=pd.Timestamp('2026-10-26 18:05'))
    assert before.index.max() == pd.Timestamp('2026-10-23')
    assert after.index.max() == pd.Timestamp('2026-10-26')
    with mock.patch.object(pp.yf, 'download', return_value=raw.iloc[:0]):
        try:
            pp.get_daily_data_from_yahoo(); raise AssertionError("empty fetch must raise")
        except RuntimeError:
            pass


def test_missing_trading_days():
    f = pp.count_missing_trading_days
    assert f(pd.Timestamp('2026-10-23 17:00'), pd.Timestamp('2026-10-24 12:00')) == 0   # Sat after Fri
    assert f(pd.Timestamp('2026-10-23 17:00'), pd.Timestamp('2026-10-26 09:00')) == 0   # Mon pre-open
    assert f(pd.Timestamp('2026-10-23 17:00'), pd.Timestamp('2026-10-26 16:59')) == 1   # Mon, no bar yet
    assert f(pd.Timestamp('2026-10-26 16:00'), pd.Timestamp('2026-10-26 16:59')) == 0
    # #62: archive froze on Fri 2026-08-21; by the 16:59 run on Wed 08-26 it was 3 sessions behind
    assert f(pd.Timestamp('2026-08-21 17:00'), pd.Timestamp('2026-08-26 16:59')) == 3


if __name__ == '__main__':
    tests = [v for k, v in dict(globals()).items() if k.startswith('test_')]
    for t in tests:
        t(); print(f"PASS {t.__name__}")
    print(f"{len(tests)}/{len(tests)} passed")
