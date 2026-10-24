"""
Pinned regression tests for RLTradingEnv's predictor-window slicing (FINDINGS_LEDGER.md #63/#64).

The bar-stride path assumed 14 bars per trading day; on the (9,18) session (9 bars/day) c/d windows
spanned ~1.56x their trained time scale. These checks pin the calendar-based c/d windows to the same
grid the c/d training series use (one 16:00 bar per trading day / per 7 calendar days).

Pure pandas, no pytest dependency (rl_env has none): run with `python tests/test_env_windows.py`.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.rl_environments import RLTradingEnv


def _session_series(start='2026-01-05', end='2026-06-30', hours=range(9, 18)) -> pd.Series:
    """Hourly bars 09:00-17:00 on business days, value = running bar number (so slices are checkable)."""
    days = pd.bdate_range(start, end)
    index = pd.DatetimeIndex([d + pd.Timedelta(hours=h) for d in days for h in hours])
    return pd.Series(np.arange(len(index), dtype=float), index=index, name='price')


def _env() -> RLTradingEnv:
    env = RLTradingEnv.__new__(RLTradingEnv)  # only the slicing helpers are exercised
    env.price_sampling_rate_minutes = 60
    return env


def _predictor(sampling_rate_minutes, rolling_window_size, before=True, hour=16):
    return SimpleNamespace(sampling_rate_minutes=sampling_rate_minutes, rolling_window_size=rolling_window_size,
                           daily_prediction_hour=hour, predict_before_daily_prediction_hour=before)


def test_daily_window_is_one_bar_per_trading_day():
    series, env = _session_series(), _env()
    ts = pd.Timestamp('2026-03-11 16:00')  # a Wednesday
    window = env._slice_rolling_window(series, _predictor(840, 15), ts)
    expected = series[(series.index.hour == 16) & (series.index <= ts)].index[-15:]
    assert list(window.index) == list(expected), (window.index, expected)
    assert all(t.hour == 16 for t in window.index)


def test_daily_window_ignores_predict_before_like_training():
    series, env = _session_series(), _env()
    ts = pd.Timestamp('2026-03-11 16:00')
    for before in (True, False):
        window = env._slice_rolling_window(series, _predictor(840, 15, before=before), ts)
        assert window.index[-1] == ts and len(window) == 15
    early = env._slice_rolling_window(series, _predictor(840, 15), pd.Timestamp('2026-03-11 10:00'))
    assert early.index[-1] == pd.Timestamp('2026-03-10 16:00'), "today's bar not yet known at 10:00"


def test_windows_match_training_geometry():
    """Env window at row k == the training X whose targets start at row k+1 (create_rolling_window_view)."""
    from src.pipeline.preprocessing import create_rolling_window_view
    series, env = _session_series(), _env()
    daily = series[series.index.hour == 16]
    rw, fh = 15, 3
    X, Y, X_dates, Y_dates = create_rolling_window_view(daily, rw, fh, 16, 840, True, False)
    pred = _predictor(840, rw); pred.preset_type = 'c1'
    for i in (0, len(X) // 2, len(X) - 1):
        last_input_ts = pd.Timestamp(np.asarray(X_dates[i]).ravel()[-1])
        for native in (False, True):
            env._native_series = {('c', 'price'): daily} if native else {}
            window = env._slice_rolling_window(series, pred, last_input_ts)
            assert np.allclose(window.values, np.asarray(X[i]).ravel()), (i, native)


def test_weekly_window_is_seven_calendar_days_apart():
    series, env = _session_series(), _env()
    ts = pd.Timestamp('2026-04-16 16:00')  # a Thursday
    window = env._slice_rolling_window(series, _predictor(4200, 8), ts)
    assert len(window) == 8
    assert window.index[-1] == ts
    assert set(np.diff(window.index).astype('timedelta64[D]').astype(int)) == {7}


def test_weekly_window_falls_back_to_previous_session_on_holiday():
    series, env = _session_series(), _env()
    holiday = pd.Timestamp('2026-04-09')  # drop a Thursday entirely
    series = series[series.index.normalize() != holiday]
    window = env._slice_rolling_window(series, _predictor(4200, 4), pd.Timestamp('2026-04-23 16:00'))
    holiday_value = window.loc[holiday + pd.Timedelta(hours=16)]
    assert holiday_value == series.loc['2026-04-08 16:00'], "as-of lookup should use the preceding 16:00 bar"


def test_hourly_predictors_keep_contiguous_bars():
    series, env = _session_series(), _env()
    ts = pd.Timestamp('2026-03-11 16:00')
    window = env._slice_rolling_window(series, _predictor(60, 42), ts)
    assert len(window) == 42 and window.index[-1] == series.index[series.index.get_loc(ts) - 1]


def test_native_series_is_used_for_cd_with_asof_semantics():
    series, env = _session_series(), _env()
    days = pd.bdate_range('2026-01-05', '2026-06-30')
    native = pd.Series(np.arange(len(days), dtype=float) * 10, index=days + pd.Timedelta(hours=16))
    env._native_series = {('c', 'price'): native}
    ts = pd.Timestamp('2026-03-11 16:00')
    pred = _predictor(840, 15); pred.preset_type = 'c1'
    window = env._slice_rolling_window(series, pred, ts, kind='price')
    assert list(window.index) == list(native.index[native.index <= ts][-15:]), "as-of: newest known row included"
    assert window.iloc[-1] == native.loc[ts], "values must come from the native series"
    assert env._slice_rolling_window(series, pred, ts + pd.Timedelta(minutes=59)).index[-1] == ts


def test_native_series_falls_back_when_category_or_kind_missing():
    series, env = _session_series(), _env()
    env._native_series = {('c', 'price'): pd.Series(dtype=float)}
    pred = _predictor(4200, 8); pred.preset_type = 'd1'   # no ('d', 'price') entry -> calendar path
    window = env._slice_rolling_window(series, pred, pd.Timestamp('2026-04-16 16:00'))
    assert len(window) == 8 and window.index[-1].hour == 16


def test_too_short_history_raises():
    series, env = _session_series(end='2026-01-20'), _env()
    try:
        env._slice_rolling_window(series, _predictor(4200, 48), pd.Timestamp('2026-01-20 16:00'))
    except ValueError:
        return
    raise AssertionError("expected ValueError for a window reaching before the series start")


if __name__ == '__main__':
    tests = [v for k, v in dict(globals()).items() if k.startswith('test_')]
    for t in tests:
        t(); print(f"ok  {t.__name__}")
    print(f"{len(tests)} passed")
