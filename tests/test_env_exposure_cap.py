"""
Pinned tests for RLTradingEnv's opt-in exposure cap (max_direction_exposure, FINDINGS_LEDGER.md #73).

The legacy sizing pyramids 50%-of-cash buys without limit; KO leverage drift then pushed the long-history
benchmark's exposure to 23-193x before ruin. These checks pin: legacy behaviour unchanged when the cap is
None, buys shrunk to the headroom, drift trimmed back to the cap (highest leverage first), and trims reported
to the trade callback.

Pure pandas, no pytest dependency: run with `python tests/test_env_exposure_cap.py`.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.rl_environments import RLTradingEnv

TS = [pd.Timestamp('2026-03-02 16:00'), pd.Timestamp('2026-03-03 16:00')]


class _ProductSet:
    """Two long legs (2.5x and 4.5x) and one short leg, prices 100 throughout; leverages overridable."""
    def __init__(self, leverages=None):
        leverages = leverages or {}
        spec = {'L25': ('long', 2.5), 'L45': ('long', 4.5), 'S45': ('short', 4.5)}
        self.by_isin = {isin: SimpleNamespace(direction=d, leverage_series=pd.Series(leverages.get(isin, [lev] * len(TS)), index=TS))
                        for isin, (d, lev) in spec.items()}
        self.price_frame = pd.DataFrame(100.0, index=TS, columns=list(spec))

    def get_product_from_leverage_span(self, date, direction, leverage_span, search_ascending=True):
        hits = [i for i, p in self.by_isin.items() if p.direction == direction
                and leverage_span[0] <= p.leverage_series[date] < leverage_span[1]]
        if not hits: raise KeyError(leverage_span)
        return hits[0]


class _Env(RLTradingEnv):
    current_step_timestamp = property(lambda self: TS[self.current_step])


def _env(cap=None, leverages=None, cash=1000.0) -> _Env:
    env = _Env.__new__(_Env)
    env._product_set = _ProductSet(leverages)
    env._leverage_categories, env._include_open_leverage_category, env._action_enum = (1.0, 2.0, 3.0, 4.0, 5.0), False, None
    env.trading_quantity_per_leverage_factor = 2.5            # production: 50% of balance per buy
    env.sell_opposite_direction_if_no_cash = env.sell_all_opposite_products_if_no_cash = True
    env.max_direction_exposure, env.exposure_trim_tolerance = cap, 0.25
    env.commission_rate, env.verbose, env.current_step, env.cash = 0.0, False, 0, cash
    env.shares_per_product = pd.Series(0.0, index=list(env._product_set.by_isin))
    return env


def _action(env, label):
    return {v: k for k, v in env.action_enum_dict.items()}[label]


def test_legacy_sizing_unchanged_without_cap():
    env = _env()
    for _ in range(3): env.take_action(_action(env, 'Buy long 4.0x - 5.0x'))
    assert env.shares_per_product['L45'] == 10, env.shares_per_product   # 50% of balance per buy until cash runs out
    assert np.isclose(env.direction_exposure('long'), 4.5)


def test_buy_is_shrunk_to_headroom():
    env = _env(cap=2.0)
    env.take_action(_action(env, 'Buy long 4.0x - 5.0x'))
    assert env.shares_per_product['L45'] == 4                    # floor(2.0 * 1000 / (4.5 * 100))
    assert env.direction_exposure('long') <= 2.0
    env.take_action(_action(env, 'Buy long 4.0x - 5.0x'))
    assert env.shares_per_product['L45'] == 4, "no headroom left -> no further pyramiding"


def test_cap_is_per_direction():
    env = _env(cap=2.0)
    env.take_action(_action(env, 'Buy long 4.0x - 5.0x'))
    env.take_action(_action(env, 'Buy short 4.0x - 5.0x'))
    assert env.shares_per_product['S45'] == 4 and env.direction_exposure('short') <= 2.0


def test_drift_is_trimmed_highest_leverage_first():
    env = _env(cap=2.0, leverages={'L45': [4.5, 15.0]})          # L45 nears its barrier on day 2
    env.shares_per_product[['L25', 'L45']] = [2, 2]; env.cash = 600.0
    assert np.isclose(env.direction_exposure('long'), 1.4)
    env.current_step = 1
    assert np.isclose(env.direction_exposure('long'), (200 * 2.5 + 200 * 15) / 1000)   # 3.5 > 2.5 -> trim
    sold = []
    env._trim_direction_exposure('long', lambda **k: sold.append(k))
    assert env.shares_per_product['L25'] == 2, "lower-leverage leg kept"
    # excess 1.5 of the leg's 3.0 -> sell ceil(2 * 1.5 / 3.0) = 1 share, landing exactly on the cap
    assert env.shares_per_product['L45'] == 1 and sold == [dict(isin='L45', amount=1, action='sell')]
    assert env.direction_exposure('long') <= 2.0 and np.isclose(env.current_balance, 1000.0)


def test_partial_trim_and_tolerance():
    env = _env(cap=2.0, leverages={'L45': [4.5, 6.0]})
    env.shares_per_product['L45'] = 4; env.cash = 600.0
    env.current_step = 1
    assert np.isclose(env.direction_exposure('long'), 2.4)       # within 1.25x the cap -> untouched
    env._trim_direction_exposure('long'); assert env.shares_per_product['L45'] == 4
    env.shares_per_product['L45'] = 5; env.cash = 500.0           # 3.0 > 2.5 -> partial trim to <= 2.0
    env._trim_direction_exposure('long')
    assert 0 < env.shares_per_product['L45'] < 5 and env.direction_exposure('long') <= 2.0


def test_unknown_leverage_counts_as_infinite_and_is_sold():
    env = _env(cap=2.0, leverages={'L45': [4.5, np.nan]})
    env.shares_per_product['L45'] = 1; env.cash = 900.0
    env.current_step = 1
    assert env.direction_exposure('long') == np.inf
    env._trim_direction_exposure('long'); assert env.shares_per_product['L45'] == 0


if __name__ == '__main__':
    tests = [v for k, v in dict(globals()).items() if k.startswith('test_')]
    for t in tests:
        t(); print(f"ok  {t.__name__}")
    print(f"{len(tests)} passed")
