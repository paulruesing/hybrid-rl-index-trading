"""
Regression: swapping env.product_set (update_portfolio does it daily) must not break buying a NEW ISIN.
Before: shares_per_product kept the construction-time index -> KeyError(isin) in take_action, so predict_and_trade
crashed every day 2026-11-24..27 (a freshly scraped product won the leverage bucket). Run: python tests/test_product_set_swap.py
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.test_env_exposure_cap import TS, _env, _action, _ProductSet


class _NewSet(_ProductSet):
    """Old legs gone for the 4-5x long bucket; only a NEW product NEW45 is available there."""
    def __init__(self):
        super().__init__()
        del self.by_isin['L45']
        self.by_isin['NEW45'] = SimpleNamespace(direction='long', leverage_series=pd.Series([4.5] * len(TS), index=TS))
        self.price_frame = pd.DataFrame(100.0, index=TS, columns=list(self.by_isin))


def test_buy_new_isin_after_product_set_swap():
    env = _env()
    env.shares_per_product['L25'] = 3.0           # an existing holding that is still in the new set
    env.product_set = _NewSet()
    env.take_action(_action(env, 'Buy long 4.0x - 5.0x'))   # used to raise KeyError('NEW45')
    assert env.shares_per_product['NEW45'] > 0
    assert env.shares_per_product['L25'] == 3.0


def test_swap_keeps_held_isin_that_left_the_set():
    env = _env()
    env.shares_per_product['L45'] = 5.0
    env.product_set = _NewSet()
    assert env.shares_per_product['L45'] == 5.0 and 'NEW45' in env.shares_per_product.index
    assert env.shares_per_product.name == 'Shares'


def test_buy_is_safe_even_without_reindex():
    env = _env()
    env._product_set = _NewSet()                  # bypass the setter (legacy path)
    env.take_action(_action(env, 'Buy long 4.0x - 5.0x'))
    assert env.shares_per_product['NEW45'] > 0


def test_held_isin_missing_from_product_set_never_crashes(capsys=None):
    env = _env(cap=2.0)
    env.shares_per_product['GONE'] = 7.0          # wikifolio holds it, the scrape no longer lists it
    assert env.direction_exposure('long') == 0.0   # used to KeyError in by_isin['GONE']
    env._trim_direction_exposure('long')           # used to KeyError too
    assert env.open_positions.empty or 'GONE' not in env.open_positions.index
    env.take_action(_action(env, 'Buy long 4.0x - 5.0x'))   # a normal buy still works
    assert env.shares_per_product['L45'] > 0 and env.shares_per_product['GONE'] == 7.0
    assert 'GONE' in env._warned_unmanaged_isins


if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('test_'): f(); print('ok', n)
