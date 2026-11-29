"""ADR-0016: production recommendation = 1x long. Pure tests. Run: python tests/test_production_sizing.py"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.production_sizing import one_x_long_plan

TS = [pd.Timestamp('2026-11-27 16:00')]


class _Set:
    def __init__(self, spec, price=10.0):
        self.by_isin = {i: SimpleNamespace(direction=d, leverage_series=pd.Series([lev], index=TS)) for i, (d, lev) in spec.items()}
        self.price_frame = pd.DataFrame(price, index=TS, columns=list(spec))

    def get_product_from_leverage_span(self, date, direction, leverage_span, return_all=False, search_ascending=True):
        hits = sorted((p.leverage_series[date], i) for i, p in self.by_isin.items()
                      if p.direction == direction and leverage_span[0] <= p.leverage_series[date] <= leverage_span[1])
        if not hits: raise KeyError
        return [i for _, i in hits] if return_all else hits[0][1]


SPEC = {'L11': ('long', 1.1), 'L15': ('long', 1.5), 'L45': ('long', 4.5), 'S12': ('short', 1.2)}
TS0 = TS[0]


def test_all_cash_buys_the_lowest_leverage_one_x_long():
    p = one_x_long_plan(_Set(SPEC), TS0, cash=11000.0, holdings={})
    assert p['status'] == 'buy' and p['target_isin'] == 'L11'
    assert p['trades'] == [dict(action='buy', isin='L11', amount=1000.0)]    # 11000 / 1.1 / 10


def test_hold_when_already_at_target():
    p = one_x_long_plan(_Set(SPEC), TS0, cash=910.0, holdings={'L11': 909.0})   # exposure 909*10*1.1/10000 = 1.0
    assert p['status'] == 'hold' and p['trades'] == []


def test_agent_style_positions_are_sold_and_replaced():
    p = one_x_long_plan(_Set(SPEC), TS0, cash=1000.0, holdings={'L45': 100.0, 'S12': 50.0})
    sells = {t['isin'] for t in p['trades'] if t['action'] == 'sell'}
    assert sells == {'L45', 'S12'} and p['trades'][-1]['action'] == 'buy' and p['trades'][-1]['isin'] == 'L11'
    assert p['trades'][0]['action'] == 'sell'                                  # sells first


def test_held_one_x_product_is_kept_not_swapped_for_a_lower_leverage_one():
    p = one_x_long_plan(_Set(SPEC), TS0, cash=0.0, holdings={'L15': 600.0})    # exposure 600*10*1.5/6000 = 1.5 -> rebalance
    assert p['target_isin'] == 'L15' and p['status'] == 'rebalance'
    assert p['trades'] == [dict(action='sell', isin='L15', amount=200.0)]      # 6000/1.5/10 = 400 target


def test_unknown_held_isin_is_sold_and_not_valued():
    p = one_x_long_plan(_Set(SPEC), TS0, cash=10000.0, holdings={'GONE': 5.0})
    assert {'action': 'sell', 'isin': 'GONE', 'amount': 5.0} in p['trades'] and p['target_isin'] == 'L11'


def test_no_one_x_product_degrades_to_message_not_crash():
    p = one_x_long_plan(_Set({'L45': ('long', 4.5)}), TS0, cash=1000.0, holdings={})
    assert p['status'] == 'no_product' and p['trades'] == []


def test_trade_implementor_keeps_several_trades_in_the_same_second():
    from src.pipeline.rl_environments import TradeImplementor
    t = TradeImplementor()
    for i in range(3): t(isin=f'I{i}', amount=1.0, action='sell')
    assert [d['isin'] for d in t.action_log.values()] == ['I0', 'I1', 'I2'] and len(set(t.action_log)) == 3


def test_drawdown_pushing_a_held_product_past_two_x_is_a_hold():
    ps = _Set({'H': ('long', 2.4), 'L11': ('long', 1.1)})          # bought at 1.8x, a DAX drawdown lifted it to 2.4x
    p = one_x_long_plan(ps, TS0, cash=5838.0, holdings={'H': 417.0})   # exposure 417*10*2.4/10008 ~ 1.0
    assert p['status'] == 'hold' and p['target_isin'] == 'H' and p['trades'] == []


def test_held_product_at_or_above_exit_bound_is_replaced():
    ps = _Set({'H': ('long', 3.2), 'L11': ('long', 1.1)})
    p = one_x_long_plan(ps, TS0, cash=7000.0, holdings={'H': 300.0})
    assert p['target_isin'] == 'L11' and {'action': 'sell', 'isin': 'H', 'amount': 300.0} in p['trades']


def test_new_products_only_in_one_to_two():
    p = one_x_long_plan(_Set({'L25': ('long', 2.5)}), TS0, cash=1000.0, holdings={})
    assert p['status'] == 'no_product'


def test_rebalance_band_is_ten_percent():
    ps = _Set({'L10': ('long', 1.0)})
    assert one_x_long_plan(ps, TS0, cash=0.0, holdings={'L10': 920.0}, total_value=10000.0)['status'] == 'hold'       # 0.92
    assert one_x_long_plan(ps, TS0, cash=0.0, holdings={'L10': 850.0}, total_value=10000.0)['status'] == 'rebalance'  # 0.85
    assert one_x_long_plan(ps, TS0, cash=0.0, holdings={'L10': 1120.0}, total_value=10000.0)['status'] == 'rebalance'  # 1.12


def test_balance_is_scraped_total_value_and_held_prices_are_scraped_prices():
    ps = _Set({'L10': ('long', 1.0)})                     # model price 10
    p = one_x_long_plan(ps, TS0, cash=500.0, holdings={'L10': 900.0}, total_value=20000.0, held_prices={'L10': 20.0})
    assert p['balance'] == 20000.0 and abs(p['exposure'] - 0.9) < 1e-9 and p['status'] == 'hold'


def test_unpriced_first_choice_falls_through_to_next_candidate():
    ps = _Set({'A': ('long', 1.05), 'B': ('long', 1.4)})
    ps.price_frame.loc[TS0, 'A'] = float('nan')
    p = one_x_long_plan(ps, TS0, cash=1400.0, holdings={})
    assert p['target_isin'] == 'B' and p['trades'][0]['action'] == 'buy'
    ps.price_frame.loc[TS0, 'B'] = float('nan')
    assert one_x_long_plan(ps, TS0, cash=1400.0, holdings={})['status'] == 'no_price'


def test_no_data_plan_carries_status_and_reason():
    from src.pipeline.production_sizing import no_data_plan
    p = no_data_plan("wikifolio cash/holdings could not be fetched")
    assert p['status'] == 'no_data' and p['trades'] == [] and 'could not be fetched' in p['note'] and p['target_isin'] is None


if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('test_'): f(); print('ok', n)
