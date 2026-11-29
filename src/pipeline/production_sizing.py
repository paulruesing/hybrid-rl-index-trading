"""
Production sizing per ADR-0016 (option B): the displayed recommendation is a constant 1x long DAX position.

Phase 1 (FINDINGS_LEDGER #78/#79) found the 2x capped agent dominated by plain 1x buy-and-hold on every long-history
measure, so the recommendation is no longer the LSTM agent's decision. The agent keeps running as a research
signal (see ``workflow.predict_and_trade``). This module is pure (no I/O, no scraping): given the certificate set,
the wikifolio cash and holdings, it returns the trades that bring the wikifolio to ~1x DAX long.

Exposure of a certificate position is ``shares * price * leverage / balance``; the target is 1.0, so the invested
fraction is 1 / leverage of the balance (a 1.05x product -> 95% invested, rest cash). The 1x bucket is the span
(1.0, 2.0), the same bucket the agent's "Buy long 1.0x - 2.0x" action uses; the lowest-leverage long product wins,
except that an already-held long product is KEPT while its leverage stays below the exit bound (3.0): a DAX
drawdown can push a 1.8x product past 2.0 without making it a reason to sell. New products are picked in (1, 2) only.
The balance is the scraped wikifolio total value and held products are priced at their scraped prices.
"""
from typing import Mapping, Optional

import numpy as np
import pandas as pd

PRODUCTION_STRATEGY = "1x long (ADR-0016 B)"
ONE_X_SPAN = (1.0, 2.0)         # where NEW products are picked
EXIT_LEVERAGE = 3.0             # a held long is kept while its leverage is below this
REBALANCE_TOLERANCE = 0.10      # trade only if exposure is outside 1 +/- this, or nothing is held


def _leverage_at(product_set, isin: str, ts) -> float:
    lev = product_set.by_isin[isin].leverage_series.get(ts, np.nan)
    return float(lev) if np.isfinite(lev) else np.nan


def one_x_long_plan(product_set, ts, cash: float, holdings: Mapping[str, float], total_value: Optional[float] = None,
                    held_prices: Optional[Mapping[str, float]] = None, span=ONE_X_SPAN,
                    exit_leverage: float = EXIT_LEVERAGE, tolerance: float = REBALANCE_TOLERANCE) -> dict:
    """
    Plan the trades that make the wikifolio a 1x long DAX position.

    Parameters
    ----------
    product_set : KOCertificateSet (needs by_isin, price_frame, get_product_from_leverage_span)
    ts : timestamp the model prices/leverages are read at
    cash : wikifolio cash in EUR
    holdings : ISIN -> shares currently held on the wikifolio (zero entries ignored)
    total_value : scraped wikifolio total value (the balance); falls back to cash + valued holdings if missing
    held_prices : scraped wikifolio prices per held ISIN; the product set's price at ``ts`` is the fallback

    Returns
    -------
    dict with keys ``status`` ('buy' | 'rebalance' | 'hold' | 'no_product' | 'no_price'), ``target_isin``,
    ``leverage``, ``target_shares``, ``exposure`` (current, 1.0 = target), ``balance``, ``trades`` (list of
    ``{'action', 'isin', 'amount'}``, sells first) and ``note`` (human-readable one-liner).
    """
    held = {i: float(sh) for i, sh in holdings.items() if sh}
    held_prices = held_prices or {}

    def _model_price(isin):
        try:
            p = float(product_set.price_frame.loc[ts, isin])
        except KeyError:
            return np.nan
        return p if np.isfinite(p) and p > 0 else np.nan

    def _held_price(isin):
        p = held_prices.get(isin)
        if p is not None and np.isfinite(p) and p > 0: return float(p)
        return _model_price(isin)

    # target: keep a held long below the exit bound (lowest leverage first), else the lowest-leverage priced long in span
    target, lev, price = None, np.nan, np.nan
    keep = sorted((_leverage_at(product_set, i, ts), i) for i in held
                  if i in product_set.by_isin and product_set.by_isin[i].direction == 'long')
    for lv, isin in keep:
        if np.isfinite(lv) and span[0] <= lv < exit_leverage and np.isfinite(_held_price(isin)):
            target, lev, price = isin, lv, _held_price(isin)
            break
    if target is None:
        try:
            candidates = product_set.get_product_from_leverage_span(date=ts, direction='long', leverage_span=span,
                                                                    return_all=True)
        except KeyError:
            candidates = []
        if isinstance(candidates, str): candidates = [candidates]
        saw_candidate = bool(candidates)
        for cand in candidates:                      # no price for the first choice -> try the next one
            lv, pr = _leverage_at(product_set, cand, ts), _model_price(cand)
            if np.isfinite(lv) and lv > 0 and np.isfinite(pr):
                target, lev, price = cand, lv, pr
                break
        if target is None:
            status = 'no_price' if saw_candidate else 'no_product'
            return dict(status=status, target_isin=None, leverage=np.nan, target_shares=0.0, exposure=np.nan, balance=np.nan,
                        trades=[], note=("No long product with leverage in %s has a price" if saw_candidate else
                                         "No tradeable long product with leverage in %s") % (span,) + " -- no 1x recommendation today.")

    known_value = sum(sh * _held_price(i) for i, sh in held.items() if np.isfinite(_held_price(i)))
    balance = float(total_value) if total_value is not None and np.isfinite(total_value) and total_value > 0 \
        else float(cash) + known_value
    target_shares = float(np.floor(max(balance, 0.0) / lev / price))
    have = held.get(target, 0.0)
    exposure = have * price * lev / balance if balance > 0 else np.nan

    trades = [dict(action='sell', isin=i, amount=sh) for i, sh in held.items() if i != target]
    if have == 0:
        status = 'buy'
    elif np.isfinite(exposure) and abs(exposure - 1.0) > tolerance:
        status = 'rebalance'
    else:
        status = 'hold'
    if status in ('buy', 'rebalance'):
        delta = target_shares - have
        if delta > 0: trades.append(dict(action='buy', isin=target, amount=float(delta)))
        elif delta < 0: trades.append(dict(action='sell', isin=target, amount=float(-delta)))
    trades = [t for t in trades if t['amount'] > 0]
    trades.sort(key=lambda t: t['action'] != 'sell')     # sell first: frees the cash the buy needs
    if not trades and status != 'hold': status = 'hold'
    note = (f"1x long via {target} (leverage {lev:.2f}x, target {target_shares:.0f} shares): "
            + ("already there, hold." if not trades else f"{len(trades)} trade(s)."))
    return dict(status=status, target_isin=target, leverage=lev, target_shares=target_shares,
                exposure=exposure, balance=balance, trades=trades, note=note)


def no_data_plan(reason: str) -> dict:
    """ A plan row for runs that could not derive a recommendation (wikifolio data missing, sizing raised). """
    return dict(status='no_data', target_isin=None, leverage=np.nan, target_shares=0.0, exposure=np.nan, balance=np.nan,
                trades=[], note=f"No 1x recommendation today: {reason}")


NO_RECOMMENDATION_STATUSES = ('no_data', 'no_product', 'no_price')


def recommendation_message(stage: str, plan: dict, strategy: str = PRODUCTION_STRATEGY) -> str:
    """ Telegram headline for a plan. A plan without a recommendation must not carry the 1x long headline (R16a). """
    if plan.get('status') in NO_RECOMMENDATION_STATUSES:
        return f"[{stage}] Keine Empfehlung. {plan['note']}"
    return f"[{stage}] Recommendation: {strategy}. {plan['note']}"
