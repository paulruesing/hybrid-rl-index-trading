"""
Production sizing per ADR-0016 (option B): the displayed recommendation is a constant 1x long DAX position.

Phase 1 (FINDINGS_LEDGER #78/#79) found the 2x capped agent dominated by plain 1x buy-and-hold on every long-history
measure, so the recommendation is no longer the LSTM agent's decision. The agent keeps running as a research
signal (see ``workflow.predict_and_trade``). This module is pure (no I/O, no scraping): given the certificate set,
the wikifolio cash and holdings, it returns the trades that bring the wikifolio to ~1x DAX long.

Exposure of a certificate position is ``shares * price * leverage / balance``; the target is 1.0, so the invested
fraction is 1 / leverage of the balance (a 1.05x product -> 95% invested, rest cash). The 1x bucket is the span
(1.0, 2.0), the same bucket the agent's "Buy long 1.0x - 2.0x" action uses; the lowest-leverage long product wins,
except that an already-held long product in that span is kept to avoid daily churn.
"""
from typing import Mapping, Optional

import numpy as np
import pandas as pd

PRODUCTION_STRATEGY = "1x long (ADR-0016 B)"
ONE_X_SPAN = (1.0, 2.0)
REBALANCE_TOLERANCE = 0.25      # trade only if exposure is outside 1 +/- this, or nothing is held (ADR-0014 uses the same)


def _leverage_at(product_set, isin: str, ts) -> float:
    lev = product_set.by_isin[isin].leverage_series.get(ts, np.nan)
    return float(lev) if np.isfinite(lev) else np.nan


def one_x_long_plan(product_set, ts, cash: float, holdings: Mapping[str, float],
                    span=ONE_X_SPAN, tolerance: float = REBALANCE_TOLERANCE) -> dict:
    """
    Plan the trades that make the wikifolio a 1x long DAX position.

    Parameters
    ----------
    product_set : KOCertificateSet (needs by_isin, price_frame, get_product_from_leverage_span)
    ts : timestamp the prices/leverages are read at
    cash : wikifolio cash in EUR
    holdings : ISIN -> shares currently held on the wikifolio (zero entries ignored)

    Returns
    -------
    dict with keys ``status`` ('buy' | 'rebalance' | 'hold' | 'no_product' | 'no_price'), ``target_isin``,
    ``leverage``, ``target_shares``, ``exposure`` (current, 1.0 = target), ``trades`` (list of
    ``{'action', 'isin', 'amount'}``, sells first) and ``note`` (human-readable one-liner).
    """
    held = {i: float(s) for i, s in holdings.items() if s}

    def _price(isin):
        try:
            p = float(product_set.price_frame.loc[ts, isin])
        except KeyError:
            return np.nan
        return p if np.isfinite(p) and p > 0 else np.nan

    # target product: keep a held 1x long if one still exists, else the lowest-leverage long in the span
    target, lev = None, np.nan
    for isin in held:
        if isin in product_set.by_isin and product_set.by_isin[isin].direction == 'long':
            lv = _leverage_at(product_set, isin, ts)
            if np.isfinite(lv) and span[0] <= lv <= span[1] and np.isfinite(_price(isin)) and (target is None or lv < lev):
                target, lev = isin, lv
    if target is None:
        try:
            cand = product_set.get_product_from_leverage_span(date=ts, direction='long', leverage_span=span)
        except KeyError:
            cand = None
        if cand is not None:
            target, lev = cand, _leverage_at(product_set, cand, ts)
    if target is None or not np.isfinite(lev) or lev <= 0:
        return dict(status='no_product', target_isin=None, leverage=np.nan, target_shares=0.0, exposure=np.nan, trades=[],
                    note=f"No tradeable long product with leverage in {span} -- no 1x recommendation today.")
    price = _price(target)
    if not np.isfinite(price):
        return dict(status='no_price', target_isin=target, leverage=lev, target_shares=0.0, exposure=np.nan, trades=[],
                    note=f"No price for {target} at {ts} -- no 1x recommendation today.")

    # balance: cash + holdings we can value (unknown/unpriced positions are sold, not valued)
    known_value = sum(s * _price(i) for i, s in held.items() if np.isfinite(_price(i)))
    balance = float(cash) + known_value
    target_shares = float(np.floor(max(balance, 0.0) / lev / price))
    have = held.get(target, 0.0)
    exposure = have * price * lev / balance if balance > 0 else np.nan

    trades = [dict(action='sell', isin=i, amount=s) for i, s in held.items() if i != target]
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
                exposure=exposure, trades=trades, note=note)
