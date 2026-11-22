"""
Daily, read-only record of what is ACTUALLY held on wikifolio (W1, 2026-11-22).

Why: `portfolio_snapshots.csv` is only written inside a successful `predict_and_trade`, and in the four weeks
before 2026-11-22 none succeeded; and nothing recorded what Paul really trades vs what the system recommends
(`trade_log.csv`'s `completed` flag is never set, FINDINGS_LEDGER #70). This module appends one row per snapshot to
`data/portfolios/wikifolio_snapshots.csv`, independent of the prediction chain. It reuses the existing scraper
(`web_interaction.login_to_wikifolio` + `scrape_portfolio_holdings_from_wikifolio`); it adds no login flow, never
clicks anything that trades, and never raises into the caller's driver cleanup.

Not recorded: wikifolio's own order/trade history. The existing scraper only reads the holdings table; scraping
the history needs selectors only a live session can establish. Executed trades are instead DERIVED from consecutive
snapshots (share-count changes per ISIN), see `src/dashboard/wikifolio_compare.py`.
"""
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

SNAPSHOT_COLUMNS = ["snapshot_timestamp", "cash", "value", "holdings_json", "prices_json", "source"]
# Weekday window in which a snapshot must not run: the pre-trade chain (16:05-16:50), predict_and_trade (16:59, about
# 15 min) and its messages. The scheduler is single-threaded, so anything running here delays the 16:59 slot.
BLOCKED_FROM, BLOCKED_UNTIL = (16, 0), (17, 30)


def snapshot_allowed(now: datetime) -> bool:
    """ False on weekdays between 16:00 and 17:30 (see BLOCKED_*); the snapshot is then skipped, not deferred. """
    if now.weekday() < 5 and BLOCKED_FROM <= (now.hour, now.minute) < BLOCKED_UNTIL:
        return False
    return True


def append_snapshot(path, cash: float, value: float, shares_p_isin: dict, price_p_isin: dict,
                    now: Optional[datetime] = None, source: str = "daily") -> pd.Series:
    """ Append one row (header written on first use). Returns the row. Plain append: a crash can lose at most this row. """
    now = now or datetime.now()
    row = pd.Series({
        "snapshot_timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
        "cash": float(cash), "value": float(value),
        "holdings_json": json.dumps({k: float(v) for k, v in shares_p_isin.items() if v}, sort_keys=True),
        "prices_json": json.dumps({k: (None if v is None else float(v)) for k, v in price_p_isin.items()}, sort_keys=True),
        "source": source,
    })[SNAPSHOT_COLUMNS]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    row.to_frame().T.to_csv(path, mode="a", header=not path.exists(), index=False)
    return row


def take_snapshot(path, login: Callable[[], object], scrape: Callable[[object], tuple],
                  now: Optional[datetime] = None) -> Optional[pd.Series]:
    """
    Log in, read cash/value/holdings, append a row, ALWAYS close the browser. Returns the row, or None if skipped
    because `now` is inside the blocked window. Exceptions from login/scrape propagate (after the driver is closed)
    so the scheduler reports them; nothing is written in that case.

    Parameters
    ----------
    login : () -> driver
        e.g. ``lambda: webinteraction.login_to_wikifolio(user, password)``.
    scrape : (driver) -> (cash, value, shares_p_isin, price_p_isin)
        ``webinteraction.scrape_portfolio_holdings_from_wikifolio``.
    """
    now = now or datetime.now()
    if not snapshot_allowed(now):
        return None
    driver = login()
    try:
        cash, value, shares, prices = scrape(driver)
    finally:
        try:
            driver.quit()
        except Exception:
            pass
    return append_snapshot(path, cash, value, shares, prices, now=now)
