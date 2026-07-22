"""
Portfolio / certificate snapshot (DASHBOARD_AGENDA.md §3.1.3, §1.7, §1.8).

Reuses ``KOCertificateSet.load_from_csv`` + a read-only ``StockPriceDataManager`` via
``data_access.load_portfolio_snapshot`` -- byte-for-byte the same fields
``workflow.py``'s ``describe_portfolio()`` shows (verified directly, not just asserted, before
this page was written).
"""
import streamlit as st

from src.dashboard import data_access as da
from src.dashboard.utils import render_freshness_badge, render_load_result_status, render_page_error

st.title("Portfolio / Certificate Snapshot")

st.info(
    "This shows certificate **metadata as of the last successful scrape** -- not "
    "\"currently held positions\". `env.open_positions` is a cached, in-memory-only property of "
    "the live `RLTradingEnv` process and is not persisted to any file "
    "(DASHBOARD_AGENDA.md §1.7); this panel cannot show current holdings from files alone."
)

try:
    result = da.load_portfolio_snapshot()
    # Portfolio scrapes are scheduled on weekdays alongside predict_and_trade -- red past ~3 days
    # per agenda §7.3.
    render_freshness_badge(result, amber_after_days=2, red_after_days=3)
    render_load_result_status(result)

    if result.ok:
        st.dataframe(result.data, width="stretch", height=500)

except Exception as e:
    render_page_error(e, "Portfolio")
