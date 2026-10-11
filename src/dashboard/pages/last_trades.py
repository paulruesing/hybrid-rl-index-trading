"""
Last trades (Production) -- 2026-07-27.

Reads `workflow.py`'s new `log_trade_recommendations` hook (called after every `env.step()` inside
`predict_and_trade`, regardless of whether cash/holdings info was stale that run) -- one row per
recommended trade, most recent first.
"""
import streamlit as st

from src.dashboard import data_access as da
from src.dashboard.utils import render_freshness_badge, render_load_result_status, render_page_error

st.title("Last Trades")
st.caption("Most recently recommended trades (`TradeImplementor.action_log`), not necessarily executed.")

try:
    result = da.load_last_trades()
    render_freshness_badge(result, amber_after_days=1, red_after_days=2)
    render_load_result_status(result)

    if result.ok:
        st.dataframe(result.data, width="stretch", height=500)

except Exception as e:
    render_page_error(e, "Last Trades")
