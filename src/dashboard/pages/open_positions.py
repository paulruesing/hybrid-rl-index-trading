"""
Open positions (Production) -- 2026-07-27.

Reads the REAL scraped wikifolio position (`workflow.py`'s new `log_portfolio_snapshot`, called
right after `update_env_from_scrape` succeeds inside `predict_and_trade`) -- distinct from the
"Available Certificates" page, which shows the certificate *universe* (what's tradeable), not
current holdings. `env.cash`/`env.shares_per_product` (the RL env's own internal simulated
bookkeeping used for decisions) are NOT what this page shows.
"""
import streamlit as st

from src.dashboard import data_access as da
from src.dashboard.utils import render_freshness_badge, render_load_result_status, render_page_error

st.title("Open Positions")
st.caption("The real, scraped wikifolio position as of the last successful `predict_and_trade` run.")

try:
    result = da.load_open_positions()
    render_freshness_badge(result, amber_after_days=1, red_after_days=2)
    render_load_result_status(result)

    if result.ok:
        data = result.data
        c1, c2, c3 = st.columns(3)
        c1.metric("Cash", f"{data['cash']:.2f}")
        c2.metric("Total value", f"{data['value']:.2f}")
        c3.metric("Open positions", len(data['holdings']))
        st.dataframe(data['holdings'], width="stretch")

except Exception as e:
    render_page_error(e, "Open Positions")
