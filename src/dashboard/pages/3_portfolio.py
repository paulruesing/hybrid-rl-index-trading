"""
Available certificates (Development) -- renamed from "Portfolio" 2026-07-27: that name was misleading
(DASHBOARD_AGENDA.md §3.1.3, §1.7, §1.8) -- this is the certificate UNIVERSE as of the last scrape
(what's tradeable), not current holdings. Current holdings now live on the "Open Positions" page
(Production section), reading the new predict_and_trade portfolio-snapshot log.

Reuses ``KOCertificateSet.load_from_csv`` + a read-only ``StockPriceDataManager`` via
``data_access.load_portfolio_snapshot`` -- byte-for-byte the same fields
``workflow.py``'s ``describe_portfolio()`` shows (verified directly, not just asserted, before
this page was written).

Leverage coverage section added 2026-08-03 (user request): for every (direction, leverage bucket)
combination the agent's action space could produce, is there currently a tradeable certificate
covering it? Read-only here (just inspects the last scrape); `workflow.py`'s scheduled
`ensure_leverage_coverage` is what actually searches for and adds a replacement ISIN when a gap
is found.
"""
import streamlit as st

from src.dashboard import data_access as da
from src.dashboard.utils import render_freshness_badge, render_load_result_status, render_page_error

st.title("Available Certificates")

st.info(
    "This shows the certificate **universe as of the last successful scrape** (what's tradeable) -- "
    "not current holdings. For current holdings, see **Open Positions** under Production."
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

st.divider()
st.subheader("Leverage coverage")
st.caption(
    "For every (direction, leverage bucket) combination the agent's action space could produce: is "
    "there a tradeable certificate covering it right now? A gap here means a matching agent "
    "recommendation couldn't actually be executed."
)

try:
    coverage_result = da.load_leverage_coverage()
    render_load_result_status(coverage_result)

    if coverage_result.ok:
        coverage_df = coverage_result.data
        n_missing = int((~coverage_df['covered']).sum())
        if n_missing:
            st.warning(f"{n_missing} of {len(coverage_df)} leverage bucket(s) uncovered.")
        else:
            st.success("All leverage buckets covered.")

        display_df = coverage_df.copy()
        display_df['leverage_span'] = display_df['leverage_span'].apply(lambda s: f"{s[0]:g}x - {s[1]:g}x")
        display_df['covered'] = display_df['covered'].map({True: "✅", False: "❌"})
        st.dataframe(
            display_df.rename(columns={'direction': 'Direction', 'leverage_category': 'Category',
                                       'leverage_span': 'Leverage Span', 'covered': 'Covered', 'isin': 'ISIN'}),
            width="stretch", hide_index=True)

except Exception as e:
    render_page_error(e, "Leverage Coverage")
