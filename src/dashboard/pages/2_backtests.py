"""
Backtest Database leaderboard (DASHBOARD_AGENDA.md §3.1.2). Reuses ``describe_best_backtests``'s
exact sort/select logic via ``data_access.load_backtest_leaderboard`` -- real data, but stale
(the freshness badge below makes that visible rather than silently misleading).
"""
import streamlit as st

from src.dashboard import data_access as da
from src.dashboard.utils import render_freshness_badge, render_load_result_status, render_page_error

st.title("Backtest Database")

try:
    criterion = st.selectbox("Sort by", ["Mean", "Median", "SharpeRatio"], index=0)
    top_n = st.number_input("Show top N (0 = show all)", min_value=0, value=0, step=5)
    k_best = None if top_n == 0 else int(top_n)

    result = da.load_backtest_leaderboard(criterion=criterion, k_best=k_best)
    render_freshness_badge(result)
    render_load_result_status(result)

    if result.ok:
        df = result.data
        st.dataframe(df, width="stretch", height=500)

        if {"Mean", "SharpeRatio"}.issubset(df.columns):
            st.subheader("Sharpe vs. mean return")
            try:
                if "predictor_instances" in df.columns:
                    st.scatter_chart(df, x="Mean", y="SharpeRatio", color="predictor_instances")
                else:
                    st.scatter_chart(df, x="Mean", y="SharpeRatio")
            except Exception as chart_exc:
                st.warning(f"Could not render scatter chart ({chart_exc}); showing the raw columns instead.")
                cols = [c for c in ["Mean", "SharpeRatio", "predictor_instances"] if c in df.columns]
                st.dataframe(df[cols], width="stretch")

except Exception as e:
    render_page_error(e, "Backtests")
