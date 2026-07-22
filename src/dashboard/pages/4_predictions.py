"""
Prediction plot gallery (DASHBOARD_AGENDA.md §3.1.4). Zero new code beyond a file lister +
``st.image`` -- the plots themselves are already produced by ``env.plot_current_predictions``.
"""
import streamlit as st

from src.dashboard import data_access as da
from src.dashboard.utils import render_freshness_badge, render_load_result_status, render_page_error

st.title("Prediction Plot Gallery")

try:
    n = st.slider("Number of most-recent plots to show", min_value=1, max_value=50, value=12)
    result = da.list_prediction_plots(n=n)
    # Predictions are scheduled on weekdays alongside predict_and_trade -- red past ~3 days per agenda §7.3.
    render_freshness_badge(result, amber_after_days=2, red_after_days=3)
    render_load_result_status(result)

    if result.ok:
        for item in result.data:
            st.image(item["path"], caption=f"{item['name']} ({item['mtime']})", width="stretch")

except Exception as e:
    render_page_error(e, "Predictions")
