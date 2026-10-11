"""
Last prediction (Production) -- 2026-07-27, history chart added 2026-07-28.

Reads `live_predictions.csv` (`PHASE2_IMPLEMENTATION_AGENDA.md` §4's `log_live_predictions`, called
inside `predict_and_trade` right after the price update) -- one row per predictor for the most recent
prediction round. Doubles as this project's first real drift-monitoring data source now landing.

The history chart below plots recent vs. previous predictions for one selected predictor (predicted
price at target_timestamp, overlaid against the actual/reference price), with an optional shaded
corridor: +/-1 empirical std of that predictor's OWN resolved live prediction errors, in price space.
The corridor is deliberately withheld until there are >= 15 resolved predictions for that predictor
(the same min_n_resolved threshold `evaluate_drift` itself requires) -- showing a "confidence band"
built from a handful of points would be decorative, not a real uncertainty estimate, and every other
predictor differs enough in natural horizon/error scale (see FINDINGS_LEDGER.md #32's horizon-scale
confound) that a per-predictor, data-gated band is the only honest choice here.
"""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.dashboard import data_access as da
from src.dashboard.utils import render_freshness_badge, render_load_result_status, render_page_error

MIN_N_RESOLVED_FOR_CORRIDOR = 15  # matches evaluate_drift's own min_n_resolved gate (evaluation.py)

st.title("Last Prediction")
st.caption("Every predictor's most recent logged prediction (feeds drift monitoring).")

try:
    result = da.load_last_prediction()
    render_freshness_badge(result, amber_after_days=2, red_after_days=2)
    render_load_result_status(result)

    if result.ok:
        st.dataframe(result.data, width="stretch")

except Exception as e:
    render_page_error(e, "Last Prediction")

st.divider()
st.subheader("Prediction history: recent vs. previous")
st.caption(
    "Predicted price at the time it was forecast, vs. the actual price once known -- overlaid so "
    "accuracy is visible directly, not just via the hit-rate/MSE numbers above."
)

try:
    all_history = da.load_prediction_history()
    if not all_history.ok:
        st.info(all_history.message)
    else:
        predictor_options = sorted(all_history.data['predictor_name'].unique())
        default_predictor = (result.data['predictor_name'].iloc[0]
                             if result.ok and not result.data.empty else predictor_options[0])
        selected_predictor = st.selectbox(
            "Predictor", predictor_options,
            index=predictor_options.index(default_predictor) if default_predictor in predictor_options else 0)

        hist_result = da.load_prediction_history(predictor_name=selected_predictor)
        if not hist_result.ok:
            st.info(hist_result.message)
        else:
            hist = hist_result.data.copy()

            # "Actual price" series: reference_price at prediction time, chained with resolved
            # actual_price at target time -- together these form one continuous known-price line.
            actual_a = hist[['prediction_timestamp', 'reference_price']].rename(
                columns={'prediction_timestamp': 'timestamp', 'reference_price': 'price'})
            actual_b = hist.loc[hist['resolved'].astype(bool), ['target_timestamp', 'actual_price']].rename(
                columns={'target_timestamp': 'timestamp', 'actual_price': 'price'})
            actual_series = pd.concat([actual_a, actual_b], ignore_index=True).dropna(subset=['price'])
            actual_series = actual_series.drop_duplicates(subset=['timestamp']).sort_values('timestamp')
            actual_series['series'] = 'Actual price'

            predicted_series = hist[['target_timestamp', 'predicted_price', 'reference_price']].rename(
                columns={'target_timestamp': 'timestamp', 'predicted_price': 'price'}).sort_values('timestamp')
            predicted_series['series'] = 'Predicted price'

            # sq_error_scaled = ((predicted_ratio - actual_ratio) * 100) ** 2 (evaluation.py) -- undo
            # that scaling to get a ratio-space RMS error, then multiply by each row's own
            # reference_price to convert it into a price-space corridor width.
            resolved = hist[hist['resolved'].astype(bool)]
            show_corridor = len(resolved) >= MIN_N_RESOLVED_FOR_CORRIDOR
            if show_corridor:
                rms_error_ratio = np.sqrt(resolved['sq_error_scaled'].mean()) / 100.0
                predicted_series['price_lower'] = (
                    predicted_series['price'] - predicted_series['reference_price'] * rms_error_ratio)
                predicted_series['price_upper'] = (
                    predicted_series['price'] + predicted_series['reference_price'] * rms_error_ratio)

            base_cols = ['timestamp', 'price', 'series']
            chart_df = pd.concat([actual_series[base_cols], predicted_series[base_cols]], ignore_index=True)

            layers = []
            if show_corridor:
                layers.append(
                    alt.Chart(predicted_series).mark_area(opacity=0.15, color='orange').encode(
                        x='timestamp:T', y='price_lower:Q', y2='price_upper:Q'))
            layers.append(
                alt.Chart(chart_df).mark_line(point=True).encode(
                    x=alt.X('timestamp:T', title='Time'),
                    y=alt.Y('price:Q', title='Price', scale=alt.Scale(zero=False)),
                    color=alt.Color('series:N', title=None,
                                    scale=alt.Scale(domain=['Actual price', 'Predicted price'],
                                                    range=['#1f77b4', '#ff7f0e']))))

            st.altair_chart(alt.layer(*layers).properties(height=400).interactive(), use_container_width=True)

            if show_corridor:
                st.caption(f"Shaded band: +/-1 empirical std of {selected_predictor}'s own resolved live "
                          f"prediction error ({len(resolved)} resolved predictions).")
            else:
                st.caption(f"No corridor shown yet -- only {len(resolved)} resolved prediction(s) for "
                          f"{selected_predictor} so far (need >= {MIN_N_RESOLVED_FOR_CORRIDOR} for an "
                          f"honest error-band estimate).")

except Exception as e:
    render_page_error(e, "Prediction History")
