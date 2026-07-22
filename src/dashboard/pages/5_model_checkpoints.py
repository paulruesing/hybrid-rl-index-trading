"""
Model checkpoint inventory (DASHBOARD_AGENDA.md §3.1.5). Reuses
``PredictorManager(data_manager=None, initialisation_dir=WORKING_DIR_PREDICTORS, recursive=True)``
via ``data_access.load_checkpoint_inventory`` -- directly useful for a solo operator
sanity-checking "did fine-tuning actually run this week."
"""
import streamlit as st

from src.dashboard import data_access as da
from src.dashboard.utils import render_freshness_badge, render_load_result_status, render_page_error

st.title("Model Checkpoint Inventory")

try:
    retention_days = st.number_input(
        "Retention window (days, CLAUDE.md's stated fine-tune retention)", min_value=1, value=30
    )
    result = da.load_checkpoint_inventory(retention_days=int(retention_days))
    render_freshness_badge(result)
    render_load_result_status(result)

    if result.ok:
        df = result.data.copy()

        st.subheader("Per-preset summary")
        df["_within_int"] = df["Within Retention Window"].fillna(False).astype(int)
        summary = (
            df.groupby("Preset")
            .agg(
                n_checkpoints=("Name", "count"),
                n_within_retention_window=("_within_int", "sum"),
                best_val_hit_rate=("Val Hit Rate", "max"),
            )
            .reset_index()
        )
        st.dataframe(summary, width="stretch")

        st.subheader("All checkpoints")
        st.dataframe(df.drop(columns=["_within_int"]), width="stretch", height=500)

except Exception as e:
    render_page_error(e, "Model Checkpoints")
