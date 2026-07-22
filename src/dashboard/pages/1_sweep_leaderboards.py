"""
Stage B / Stage C sweep leaderboards (DASHBOARD_AGENDA.md §3.1.1) -- the single highest
value-per-effort panel: the most actively updated data on disk, replacing the by-hand CSV
re-reading this project's research docs otherwise require.
"""
import streamlit as st

from src.dashboard import data_access as da
from src.dashboard.utils import render_freshness_badge, render_load_result_status, render_page_error

st.title("Sweep Leaderboards")

try:
    st.header("Stage B -- hyperparameter sweeps")
    st.caption(
        "No fixed update cadence (ad hoc research runs), so the freshness badge below shows a "
        "timestamp only, without a red/green judgement (DASHBOARD_AGENDA.md §7.3)."
    )
    b_result = da.load_stage_b_sweeps()
    render_freshness_badge(b_result)
    render_load_result_status(b_result)

    if b_result.ok:
        df = b_result.data

        sidecar_result = da.load_stage_b_sidecars()
        if sidecar_result.ok:
            with st.expander("Swept parameters per run (from .constants.json sidecars)"):
                st.dataframe(
                    sidecar_result.data[["Sweep Run", "grid_axes"]],
                    width="stretch",
                )

        run_options = sorted(df["Sweep Run"].unique())
        selected_runs = st.multiselect(
            "Filter by sweep run", run_options, default=run_options, key="stageb_runs"
        )
        filtered = df[df["Sweep Run"].isin(selected_runs)] if selected_runs else df

        sort_candidates = ["Dir AUC", "Val HR", "Dir AUC SE", "Pred Std Ratio", "Val Loss vs Naive"]
        sort_options = [c for c in sort_candidates if c in filtered.columns]
        if sort_options:
            sort_col = st.selectbox("Sort by", sort_options, key="stageb_sort")
            filtered = filtered.sort_values(by=sort_col, ascending=False)

        st.dataframe(filtered, width="stretch", height=500)

    st.divider()
    st.header("Stage C -- walk-forward validation (does it survive out-of-sample)")
    c_result = da.load_stage_c_summaries()
    render_freshness_badge(c_result)
    render_load_result_status(c_result)

    if c_result.ok:
        cdf = c_result.data.copy()
        if "n Collapsed Folds" in cdf.columns:
            cdf.insert(
                2, "Collapse?",
                cdf["n Collapsed Folds"].apply(lambda n: "\U0001F534 collapsed" if (n or 0) > 0 else ""),
            )
            n_flagged = int((cdf["n Collapsed Folds"].fillna(0) > 0).sum())
            if n_flagged:
                st.warning(
                    f"{n_flagged} row(s) have at least one collapsed fold -- the output-collapse "
                    "tripwire this project's research has repeatedly gated decisions on."
                )
        st.dataframe(cdf, width="stretch", height=400)

except Exception as e:
    render_page_error(e, "Sweep Leaderboards")
