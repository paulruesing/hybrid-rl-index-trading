"""
Drift-monitoring panel (DASHBOARD_AGENDA.md §3.2.6) -- Tier-2, blocked on other in-flight work.

``data/prediction_tracking/drift_checks.csv`` genuinely does not exist yet: this pass verified (via
grep) that none of ``monitor_drift``/``log_live_predictions``/``evaluate_drift`` from
``PHASE2_IMPLEMENTATION_AGENDA.md`` item 2.3 has landed in ``src/pipeline/evaluation.py`` or
``src/workflow.py``. This page shows an explicit "not implemented yet" state rather than crashing
or silently showing nothing. Once that agenda's schema lands and starts producing the CSV,
``data_access.load_drift_status`` will start returning real rows automatically -- no change needed
here beyond removing this placeholder note.
"""
import streamlit as st

from src.dashboard import data_access as da
from src.dashboard.utils import render_load_result_status, render_page_error

st.title("Drift Status")

try:
    result = da.load_drift_status()
    render_load_result_status(result)

    if not result.ok:
        st.markdown(
            "See **`PHASE2_IMPLEMENTATION_AGENDA.md`§4** for the full design: `log_live_predictions`, "
            "`monitor_drift()`, and the `data/prediction_tracking/drift_checks.csv` schema "
            "(`check_date, preset_type, n_resolved_30d, live_hit_rate, live_mse, baseline_mean, "
            "baseline_std, below_bound, consecutive_below`) are all specified there but not yet "
            "implemented in code."
        )
    else:
        st.dataframe(result.data, width="stretch", height=500)

except Exception as e:
    render_page_error(e, "Drift Status")
