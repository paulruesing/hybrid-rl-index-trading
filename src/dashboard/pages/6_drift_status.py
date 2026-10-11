"""
Drift-monitoring panel (DASHBOARD_AGENDA.md §3.2.6).

`PHASE2_IMPLEMENTATION_AGENDA.md` §4's `monitor_drift`/`log_live_predictions`/`evaluate_drift` landed
in code 2026-07-27 (`FINDINGS_LEDGER.md` #31) -- this is no longer a "not implemented" placeholder.
It has no rows yet for two live-data reasons, not a code gap: no walk-forward baseline has been saved
(`save_walk_forward_baseline` never run against real data), and `predict_and_trade` hasn't accumulated
enough resolved live predictions yet (`evaluate_drift`'s own `min_n_resolved=15` gate). Once both
exist, `data_access.load_drift_status` starts returning real rows automatically -- no change needed
here beyond this note becoming stale in turn.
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
            "Drift monitoring is **implemented in code** (`FINDINGS_LEDGER.md` #31, "
            "`PHASE2_IMPLEMENTATION_AGENDA.md` §4) but has produced no data yet. Two things still "
            "need to happen: (1) generate and save a walk-forward baseline via "
            "`save_walk_forward_baseline` (not yet run against real data); (2) let "
            "`predict_and_trade` run for a while in production to accumulate resolved predictions "
            "(`evaluate_drift` needs `n_resolved >= 15` before it will produce a verdict for a preset)."
        )
    else:
        st.dataframe(result.data, width="stretch", height=500)

except Exception as e:
    render_page_error(e, "Drift Status")
