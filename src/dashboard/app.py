"""
Dashboard entrypoint (DASHBOARD_AGENDA.md §5, §7.1).

Launch with:

    streamlit run src/dashboard/app.py --server.address=127.0.0.1

This process is fully independent of ``python src/workflow.py``'s ``WorkflowProcess``/
``ChatbotProcess`` pair -- it is never imported by, or registered as a ``multiprocessing.Process``
alongside, that pipeline (agenda §5). It is strictly read-only: no page here ever calls
``update_portfolio``, ``predict_and_trade``, ``fine_tune_predictors``, ``back_test_predictors``, or
any ``agent``/``env`` mutation (agenda §4, §9).

Streamlit auto-discovers ``pages/*.py`` next to this file and builds the sidebar navigation from
the numeric-prefixed filenames -- no explicit ``st.navigation`` wiring needed for that part.
"""
import streamlit as st

from src.dashboard import data_access as da
from src.dashboard.utils import render_freshness_badge

st.set_page_config(page_title="Hybrid RL Index Trading -- Dashboard", layout="wide")

st.title("Hybrid RL Index Trading -- Ops Dashboard")
st.caption(
    "Read-only, localhost-only. Every panel reads files this project already produces off disk -- "
    "it never triggers a trade, a scrape, a fine-tune, or any other action."
)

st.markdown(
    """
Use the pages in the sidebar:

1. **Sweep Leaderboards** -- Stage B / Stage C hyperparameter research (the most actively updated data on disk)
2. **Backtests** -- Backtest Database leaderboard
3. **Portfolio** -- certificate snapshot as of the last successful scrape (**not** current holdings, see the page for why)
4. **Predictions** -- prediction plot gallery
5. **Model Checkpoints** -- fine-tune checkpoint inventory
6. **Drift Status** -- placeholder until `PHASE2_IMPLEMENTATION_AGENDA.md` item 2.3 lands
7. **Scrape Health** -- placeholder until `SCRAPER_MIGRATION_AGENDA.md` §6 lands
"""
)

st.divider()
st.subheader("At a glance")

_SUMMARY_SPECS = [
    ("Stage B/C sweeps", lambda: da.load_stage_b_sweeps(), None, None),
    ("Backtest DB", lambda: da.load_backtest_leaderboard(), None, None),
    ("Portfolio", lambda: da.load_portfolio_snapshot(), 2, 3),
    ("Predictions", lambda: da.list_prediction_plots(), 2, 3),
    ("Checkpoints", lambda: da.load_checkpoint_inventory(), None, None),
]

cols = st.columns(len(_SUMMARY_SPECS))
for col, (label, loader, amber, red) in zip(cols, _SUMMARY_SPECS):
    with col:
        st.markdown(f"**{label}**")
        try:
            result = loader()
            render_freshness_badge(result, amber_after_days=amber, red_after_days=red)
            st.caption(result.message)
        except Exception as e:
            st.error(f"error: {e}")
