"""
Dashboard entrypoint (DASHBOARD_AGENDA.md §5, §7.1).

Launch with (PYTHONPATH must include the repo root -- see CLAUDE.md's Running section):

    PYTHONPATH="$(pwd):$PYTHONPATH" streamlit run src/dashboard/app.py --server.address=127.0.0.1

This process is fully independent of ``python src/workflow.py``'s ``WorkflowProcess``/
``ChatbotProcess`` pair -- it is never imported by, or registered as a ``multiprocessing.Process``
alongside, that pipeline (agenda §5). It is strictly read-only: no page here ever calls
``update_portfolio``, ``predict_and_trade``, ``fine_tune_predictors``, ``back_test_predictors``, or
any ``agent``/``env`` mutation (agenda §4, §9).

2026-07-27: switched from implicit ``pages/*.py`` auto-discovery to explicit ``st.Page``/
``st.navigation`` with named sections -- the user asked for the sidebar split along a
Production (what the live system is doing right now) vs. Development (research/backtest artifacts)
axis, which the numeric-prefix auto-discovery convention has no way to express.
"""
import sys
from pathlib import Path

# Self-sufficient path bootstrap (mirrors data_access.py's own) -- streamlit only adds this script's
# own directory to sys.path, not the repo root, so `from src.dashboard import ...` below would fail
# with ModuleNotFoundError without either this or an external PYTHONPATH (found 2026-07-27).
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import streamlit as st

st.set_page_config(page_title="Hybrid RL Index Trading -- Dashboard", layout="wide")

_PAGES_DIR = Path(__file__).parent / "pages"

production_pages = [
    st.Page(_PAGES_DIR / "last_prediction.py", title="Last Prediction", icon="\U0001F52E"),
    st.Page(_PAGES_DIR / "4_predictions.py", title="Prediction Plot Gallery", icon="\U0001F5BC"),
    st.Page(_PAGES_DIR / "last_trades.py", title="Last Trades", icon="\U0001F4B1"),
    st.Page(_PAGES_DIR / "open_positions.py", title="Open Positions", icon="\U0001F4BC", default=True),
    st.Page(_PAGES_DIR / "6_drift_status.py", title="Drift Status", icon="\U0001F4C9"),
    st.Page(_PAGES_DIR / "7_scrape_health.py", title="Scrape Health", icon="\U0001F310"),
]
development_pages = [
    st.Page(_PAGES_DIR / "1_sweep_leaderboards.py", title="Sweep Leaderboards", icon="\U0001F9EA"),
    st.Page(_PAGES_DIR / "2_backtests.py", title="Backtests", icon="\U0001F4CA"),
    st.Page(_PAGES_DIR / "5_model_checkpoints.py", title="Model Checkpoints", icon="\U0001F5C3"),
    st.Page(_PAGES_DIR / "3_portfolio.py", title="Available Certificates", icon="\U0001F4C4"),
]

nav = st.navigation({"Production": production_pages, "Development": development_pages})

st.title("Hybrid RL Index Trading -- Ops Dashboard")
st.caption(
    "Read-only, localhost-only. Every panel reads files this project already produces off disk -- "
    "it never triggers a trade, a scrape, a fine-tune, or any other action."
)

st.markdown(
    """
**Production** (what the live system is doing right now): Last Prediction, Prediction Plot Gallery,
Last Trades, Open Positions, Drift Status, Scrape Health.

**Development** (research/backtest artifacts, needed less often): Sweep Leaderboards, Backtests,
Model Checkpoints, Available Certificates.
"""
)

nav.run()
