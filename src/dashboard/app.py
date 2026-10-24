"""
Dashboard entrypoint (DASHBOARD_AGENDA.md §5, §7.1) -- redesigned 2026-10-24.

Served by the launchd agent ``com.paulrusing.hybridrl.dashboard`` (cwd = repo root, so the theme in
``<repo>/.streamlit/config.toml`` applies):

    streamlit run src/dashboard/app.py --server.address=100.77.75.74 --server.port=8501 --server.headless=true

Locally: ``PYTHONPATH="$(pwd)" streamlit run src/dashboard/app.py --server.address=127.0.0.1``.

Five pages, mobile-first, German UI:

- **Heute** -- system health traffic light, last recommendation, per-predictor signal, DAX chart.
- **Performance** -- live track record vs. the "always up" baseline, portfolio value, benchmark #63.
- **Modelle** -- newest checkpoint per preset, ValHR, age vs. the 30-day loading cutoff.
- **Daten** -- coverage per data source (span, last bar, gaps, zero-volume share), scrape health.
- **Forschung** -- searchable FINDINGS_LEDGER.md, sweep leaderboards, legacy backtest database.

Independent of ``workflow.py``'s process pair and strictly read-only (agenda §4, §5): no page writes a
file or triggers a workflow function.
"""
import sys
from pathlib import Path

# streamlit only puts this script's directory on sys.path, not the repo root (found 2026-07-27).
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import streamlit as st  # noqa: E402

from src.dashboard.theme import inject_css  # noqa: E402

st.set_page_config(page_title="Hybrid RL · DAX", page_icon="📈", layout="centered",
                   initial_sidebar_state="collapsed")
inject_css()

_PAGES = Path(__file__).parent / "pages"
pages = [
    st.Page(_PAGES / "heute.py", title="Heute", icon=":material/today:", default=True),
    st.Page(_PAGES / "performance.py", title="Performance", icon=":material/monitoring:"),
    st.Page(_PAGES / "modelle.py", title="Modelle", icon=":material/neurology:"),
    st.Page(_PAGES / "daten.py", title="Daten", icon=":material/database:"),
    st.Page(_PAGES / "forschung.py", title="Forschung", icon=":material/science:"),
]
nav = st.navigation(pages, position="top")

# On a phone Streamlit folds the top navigation into a hidden sidebar (">>"), which is easy to miss.
# This compact, wrapping link row is shown only on narrow screens (CSS class .st-key-mobnav, theme.py).
with st.container(horizontal=True, key="mobnav", gap="small"):
    for p in pages:
        st.page_link(p, label=p.title, icon=p.icon)

nav.run()
