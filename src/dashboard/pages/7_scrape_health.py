"""
Scrape-health panel (DASHBOARD_AGENDA.md §3.2.7) -- Tier-2, blocked on other in-flight work.

``data/scrape_tracking/scrape_run_log.csv`` genuinely does not exist yet: this pass verified (via
grep) that none of ``fetch_ko_certificates_from_onvista``, ``fetch_stammdaten_from_deutsche_boerse``,
``from_onvista_scrape``, or the scrape-tracking machinery from ``SCRAPER_MIGRATION_AGENDA.md`` §6
has landed in ``src/pipeline/web_interaction.py``/``financial_products.py``/``workflow.py``. This
page shows an explicit "not implemented yet" state rather than crashing or silently showing
nothing. Once that agenda lands and starts producing the CSV, ``data_access.load_scrape_health``
will start returning real rows automatically -- no change needed here beyond removing this
placeholder note.
"""
import streamlit as st

from src.dashboard import data_access as da
from src.dashboard.utils import render_load_result_status, render_page_error

st.title("Scrape Health")

try:
    result = da.load_scrape_health()
    render_load_result_status(result)

    if not result.ok:
        st.markdown(
            "See **`SCRAPER_MIGRATION_AGENDA.md`§6** for the full design: a redesigned "
            "`update_portfolio`, `evaluate_scrape_streak(n_success, prev_consecutive_zero_success)`, "
            "and the `data/scrape_tracking/scrape_run_log.csv` schema (`run_timestamp, "
            "n_total_candidates, n_success, n_partial, n_carried_forward_missing, n_failed, "
            "failed_isins, consecutive_zero_success_runs, alerted`) are all specified there but not "
            "yet implemented in code."
        )
    else:
        st.dataframe(result.data, width="stretch", height=500)

except Exception as e:
    render_page_error(e, "Scrape Health")
