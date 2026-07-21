"""
Cross-cutting, project-code-free helpers shared by every dashboard page.

Deliberately kept separate from ``data_access.py``: this module never imports anything under
``src.pipeline`` (see ``DASHBOARD_AGENDA.md`` §7.1 -- "data_access.py is the only module allowed to
import project code"). It only knows about dates, Streamlit rendering, and the ``LoadResult``
contract every ``data_access.py`` loader returns.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import streamlit as st


@dataclass
class LoadResult:
    """
    Uniform return contract for every loader in ``data_access.py``.

    Every loader returns one of these instead of raising -- this is what lets every dashboard page
    degrade to a clear, non-crashing "no data yet" / "error" message on missing or malformed input
    (DASHBOARD_AGENDA.md §7.4), instead of a page-killing traceback.

    Attributes
    ----------
    ok : bool
        True if the loader produced usable data (may still be an empty-but-valid frame).
    data : Any
        The loaded payload (a DataFrame, list of dicts, etc.) -- always a valid, empty-safe value
        even when ``ok`` is False, so callers can render it without a None-check.
    message : str
        Human-readable status line, shown in the UI in both the success and empty/error cases.
    error : str, optional
        The underlying exception message, only set when a genuine (not "no data yet") error
        occurred while loading.
    source_path : Path, optional
        The file or directory the freshness badge should be timestamped against.
    mtime : pandas.Timestamp, optional
        Modification time of the newest contributing file, used by the freshness badge.
    """
    ok: bool
    data: Any = None
    message: str = ""
    error: Optional[str] = None
    source_path: Optional[Path] = None
    mtime: Optional[pd.Timestamp] = None


# --------------------------------------------------------------------------------------------
# Freshness badge (DASHBOARD_AGENDA.md §7.3)
# --------------------------------------------------------------------------------------------
@dataclass
class Freshness:
    status: str  # one of 'green', 'amber', 'red', 'neutral', 'unknown'
    age_days: Optional[float]
    label: str


def compute_freshness(mtime: Optional[pd.Timestamp],
                       amber_after_days: Optional[float] = None,
                       red_after_days: Optional[float] = None,
                       now: Optional[pd.Timestamp] = None) -> Freshness:
    """
    Compute a green/amber/red freshness judgement for a data source's newest file mtime.

    Parameters
    ----------
    mtime : pandas.Timestamp or None
        Modification time of the source's newest contributing file. None means "unknown" (e.g. no
        file exists yet at all).
    amber_after_days, red_after_days : float, optional
        Per-source staleness thresholds. If both are None, no red/green judgement is made --
        the source has no fixed update cadence (e.g. sweep leaderboards, DASHBOARD_AGENDA.md §7.3)
        and only the "as of / N days ago" timestamp is shown, with a neutral status.
    now : pandas.Timestamp, optional
        Reference "current time"; defaults to ``pd.Timestamp.now()``. Exposed for testing so the
        freshness-badge threshold-crossing test (agenda §8 item 3) can be deterministic.

    Returns
    -------
    Freshness
    """
    if now is None:
        now = pd.Timestamp.now()

    if mtime is None:
        return Freshness(status="unknown", age_days=None, label="no file found yet")

    age_days = (now - pd.Timestamp(mtime)).total_seconds() / 86400.0
    age_label = f"as of {pd.Timestamp(mtime).strftime('%Y-%m-%d %H:%M')}, {age_days:.1f} days ago"

    if amber_after_days is None and red_after_days is None:
        return Freshness(status="neutral", age_days=age_days, label=age_label)

    if red_after_days is not None and age_days >= red_after_days:
        status = "red"
    elif amber_after_days is not None and age_days >= amber_after_days:
        status = "amber"
    else:
        status = "green"
    return Freshness(status=status, age_days=age_days, label=age_label)


_STATUS_COLOR = {
    "green": "#2e7d32",
    "amber": "#b8860b",
    "red": "#c62828",
    "neutral": "#666666",
    "unknown": "#999999",
}
_STATUS_ICON = {
    "green": "\U0001F7E2",   # green circle
    "amber": "\U0001F7E1",   # yellow circle
    "red": "\U0001F534",     # red circle
    "neutral": "⚪",     # white circle
    "unknown": "❓",     # question mark
}


def render_freshness_badge(result: LoadResult,
                           amber_after_days: Optional[float] = None,
                           red_after_days: Optional[float] = None) -> None:
    """Render a small colored "as of <timestamp>, N days ago" badge for a loader's result."""
    fresh = compute_freshness(result.mtime, amber_after_days=amber_after_days, red_after_days=red_after_days)
    icon = _STATUS_ICON[fresh.status]
    color = _STATUS_COLOR[fresh.status]
    if fresh.status == "unknown":
        st.caption(f"{icon} {fresh.label}")
    else:
        st.markdown(f"<span style='color:{color}'>{icon} {fresh.label}</span>", unsafe_allow_html=True)


def render_load_result_status(result: LoadResult) -> None:
    """Render the non-crashing empty/error/ok status line for a LoadResult (agenda §7.4)."""
    if result.error is not None:
        st.error(f"{result.message}\n\nDetails: {result.error}")
    elif not result.ok:
        st.info(result.message)
    else:
        st.caption(result.message)


def render_page_error(exc: Exception, page_name: str) -> None:
    """
    Render a page-level error state without re-raising.

    Every page wraps its body in try/except and calls this on the exception (agenda §7.4) so one
    broken page can never take down the rest of the multi-page app.
    """
    st.error(f"'{page_name}' failed to render: {exc}")
