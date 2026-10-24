"""
Visual system for the dashboard: one colour palette, a little CSS, and small HTML building blocks.

Design rules (applied everywhere, so every page reads as one app):

- Colours are chosen to work on BOTH Streamlit's light and dark theme (mid-lightness hues; card
  backgrounds are translucent tints, text always inherits the theme's ink colour).
- Status colours (good/warning/critical) are reserved for system state and always ship with an
  icon + a word, never colour alone.
- Up/down (polarity) uses the blue <-> red diverging pair; neutral/reference marks are grey.
- Charts are Plotly, rendered with ``theme="streamlit"`` so axis/text ink follows light/dark mode,
  with zoom/drag disabled (``fixedrange``) so a thumb scrolling the page on a phone never gets
  captured by a chart.
"""
from __future__ import annotations

import html
from typing import Iterable, Optional

import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------------------------
BLUE = "#2a78d6"      # series 1 / "steigend" / long
RED = "#e34948"       # "fallend" / short
ORANGE = "#eb6834"    # series 2 / highlight markers
AQUA = "#1baf7a"      # series 3
GREY = "#898781"      # reference lines, baselines, muted marks
GRID = "rgba(137,135,129,0.22)"

STATUS = {
    "green": {"color": "#0ca30c", "icon": "✓", "word": "OK"},
    "amber": {"color": "#e59a00", "icon": "!", "word": "Achtung"},
    "red": {"color": "#d03b3b", "icon": "✕", "word": "Störung"},
    "grey": {"color": "#898781", "icon": "?", "word": "Unbekannt"},
}
STATUS_RANK = {"green": 0, "grey": 1, "amber": 2, "red": 3}

PLOTLY_CONFIG = {"displayModeBar": False, "scrollZoom": False, "responsive": True}


def worst(statuses: Iterable[str]) -> str:
    statuses = list(statuses)
    return max(statuses, key=lambda s: STATUS_RANK.get(s, 0)) if statuses else "grey"


# ---------------------------------------------------------------------------------------------
# CSS (injected once per page run by app.py)
# ---------------------------------------------------------------------------------------------
_CSS = """
<style>
/* Tighter, phone-friendly page padding */
.block-container {padding-top: 3.2rem; padding-bottom: 3rem; padding-left: 1rem; padding-right: 1rem;
                  max-width: 920px;}
@media (min-width: 700px) {.block-container {padding-left: 2rem; padding-right: 2rem;}}
h1 {font-size: 1.65rem !important; margin-bottom: 0 !important;}
h2, h3 {letter-spacing: -0.01em;}

.hr-card {border: 1px solid rgba(137,135,129,0.25); border-radius: 16px; padding: 14px 16px;
          background: rgba(137,135,129,0.06); margin-bottom: 12px;}
.hr-muted {opacity: 0.68; font-size: 0.86rem;}
.hr-small {font-size: 0.86rem;}
.hr-eyebrow {text-transform: uppercase; letter-spacing: 0.06em; font-size: 0.72rem; opacity: 0.65;
             font-weight: 600; margin-bottom: 4px;}

/* Health hero */
.hr-hero {display: flex; gap: 16px; align-items: center;}
.hr-light {flex: 0 0 auto; width: 58px; height: 58px; border-radius: 50%; display: flex;
           align-items: center; justify-content: center; color: #fff; font-size: 30px; font-weight: 700;
           box-shadow: 0 0 0 6px var(--hr-halo);}
.hr-hero-title {font-size: 1.35rem; font-weight: 700; line-height: 1.2;}
.hr-reasons {list-style: none; padding: 0; margin: 12px 0 0 0;}
.hr-reasons li {display: flex; gap: 10px; align-items: flex-start; padding: 7px 0;
                border-top: 1px solid rgba(137,135,129,0.18); font-size: 0.93rem; line-height: 1.35;}
.hr-dot {flex: 0 0 auto; width: 20px; height: 20px; border-radius: 50%; color: #fff; font-size: 12px;
         font-weight: 700; display: inline-flex; vertical-align: -4px; align-items: center; justify-content: center; margin-top: 1px;}
.hr-reason-title {font-weight: 600;}

/* Recommendation */
.hr-reco {display: flex; flex-wrap: wrap; gap: 10px 22px; align-items: baseline;}
.hr-big {font-size: 2.0rem; font-weight: 800; letter-spacing: -0.02em; line-height: 1.1;}
.hr-chip {display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 0.8rem;
          font-weight: 600; border: 1px solid currentColor;}

/* KPI tiles */
.hr-kpis {display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 10px;
          margin-bottom: 12px;}
.hr-kpi {border: 1px solid rgba(137,135,129,0.25); border-radius: 14px; padding: 10px 12px;
         background: rgba(137,135,129,0.06);}
.hr-kpi-label {font-size: 0.78rem; opacity: 0.7;}
.hr-kpi-value {font-size: 1.45rem; font-weight: 700; line-height: 1.25;}
.hr-kpi-sub {font-size: 0.78rem; opacity: 0.7;}

/* Model / data rows */
.hr-row {display: flex; justify-content: space-between; gap: 12px; align-items: center;}
.hr-pill {display: inline-flex; align-items: center; gap: 6px; font-size: 0.82rem; font-weight: 600;}
.hr-swatch {display: inline-block; width: 10px; height: 10px; border-radius: 50%;}

footer {visibility: hidden;}

/* Phone-only page links (app.py); the regular top navigation takes over on wider screens */
.st-key-mobnav {flex-wrap: wrap; row-gap: 2px; margin-bottom: 4px;}
.st-key-mobnav a {padding: 2px 8px !important; border-radius: 999px; border: 1px solid rgba(137,135,129,0.3);}
.st-key-mobnav p {font-size: 0.85rem !important;}
@media (min-width: 768px) {.st-key-mobnav {display: none !important;}}
</style>
"""


def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------------------------
# HTML building blocks
# ---------------------------------------------------------------------------------------------
def esc(s) -> str:
    return html.escape(str(s))


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def status_dot(status: str, size: int = 20) -> str:
    s = STATUS.get(status, STATUS["grey"])
    return (f"<span class='hr-dot' style='background:{s['color']};width:{size}px;height:{size}px' "
            f"aria-label='{s['word']}'>{s['icon']}</span>")


def health_hero(status: str, title: str, subtitle: str, reasons: list[dict]) -> None:
    """
    The big traffic light. ``reasons``: dicts with keys status, title, detail (plain text).
    """
    s = STATUS.get(status, STATUS["grey"])
    halo = _hex_to_rgba(s["color"], 0.18)
    bg = _hex_to_rgba(s["color"], 0.07)
    border = _hex_to_rgba(s["color"], 0.45)
    items = "".join(
        f"<li>{status_dot(r['status'])}<div><div class='hr-reason-title'>{esc(r['title'])}</div>"
        f"<div class='hr-muted'>{esc(r['detail'])}</div></div></li>"
        for r in reasons
    )
    st.markdown(
        f"""<div class='hr-card' style='background:{bg};border-color:{border}'>
              <div class='hr-hero'>
                <div class='hr-light' style='background:{s['color']};--hr-halo:{halo}'
                     role='img' aria-label='Systemstatus: {s['word']}'>{s['icon']}</div>
                <div><div class='hr-eyebrow'>Systemzustand</div>
                     <div class='hr-hero-title'>{esc(title)}</div>
                     <div class='hr-muted'>{esc(subtitle)}</div></div>
              </div>
              <ul class='hr-reasons'>{items}</ul>
            </div>""",
        unsafe_allow_html=True,
    )


def card(inner_html: str, eyebrow: Optional[str] = None, accent: Optional[str] = None) -> None:
    style = f" style='border-left:5px solid {accent}'" if accent else ""
    eb = f"<div class='hr-eyebrow'>{esc(eyebrow)}</div>" if eyebrow else ""
    st.markdown(f"<div class='hr-card'{style}>{eb}{inner_html}</div>", unsafe_allow_html=True)


def kpi_tiles(tiles: list[dict]) -> None:
    """tiles: dicts with label, value, sub (optional)."""
    body = "".join(
        f"<div class='hr-kpi'><div class='hr-kpi-label'>{esc(t['label'])}</div>"
        f"<div class='hr-kpi-value'>{esc(t['value'])}</div>"
        + (f"<div class='hr-kpi-sub'>{esc(t['sub'])}</div>" if t.get("sub") else "")
        + "</div>"
        for t in tiles
    )
    st.markdown(f"<div class='hr-kpis'>{body}</div>", unsafe_allow_html=True)


def unavailable(message: str) -> None:
    """Uniform 'data not available' state."""
    st.markdown(
        f"<div class='hr-card hr-small' style='border-style:dashed'>"
        f"{status_dot('grey', 18)} <b>Nicht verfügbar.</b> {esc(message)}</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------------------------
# Plotly styling
# ---------------------------------------------------------------------------------------------
def style_fig(fig: go.Figure, height: int = 300, legend: bool = True, hovermode: str = "x unified") -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=4, r=8, t=28 if legend else 8, b=4),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="system-ui, -apple-system, 'Segoe UI', sans-serif", size=13),
        hovermode=hovermode,
        dragmode=False,
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, title=None,
                    bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(font_size=13),
    )
    fig.update_xaxes(showgrid=False, fixedrange=True, zeroline=False, linecolor=GRID, ticks="")
    fig.update_yaxes(showgrid=True, gridcolor=GRID, fixedrange=True, zeroline=False, ticks="")
    return fig


def show_fig(fig: go.Figure, key: Optional[str] = None) -> None:
    st.plotly_chart(fig, theme="streamlit", config=PLOTLY_CONFIG, key=key)
