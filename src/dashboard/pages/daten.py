"""
"Daten" -- coverage per data source: span, last bar, gaps, zero-volume share, plus the health of the
two daily collection jobs (hourly price download, certificate scrape) and the leverage coverage of
the tradeable certificate universe. Spans of the large interpolated files come from their filenames.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.dashboard import data_access as da
from src.dashboard import theme as th
from src.dashboard.utils import business_days_between, fmt_age, fmt_date, fmt_num, fmt_pct

now = pd.Timestamp.now()
st.title("Daten")
st.caption("Welche Daten liegen vor, wie aktuell sind sie, und wo sind Lücken?")

# ------------------------------------------------------------------ 1. coverage timeline
st.subheader("Abdeckung je Quelle")
try:
    bars = []
    hourly = da.hourly_coverage_stats()
    if hourly.ok:
        bars.append(("Stündlich ^GDAXI (live)", hourly.data["start"], hourly.data["end"], th.BLUE))
    interp = da.interpolated_coverage()
    if interp.ok:
        for _, r in interp.data[interp.data["series"] == "open"].sort_values("resolution").iterrows():
            bars.append((f"Interpoliert {r['resolution']}", r["start"], r["end"], th.AQUA))
    other = da.other_source_spans()
    if other.ok:
        for _, r in other.data.iterrows():
            bars.append((r["source"].split(" (")[0], r["start"], r["end"], th.GREY))
    if not bars:
        th.unavailable("Keine Kursquellen gefunden.")
    else:
        fig = go.Figure()
        for label, start, end, color in bars:
            fig.add_trace(go.Bar(
                y=[label], x=[(end - start).total_seconds() * 1000], base=[start], orientation="h",
                marker=dict(color=color, cornerradius=4), showlegend=False,
                hovertemplate=f"{label}<br>{fmt_date(start)} – {fmt_date(end)}<extra></extra>"))
            fig.add_annotation(x=end, y=label, text=fmt_date(end), showarrow=False, xanchor="left", xshift=4,
                               font=dict(size=11))
        fig.update_xaxes(type="date", showgrid=True, gridcolor=th.GRID)
        fig.update_yaxes(autorange="reversed", showgrid=False)
        fig.update_layout(bargap=0.35, margin=dict(r=80))
        th.show_fig(th.style_fig(fig, height=70 + 36 * len(bars), legend=False, hovermode="closest"), key="cov")
        st.caption("Datum rechts = letzter enthaltener Tag. Blau = Quelle des Live-Betriebs.")
except Exception as e:
    th.unavailable(f"Abdeckung nicht verfügbar: {e}")

# ------------------------------------------------------------------ 2. hourly archive details
st.subheader("Stündliche DAX-Kurse")
try:
    if not hourly.ok:
        th.unavailable(hourly.message)
    else:
        h = hourly.data
        bdays = business_days_between(h["end"], now)
        th.kpi_tiles([
            {"label": "Letzter Kurs", "value": fmt_date(h["end"]), "sub": f"{h['end']:%H:%M} · {bdays} Handelstage her"},
            {"label": "Zeitraum", "value": f"{h['start']:%Y} – {h['end']:%Y}", "sub": f"{fmt_num(h['n_bars'])} Stundenkurse"},
            {"label": "Fehlende Werktage", "value": str(h["missing_weekdays_last_year"]),
             "sub": f"letzte 12 Mon. (gesamt {h['missing_weekdays_total']}, inkl. Feiertage)"},
            {"label": "Volumen = 0", "value": fmt_pct(h["zero_volume_share_90d"], 0),
             "sub": f"letzte 90 Tage (gesamt {fmt_pct(h['zero_volume_share'], 0)})"},
        ])
        notes = []
        if bdays > 1:
            notes.append(f"{th.status_dot('red' if bdays > 3 else 'amber', 16)} Kein neuer Kurs seit "
                         f"{fmt_date(h['end'], True, True)} – der tägliche Download läuft in predict_and_trade.")
        if h["volume_zero_since"] is not None:
            notes.append(f"{th.status_dot('amber', 16)} Volumen ist seit {fmt_date(h['volume_zero_since'])} "
                         "durchgehend 0 (yfinance-Anhänge ohne Volumen) – betrifft die d-Modelle mit Volumen-Feature.")
        if h["largest_gap"] is not None:
            notes.append(f"Größte Lücke: {h['largest_gap'].days} Tage {h['largest_gap'].seconds // 3600} Std. "
                         f"(bis {fmt_date(h['largest_gap_end'])}).")
        th.card("<br>".join(notes) + f"<div class='hr-muted' style='margin-top:6px'>Datei: {th.esc(h['file'])}</div>")
except Exception as e:
    th.unavailable(f"Kursarchiv-Details nicht verfügbar: {e}")

with st.expander("Interpolierte Reihen (neueste Datei je Auflösung)"):
    if interp.ok:
        t = interp.data.sort_values(["series", "resolution"]).copy()
        t["Bis"] = t["end"].apply(fmt_date)
        t["Ab"] = t["start"].apply(fmt_date)
        t["Geschrieben"] = t["written"].apply(lambda x: fmt_date(x, True))
        st.dataframe(t.rename(columns={"series": "Reihe", "resolution": "Auflösung"})[
            ["Reihe", "Auflösung", "Ab", "Bis", "Geschrieben"]], hide_index=True)
        st.caption("Zeitraum aus dem Dateinamen – die Dateien selbst werden hier nicht geparst.")
    else:
        th.unavailable(interp.message)

# ------------------------------------------------------------------ 3. collection jobs
st.subheader("Tägliche Sammeljobs")
try:
    dl = da.load_intraday_download_log()
    if dl.ok:
        d = dl.data.sort_values("run_timestamp")
        last = d.iloc[-1]
        recent = d.tail(10)
        st.markdown(
            f"**Kurs-Download** · letzter Lauf {fmt_date(last['run_timestamp'], True, True)} "
            f"({fmt_age(last['run_timestamp'], now)}) · "
            f"{'erfolgreich' if last['succeeded'] else 'fehlgeschlagen'} · "
            f"{int(recent['succeeded'].sum())}/{len(recent)} der letzten Läufe erfolgreich")
    else:
        th.unavailable(dl.message)

    sc = da.load_scrape_log()
    if sc.ok:
        s = sc.data.sort_values("run_timestamp")
        last = s.iloc[-1]
        share = last["n_success"] / last["n_total_candidates"] if last["n_total_candidates"] else np.nan
        st.markdown(
            f"**Zertifikats-Scrape** · letzter Lauf {fmt_date(last['run_timestamp'], True, True)} "
            f"({fmt_age(last['run_timestamp'], now)}) · {int(last['n_success'])} von "
            f"{int(last['n_total_candidates'])} Kandidaten erfolgreich ({fmt_pct(share, 0)})")
        fig = go.Figure()
        fig.add_trace(go.Bar(x=s["run_timestamp"], y=s["n_success"], name="Erfolgreich",
                             marker=dict(color=th.BLUE, line=dict(width=0)),
                             hovertemplate="%{x|%d.%m.}: %{y} erfolgreich<extra></extra>"))
        fig.add_trace(go.Bar(x=s["run_timestamp"], y=s["n_failed"], name="Fehlgeschlagen",
                             marker=dict(color=th.RED, line=dict(width=0)),
                             hovertemplate="%{x|%d.%m.}: %{y} fehlgeschlagen<extra></extra>"))
        fig.update_layout(barmode="stack", bargap=0.25)
        fig.update_xaxes(tickformat="%d.%m.")
        th.show_fig(th.style_fig(fig, height=230), key="scrape")
    else:
        th.unavailable(sc.message)
except Exception as e:
    th.unavailable(f"Job-Logs nicht verfügbar: {e}")

# ------------------------------------------------------------------ 4. certificate universe
st.subheader("Zertifikate & Hebelabdeckung")
try:
    prices = da.load_hourly_prices()
    s_now = float(prices.data["Close"].iloc[-1]) if prices.ok else None
    uni = da.load_certificate_universe(underlying=s_now)
    if not uni.ok:
        th.unavailable(uni.message)
    else:
        u = uni.data
        cov = da.leverage_coverage(u)
        n_missing = int((cov["n"] == 0).sum())
        head = (f"{th.status_dot('green' if n_missing == 0 else 'amber', 18)} "
                + ("Alle Hebelstufen abgedeckt." if n_missing == 0 else
                   f"{n_missing} von {len(cov)} Hebelstufen ohne passendes Zertifikat."))
        cells = ""
        for direction, label in [("long", "Long"), ("short", "Short")]:
            row = cov[cov["direction"] == direction]
            tds = "".join(
                f"<td style='text-align:center;padding:6px'>"
                f"<div style='font-weight:700;color:{th.STATUS['green']['color'] if r['n'] else th.STATUS['red']['color']}'>"
                f"{'✓' if r['n'] else '✕'}</div><div class='hr-muted'>{r['n']}</div></td>"
                for _, r in row.iterrows())
            cells += f"<tr><td style='padding:6px'><b>{label}</b></td>{tds}</tr>"
        header = "".join(f"<th style='padding:6px;font-weight:600'>{b}</th>" for b in cov["bucket"].unique())
        th.card(f"<div class='hr-small'>{head}</div>"
                f"<table style='width:100%;border-collapse:collapse;margin-top:8px'><tr><th></th>{header}</tr>{cells}</table>"
                f"<div class='hr-muted' style='margin-top:6px'>{fmt_num(len(u))} Zertifikate im letzten Scrape "
                f"({fmt_date(uni.mtime)}, {fmt_age(uni.mtime, now)}). Zahl = Kandidaten je Stufe. Hebel genähert aus "
                f"Basispreis und DAX {fmt_num(s_now) if s_now else '–'}; maßgeblich ist die Berechnung im Live-System.</div>",
                eyebrow="Agent-Aktionsraum")
        with st.expander("Zertifikate mit Hebel 1–5x"):
            t = u[(u["leverage"] >= 1) & (u["leverage"] <= 5)].sort_values(["direction", "leverage"]).copy()
            t["Hebel ca."] = t["leverage"].round(2)
            t["Basispreis ca."] = t["base_now"].round(0)
            st.dataframe(t.rename(columns={"isin": "ISIN", "direction": "Richtung"})[
                ["ISIN", "Richtung", "Hebel ca.", "Basispreis ca."]], hide_index=True)
except Exception as e:
    th.unavailable(f"Zertifikate nicht verfügbar: {e}")
