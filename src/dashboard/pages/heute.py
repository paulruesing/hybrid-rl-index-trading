"""
"Heute" -- the one screen that matters: is the system healthy, what does it recommend, what do the
predictors say, and where is the DAX. Loads only small files (tracking CSVs, one ~2 MB hourly archive,
filename listings); never the 300 MB of interpolated price history.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.dashboard import data_access as da
from src.dashboard import theme as th
from src.dashboard.health import compute_health
from src.dashboard.utils import fmt_age, fmt_date, fmt_num, fmt_pct

now = pd.Timestamp.now()

st.title("Heute")
st.caption(f"{fmt_date(now, True, True)} · Hybrid RL DAX-Trading")

# ------------------------------------------------------------------ 1. health
try:
    health = compute_health(now)
    th.health_hero(health["status"], health["title"], health["subtitle"], health["checks"])
except Exception as e:  # never let the landing page die
    th.unavailable(f"Systemprüfung fehlgeschlagen: {e}")
    health = {"last_predict": None}

prices = da.load_hourly_prices()
daily = da.daily_close(prices.data) if prices.ok else pd.Series(dtype=float)

# ------------------------------------------------------------------ 2. recommendation
st.subheader("Empfehlung")
try:
    trades = da.load_trade_log()
    if not trades.ok:
        th.unavailable(trades.message)
    else:
        tl = trades.data
        last = tl.iloc[-1]
        ts = last["timestamp"]
        is_today = pd.notna(ts) and ts.normalize() == now.normalize()

        universe = da.load_certificate_universe()
        direction, lev = None, np.nan
        if universe.ok:
            match = universe.data[universe.data["isin"] == last["isin"]]
            if len(match):
                row = match.iloc[0]
                direction = row["direction"]
                base, base_date, slope = da._latest_base_price(row)
                if len(daily) and pd.notna(ts):
                    s_at = daily[daily.index <= ts.normalize()]
                    s_at = s_at.iloc[-1] if len(s_at) else daily.iloc[0]
                    if base_date is not None and pd.notna(base):
                        base = base + slope * max(0, (ts - base_date).days)
                    lev = da.approx_leverage(direction, s_at, base)

        action_de = {"buy": "Kaufen", "sell": "Verkaufen"}.get(str(last["action"]).lower(), str(last["action"]))
        if direction == "long":
            dir_html = f"<span class='hr-big' style='color:{th.BLUE}'>▲ LONG</span>"
        elif direction == "short":
            dir_html = f"<span class='hr-big' style='color:{th.RED}'>▼ SHORT</span>"
        else:
            dir_html = "<span class='hr-big'>Richtung ?</span>"
        lev_html = (f"<span class='hr-big' style='font-weight:700'>{fmt_num(lev, 1)}×</span>"
                    f"<span class='hr-muted'> Hebel ca.</span>" if pd.notna(lev) else
                    "<span class='hr-muted'>Hebel unbekannt</span>")
        done = bool(last["completed"])
        exec_color = th.STATUS["green"]["color"] if done else th.STATUS["amber"]["color"]
        exec_chip = (f"<span class='hr-chip' style='color:{exec_color}'>"
                     f"{'✓ ausgeführt' if done else '! nicht ausgeführt'}</span>")
        n_done = int(tl["completed"].sum())
        stale_note = ""
        if not is_today:
            stale_note = (f"<div class='hr-small' style='margin-top:10px'>{th.status_dot('amber', 16)} "
                          f"Keine Empfehlung heute. Diese stammt vom {fmt_date(ts, True, True)} "
                          f"({fmt_age(ts, now)}).</div>")
        th.card(
            f"<div class='hr-reco'>{dir_html}{lev_html}</div>"
            f"<div style='margin-top:8px' class='hr-small'><b>{th.esc(action_de)}</b> · ISIN "
            f"<code>{th.esc(last['isin'])}</code> · Menge {fmt_num(last['amount'])} &nbsp;{exec_chip}</div>"
            f"{stale_note}"
            f"<div class='hr-muted' style='margin-top:8px'>{len(tl)} Empfehlungen seit {fmt_date(tl['timestamp'].min())}, "
            f"davon {n_done} ausgeführt. Hebel aus Basispreis (Scrape) und DAX-Schluss genähert.</div>",
            eyebrow=("Heutige Empfehlung" if is_today else "Letzte Empfehlung") + " · DEVELOPMENT",  # matches workflow.RECOMMENDATION_STAGE
            accent=th.BLUE if direction == "long" else th.RED if direction == "short" else None,
        )
except Exception as e:
    th.unavailable(f"Empfehlung konnte nicht geladen werden: {e}")

# ------------------------------------------------------------------ 2b. research signal (ADR-0016)
try:
    rs = da.load_research_signal()
    if rs.ok:
        r_last = rs.data.iloc[-1]
        th.card(
            f"<div class='hr-small'><b>{th.esc(str(r_last['agent_action']))}</b> · mittleres Potenzial "
            f"{fmt_num(r_last['avg_potential_pct'], 2)} %</div>"
            f"<div class='hr-muted' style='margin-top:8px'>Entscheidung des LSTM-Agenten vom {fmt_date(r_last['timestamp'], True, True)}. "
            f"Nur zur Beobachtung: die Empfehlung oben ist 1× long (ADR-0016), unabhängig von diesem Signal.</div>",
            eyebrow="Forschungssignal · DEVELOPMENT",
        )
except Exception as e:
    th.unavailable(f"Forschungssignal konnte nicht geladen werden: {e}")

# ------------------------------------------------------------------ 3. per-predictor signal
st.subheader("Signal je Modell")
try:
    preds = da.load_live_predictions()
    ens = da.load_ensemble_config()
    if not preds.ok:
        th.unavailable(preds.message)
    else:
        df = preds.data
        latest = df.sort_values("prediction_timestamp").groupby("preset_type").tail(1).set_index("preset_type")
        presets = [p for p in da.PRESET_ORDER if p in latest.index]
        in_ens = set(ens.data.get("presets", [])) if ens.ok else set(presets)
        newest_ts = latest["prediction_timestamp"].max()

        ys, xs, colors, opac, texts, hovers = [], [], [], [], [], []
        for p in presets:
            r = latest.loc[p]
            chg = r["predicted_change"]
            stale = (newest_ts - r["prediction_timestamp"]) > pd.Timedelta(days=2)
            member = p in in_ens
            ys.append(f"{p} · {da.PRESET_HORIZON_DE[p]}")
            xs.append(chg * 100)
            colors.append(th.BLUE if chg >= 0 else th.RED)
            opac.append(1.0 if member and not stale else 0.35)
            texts.append(fmt_pct(chg, 2, signed=True))
            hovers.append(f"<b>{p}</b> ({da.PRESET_HORIZON_DE[p]})<br>erwartete Änderung {fmt_pct(chg, 2, True)}"
                          f"<br>Vorhersage vom {fmt_date(r['prediction_timestamp'], True)} ({r['source']})"
                          f"<br>{'im Ensemble' if member else 'nicht im Ensemble'}")

        n_up = sum(1 for p in presets if p in in_ens and latest.loc[p, "predicted_change"] > 0)
        n_ens = sum(1 for p in presets if p in in_ens)
        verdict = ("steigend" if n_up > n_ens / 2 else "fallend" if n_up < n_ens / 2 else "uneinig")
        th.card(
            f"<b>{n_up} von {n_ens}</b> Ensemble-Modellen erwarten steigende Kurse → Tendenz "
            f"<b style='color:{th.BLUE if verdict == 'steigend' else th.RED if verdict == 'fallend' else 'inherit'}'>"
            f"{verdict}</b>.<div class='hr-muted'>Letzte Vorhersage: {fmt_date(newest_ts, True, True)} "
            f"({fmt_age(newest_ts, now)}). Blass = nicht im Ensemble oder älter als die neueste Runde.</div>",
        )
        fig = go.Figure(go.Bar(
            x=xs, y=ys, orientation="h", marker=dict(color=colors, opacity=opac, cornerradius=4),
            text=texts, textposition="outside", cliponaxis=False, hovertext=hovers, hoverinfo="text",
        ))
        fig.add_vline(x=0, line_width=1, line_color=th.GREY)
        span = max(abs(min(xs + [0])), abs(max(xs + [0]))) or 1
        fig.update_xaxes(range=[-span * 1.7, span * 1.7], ticksuffix=" %", showgrid=True, gridcolor=th.GRID)
        fig.update_yaxes(autorange="reversed", showgrid=False)
        th.show_fig(th.style_fig(fig, height=60 + 34 * len(ys), legend=False, hovermode="closest"), key="signal")
except Exception as e:
    th.unavailable(f"Signale konnten nicht geladen werden: {e}")

# ------------------------------------------------------------------ 4. DAX chart
st.subheader("DAX – letzte 3 Monate")
try:
    if not prices.ok or daily.empty:
        th.unavailable(prices.message)
    else:
        end = daily.index.max()
        window = daily[daily.index >= end - pd.Timedelta(days=92)]
        chg = window.iloc[-1] / window.iloc[0] - 1
        th.kpi_tiles([
            {"label": "DAX Schluss", "value": fmt_num(window.iloc[-1]), "sub": f"am {fmt_date(end)}"},
            {"label": "3 Monate", "value": fmt_pct(chg, 1, True), "sub": f"seit {fmt_date(window.index[0])}"},
        ])
        fig = go.Figure(go.Scatter(
            x=window.index, y=window.values, mode="lines", name="DAX (Tagesschluss)",
            line=dict(color=th.BLUE, width=2), hovertemplate="%{x|%d.%m.%Y}: %{y:,.0f}<extra></extra>",
        ))
        trades = da.load_trade_log()
        universe = da.load_certificate_universe()
        n_markers = 0
        if trades.ok:
            tl = trades.data[trades.data["timestamp"] >= window.index[0]].copy()
            dir_map = dict(zip(universe.data["isin"], universe.data["direction"])) if universe.ok else {}
            tl["direction"] = tl["isin"].map(dir_map).fillna("unbekannt")
            tl["day"] = tl["timestamp"].dt.normalize()
            tl["price"] = tl["day"].map(window)
            tl = tl.dropna(subset=["price"])
            for direction, symbol, color, label in [("long", "triangle-up", th.ORANGE, "Empfehlung Long"),
                                                    ("short", "triangle-down", th.RED, "Empfehlung Short"),
                                                    ("unbekannt", "circle", th.GREY, "Empfehlung")]:
                sub = tl[tl["direction"] == direction]
                if sub.empty:
                    continue
                n_markers += len(sub)
                fig.add_trace(go.Scatter(
                    x=sub["day"], y=sub["price"], mode="markers", name=label,
                    marker=dict(symbol=symbol, size=11, color=color, line=dict(width=1.5, color="rgba(255,255,255,0.9)")),
                    customdata=np.stack([sub["isin"], np.where(sub["completed"], "ausgeführt", "nicht ausgeführt")], axis=1),
                    hovertemplate="%{x|%d.%m.%Y}: " + label + "<br>%{customdata[0]} · %{customdata[1]}<extra></extra>",
                ))
        fig.update_yaxes(tickformat=",.0f")
        fig.update_xaxes(tickformat="%d.%m.")
        th.show_fig(th.style_fig(fig, height=300, legend=n_markers > 0), key="dax")
        if n_markers == 0:
            st.caption("Keine Empfehlungen in diesem Zeitraum.")
        st.caption(f"Quelle: {prices.source_path.name}")
except Exception as e:
    th.unavailable(f"Kurschart konnte nicht erstellt werden: {e}")

# ------------------------------------------------------------------ 5. details
with st.expander("Zeitplan: letzte erfolgreiche Läufe"):
    diary = da.load_schedule_diary()
    if diary.ok:
        d = diary.data.sort_values("last_success", ascending=False).copy()
        d["Zuletzt erfolgreich"] = d["last_success"].apply(lambda t: fmt_date(t, True, True))
        d["Alter"] = d["last_success"].apply(lambda t: fmt_age(t, now))
        st.dataframe(d.rename(columns={"function": "Aufgabe"})[["Aufgabe", "Zuletzt erfolgreich", "Alter"]],
                     hide_index=True)
        st.caption("Aus input/schedule_diary.txt (speichert nur Tag/Wochentag/Uhrzeit; Monat rekonstruiert).")
    else:
        th.unavailable(diary.message)

with st.expander("Letzte Fehlermeldungen aus workflow.log"):
    fails = da.load_workflow_failures()
    if fails.ok and len(fails.data):
        f = fails.data.sort_values("timestamp", ascending=False).head(15).copy()
        f["Zeit"] = f["timestamp"].apply(lambda t: fmt_date(t, True, True))
        f["Ursache"] = f["error"].apply(da.explain_error)
        st.dataframe(f.rename(columns={"function": "Aufgabe"})[["Zeit", "Aufgabe", "Ursache"]],
                     hide_index=True)
    elif fails.ok:
        st.caption("Keine Fehlermeldungen im Log-Ende.")
    else:
        th.unavailable(fails.message)

if st.button("Daten neu laden", icon=":material/refresh:", type="tertiary"):
    st.cache_data.clear()
    st.rerun()
