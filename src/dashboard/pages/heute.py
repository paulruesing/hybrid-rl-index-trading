"""
"Heute" -- the one screen that matters: is the system healthy, what does it recommend, what do the
predictors say, and where is the DAX. Loads only small files (tracking CSVs, one ~2 MB hourly archive,
filename listings); never the 300 MB of interpolated price history.
"""
import json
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

# ------------------------------------------------------------------ 2. recommendation (ADR-0016: today's 1x-long plan)
st.subheader("Empfehlung")
try:
    plans = da.load_production_plan()
    if not plans.ok:
        th.unavailable("Noch keine 1×-long-Empfehlung protokolliert (ab dem ersten Lauf nach dem Deploy). "
                       f"{plans.message}")
    else:
        pl = plans.data.iloc[-1]
        ts = pl["timestamp"]
        is_today = pd.notna(ts) and ts.normalize() == now.normalize()
        status_de = {"hold": "Halten", "buy": "Kaufen", "rebalance": "Umschichten",
                     "no_product": "Keine Empfehlung", "no_price": "Keine Empfehlung",
                     "no_data": "Keine Daten"}.get(str(pl["status"]), str(pl["status"]))
        trades_list = json.loads(pl["trades_json"]) if isinstance(pl["trades_json"], str) else []
        action_de = {"buy": "Kaufen", "sell": "Verkaufen"}
        no_plan = str(pl["status"]) in ("no_data", "no_product", "no_price")
        trade_html = "" if no_plan else "".join(
            f"<div class='hr-small'><b>{th.esc(action_de.get(t['action'], t['action']))}</b> · ISIN <code>{th.esc(t['isin'])}</code>"
            f" · Menge {fmt_num(t['amount'])}</div>" for t in trades_list) or "<div class='hr-small'>Keine Trades nötig.</div>"
        exp = pl["exposure"]
        stale_note = ""
        if not is_today:
            stale_note = (f"<div class='hr-small' style='margin-top:10px'>{th.status_dot('amber', 16)} "
                          f"Heute kein Plan. Dieser stammt vom {fmt_date(ts, True, True)} ({fmt_age(ts, now)}).</div>")
        th.card(
            ("<div class='hr-reco'><span class='hr-big' style='color:var(--hr-grey, #888)'>Keine Empfehlung</span>"
             f"<span class='hr-muted'> · {th.esc(status_de)}</span></div>" if no_plan else
             f"<div class='hr-reco'><span class='hr-big' style='color:{th.BLUE}'>▲ LONG</span>"
             f"<span class='hr-big' style='font-weight:700'>1×</span><span class='hr-muted'> · {th.esc(status_de)}</span></div>")
            + ("" if no_plan else
               f"<div class='hr-small' style='margin-top:8px'>Ziel-ISIN <code>{th.esc(str(pl['target_isin']))}</code> · "
               f"Hebel {fmt_num(pl['leverage'], 2)}× · aktuelle Exponierung {fmt_num(exp, 2)}×</div>") +
            f"<div style='margin-top:8px'>{trade_html}</div>{stale_note}"
            f"<div class='hr-muted' style='margin-top:8px'>{th.esc(str(pl['strategy']))}. {th.esc(str(pl['note']))}</div>",
            eyebrow=("Heutiger Plan" if is_today else "Letzter Plan") + " · DEVELOPMENT",  # matches workflow.RECOMMENDATION_STAGE
            accent=th.BLUE,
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
            f"Nur zur Beobachtung: die Empfehlung oben ist 1× long (ADR-0016), unabhängig von diesem Signal.</div>"
            + (f"<div class='hr-small' style='margin-top:6px'>Aktive Presets: <code>{th.esc(str(r_last['presets']))}</code> "
               "(c1/c2 nur als Schattenprotokoll, ADR-0019)</div>"
               if "presets" in rs.data.columns and isinstance(r_last.get("presets"), str) and r_last["presets"] else ""),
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
        shadow_set = set(ens.data.get("shadow", [])) if ens.ok else set()     # ADR-0019 B: c1/c2, logged only
        newest_ts = latest["prediction_timestamp"].max()

        ys, xs, colors, opac, texts, hovers = [], [], [], [], [], []
        for p in presets:
            r = latest.loc[p]
            chg = r["predicted_change"]
            stale = (newest_ts - r["prediction_timestamp"]) > pd.Timedelta(days=2)
            member = p in in_ens
            ys.append(f"{p} · {da.PRESET_HORIZON_DE[p]}" + (" · Schattenprotokoll" if p in shadow_set else ""))
            xs.append(chg * 100)
            colors.append(th.BLUE if chg >= 0 else th.RED)
            opac.append(1.0 if member and not stale else 0.35)
            texts.append(fmt_pct(chg, 2, signed=True))
            hovers.append(f"<b>{p}</b> ({da.PRESET_HORIZON_DE[p]})<br>erwartete Änderung {fmt_pct(chg, 2, True)}"
                          f"<br>Vorhersage vom {fmt_date(r['prediction_timestamp'], True)} ({r['source']})"
                          f"<br>{'im Ensemble' if member else 'Schattenprotokoll (nicht im Signal)' if p in shadow_set else 'nicht im Ensemble'}")

        n_up = sum(1 for p in presets if p in in_ens and latest.loc[p, "predicted_change"] > 0)
        n_ens = sum(1 for p in presets if p in in_ens)
        verdict = ("steigend" if n_up > n_ens / 2 else "fallend" if n_up < n_ens / 2 else "uneinig")
        th.card(
            f"<b>{n_up} von {n_ens}</b> Ensemble-Modellen erwarten steigende Kurse → Tendenz "
            f"<b style='color:{th.BLUE if verdict == 'steigend' else th.RED if verdict == 'fallend' else 'inherit'}'>"
            f"{verdict}</b>.<div class='hr-muted'>Letzte Vorhersage: {fmt_date(newest_ts, True, True)} "
            f"({fmt_age(newest_ts, now)}). Blass = nicht im Ensemble (c1/c2: Schattenprotokoll) oder älter als die neueste Runde.</div>",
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
