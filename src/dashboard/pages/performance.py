"""
"Performance" -- how is the system doing, framed honestly: small samples get wide intervals, every
hit rate is shown next to the trivial "always up" baseline, and the latest agent benchmark (#63) is
shown with its bootstrap confidence intervals and noise floor rather than as a headline number.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.dashboard import data_access as da
from src.dashboard import theme as th
from src.dashboard.utils import fmt_age, fmt_date, fmt_num, fmt_pct, wilson_interval

now = pd.Timestamp.now()
st.title("Performance")
st.caption("Live-Bilanz, Depotwert und der aktuelle Benchmark – mit Unsicherheit, ohne Schönfärberei.")

# ------------------------------------------------------------------ 1. live track record
st.subheader("Live-Trefferquote")
try:
    preds = da.load_live_predictions()
    if not preds.ok:
        th.unavailable(preds.message)
    else:
        all_df = preds.data
        ens = da.load_ensemble_config()
        shadow = set(ens.data.get("shadow", [])) if ens.ok else set()        # ADR-0019 B: c is a shadow record, not a signal member
        df = all_df[~all_df["preset_type"].isin(shadow)]
        sh_res = all_df[all_df["preset_type"].isin(shadow) & all_df["resolved"]]
        res = df[df["resolved"]]
        n, k = len(res), int(res["hit"].sum())
        n_up = int((res["actual_ratio"] > 1).sum())
        overdue = df[(~df["resolved"]) & (df["target_timestamp"] < now)]
        hr = k / n if n else np.nan
        base = n_up / n if n else np.nan
        lo, hi = wilson_interval(k, n)
        blo, bhi = wilson_interval(n_up, n)
        th.kpi_tiles([
            {"label": "Trefferquote Modelle", "value": fmt_pct(hr, 0) if n else "–",
             "sub": f"{k} von {n} richtig" + (f" · ohne Schatten {', '.join(sorted(shadow))}" if shadow else "")},
            {"label": "Baseline „immer steigend“", "value": fmt_pct(base, 0) if n else "–",
             "sub": f"{n_up} von {n} stiegen"},
            {"label": "Ausgewertet", "value": f"{n} / {len(df)}", "sub": "aufgelöst / geloggt"},
        ] + ([{"label": "Schatten (" + ", ".join(sorted(shadow)) + ")", "value": fmt_pct(sh_res["hit"].mean(), 0) if len(sh_res) else "–",
               "sub": f"{int(sh_res['hit'].sum())} von {len(sh_res)} richtig, nur Protokoll"}] if shadow else []))
        if n:
            fig = go.Figure()
            for i, (label, val, l, h, color) in enumerate([
                    ("Modelle", hr, lo, hi, th.BLUE), ("Immer steigend", base, blo, bhi, th.GREY)]):
                fig.add_trace(go.Scatter(
                    x=[val * 100], y=[label], mode="markers", marker=dict(size=13, color=color),
                    error_x=dict(type="data", symmetric=False, array=[(h - val) * 100], arrayminus=[(val - l) * 100],
                                 color=color, thickness=2, width=6),
                    hovertemplate=f"{label}: {fmt_pct(val, 0)}<br>95 %-Intervall {fmt_pct(l, 0)} – {fmt_pct(h, 0)}"
                                  "<extra></extra>", showlegend=False))
            fig.add_vline(x=50, line_dash="dot", line_color=th.GREY, line_width=1,
                          annotation_text="Münzwurf", annotation_position="top",
                          annotation_font=dict(size=11, color=th.GREY))
            fig.update_xaxes(range=[0, 100], ticksuffix=" %", showgrid=True, gridcolor=th.GRID)
            fig.update_yaxes(autorange="reversed", showgrid=False)
            fig = th.style_fig(fig, height=180, legend=False, hovermode="closest")
            fig.update_layout(margin=dict(t=26))
            th.show_fig(fig, key="hit")
        verdict = ("Zu wenige ausgewertete Vorhersagen für eine Aussage." if n < 30 else
                   "Die Modelle schlagen die Baseline." if lo > base else
                   "Kein nachweisbarer Vorteil gegenüber der Baseline.")
        th.card(
            f"<b>{verdict}</b> Das 95 %-Intervall der Trefferquote reicht von {fmt_pct(lo, 0)} bis {fmt_pct(hi, 0)}"
            f" (n = {n}). In einem steigenden Markt erreicht schon „immer steigend“ {fmt_pct(base, 0)}."
            + (f"<div class='hr-small' style='margin-top:8px'>{th.status_dot('amber', 16)} "
               f"{len(overdue)} Vorhersagen sind fällig, aber noch nicht ausgewertet (Zieldatum überschritten, "
               f"resolved = False) – die Auswertung läuft nur mit predict_and_trade.</div>" if len(overdue) else ""),
            eyebrow="Einordnung",
        )
        with st.expander("Je Modell"):
            res_all = all_df[all_df["resolved"]]
            g = (res_all.assign(up=res_all["actual_ratio"] > 1)
                 .groupby("preset_type").agg(n=("hit", "size"), Treffer=("hit", "sum"), gestiegen=("up", "sum")))
            g["Trefferquote"] = (g["Treffer"] / g["n"]).map(lambda v: fmt_pct(v, 0))
            all_n = all_df.groupby("preset_type").size().rename("geloggt")
            g = g.join(all_n, how="right").fillna({"n": 0, "Treffer": 0, "gestiegen": 0})
            g.index = [f"{i} (Schatten)" if i in shadow else i for i in g.index]
            st.dataframe(g.reset_index().rename(columns={"preset_type": "Modell", "n": "ausgewertet"}),
                         hide_index=True)
            st.caption("Geloggt wird in live_predictions.csv; bis 18.08.2026 liefen ETF-Proxy- und DAX-Vorhersagen parallel.")
except Exception as e:
    th.unavailable(f"Trefferquote konnte nicht berechnet werden: {e}")

# ------------------------------------------------------------------ 2. portfolio value
st.subheader("Depotwert")
try:
    snaps = da.load_portfolio_snapshots()
    if not snaps.ok:
        th.unavailable(snaps.message)
    else:
        s = snaps.data
        first, last = s.iloc[0], s.iloc[-1]
        th.kpi_tiles([
            {"label": "Aktueller Wert", "value": fmt_num(last["value"]), "sub": f"Stand {fmt_date(last['snapshot_timestamp'])}"},
            {"label": "Seit Start", "value": fmt_pct(last["value"] / first["value"] - 1, 2, True),
             "sub": f"seit {fmt_date(first['snapshot_timestamp'])}"},
            {"label": "Offene Positionen", "value": str(int(last["n_positions"])) if pd.notna(last["n_positions"]) else "–",
             "sub": f"Cash {fmt_num(last['cash'])}"},
        ])
        fig = go.Figure(go.Scatter(
            x=s["snapshot_timestamp"], y=s["value"], mode="lines+markers", name="Depotwert",
            line=dict(color=th.BLUE, width=2), marker=dict(size=6),
            hovertemplate="%{x|%d.%m.%Y %H:%M}: %{y:,.0f}<extra></extra>"))
        fig.update_yaxes(tickformat=",.0f")
        fig.update_xaxes(tickformat="%d.%m.")
        th.show_fig(th.style_fig(fig, height=240, legend=False), key="pv")
        st.caption(f"Echter, gescrapter Wikifolio-Stand aus portfolio_snapshots.csv – letzter Eintrag "
                   f"{fmt_age(last['snapshot_timestamp'], now)}.")
        if int(s["n_positions"].fillna(0).max()) == 0:
            st.caption("Im gesamten Zeitraum war keine Position offen – die Empfehlungen wurden nicht ausgeführt.")
except Exception as e:
    th.unavailable(f"Depotwert konnte nicht geladen werden: {e}")

# ------------------------------------------------------------------ 3. benchmark #63
st.subheader("Benchmark: Agent vs. Buy & Hold")
try:
    bm = da.load_benchmark_63()
    if not bm.ok:
        th.unavailable(bm.message)
    else:
        arms, boot, meta = bm.data["arms"], bm.data["boot"], bm.data["meta"]
        m0 = meta.get("seed0", {})
        noise = m0.get("expected_max_noise_sharpe_N5")
        th.card(
            "<b>Ein Vorteil gegenüber Buy &amp; Hold ist nicht nachgewiesen.</b> Der Agent hat in beiden Läufen "
            "eine leicht höhere Sharpe-Ratio, aber die 95 %-Intervalle schließen null ein. Seine höhere "
            "Durchschnittsrendite kommt mit etwa 3-facher Volatilität (fast immer höchste Hebelstufe)."
            f"<div class='hr-muted' style='margin-top:6px'>Walk-forward, rein out-of-sample, "
            f"{m0.get('n_epochs', 69)} Monate {fmt_date(m0.get('first_epoch'))[3:]} – {fmt_date(m0.get('last_epoch'))[3:]}, "
            "2 Seeds, gepaarter Bootstrap (20.000×). FINDINGS_LEDGER #63.</div>",
            eyebrow="Ergebnis #63 · 11.10.2026", accent=th.STATUS["amber"]["color"])

        # Forest plot of paired-bootstrap Sharpe differences
        comps = [("A_prod_equal vs D1_buyhold_1x", "Agent − Buy & Hold"),
                 ("A_prod_equal vs D2_MA_default", "Agent − Gleit. Durchschnitt"),
                 ("B_all7_equal vs A_prod_equal", "Alle 7 − Agent"),
                 ("C_all7_minvar vs A_prod_equal", "Min-Varianz − Agent")]
        fig = go.Figure()
        for seed, color, offset in [("seed0", th.BLUE, -0.12), ("seed1", th.ORANGE, 0.12)]:
            sub = boot[boot["seed"] == seed].set_index("comparison")
            ys, xs, lo, hi, ps = [], [], [], [], []
            for key, label in comps:
                if key in sub.index:
                    r = sub.loc[key]
                    ys.append(label); xs.append(r["d_sharpe"]); lo.append(r["ci_lo"]); hi.append(r["ci_hi"])
                    ps.append(r["p_better"])
            fig.add_trace(go.Scatter(
                x=xs, y=ys, mode="markers", name=f"Seed {seed[-1]}", orientation="h",
                marker=dict(size=10, color=color, line=dict(width=1.5, color="rgba(255,255,255,0.9)")),
                error_x=dict(type="data", symmetric=False, array=np.subtract(hi, xs), arrayminus=np.subtract(xs, lo),
                             color=color, thickness=2, width=5),
                customdata=np.stack([lo, hi, ps], axis=1) if xs else None,
                hovertemplate="%{y}<br>ΔSharpe %{x:+.3f}<br>95 %-KI [%{customdata[0]:+.2f}, %{customdata[1]:+.2f}]"
                              "<br>P(besser) %{customdata[2]:.0%}<extra>" + f"Seed {seed[-1]}</extra>"))
        fig.add_vline(x=0, line_width=1.5, line_color=th.GREY)
        fig.update_layout(scattermode="group", scattergap=0.5)
        fig.update_yaxes(autorange="reversed", showgrid=False)
        fig.update_xaxes(title=dict(text="Δ Sharpe-Ratio mit 95 %-Intervall", font=dict(size=12)),
                         showgrid=True, gridcolor=th.GRID)
        th.show_fig(th.style_fig(fig, height=300, hovermode="closest"), key="forest")
        st.caption("Balken, die die Nulllinie kreuzen = kein gesicherter Unterschied. "
                   "Nur „Agent − Gleitender Durchschnitt“ liegt in beiden Seeds klar rechts.")

        # Sharpe per arm with noise floor
        order = ["A_prod_equal", "B_all7_equal", "C_all7_minvar", "D1_buyhold_1x", "D2_MA_default"]
        fig = go.Figure()
        for seed, color in [("seed0", th.BLUE), ("seed1", th.ORANGE)]:
            sub = arms[arms["seed"] == seed].set_index("arm").reindex(order)
            fig.add_trace(go.Scatter(
                x=sub["sharpe"], y=[da.ARM_LABELS[a] for a in order], mode="markers", name=f"Seed {seed[-1]}",
                orientation="h",
                marker=dict(size=10, color=color, line=dict(width=1.5, color="rgba(255,255,255,0.9)")),
                customdata=np.stack([sub["mean"] * 100, sub["std"] * 100], axis=1),
                hovertemplate="%{y}<br>Sharpe %{x:.3f}<br>Ø %{customdata[0]:.2f} %/Monat, "
                              "Std %{customdata[1]:.1f} %<extra>" + f"Seed {seed[-1]}</extra>"))
        if noise:
            fig.add_vrect(x0=-noise, x1=noise, fillcolor=th.GREY, opacity=0.12, line_width=0)
            fig.add_annotation(x=noise, y=1.02, yref="paper", text=f"Rauschband ±{noise:.2f}".replace(".", ","),
                               showarrow=False, xanchor="right", font=dict(size=11, color=th.GREY))
        fig.add_vline(x=0, line_width=1, line_color=th.GREY)
        fig.update_layout(scattermode="group", scattergap=0.5)
        fig.update_yaxes(autorange="reversed", showgrid=False)
        fig.update_xaxes(title=dict(text="Monatliche Sharpe-Ratio", font=dict(size=12)), showgrid=True, gridcolor=th.GRID)
        th.show_fig(th.style_fig(fig, height=290, hovermode="closest"), key="sharpe")
        st.caption("Graues Band: so hoch kann die beste von 5 reinen Zufallsstrategien allein durch Glück liegen "
                   "(erwartetes Maximum). Alle Strategien außer dem gleitenden Durchschnitt liegen nur knapp darüber.")

        with st.expander("Verlauf: Wachstum von 1 € (log-Skala)"):
            mon = bm.data["monthly"].get("seed0")
            if mon is None or mon.empty:
                th.unavailable("monthly_policy_returns.csv fehlt.")
            else:
                fig = go.Figure()
                for arm, color in [("A_prod_equal", th.BLUE), ("D1_buyhold_1x", th.GREY)]:
                    if arm not in mon.columns:
                        continue
                    r = mon[arm].dropna()
                    r = r[r.index >= pd.Timestamp(m0.get("first_epoch", r.index.min()))]
                    growth = (1 + r).cumprod()
                    fig.add_trace(go.Scatter(x=growth.index, y=growth.values, mode="lines", name=da.ARM_LABELS[arm],
                                             line=dict(color=color, width=2),
                                             hovertemplate="%{x|%m/%Y}: %{y:.2f} €<extra>" + da.ARM_LABELS[arm] + "</extra>"))
                fig.update_yaxes(type="log")
                th.show_fig(th.style_fig(fig, height=260), key="growth")
                st.caption("Seed 0, synthetische KO-Zertifikate, Kosten 0,1 % je Trade. Die starken Ausschläge "
                           "zeigen das ~3× höhere Risiko; ein einzelner Pfad beweist keinen Vorteil.")

        with st.expander("Wichtige Einschränkungen"):
            st.markdown(
                "- **69 Monate, ein Marktregime**: Der DAX hat sich 2020–2026 etwa verdoppelt – das begünstigt "
                "long-lastige Modelle.\n"
                "- **Getestet wurde der beabsichtigte Agent**: Der damals live laufende Agent bekam durch einen "
                "Fenster-Bug ein anderes Signal (#63); behoben in #64.\n"
                "- **Synthetische Zertifikate**, Risikoprämie 0, frische Modelle je Fold statt der Feintuning-Kette.\n"
                "- Volumen ist seit 06.08.2026 in den Kursdaten 0 (betrifft d-Modelle).\n\n"
                f"Details: `{da.BENCHMARK_63_DIR.relative_to(da._REPO_ROOT)}/WRITEUP.md`")
except Exception as e:
    th.unavailable(f"Benchmark konnte nicht geladen werden: {e}")

# ------------------------------------------------------------------ 3b. recommended vs actually held (W1)
st.subheader("Empfohlen vs. tatsächlich gehalten")
try:
    from src.dashboard import wikifolio_compare as wc
    trades_w, snaps_w = da.load_trade_log(), da.load_wikifolio_snapshots()
    if not trades_w.ok:
        th.unavailable(trades_w.message)
    elif not snaps_w.ok:
        th.unavailable(snaps_w.message)
    else:
        cmp = wc.compare(trades_w.data, snaps_w.data)
        summ = wc.adherence_summary(cmp)
        n_days = wc.daily_holdings(snaps_w.data).shape[0]
        if summ["n_judged"]:
            st.markdown(f"Von {summ['n_judged']} beurteilbaren Empfehlungen: **{summ['n_full']} umgesetzt**, "
                        f"**{summ['n_partial']} teilweise**, **{summ['n_later']} später (Folgetag)**, "
                        f"**{summ['n_not']} nicht umgesetzt**. Dazu {summ['n_unrecommended']} Veränderungen ohne Empfehlung "
                        f"und {summ['n_no_snapshot']} Empfehlungen ohne vergleichbaren Snapshot.")
        st.caption(f"Grundlage: {n_days} tägliche Wikifolio-Snapshots (letzter: "
                   f"{fmt_date(snaps_w.data['snapshot_timestamp'].max(), True, True)}). Ausgeführte Trades werden aus der "
                   "Änderung der Stückzahl je ISIN zwischen zwei aufeinanderfolgenden Börsentagen abgeleitet (Auflösung: ein "
                   "Tag; mehrere Trades eines Tages saldieren sich; die Wikifolio-Orderhistorie selbst wird nicht ausgelesen; "
                   "Feiertage werden nicht berücksichtigt). **Grenzen:** Ein Rückgang der Stückzahl kann ein Knock-out oder "
                   "Ablauf des Zertifikats sein und ist dann kein Verkauf. „Umgesetzt“ heißt nur: gleiche ISIN, gleiche "
                   "Richtung, passende Menge. Es belegt nicht, dass die Empfehlung der Grund war. Gleiche Richtung in "
                   "anderer ISIN zählt nicht als gefolgt.")
        shown = cmp.copy()
        shown["Tag"] = shown["Tag"].apply(lambda x: fmt_date(x))
        shown["Veränderung"] = shown["Veränderung"].apply(lambda x: "–" if pd.isna(x) else f"{x:+,.0f}")
        st.dataframe(shown, hide_index=True)
except Exception as e:
    th.unavailable(f"Vergleich konnte nicht berechnet werden: {e}")

# ------------------------------------------------------------------ 4. history details
with st.expander("Vorhersage vs. tatsächlicher Kurs (je Modell)"):
    try:
        preds = da.load_live_predictions()
        if not preds.ok:
            th.unavailable(preds.message)
        else:
            df = preds.data
            dax = df[df["source"] == "DAX"]
            options = [p for p in da.PRESET_ORDER if p in set(df["preset_type"])]
            preset = st.selectbox("Modell", options, index=0)
            src = st.radio("Kursquelle", ["DAX", "ETF-Proxy"], horizontal=True,
                           index=0 if len(dax[dax["preset_type"] == preset]) else 1)
            h = df[(df["preset_type"] == preset) & (df["source"] == src)].sort_values("target_timestamp")
            if h.empty:
                st.caption("Keine Vorhersagen für diese Auswahl.")
            else:
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=h["prediction_timestamp"], y=h["reference_price"], mode="lines+markers",
                                         name="Kurs bei Vorhersage", line=dict(color=th.GREY, width=2),
                                         marker=dict(size=6)))
                fig.add_trace(go.Scatter(x=h["target_timestamp"], y=h["predicted_price"], mode="markers",
                                         name="Vorhergesagt (am Zieldatum)", marker=dict(size=9, color=th.BLUE)))
                rr = h[h["resolved"]]
                if len(rr):
                    fig.add_trace(go.Scatter(x=rr["target_timestamp"], y=rr["actual_price"], mode="markers",
                                             name="Tatsächlich", marker=dict(size=9, color=th.ORANGE, symbol="diamond")))
                th.show_fig(th.style_fig(fig, height=280, hovermode="closest"), key="pva")
                st.caption(f"{len(h)} Vorhersagen, {len(rr)} ausgewertet.")
    except Exception as e:
        th.unavailable(f"Verlauf nicht verfügbar: {e}")

with st.expander("Alle Empfehlungen (trade_log.csv)"):
    trades = da.load_trade_log()
    if trades.ok:
        t = trades.data.sort_values("timestamp", ascending=False).copy()
        t["Zeit"] = t["timestamp"].apply(lambda x: fmt_date(x, True, True))
        t["Aktion"] = t["action"].map({"buy": "Kaufen", "sell": "Verkaufen"}).fillna(t["action"])
        t["Ausgeführt"] = t["completed"].map({True: "ja", False: "nein"})
        st.dataframe(t.rename(columns={"isin": "ISIN", "amount": "Menge"})[["Zeit", "Aktion", "ISIN", "Menge", "Ausgeführt"]],
                     hide_index=True)
    else:
        th.unavailable(trades.message)

with st.expander("Drift-Überwachung (drift_checks.csv)"):
    drift = da.load_drift_checks()
    if drift.ok:
        _sh = set(da.load_ensemble_config().data.get("shadow", []))
        st.dataframe(drift.data.assign(preset_type=[f"{p} (Schatten)" if p in _sh else p for p in drift.data["preset_type"]]), hide_index=True)
        st.caption(f"Letzter Check: {drift.data['check_date'].max()} – benötigt ≥ 15 ausgewertete Vorhersagen je "
                   "Modell für ein Urteil.")
    else:
        th.unavailable(drift.message)
