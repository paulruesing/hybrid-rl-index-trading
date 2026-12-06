"""
"Modelle" -- newest checkpoint per preset (from filenames only; nothing is loaded into PyTorch), its
validation hit rate, its age, and when it falls out of the predictor manager's 30-day loading window.
"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.dashboard import data_access as da
from src.dashboard import theme as th
from src.dashboard.utils import file_mtime, fmt_age, fmt_date, fmt_pct

now = pd.Timestamp.now()
cutoff = da.CHECKPOINT_LOADING_CUTOFF_DAYS
st.title("Modelle")
st.caption(f"Neuester Checkpoint je Preset. Der Live-Betrieb lädt nur Checkpoints, die jünger als {cutoff} Tage sind.")

try:
    ck = da.load_checkpoints()
    ens = da.load_ensemble_config()
    if not ck.ok:
        th.unavailable(ck.message)
    else:
        df = ck.data
        in_ens = set(ens.data.get("presets", []))
        shadow_set = set(ens.data.get("shadow", []))
        newest = df.sort_values("trained").groupby("preset").tail(1).set_index("preset")
        presets = [p for p in da.PRESET_ORDER if p in newest.index] + \
                  [p for p in newest.index if p not in da.PRESET_ORDER]
        last_ft = df["trained"].max()
        ens_newest = newest.loc[[p for p in presets if p in in_ens]] if in_ens else newest
        expiry = ens_newest["trained"].min() + pd.Timedelta(days=cutoff) if len(ens_newest) else None
        days_left = (expiry - now).days if expiry is not None else None

        th.kpi_tiles([
            {"label": "Letztes Feintuning", "value": fmt_date(last_ft), "sub": fmt_age(last_ft, now)},
            {"label": "Ensemble läuft ab am", "value": fmt_date(expiry) if expiry is not None else "–",
             "sub": (f"in {days_left} Tagen" if days_left is not None and days_left >= 0 else "abgelaufen")},
            {"label": "Im Ensemble", "value": f"{sum(p in in_ens for p in presets)} Modelle",
             "sub": ", ".join(p for p in presets if p in in_ens) or "–"},
        ])

        rows_html = []
        for p in presets:
            r = newest.loc[p]
            age = r["age_days"]
            status = "red" if age > cutoff else "amber" if age > 21 else "green"
            member = p in in_ens
            age_txt = (f"{age:.0f} Tage alt – <b>wird nicht mehr geladen</b>" if age > cutoff
                       else f"{age:.0f} Tage alt")
            hr = r["val_hr"]
            bar_w = max(0, min(100, (hr - 0.4) / 0.35 * 100))  # 40 %..75 % scale
            bar_color = th.BLUE if hr > 0.5 else th.RED
            rows_html.append(
                f"<div style='padding:9px 0;border-top:1px solid rgba(137,135,129,0.18)'>"
                f"<div class='hr-row'><div>{th.status_dot(status, 18)} <b>{p}</b> "
                f"<span class='hr-muted'>· {da.PRESET_HORIZON_DE.get(p, '')}"
                f"{' · im Ensemble' if member else ' · Schattenprotokoll' if p in shadow_set else ' · nicht im Ensemble'}</span></div>"
                f"<div><b>{fmt_pct(hr, 1)}</b> <span class='hr-muted'>ValHR</span></div></div>"
                f"<div style='height:6px;border-radius:3px;background:rgba(137,135,129,0.18);margin:6px 0 4px 0;"
                f"position:relative'><div style='width:{bar_w:.0f}%;height:6px;border-radius:3px;"
                f"background:{bar_color};opacity:{1 if member else 0.45}'></div>"
                f"<div style='position:absolute;left:{(0.5 - 0.4) / 0.35 * 100:.0f}%;top:-3px;width:2px;height:12px;"
                f"background:{th.GREY}'></div></div>"
                f"<div class='hr-muted'>{r['architecture']} · trainiert {fmt_date(r['trained'], True)} · {age_txt}</div>"
                f"</div>")
        th.card("".join(rows_html), eyebrow="Checkpoints je Preset")
        st.caption("ValHR = Trefferquote der Richtung auf dem Validierungsabschnitt (graue Marke = 50 %, Münzwurf). "
                   "Durch die Feintuning-Kette nicht rein out-of-sample – eher optimistisch. Ehrlicher Test: "
                   "Seite Performance → Benchmark #63.")

        with st.expander("Verlauf der ValHR über alle Feintunings"):
            fig = go.Figure()
            for cat, color, label in [("b", th.GREY, "b · stündlich"), ("c", th.BLUE, "c · täglich"),
                                      ("d", th.ORANGE, "d · wöchentlich")]:
                sub = df[df["preset"].str.startswith(cat)]
                if sub.empty:
                    continue
                fig.add_trace(go.Scatter(
                    x=sub["trained"], y=sub["val_hr"] * 100, mode="markers", name=label,
                    marker=dict(size=9, color=color, line=dict(width=1.5, color="rgba(255,255,255,0.9)")),
                    customdata=sub["preset"], hovertemplate="%{customdata} · %{x|%d.%m.%Y}: %{y:.1f} %<extra></extra>"))
            fig.add_hline(y=50, line_dash="dot", line_color=th.GREY, line_width=1)
            fig.update_yaxes(ticksuffix=" %")
            fig.update_xaxes(tickformat="%d.%m.")
            th.show_fig(th.style_fig(fig, height=280, hovermode="closest"), key="valhr")

        with st.expander(f"Alle {len(df)} Checkpoint-Dateien"):
            t = df.sort_values("trained", ascending=False).copy()
            t["Trainiert"] = t["trained"].apply(lambda x: fmt_date(x, True))
            t["Alter (Tage)"] = t["age_days"].round(0).astype(int)
            t["ValHR"] = t["val_hr"].map(lambda v: fmt_pct(v, 1))
            t["TrainHR"] = t["train_hr"].map(lambda v: fmt_pct(v, 1))
            t["Geladen?"] = (t["age_days"] <= cutoff).map({True: "ja", False: "nein"})
            st.dataframe(t.rename(columns={"preset": "Preset", "architecture": "Architektur", "file": "Datei"})[
                ["Preset", "Trainiert", "Alter (Tage)", "ValHR", "TrainHR", "Geladen?", "Architektur", "Datei"]],
                hide_index=True)
except Exception as e:
    th.unavailable(f"Checkpoints konnten nicht geladen werden: {e}")

with st.expander("Letzte Vorhersage-Grafik"):
    plot = da.latest_prediction_plot()
    if plot.ok:
        try:
            st.image(plot.data, caption=f"{plot.message} ({fmt_age(file_mtime(plot.source_path), now)})", width="stretch")
        except Exception as e:
            th.unavailable(f"Bild nicht lesbar: {e}")
    else:
        th.unavailable(plot.message)
