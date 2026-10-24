"""
"Forschung" -- the research log (FINDINGS_LEDGER.md) as a searchable, filterable list, newest first,
plus the raw research leaderboards (Stage B sweeps, Stage C walk-forward, legacy Backtest Database)
that used to be separate pages.
"""
import pandas as pd
import streamlit as st

from src.dashboard import data_access as da
from src.dashboard import theme as th
from src.dashboard.utils import fmt_date

st.title("Forschung")
st.caption("Erkenntnisse aus FINDINGS_LEDGER.md – neueste zuerst.")

TAG_STATUS = {
    "Übernommen / umgesetzt": "green",
    "Teilweise übernommen": "amber",
    "Validiert, nicht übernommen": "amber",
    "Offen": "grey",
    "Gemessen / validiert": "grey",
    "Verworfen / Null-Ergebnis": "red",
    "Sonstiges": "grey",
}

try:
    led = da.load_findings_ledger()
    if not led.ok:
        th.unavailable(led.message)
    else:
        df = led.data
        query = st.text_input("Suche", placeholder="z. B. dropout, Hebel, b-Presets, Volumen …",
                              label_visibility="collapsed")
        c1, c2 = st.columns(2)
        areas = c1.multiselect("Bereich", sorted(df["area"].unique()), placeholder="Alle Bereiche")
        tags = c2.multiselect("Status", [t for t in TAG_STATUS if t in set(df["status_tag"])],
                              placeholder="Alle Status")
        f = df
        if query:
            q = query.lower()
            hay = (f["category"] + " " + f["headline"] + " " + f["lever"] + " " + f["effect"] + " " + f["status"]).str.lower()
            f = f[hay.str.contains(q, regex=False)]
        if areas:
            f = f[f["area"].isin(areas)]
        if tags:
            f = f[f["status_tag"].isin(tags)]

        st.caption(f"{len(f)} von {len(df)} Einträgen · Stand {fmt_date(led.mtime, True)}")
        limit = 15
        show_all = len(f) > limit and st.toggle(f"Alle {len(f)} anzeigen", value=False)
        for _, r in (f if show_all else f.head(limit)).iterrows():
            title = r["headline"].replace("**", "") or r["lever"].replace("**", "")[:90]
            date = fmt_date(r["date"]) if pd.notna(r["date"]) else r["date_raw"]
            icon = {"green": ":material/check_circle:", "amber": ":material/pending:", "red": ":material/cancel:",
                    "grey": ":material/radio_button_unchecked:"}[TAG_STATUS.get(r["status_tag"], "grey")]
            with st.expander(f"#{r['nr']} · {date} · {title[:110]}", icon=icon):
                st.markdown(f"**{r['category']}** · {r['status_tag']}")
                st.markdown(f"**Getestet:** {r['lever']}")
                st.markdown(f"**Ergebnis:** {r['effect']}")
                st.markdown(f"**Status:** {r['status']}")
                st.caption(f"Quelle: {r['source']}")
        if len(f) == 0:
            st.info("Keine Einträge für diese Suche.")
except Exception as e:
    th.unavailable(f"Ledger konnte nicht geladen werden: {e}")

st.divider()
st.subheader("Rohdaten der Forschung")

with st.expander("Stage B – Hyperparameter-Sweeps"):
    b = da.load_stage_b_sweeps()
    if b.ok:
        bdf = b.data
        runs = sorted(bdf["Sweep-Lauf"].unique(), reverse=True)
        sel = st.selectbox("Sweep-Lauf", runs, index=0)
        sub = bdf[bdf["Sweep-Lauf"] == sel].dropna(axis=1, how="all")
        sort_cols = [c for c in ["Dir AUC", "Val HR", "Pred Std Ratio"] if c in sub.columns]
        if sort_cols:
            sub = sub.sort_values(sort_cols[0], ascending=False)
        st.dataframe(sub, hide_index=True, height=360)
        st.caption(b.message)
    else:
        th.unavailable(b.message)

with st.expander("Stage C – Walk-forward-Validierung"):
    c = da.load_stage_c_summaries()
    if c.ok:
        cdf = c.data.copy()
        if "n Collapsed Folds" in cdf.columns:
            n_flag = int((cdf["n Collapsed Folds"].fillna(0) > 0).sum())
            if n_flag:
                st.caption(f"{n_flag} Zeilen mit mindestens einem kollabierten Fold.")
        st.dataframe(cdf.sort_values("Validierungslauf", ascending=False), hide_index=True, height=360)
        st.caption(c.message)
    else:
        th.unavailable(c.message)

with st.expander("Backtest Database (Altbestand, ETF-Ära)"):
    bt = da.load_backtest_database()
    if bt.ok:
        crit = st.selectbox("Sortieren nach", [x for x in ["SharpeRatio", "Mean", "Median"] if x in bt.data.columns])
        st.dataframe(bt.data.sort_values(crit, ascending=False), hide_index=True, height=360)
        st.caption(f"{bt.message} – vor dem Wechsel auf den reinen DAX (#61); nur noch historisch relevant.")
    else:
        th.unavailable(bt.message)
