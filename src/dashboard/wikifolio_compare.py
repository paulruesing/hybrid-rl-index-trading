"""
Recommended vs actually held (W1). Pure pandas, no streamlit and no `src.pipeline` import, so it is testable
and the dashboard keeps its "reads files only" contract.

Inputs: the recommendation log (`trade_log.csv`: timestamp, isin, amount, action) and the daily wikifolio
snapshots (`wikifolio_snapshots.csv`: snapshot_timestamp, cash, value, holdings_json). Executed trades are
DERIVED from the change in shares per ISIN between consecutive snapshot days; wikifolio's own order history is
not scraped. Resolution is therefore one day: several trades in a day net out, and a trade made after that day's
snapshot shows up in the next day's change (reported as "später umgesetzt").
"""
import json
from typing import Optional

import pandas as pd

FULL, PARTIAL = 0.9, 0.1          # share of the recommended amount that was actually traded
STATUS_FULL, STATUS_PARTIAL = "umgesetzt", "teilweise umgesetzt"
STATUS_LATER, STATUS_NO = "später umgesetzt", "nicht umgesetzt"
STATUS_NO_SNAPSHOT, STATUS_UNRECOMMENDED = "kein Snapshot", "ohne Empfehlung"


def daily_holdings(snaps: pd.DataFrame) -> pd.DataFrame:
    """ One row per calendar day (the day's LAST snapshot): columns day, cash, value, holdings (dict isin -> shares). """
    d = snaps.copy()
    d["snapshot_timestamp"] = pd.to_datetime(d["snapshot_timestamp"], errors="coerce")
    d = d.dropna(subset=["snapshot_timestamp"]).sort_values("snapshot_timestamp")
    d["day"] = d["snapshot_timestamp"].dt.normalize()

    def _load(s):
        try:
            return {k: float(v) for k, v in json.loads(s).items()} if isinstance(s, str) and s.strip() else {}
        except (ValueError, TypeError):
            return {}

    d["holdings"] = d["holdings_json"].apply(_load)
    return d.groupby("day", as_index=False).last()[["day", "cash", "value", "holdings"]]


def daily_changes(daily: pd.DataFrame) -> pd.DataFrame:
    """ Share changes per ISIN between consecutive snapshot days: columns day (the LATER day), isin, delta. """
    rows = []
    prev = None
    for _, r in daily.iterrows():
        if prev is not None:
            for isin in set(prev) | set(r["holdings"]):
                delta = r["holdings"].get(isin, 0.0) - prev.get(isin, 0.0)
                if abs(delta) > 1e-9:
                    rows.append({"day": r["day"], "isin": isin, "delta": delta})
        prev = r["holdings"]
    return pd.DataFrame(rows, columns=["day", "isin", "delta"])


def _ratio(action: str, amount: float, delta: float) -> float:
    traded = delta if action == "buy" else -delta if action == "sell" else 0.0
    return traded / amount if amount else 0.0


def compare(trade_log: pd.DataFrame, snaps: Optional[pd.DataFrame]) -> pd.DataFrame:
    """
    One row per (recommendation day, ISIN), plus one per day/ISIN that changed without a recommendation.

    Columns: Tag, ISIN, Empfohlen (text), Veränderung (shares), Status. `Veränderung` is the change between the
    snapshot of that day and the previous snapshot day. If there is no snapshot for the day, or no previous one
    to compare with, the status is "kein Snapshot".
    """
    cols = ["Tag", "ISIN", "Empfohlen", "Veränderung", "Status"]
    rec = trade_log.copy()
    rec["day"] = pd.to_datetime(rec["timestamp"]).dt.normalize()
    rec = rec.groupby(["day", "isin", "action"], as_index=False)["amount"].sum()   # a day's duplicates net up
    daily = daily_holdings(snaps) if snaps is not None and len(snaps) else pd.DataFrame(columns=["day", "holdings"])
    days = list(daily["day"])
    changes = daily_changes(daily) if len(daily) else pd.DataFrame(columns=["day", "isin", "delta"])
    delta_of = {(r.day, r.isin): r.delta for r in changes.itertuples()}
    out, recommended_keys = [], set()
    for r in rec.itertuples():
        recommended_keys.add((r.day, r.isin))
        text = f"{'Kaufen' if r.action == 'buy' else 'Verkaufen' if r.action == 'sell' else r.action} {r.amount:,.0f}"
        if r.day not in days or days.index(r.day) == 0:
            out.append((r.day, r.isin, text, None, STATUS_NO_SNAPSHOT))
            continue
        d0 = delta_of.get((r.day, r.isin), 0.0)
        ratio = _ratio(r.action, r.amount, d0)
        status = STATUS_FULL if ratio >= FULL else STATUS_PARTIAL if ratio >= PARTIAL else STATUS_NO
        if status == STATUS_NO:
            i = days.index(r.day)
            if i + 1 < len(days):
                nxt = delta_of.get((days[i + 1], r.isin), 0.0)
                if _ratio(r.action, r.amount, nxt) >= 0.5:
                    status, d0 = STATUS_LATER, nxt
        out.append((r.day, r.isin, text, d0, status))
    for (day, isin), delta in delta_of.items():
        if (day, isin) not in recommended_keys:
            out.append((day, isin, "–", delta, STATUS_UNRECOMMENDED))
    res = pd.DataFrame(out, columns=cols).sort_values(["Tag", "ISIN"], ascending=[False, True]).reset_index(drop=True)
    return res


def adherence_summary(cmp: pd.DataFrame) -> dict:
    """ Counts over rows that could be judged (status not "kein Snapshot" / "ohne Empfehlung"). """
    judged = cmp[~cmp["Status"].isin([STATUS_NO_SNAPSHOT, STATUS_UNRECOMMENDED])]
    n = len(judged)
    followed = int(judged["Status"].isin([STATUS_FULL, STATUS_PARTIAL, STATUS_LATER]).sum())
    return {"n_judged": n, "n_followed": followed, "n_not": n - followed,
            "n_unrecommended": int((cmp["Status"] == STATUS_UNRECOMMENDED).sum()),
            "n_no_snapshot": int((cmp["Status"] == STATUS_NO_SNAPSHOT).sum())}
