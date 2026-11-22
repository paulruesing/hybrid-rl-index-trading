"""
Recommended vs actually held (W1). Pure pandas, no streamlit and no `src.pipeline` import, so it is testable
and the dashboard keeps its "reads files only" contract.

Inputs: the recommendation log (`trade_log.csv`: timestamp, isin, amount, action) and the daily wikifolio
snapshots (`wikifolio_snapshots.csv`: snapshot_timestamp, cash, value, holdings_json). Executed trades are
DERIVED from the change in shares per ISIN between consecutive snapshot days; wikifolio's own order history is
not scraped. Resolution is therefore one day: several trades in a day net out, and a trade made after that day's
snapshot shows up in the next day's change (reported as "später umgesetzt").

Rules (reviewer R6, 2026-11-22):
  - Two snapshot days are only compared if they are consecutive WEEKDAYS (exchange holidays are not modelled, so a
    holiday gap also yields "kein Snapshot"): a change spread over a missing day cannot be pinned to a recommendation.
  - A change is attributed to at most one recommendation. Same-day claims come first; a next-day change can only
    satisfy an earlier recommendation ("später umgesetzt") with what no same-day recommendation used, and what is
    attributed is then removed from "ohne Empfehlung".
  - Several recommendations for the same ISIN on one day: the LAST one counts (the log repeats the same buy daily; they
    are not additive).
"""
import json
from typing import Optional

import numpy as np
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
    """
    Share changes per ISIN between a snapshot day and the PREVIOUS WEEKDAY's snapshot: columns day (the later day),
    isin, delta. Pairs that are not consecutive weekdays produce no rows (see module docstring).
    """
    rows = []
    prev_day, prev = None, None
    for _, r in daily.iterrows():
        if prev is not None and int(np.busday_count(prev_day.date(), r["day"].date())) == 1:
            for isin in set(prev) | set(r["holdings"]):
                delta = r["holdings"].get(isin, 0.0) - prev.get(isin, 0.0)
                if abs(delta) > 1e-9:
                    rows.append({"day": r["day"], "isin": isin, "delta": delta})
        prev_day, prev = r["day"], r["holdings"]
    return pd.DataFrame(rows, columns=["day", "isin", "delta"])


def comparable_days(daily: pd.DataFrame) -> set:
    """ Days whose snapshot has a snapshot on the previous weekday to compare with (a change, or none, is then real). """
    days = list(daily["day"])
    return {d for prev, d in zip(days, days[1:]) if int(np.busday_count(prev.date(), d.date())) == 1}


def _traded(action: str, delta: float) -> float:
    """ Signed change expressed in the recommended direction (positive = went the recommended way). """
    return delta if action == "buy" else -delta if action == "sell" else 0.0


def compare(trade_log: pd.DataFrame, snaps: Optional[pd.DataFrame]) -> pd.DataFrame:
    """
    One row per (recommendation day, ISIN), plus one per remaining unexplained change ("ohne Empfehlung").

    Columns: Tag, ISIN, Empfohlen (text), Veränderung (shares attributed or left over), Status.
    """
    cols = ["Tag", "ISIN", "Empfohlen", "Veränderung", "Status"]
    rec = trade_log.copy()
    rec["day"] = pd.to_datetime(rec["timestamp"]).dt.normalize()
    rec = (rec.sort_values("timestamp").groupby(["day", "isin"], as_index=False).last())     # last one of a day, not the sum
    daily = daily_holdings(snaps) if snaps is not None and len(snaps) else pd.DataFrame(columns=["day", "holdings"])
    days = list(daily["day"])
    ok_days = comparable_days(daily) if len(daily) else set()
    changes = daily_changes(daily) if len(daily) else pd.DataFrame(columns=["day", "isin", "delta"])
    remaining = {(r.day, r.isin): float(r.delta) for r in changes.itertuples()}
    attributed = {}                                   # (rec day, isin) -> (delta taken, status)

    def take(day, isin, action, amount):
        """ Claim up to `amount` of the change on (day, isin) in the recommended direction; returns the claimed share count. """
        have = _traded(action, remaining.get((day, isin), 0.0))
        got = max(0.0, min(have, amount))
        if got:
            remaining[(day, isin)] -= got if action == "buy" else -got
        return got

    # pass 1: same-day claims (priority); pass 2: next-day claims on what is left over
    first = {}
    for r in rec.itertuples():
        if r.day not in ok_days:
            attributed[(r.day, r.isin)] = (None, STATUS_NO_SNAPSHOT)
            continue
        got = take(r.day, r.isin, r.action, r.amount)
        ratio = got / r.amount if r.amount else 0.0
        status = STATUS_FULL if ratio >= FULL else STATUS_PARTIAL if ratio >= PARTIAL else STATUS_NO
        first[(r.day, r.isin)] = (got, status)
    for r in rec.itertuples():
        if (r.day, r.isin) not in first:
            continue
        got, status = first[(r.day, r.isin)]
        if status == STATUS_NO:
            i = days.index(r.day)
            if i + 1 < len(days) and days[i + 1] in ok_days:
                nxt = days[i + 1]
                # peek first: only consume the next-day change if it clears the threshold, otherwise it stays
                # available (and shows up as "ohne Empfehlung") instead of vanishing
                available = max(0.0, min(_traded(r.action, remaining.get((nxt, r.isin), 0.0)), r.amount))
                if r.amount and available / r.amount >= 0.5:
                    got, status = take(nxt, r.isin, r.action, r.amount), STATUS_LATER
        attributed[(r.day, r.isin)] = (got if status != STATUS_NO else 0.0, status)

    out = []
    for r in rec.itertuples():
        text = f"{'Kaufen' if r.action == 'buy' else 'Verkaufen' if r.action == 'sell' else r.action} {r.amount:,.0f}"
        got, status = attributed[(r.day, r.isin)]
        signed = None if got is None else (0.0 if not got else got if r.action == "buy" else -got)
        out.append((r.day, r.isin, text, signed, status))
    for (day, isin), left in remaining.items():
        if abs(left) > 1e-9:
            out.append((day, isin, "–", left, STATUS_UNRECOMMENDED))
    return pd.DataFrame(out, columns=cols).sort_values(["Tag", "ISIN"], ascending=[False, True]).reset_index(drop=True)


def adherence_summary(cmp: pd.DataFrame) -> dict:
    """
    Four separate counts, deliberately NO single "followed" figure (reviewer R6): fully / partially / later / not
    implemented, plus changes without a recommendation and recommendations that could not be judged.
    """
    c = cmp["Status"].value_counts()
    full, part, later, no = (int(c.get(x, 0)) for x in (STATUS_FULL, STATUS_PARTIAL, STATUS_LATER, STATUS_NO))
    return {"n_full": full, "n_partial": part, "n_later": later, "n_not": no, "n_judged": full + part + later + no,
            "n_unrecommended": int(c.get(STATUS_UNRECOMMENDED, 0)), "n_no_snapshot": int(c.get(STATUS_NO_SNAPSHOT, 0))}
