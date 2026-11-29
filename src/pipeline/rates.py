"""
Cash / financing rate history 1987+ for Phase 1 (PHASE1_PLAN.md §2, Amendment 1 items 7-8; block E2a).

Research code only -- not imported by `workflow.py`.

Sources (all free, no key), stored raw per source and spliced on read:

| series_id        | span                | freq | source                                                   |
|------------------|---------------------|------|----------------------------------------------------------|
| `de_callmoney_m` | 1960-01 -> today    | M    | OECD MEI "Immediate rates: call money/interbank, Germany" via FRED `IRSTCI01DEM156N` (monthly average, % p.a.) |
| `eonia_d`        | 1999-01-04 -> 2022-01-03 | D | ECB Data Portal `EON.D.EONIA_TO.RATE`                    |
| `estr_d`         | 2019-10-01 -> today | D    | ECB Data Portal `EST.B.EU000A2X2A25.WT`                  |

**Deviation from the E2 brief ("Bundesbank/ECB"), 2026-11-22:** the Bundesbank's legacy money-market keys
(`BBK01.SU0101` etc.) are retired -- the REST API returns 404 and the legacy download says "Zeitreihe ...
nicht gültig". The OECD series is the documented Bundesbank-sourced call-money rate, served via FRED, and
is used for the pre-1999 leg only.

Splice (`cash_rate_asof`): de_callmoney_m until 1998-12, eonia_d 1999-01-04 .. 2019-09-30, estr_d from
2019-10-01 (EONIA was itself €STR + 8.5bp from 2019-10-02, so switching there avoids a methodology break
inside the euro leg).

**Two accessors (PHASE1_PLAN Amendment 3 item 5):** `cash_rate_asof` (publication-lagged) for signals,
and `cash_rate_realised` (rate in effect on the day) for P&L accrual. **Vintage:** the OECD/FRED and ECB
series are today's vintage (fetched_at); OECD history may have been revised since first publication.

**Point-in-time (PHASE1_PLAN Amendment 1 item 7):** a monthly-average observation for month M is usable
from the first business day of month M+2. A daily observation for day d is usable from the next business
day. `cash_rate_asof(dates)` returns, for each decision date t, the latest observation usable at t.
"""
from __future__ import annotations

import io
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests
from sqlalchemy import text
from sqlalchemy.engine import Engine

SOURCES = {
    "de_callmoney_m": dict(freq="M", source="OECD MEI via FRED",
                           source_key="IRSTCI01DEM156N",
                           url="https://fred.stlouisfed.org/graph/fredgraph.csv?id=IRSTCI01DEM156N"),
    "eonia_d": dict(freq="D", source="ECB Data Portal", source_key="EON.D.EONIA_TO.RATE",
                    url="https://data-api.ecb.europa.eu/service/data/EON/D.EONIA_TO.RATE?format=csvdata"),
    "estr_d": dict(freq="D", source="ECB Data Portal", source_key="EST.B.EU000A2X2A25.WT",
                   url="https://data-api.ecb.europa.eu/service/data/EST/B.EU000A2X2A25.WT?format=csvdata"),
}
# Local short rates for the PHASE1_PLAN §4 diagnostic (A7): OECD MEI call money, same family as de_callmoney_m.
# Not part of SPLICE; read them with `single_series_asof` / `single_series_realised`.
LOCAL_SOURCES = {
    "us_callmoney_m": dict(freq="M", source="OECD MEI via FRED", source_key="IRSTCI01USM156N",
                           url="https://fred.stlouisfed.org/graph/fredgraph.csv?id=IRSTCI01USM156N"),
    "jp_callmoney_m": dict(freq="M", source="OECD MEI via FRED", source_key="IRSTCI01JPM156N",
                           url="https://fred.stlouisfed.org/graph/fredgraph.csv?id=IRSTCI01JPM156N"),
    "gb_callmoney_m": dict(freq="M", source="OECD MEI via FRED", source_key="IRSTCI01GBM156N",
                           url="https://fred.stlouisfed.org/graph/fredgraph.csv?id=IRSTCI01GBM156N"),
}
SOURCES.update(LOCAL_SOURCES)
# Long-term (10-year government bond) yields for PHASE2_PLAN B2 (term spread), OECD MEI via FRED, monthly averages.
# Same publication-lag rule as the call-money series (usable from month M+2). Not part of SPLICE.
LONG_SOURCES = {
    f"{c}_longrate_m": dict(freq="M", source="OECD MEI via FRED", source_key=f"IRLTLT01{c.upper()}M156N",
                            url=f"https://fred.stlouisfed.org/graph/fredgraph.csv?id=IRLTLT01{c.upper()}M156N")
    for c in ("de", "us", "jp", "gb")
}
SOURCES.update(LONG_SOURCES)
SPLICE = [("de_callmoney_m", None, "1998-12-31"),
          ("eonia_d", "1999-01-04", "2019-09-30"),
          ("estr_d", "2019-10-01", None)]


# ---------------------------------------------------------------- fetch / parse
def parse_source(series_id: str, raw_csv: str) -> pd.Series:
    """
    Parse one source's raw CSV into a float Series (% p.a.) indexed by observation date.

    Parameters
    ----------
    series_id : str
        Key of `SOURCES`.
    raw_csv : str
        Body as returned by the source URL.

    Returns
    -------
    pd.Series
        Sorted, de-duplicated, NaNs dropped. Monthly observations are stamped on the 1st of the month.
    """
    df = pd.read_csv(io.StringIO(raw_csv))
    if SOURCES[series_id]["source"] == "OECD MEI via FRED":  # FRED csv: DATE,VALUE
        s = pd.Series(pd.to_numeric(df.iloc[:, 1], errors="coerce").values,
                      index=pd.to_datetime(df.iloc[:, 0]))
    else:
        s = pd.Series(pd.to_numeric(df["OBS_VALUE"], errors="coerce").values,
                      index=pd.to_datetime(df["TIME_PERIOD"]))
    s = s.dropna().sort_index()
    return s[~s.index.duplicated(keep="last")].rename(series_id)


def fetch_source(series_id: str, timeout: int = 60) -> pd.Series:
    """ Download and parse one source. Raises on HTTP errors or an empty result. """
    # FRED stalls (read timeout, no HTTP error) on unrecognised User-Agents; a curl UA is answered at once
    # (measured 2026-11-22: 0.1 s vs a 30 s timeout). The ECB endpoints accept either.
    r = requests.get(SOURCES[series_id]["url"], timeout=timeout, headers={"User-Agent": "curl/8.7.1"})
    r.raise_for_status()
    s = parse_source(series_id, r.text)
    if s.empty:
        raise ValueError(f"{series_id}: source returned no observations")
    return s


# ---------------------------------------------------------------- Postgres store
def ensure_schema(engine: Engine) -> None:
    """ Create `cash_rates` if absent. Idempotent. """
    with engine.begin() as conn:
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS cash_rates (
                series_id   TEXT NOT NULL,
                obs_date    DATE NOT NULL,
                value_pct   DOUBLE PRECISION NOT NULL,
                frequency   TEXT NOT NULL,
                source      TEXT NOT NULL,
                source_key  TEXT NOT NULL,
                fetched_at  TIMESTAMPTZ NOT NULL,
                PRIMARY KEY (series_id, obs_date)
            )"""))


def upsert_source(engine: Engine, series_id: str, s: pd.Series, fetched_at: datetime = None) -> int:
    """
    Idempotently upsert one source's observations, stamping `source`, `source_key` and `fetched_at`.

    Returns
    -------
    int
        Number of rows written.
    """
    from psycopg2.extras import execute_values
    meta = SOURCES[series_id]
    fetched_at = fetched_at or datetime.now(timezone.utc)
    rows = [(series_id, d.date(), float(v), meta["freq"], meta["source"], meta["source_key"], fetched_at)
            for d, v in s.items()]
    ensure_schema(engine)
    raw = engine.raw_connection()
    try:
        with raw.cursor() as cur:
            execute_values(cur, """
                INSERT INTO cash_rates (series_id, obs_date, value_pct, frequency, source, source_key, fetched_at)
                VALUES %s
                ON CONFLICT (series_id, obs_date) DO UPDATE SET
                    value_pct = EXCLUDED.value_pct, frequency = EXCLUDED.frequency,
                    source = EXCLUDED.source, source_key = EXCLUDED.source_key,
                    fetched_at = EXCLUDED.fetched_at""", rows, page_size=5000)
        raw.commit()
    finally:
        raw.close()
    return len(rows)


def read_source(engine: Engine, series_id: str) -> pd.Series:
    """ Read one stored source back as a Series (% p.a.) indexed by observation date. """
    df = pd.read_sql(text("SELECT obs_date, value_pct FROM cash_rates WHERE series_id = :s ORDER BY obs_date"),
                     engine, params={"s": series_id}, parse_dates=["obs_date"])
    return pd.Series(df["value_pct"].values, index=df["obs_date"], name=series_id)


# ---------------------------------------------------------------- point-in-time splice
def available_from(obs_dates: pd.DatetimeIndex, freq: str) -> pd.DatetimeIndex:
    """
    First date at which each observation may be used (publication lag, Amendment 1 item 7).

    Monthly (stamped on the 1st of month M) -> first business day of month M+2.
    Daily (day d) -> next business day after d.
    """
    if freq == "M":
        return (obs_dates.to_period("M") + 2).to_timestamp() + pd.offsets.BDay(0)
    if freq == "D":
        return obs_dates + pd.offsets.BDay(1)
    raise ValueError(freq)


def spliced_observations(sources: dict[str, pd.Series]) -> pd.DataFrame:
    """
    Apply the `SPLICE` windows and attach each observation's availability date.

    Parameters
    ----------
    sources : dict[str, pd.Series]
        series_id -> raw observations.

    Returns
    -------
    pd.DataFrame
        Columns `obs_date`, `available`, `value_pct`, `series_id`, sorted by `available`.
    """
    parts = []
    for sid, start, end in SPLICE:
        s = sources[sid]
        s = s[(s.index >= pd.Timestamp(start)) if start else slice(None)]
        if end:
            s = s[s.index <= pd.Timestamp(end)]
        parts.append(pd.DataFrame({"obs_date": s.index,
                                   "available": available_from(s.index, SOURCES[sid]["freq"]),
                                   "value_pct": s.values, "series_id": sid}))
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values(["available", "obs_date"]).reset_index(drop=True)


def cash_rate_asof(dates, sources: dict[str, pd.Series]) -> pd.DataFrame:
    """
    Point-in-time cash rate for each decision date.

    Parameters
    ----------
    dates : array-like of datetime
        Decision dates t.
    sources : dict[str, pd.Series]
        series_id -> raw observations (from `read_source` or `fetch_source`).

    Returns
    -------
    pd.DataFrame
        Indexed by `dates`: `rate_pct` (% p.a.), `series_id`, `obs_date` (the observation used) and
        `staleness_bd` (business days between that observation's availability and t). NaN before the
        first available observation.

    Notes
    -----
    Uses the latest observation with `available <= t` (merge_asof, backward). On the 1998->1999 handover
    the monthly December 1998 value only becomes usable in Feb 1999, while EONIA is usable from
    1999-01-05, so January 1999 decisions use the newest available row whichever source it is from.
    """
    obs = spliced_observations(sources)
    q = pd.DataFrame({"t": pd.DatetimeIndex(dates)}).sort_values("t")
    m = pd.merge_asof(q, obs, left_on="t", right_on="available", direction="backward")
    m["staleness_bd"] = [np.busday_count(a.date(), t.date()) if pd.notna(a) else np.nan
                         for a, t in zip(m["available"], m["t"])]
    m = m.set_index("t").rename(columns={"value_pct": "rate_pct"})
    return m[["rate_pct", "series_id", "obs_date", "staleness_bd"]]


def cash_rate_realised(dates, sources: dict[str, pd.Series]) -> pd.DataFrame:
    """
    Realised rate in effect on each day, for **P&L accrual only** (flat-leg interest, KO financing).

    Parameters
    ----------
    dates : array-like of datetime
        Accrual days d.
    sources : dict[str, pd.Series]
        series_id -> raw observations.

    Returns
    -------
    pd.DataFrame
        Indexed by `dates`: `rate_pct`, `series_id`, `obs_date`.

    Notes
    -----
    Unlike `cash_rate_asof`, this uses no publication lag: day d accrues at the fixing dated d (daily
    legs, last fixing <= d on TARGET holidays) or at d's own monthly average (pre-1999 leg). It therefore
    uses information published after d and **must never feed a signal or a sizing decision**. Signals use
    `cash_rate_asof` (PHASE1_PLAN Amendment 3 item 5). The splice windows are the same as `SPLICE`.
    """
    q = pd.DatetimeIndex(dates)
    rows = []
    for sid, start, end in SPLICE:
        s = sources[sid]
        if SOURCES[sid]["freq"] == "M":
            key = q.to_period("M").to_timestamp()
            val = s.reindex(key).values
            obs = key
        else:
            pos = s.index.searchsorted(q, side="right") - 1
            ok = pos >= 0
            val = np.where(ok, s.values[np.clip(pos, 0, None)], np.nan)
            obs = pd.DatetimeIndex(np.where(ok, s.index.values[np.clip(pos, 0, None)], np.datetime64("NaT")))
        in_win = np.ones(len(q), bool)
        if start:
            in_win &= q >= pd.Timestamp(start)
        if end:
            in_win &= q <= pd.Timestamp(end)
        rows.append(pd.DataFrame({"rate_pct": val, "series_id": sid, "obs_date": obs}, index=q)[in_win])
    out = pd.concat(rows).sort_index()
    return out.reindex(q)


def single_series_asof(dates, s: pd.Series, freq: str) -> pd.Series:
    """ Publication-lagged value of one series at each date (same lag rule as `cash_rate_asof`). For signals. """
    obs = pd.DataFrame({"available": available_from(s.index, freq), "v": s.values}).sort_values("available")
    q = pd.DataFrame({"t": pd.DatetimeIndex(dates)}).sort_values("t")
    m = pd.merge_asof(q, obs, left_on="t", right_on="available", direction="backward")
    return pd.Series(m["v"].values, index=pd.DatetimeIndex(m["t"]), name=s.name)


def single_series_realised(dates, s: pd.Series, freq: str) -> pd.Series:
    """ Rate in effect on each date (monthly: that month's average; daily: last fixing <= d). For P&L only. """
    q = pd.DatetimeIndex(dates)
    if freq == "M":
        key = q.to_period("M").to_timestamp()
        v = s.reindex(key).values
        out = pd.Series(v, index=q, name=s.name)
        return out.ffill()          # months after the last published average keep the last value
    pos = s.index.searchsorted(q, side="right") - 1
    return pd.Series(np.where(pos >= 0, s.values[np.clip(pos, 0, None)], np.nan), index=q, name=s.name)


# ---------------------------------------------------------------- coverage report
def coverage_report(sources: dict[str, pd.Series], fetched_at: datetime) -> str:
    """
    Human-readable coverage report: per-source span/count/gaps, splice-overlap checks, and the
    point-in-time series' coverage from 1987-12-30.
    """
    lines = [f"Cash-rate coverage report (block E2a), fetched_at {fetched_at.isoformat()}", ""]
    for sid, s in sources.items():
        meta = SOURCES[sid]
        if meta["freq"] == "D":
            bdays = pd.bdate_range(s.index.min(), s.index.max())
            missing = len(bdays.difference(s.index))
            gap = s.index.to_series().diff().dt.days.max()
            extra = f"business days without obs {missing} ({missing / len(bdays):.1%}, TARGET holidays included); max gap {gap} d"
        else:
            months = pd.period_range(s.index.min(), s.index.max(), freq="M")
            extra = f"missing months {len(months) - s.index.to_period('M').nunique()}"
        lines.append(f"{sid:16s} {meta['source']} [{meta['source_key']}]: {s.index.min().date()} -> "
                     f"{s.index.max().date()}, n={len(s)}, min {s.min():.3f} / max {s.max():.3f} %; {extra}")
    lines.append("")
    # splice-overlap sanity: monthly OECD vs monthly-mean EONIA (1999-2007), EONIA vs €STR+8.5bp
    cm, eo, es = sources["de_callmoney_m"], sources["eonia_d"], sources["estr_d"]
    eo_m = eo.resample("MS").mean()
    j = pd.concat([cm, eo_m], axis=1, join="inner").loc["1999-01-01":"2007-12-31"]
    lines.append(f"Overlap OECD-DE call money vs EONIA monthly mean, 1999-2007 (n={len(j)}): "
                 f"median |diff| {np.median(np.abs(j.iloc[:, 0] - j.iloc[:, 1])):.3f} pp, "
                 f"max |diff| {np.max(np.abs(j.iloc[:, 0] - j.iloc[:, 1])):.3f} pp")
    k = pd.concat([eo, es], axis=1, join="inner").loc["2019-10-02":]
    lines.append(f"Overlap EONIA - €STR, 2019-10-02 -> {k.index.max().date()} (n={len(k)}): "
                 f"median {np.median(k.iloc[:, 0] - k.iloc[:, 1]):.4f} pp (expected 0.085)")
    lines.append("")
    t = pd.bdate_range("1987-12-30", pd.Timestamp.today().normalize())
    pit = cash_rate_asof(t, sources)
    lines.append(f"Point-in-time series on business days 1987-12-30 -> {t.max().date()}: n={len(t)}, "
                 f"NaN {int(pit['rate_pct'].isna().sum())}, "
                 f"first non-NaN {pit['rate_pct'].first_valid_index().date()}")
    for sid in pit["series_id"].dropna().unique():
        sub = pit[pit["series_id"] == sid]
        lines.append(f"  used {sid:16s}: {sub.index.min().date()} -> {sub.index.max().date()} "
                     f"({len(sub)} days), staleness median {sub['staleness_bd'].median():.0f} bd, "
                     f"max {sub['staleness_bd'].max():.0f} bd")
    return "\n".join(lines)


def refresh_and_report(engine: Engine, report_path=None) -> str:
    """ Fetch all sources, upsert them, read them back, and write the coverage report. """
    fetched_at = datetime.now(timezone.utc)
    for sid in SOURCES:
        upsert_source(engine, sid, fetch_source(sid), fetched_at)
    sources = {sid: read_source(engine, sid) for sid in SOURCES}
    rep = coverage_report(sources, fetched_at)
    if report_path is not None:
        with open(report_path, "w") as fh:
            fh.write(rep + "\n")
    return rep
