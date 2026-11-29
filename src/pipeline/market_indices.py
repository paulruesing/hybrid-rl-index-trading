"""
Daily OHLC for the PHASE1_PLAN §4 multi-market diagnostic (block E3b). Research data only, not used by
`workflow.py`, and not yet used by any arm (T/VT on these waits for trading-reviewer R4).

Stored in Postgres table `index_daily` with `source`, `fetched_at` and a **`return_type` flag**:
the DAX (^GDAXI) is a *performance* (total-return) index, while all five §4 indices are **price** indices.
Trend votes and buy-and-hold on a price index omit dividends (~2-4% p.a.), so any comparison with the DAX
must either use a total-return series or state the bias. The only total-return companion Yahoo serves
for these is `^SP500TR` (S&P 500 TR); `^XNDX` and `^SX5T` return nothing (checked 2026-11-22).

| ticker      | index           | return_type  | currency |
|-------------|-----------------|--------------|----------|
| ^GDAXI      | DAX             | total_return | EUR      |
| ^GSPC       | S&P 500         | price        | USD      |
| ^SP500TR    | S&P 500 TR      | total_return | USD      |
| ^NDX        | Nasdaq-100      | price        | USD      |
| ^STOXX50E   | EURO STOXX 50   | price        | EUR      |
| ^N225       | Nikkei 225      | price        | JPY      |
| ^FTSE       | FTSE 100        | price        | GBP      |
"""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

UNIVERSE = {
    # Added 2026-11-29 for PHASE2_PLAN (D1 and the U4 basket read every index from this one table).
    "^GDAXI": dict(name="DAX (performance index)", return_type="total_return", currency="EUR"),
    "^GSPC": dict(name="S&P 500", return_type="price", currency="USD"),
    "^SP500TR": dict(name="S&P 500 Total Return", return_type="total_return", currency="USD"),
    "^NDX": dict(name="Nasdaq-100", return_type="price", currency="USD"),
    "^STOXX50E": dict(name="EURO STOXX 50", return_type="price", currency="EUR"),
    "^N225": dict(name="Nikkei 225", return_type="price", currency="JPY"),
    "^FTSE": dict(name="FTSE 100", return_type="price", currency="GBP"),
}
SOURCE = "yfinance"


def fetch(ticker: str) -> pd.DataFrame:
    """
    Full daily history (unadjusted OHLC) from yfinance, indexed by exchange-local calendar date.
    Raises if empty.
    """
    import yfinance as yf
    d = yf.Ticker(ticker).history(period="max", auto_adjust=False)
    if d.empty:
        raise ValueError(f"{ticker}: no data")
    return normalise(d)


def normalise(d: pd.DataFrame) -> pd.DataFrame:
    """ Exchange-local dates (tz dropped), lower-case OHLCV columns, sorted, duplicate dates removed. """
    idx = pd.DatetimeIndex(d.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    out = pd.DataFrame({c.lower(): d[c].values for c in ("Open", "High", "Low", "Close", "Volume")},
                       index=idx.normalize())
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out[out["close"].notna()]


def ensure_schema(engine: Engine) -> None:
    with engine.begin() as conn:
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS index_daily (
                ticker      TEXT NOT NULL,
                obs_date    DATE NOT NULL,
                open        DOUBLE PRECISION,
                high        DOUBLE PRECISION,
                low         DOUBLE PRECISION,
                close       DOUBLE PRECISION NOT NULL,
                volume      DOUBLE PRECISION,
                return_type TEXT NOT NULL,
                currency    TEXT NOT NULL,
                source      TEXT NOT NULL,
                fetched_at  TIMESTAMPTZ NOT NULL,
                PRIMARY KEY (ticker, obs_date)
            )"""))


def upsert(engine: Engine, ticker: str, df: pd.DataFrame, fetched_at: datetime) -> int:
    from psycopg2.extras import execute_values
    meta = UNIVERSE[ticker]
    ensure_schema(engine)

    def f(x):
        return None if pd.isna(x) else float(x)
    rows = [(ticker, ix.date(), f(r.open), f(r.high), f(r.low), float(r.close), f(r.volume),
             meta["return_type"], meta["currency"], SOURCE, fetched_at) for ix, r in df.iterrows()]
    raw = engine.raw_connection()
    try:
        with raw.cursor() as cur:
            execute_values(cur, """
                INSERT INTO index_daily (ticker, obs_date, open, high, low, close, volume, return_type, currency,
                                         source, fetched_at) VALUES %s
                ON CONFLICT (ticker, obs_date) DO UPDATE SET open=EXCLUDED.open, high=EXCLUDED.high,
                    low=EXCLUDED.low, close=EXCLUDED.close, volume=EXCLUDED.volume,
                    return_type=EXCLUDED.return_type, currency=EXCLUDED.currency, source=EXCLUDED.source,
                    fetched_at=EXCLUDED.fetched_at""", rows, page_size=5000)
        raw.commit()
    finally:
        raw.close()
    return len(rows)


def read(engine: Engine, ticker: str) -> pd.DataFrame:
    df = pd.read_sql(text("SELECT obs_date, open, high, low, close, volume FROM index_daily "
                          "WHERE ticker = :t ORDER BY obs_date"), engine, params={"t": ticker},
                     parse_dates=["obs_date"])
    return df.set_index("obs_date")


def coverage(ticker: str, df: pd.DataFrame, floor: float = 1e-4) -> dict:
    """
    Coverage/gap/range-quality stats for one series.

    Returns
    -------
    dict
        span, rows, first date with a real H/L range, share of range-invalid days after it, the largest
        calendar gaps, weekday gaps > 5 business days, non-positive closes, and the 1-day |return| > 15%
        count (spike screen).
    """
    from src.pipeline import vol_forecast as vf
    has_range = (df["high"] != df["low"]) & df["high"].notna() & df["low"].notna()
    first_hl = has_range.idxmax() if has_range.any() else None
    after = df.loc[first_hl:] if first_hl is not None else df.iloc[0:0]
    valid = vf.range_validity(after.rename(columns=str.capitalize), floor) if len(after) else pd.Series(dtype=bool)
    gaps_bd = pd.Series(np.busday_count(df.index[:-1].values.astype("datetime64[D]"),
                                        df.index[1:].values.astype("datetime64[D]")), index=df.index[1:])
    big = gaps_bd[gaps_bd > 5].sort_values(ascending=False)
    r = np.log(df["close"]).diff().abs()
    return {
        "ticker": ticker, **UNIVERSE[ticker],
        "start": str(df.index.min().date()), "end": str(df.index.max().date()), "rows": int(len(df)),
        "first_real_HL": str(first_hl.date()) if first_hl is not None else None,
        "rows_with_HL": int(len(after)),
        "HL_invalid_share_after_first": float((~valid).mean()) if len(valid) else None,
        "gaps_gt5bd": int(len(big)),
        "largest_gaps": [(str(i.date()), int(v)) for i, v in big.head(3).items()],
        "nonpositive_close": int((df["close"] <= 0).sum()),
        "abs_1d_logret_gt15pct": int((r > np.log(1.15)).sum()),
        "covers_L_1996": bool(df.index.min() <= pd.Timestamp("1995-01-02")),
    }


def refresh_and_report(engine: Engine, report_path=None) -> str:
    fetched_at = datetime.now(timezone.utc)
    lines = [f"Multi-market index coverage report (PHASE1_PLAN §4 diagnostic data), fetched_at {fetched_at.isoformat()}",
             "Source: yfinance 1.7 (unofficial). ^GDAXI is a performance (total-return) index; rows below flag return_type.", ""]
    for t in UNIVERSE:
        upsert(engine, t, fetch(t), fetched_at)
        c = coverage(t, read(engine, t))
        lines.append(f"{t:10s} {c['name']:22s} {c['return_type']:12s} {c['currency']}  {c['start']} -> {c['end']}  rows {c['rows']}")
        lines.append(f"    first real H/L {c['first_real_HL']} ({c['rows_with_HL']} rows), H/L invalid after that "
                     f"{c['HL_invalid_share_after_first']:.2%}; gaps >5 bd: {c['gaps_gt5bd']} {c['largest_gaps']}; "
                     f"non-positive closes {c['nonpositive_close']}; |1d ret|>15%: {c['abs_1d_logret_gt15pct']}; "
                     f"covers L (1995+ warm-up): {c['covers_L_1996']}")
    rep = "\n".join(lines)
    if report_path is not None:
        with open(report_path, "w") as fh:
            fh.write(rep + "\n")
    return rep
