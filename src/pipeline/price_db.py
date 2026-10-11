"""
Local Postgres backend for the interpolated DAX price/volume series (2026-07-28).

`StockPriceDataManager.update_interpolated_data()` writes a brand-new, full-history CSV snapshot per
resolution on every run (~300MB across `data/interpolated_prices_dax/` and growing, no de-duplication
across runs) -- this was the concrete scalability problem the user asked to fix. This module adds an
idempotent (upsert-based) SQL store as the intended eventual primary source; CSV writing is left
untouched for now as a fallback (dual-write, per the user's explicit choice, 2026-07-28). The database
is a local Postgres instance (via Homebrew, `brew services start postgresql@16`), not a cloud service --
chosen over Supabase because the data volume (low hundreds of thousands of rows per resolution) doesn't
need a cloud DB, and Postgres is a straightforward drop-in to Supabase later if ever wanted (Supabase
*is* managed Postgres; only `DATABASE_URL` in `input/postgres.env` would need to change).

Connection info lives in `input/postgres.env` (`input/` is gitignored, matching this project's existing
credential-file convention -- see `workflow.py`'s own `INPUT_FILES` constant), loaded via `python-dotenv`
(already a project dependency, used the same way by `workflow.py`/`chatbot.py`).
"""
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from psycopg2.extras import execute_values

_ENV_FILE = Path(__file__).resolve().parents[2] / "input" / "postgres.env"

_engine: Engine = None


def get_engine() -> Engine:
    """
    Lazily create and cache a single SQLAlchemy engine (connection pool) for the process.

    `pool_pre_ping` + `pool_recycle` matter here specifically because `workflow.py` is a long-lived
    daemon: without them a connection idle since the last daily run can be handed out already dead
    (Postgres/OS having dropped it overnight), surfacing as a spurious failure on the one call per day
    that actually matters. `pool_pre_ping` validates a connection before use and transparently
    replaces a stale one.
    """
    global _engine
    if _engine is None:
        import os
        load_dotenv(_ENV_FILE)
        database_url = os.environ.get("DATABASE_URL")
        if not database_url:
            raise RuntimeError(f"DATABASE_URL not set -- expected in {_ENV_FILE}.")
        _engine = create_engine(database_url, pool_pre_ping=True, pool_recycle=1800,
                                pool_size=5, max_overflow=5)
    return _engine


def dispose_engine() -> None:
    """ Close all pooled connections (use when a process is done with the store). """
    global _engine
    if _engine is not None:
        _engine.dispose()
        _engine = None


def ensure_schema(engine: Engine = None) -> None:
    """
    Create the `interpolated_prices` table if absent, and migrate an older instance in place.
    Idempotent -- safe to call on every write.

    Schema note (`value_column`, added 2026-08-06): the original table keyed only on
    `(ticker, series_type, resolution, timestamp)`, which silently assumed a single price convention
    -- a `series_type='price'` row didn't record whether it came from the open, close, high or low
    column. Production has only ever run `price_column='open'`, so existing rows are unambiguous and
    back-fill to `'open'`, but switching `price_column` would have quietly mixed two different series
    into one key. `value_column` makes the convention explicit and part of the key, so the two can
    coexist instead of colliding. Volume rows use `value_column='volume'`.
    """
    engine = engine or get_engine()
    with engine.begin() as conn:
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS interpolated_prices (
                ticker TEXT NOT NULL,
                series_type TEXT NOT NULL,
                resolution TEXT NOT NULL,
                "timestamp" TIMESTAMP NOT NULL,
                value DOUBLE PRECISION NOT NULL,
                PRIMARY KEY (ticker, series_type, resolution, "timestamp")
            )
        """))
        # --- migration to the value_column-aware key (idempotent) ---
        has_col = conn.execute(text("""
            SELECT 1 FROM information_schema.columns
            WHERE table_name = 'interpolated_prices' AND column_name = 'value_column'
        """)).first()
        if not has_col:
            conn.execute(text("ALTER TABLE interpolated_prices "
                              "ADD COLUMN value_column TEXT NOT NULL DEFAULT 'open'"))
            conn.execute(text("ALTER TABLE interpolated_prices "
                              "DROP CONSTRAINT IF EXISTS interpolated_prices_pkey"))
            conn.execute(text('ALTER TABLE interpolated_prices ADD PRIMARY KEY '
                              '(ticker, series_type, value_column, resolution, "timestamp")'))
        # Covers the "latest timestamp per series" and range-scan patterns read_series/store_health use.
        conn.execute(text('CREATE INDEX IF NOT EXISTS idx_interp_series_ts ON interpolated_prices '
                          '(ticker, series_type, value_column, resolution, "timestamp" DESC)'))


def upsert_series(series: pd.Series, ticker: str, resolution: str, series_type: str = "price",
                  value_column: str = "open", engine: Engine = None) -> int:
    """
    Upsert a full interpolated series for one (ticker, series_type, resolution) into Postgres.

    Idempotent by design: re-running with overlapping timestamps updates values in place (ON CONFLICT
    DO UPDATE) rather than duplicating rows -- unlike the CSV path's full-snapshot-per-run behaviour,
    which is the actual scalability problem this store exists to fix. Uses `psycopg2.extras.
    execute_values` for a single batched multi-row INSERT rather than one statement per row -- for the
    ~380k rows the 15min resolution's full 11-year history has, a naive per-row upsert would be far
    too slow to run daily.

    Parameters
    ----------
    series : pd.Series
        Datetime-indexed values (NaNs are dropped before upserting -- Postgres has no use for them and
        the interpolated CSVs can contain leading/trailing NaNs from the join step).
    ticker : str
        e.g. "DAX".
    resolution : str
        e.g. "15min", "60min", "1d", "7d" (`StockPriceDataManager`'s own `a/b/c/d_sampling_rate_str`).
    series_type : str, optional
        "price" or "volume". Defaults to "price".
    value_column : str, optional
        Which source column this series came from -- 'open'/'close'/... for prices, 'volume' for
        volume. Part of the primary key, so two conventions can coexist rather than overwrite each
        other (see `ensure_schema`). Defaults to "open".

    Returns
    -------
    int
        Number of rows upserted (0 if the series was empty after dropping NaNs).
    """
    engine = engine or get_engine()
    ensure_schema(engine)

    clean = series.dropna()
    if clean.empty:
        return 0

    rows = [(ticker, series_type, value_column, resolution, ts.to_pydatetime(), float(v))
            for ts, v in clean.items()]

    raw_conn = engine.raw_connection()
    try:
        with raw_conn.cursor() as cur:
            execute_values(cur, """
                INSERT INTO interpolated_prices
                    (ticker, series_type, value_column, resolution, "timestamp", value)
                VALUES %s
                ON CONFLICT (ticker, series_type, value_column, resolution, "timestamp")
                DO UPDATE SET value = EXCLUDED.value
            """, rows, page_size=5000)
        raw_conn.commit()
    finally:
        raw_conn.close()
    return len(rows)


def read_series(ticker: str, resolution: str, series_type: str = "price",
                value_column: str = "open", engine: Engine = None) -> pd.Series:
    """ Read one full (ticker, series_type, value_column, resolution) series, sorted by timestamp. """
    engine = engine or get_engine()
    with engine.connect() as conn:
        df = pd.read_sql(
            text("""
                SELECT "timestamp", value FROM interpolated_prices
                WHERE ticker = :ticker AND series_type = :series_type
                  AND value_column = :value_column AND resolution = :resolution
                ORDER BY "timestamp"
            """),
            conn, params={"ticker": ticker, "series_type": series_type,
                          "value_column": value_column, "resolution": resolution},
            parse_dates=["timestamp"])
    return df.set_index("timestamp")["value"]


def store_health(ticker: str = None, engine: Engine = None) -> pd.DataFrame:
    """
    One row per stored series with row count and coverage -- the observability counterpart to the
    write path (2026-08-06). Lets "is the store actually keeping up?" be answered by querying the
    store itself rather than inferring it from CSV mtimes.

    Returns
    -------
    pd.DataFrame
        Columns: `ticker, series_type, value_column, resolution, n_rows, first_ts, last_ts,
        age_days` (age of `last_ts` relative to now), sorted by series.
    """
    engine = engine or get_engine()
    ensure_schema(engine)
    where, params = ("WHERE ticker = :ticker", {"ticker": ticker}) if ticker else ("", {})
    with engine.connect() as conn:
        df = pd.read_sql(text(f"""
            SELECT ticker, series_type, value_column, resolution,
                   COUNT(*) AS n_rows, MIN("timestamp") AS first_ts, MAX("timestamp") AS last_ts
            FROM interpolated_prices {where}
            GROUP BY ticker, series_type, value_column, resolution
            ORDER BY ticker, series_type, value_column, resolution
        """), conn, params=params, parse_dates=["first_ts", "last_ts"])
    if not df.empty:
        df['age_days'] = (pd.Timestamp.now() - df['last_ts']).dt.total_seconds() / 86400.0
    return df
