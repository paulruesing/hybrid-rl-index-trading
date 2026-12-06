"""
Persist the KO certificates' quoted spread per scrape (R25, PHASE3_CONCEPT.md: "Spreads are UNVERIFIED").

`web_interaction.fetch_ko_certificates_from_onvista` parses ``spread_pct`` (and bid/ask, leverage, KO threshold) but nothing kept it.
`log_product_spreads` appends one row per product per scrape to ``data/scrape_tracking/product_spreads.csv`` and, best effort, to the
Postgres table ``ko_spreads`` (idempotent on (scrape_timestamp, isin)). It never raises: a logging problem must not break the scrape.
"""
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

COLUMNS = ["scrape_timestamp", "isin", "wkn", "direction", "leverage", "bid_price", "ask_price", "spread_pct", "spread_calc_pct",
           "ko_threshold", "underlying_price", "barrier_distance_pct", "issuer"]
_TABLE = "ko_spreads"


def build_spread_rows(frame: pd.DataFrame, underlying_price: Optional[float] = None, now: Optional[datetime] = None) -> pd.DataFrame:
    """
    One row per scraped product with COLUMNS. ``spread_calc_pct`` = (ask - bid) / ask * 100 is recomputed from the quotes as a
    cross-check of the parsed ``spread_pct``. ``barrier_distance_pct`` = distance of the underlying from the KO threshold in
    % of the underlying (long: (u - ko) / u, short: (ko - u) / u), NaN when the underlying price is unknown.
    """
    f = frame.copy()
    for c in COLUMNS:
        if c not in f.columns and c not in ("spread_calc_pct", "underlying_price", "barrier_distance_pct"):
            f[c] = np.nan
    if "scrape_timestamp" not in frame.columns or f["scrape_timestamp"].isna().all():
        f["scrape_timestamp"] = (now or datetime.now()).strftime("%Y-%m-%d %H:%M:%S")
    for c in ("leverage", "bid_price", "ask_price", "spread_pct", "ko_threshold"):
        f[c] = pd.to_numeric(f[c], errors="coerce")
    f["spread_calc_pct"] = (f["ask_price"] - f["bid_price"]) / f["ask_price"] * 100
    u = float(underlying_price) if underlying_price is not None and np.isfinite(underlying_price) and underlying_price > 0 else np.nan
    f["underlying_price"] = u
    sign = np.where(f["direction"].astype(str).str.lower() == "short", -1.0, 1.0)
    f["barrier_distance_pct"] = sign * (u - f["ko_threshold"]) / u * 100
    return f[COLUMNS].reset_index(drop=True)


def append_csv(rows: pd.DataFrame, path: Path) -> int:
    """ Append rows; an existing file keeps its header (columns are aligned to it, unknown ones dropped). """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        header = list(pd.read_csv(path, nrows=0).columns)
        rows.reindex(columns=header).to_csv(path, mode="a", header=False, index=False)
    else:
        rows.to_csv(path, index=False)
    return len(rows)


def ensure_table(engine) -> None:
    from sqlalchemy import text
    with engine.begin() as conn:
        conn.execute(text(f"""CREATE TABLE IF NOT EXISTS {_TABLE} (
            scrape_timestamp TIMESTAMP NOT NULL, isin TEXT NOT NULL, wkn TEXT, direction TEXT, leverage DOUBLE PRECISION,
            bid_price DOUBLE PRECISION, ask_price DOUBLE PRECISION, spread_pct DOUBLE PRECISION, spread_calc_pct DOUBLE PRECISION,
            ko_threshold DOUBLE PRECISION, underlying_price DOUBLE PRECISION, barrier_distance_pct DOUBLE PRECISION, issuer TEXT,
            PRIMARY KEY (scrape_timestamp, isin))"""))


def write_db(rows: pd.DataFrame, engine=None) -> int:
    """ Idempotent insert (ON CONFLICT DO NOTHING on (scrape_timestamp, isin)); engine defaults to price_db's Postgres engine. """
    from sqlalchemy import text
    if engine is None:
        from src.pipeline import price_db
        engine = price_db.get_engine()
    ensure_table(engine)
    recs = []
    for r in rows.to_dict("records"):
        r = {k: (None if (isinstance(v, float) and not np.isfinite(v)) else v) for k, v in r.items()}
        r["scrape_timestamp"] = pd.Timestamp(r["scrape_timestamp"]).to_pydatetime()      # driver-native datetime, not a pandas Timestamp
        recs.append(r)
    sql = text(f"INSERT INTO {_TABLE} ({', '.join(COLUMNS)}) VALUES ({', '.join(':' + c for c in COLUMNS)}) "
               f"ON CONFLICT (scrape_timestamp, isin) DO NOTHING")
    with engine.begin() as conn:
        conn.execute(sql, recs)
    return len(recs)


def log_product_spreads(frame, csv_path: Path, underlying_price: Optional[float] = None, use_db: bool = True, engine=None,
                        log: Callable = print, now: Optional[datetime] = None) -> int:
    """ CSV (always) + Postgres (best effort). Returns the number of CSV rows written; never raises. """
    n = 0
    try:
        if frame is None or len(frame) == 0:
            return 0
        rows = build_spread_rows(frame, underlying_price, now)
        n = append_csv(rows, csv_path)
    except Exception as e:
        try: log(f"Spread logging (CSV) failed: {e!r}")
        except Exception: pass
        return 0
    if use_db:
        try:
            write_db(rows, engine)
        except Exception as e:
            try: log(f"Spread logging (Postgres) skipped: {e!r}")
            except Exception: pass
    return n
