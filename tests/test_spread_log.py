"""R25: the scraped KO spreads are persisted (CSV + Postgres table), and logging never breaks the scrape. Run: python tests/test_spread_log.py"""
import ast, sys, tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline import spread_log as sp

TS = "2026-12-07 16:55:10"


def _frame(ts=TS):
    return pd.DataFrame({
        "isin": ["DE000AAA0001", "DE000BBB0002"], "wkn": ["A1", "B2"], "direction": ["long", "short"],
        "base_price": [22000.0, 25000.0], "ko_threshold": [22000.0, 25000.0], "valuation_date": ["open", "open"],
        "bid_price": [1.00, 2.00], "ask_price": [1.05, 2.10], "leverage": [12.0, 8.0], "spread_pct": [4.76, 4.76],
        "issuer": ["V", "V"], "features_raw": ["", ""], "scrape_timestamp": [ts, ts]})


def test_rows_have_spread_cross_check_and_barrier_distance_for_both_directions():
    r = sp.build_spread_rows(_frame(), underlying_price=24000.0)
    assert list(r.columns) == sp.COLUMNS and len(r) == 2
    assert abs(r.spread_calc_pct[0] - (1.05 - 1.00) / 1.05 * 100) < 1e-9 and r.spread_pct[0] == 4.76
    assert abs(r.barrier_distance_pct[0] - (24000 - 22000) / 24000 * 100) < 1e-9          # long: underlying above the barrier
    assert abs(r.barrier_distance_pct[1] - (24000 - 25000) / 24000 * -100) < 1e-9         # short: barrier above the underlying -> positive
    assert r.barrier_distance_pct[1] > 0 and r.underlying_price.eq(24000.0).all()


def test_missing_underlying_or_missing_columns_degrade_to_nan_not_errors():
    r = sp.build_spread_rows(_frame(), underlying_price=None)
    assert r.barrier_distance_pct.isna().all() and r.underlying_price.isna().all() and r["isin"].tolist() == ["DE000AAA0001", "DE000BBB0002"]
    thin = _frame().drop(columns=["spread_pct", "issuer", "scrape_timestamp"])
    r2 = sp.build_spread_rows(thin, 24000.0, now=datetime(2026, 12, 7, 16, 55))
    assert r2.spread_pct.isna().all() and r2.scrape_timestamp.iloc[0] == "2026-12-07 16:55:00"


def test_csv_appends_one_row_per_product_per_scrape_with_one_header():
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "scrape_tracking" / "product_spreads.csv"
        assert sp.log_product_spreads(_frame(), f, 24000.0, use_db=False) == 2
        assert sp.log_product_spreads(_frame("2026-12-08 16:55:10"), f, 24100.0, use_db=False) == 2
        df = pd.read_csv(f)
        assert len(df) == 4 and list(df.columns) == sp.COLUMNS and df.scrape_timestamp.nunique() == 2
        assert f.read_text().count("scrape_timestamp,isin") == 1


def test_csv_keeps_an_existing_header_order():
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "s.csv"
        f.write_text("isin,scrape_timestamp,spread_pct\nDE000OLD0000,2026-12-01 10:00:00,3.0\n")
        sp.log_product_spreads(_frame(), f, 24000.0, use_db=False)
        df = pd.read_csv(f)
        assert list(df.columns) == ["isin", "scrape_timestamp", "spread_pct"] and len(df) == 3 and df.spread_pct.iloc[-1] == 4.76


def _sqlite():
    from sqlalchemy import create_engine
    return create_engine("sqlite://")


def test_db_table_is_created_and_insert_is_idempotent_per_scrape_and_isin():
    from sqlalchemy import text
    eng = _sqlite()
    rows = sp.build_spread_rows(_frame(), 24000.0)
    sp.write_db(rows, eng); sp.write_db(rows, eng)                                         # same scrape twice: no duplicates
    sp.write_db(sp.build_spread_rows(_frame("2026-12-08 16:55:10"), 24000.0), eng)       # new scrape: new rows
    with eng.connect() as c:
        n, nts = c.execute(text("SELECT COUNT(*), COUNT(DISTINCT scrape_timestamp) FROM ko_spreads")).fetchone()
        v = c.execute(text("SELECT spread_pct, barrier_distance_pct FROM ko_spreads WHERE isin='DE000AAA0001' LIMIT 1")).fetchone()
    assert (n, nts) == (4, 2) and abs(v[0] - 4.76) < 1e-9 and abs(v[1] - 2000 / 24000 * 100) < 1e-6


def test_db_stores_nan_as_null():
    from sqlalchemy import text
    eng = _sqlite()
    sp.write_db(sp.build_spread_rows(_frame(), None), eng)
    with eng.connect() as c:
        assert c.execute(text("SELECT COUNT(*) FROM ko_spreads WHERE barrier_distance_pct IS NULL")).scalar() == 2


def test_logging_never_raises_and_db_failure_does_not_lose_the_csv():
    msgs = []
    class Boom:
        def begin(self): raise RuntimeError("db down")
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "s.csv"
        assert sp.log_product_spreads(_frame(), f, 24000.0, engine=Boom(), log=msgs.append) == 2
        assert len(pd.read_csv(f)) == 2 and any("Postgres" in m for m in msgs)
        assert sp.log_product_spreads(None, f, log=msgs.append) == 0 and sp.log_product_spreads(pd.DataFrame(), f, log=msgs.append) == 0
        assert sp.log_product_spreads(pd.DataFrame({"x": [1]}).rename(columns={"x": "leverage"}).assign(direction="long"), f, 1.0, use_db=False) == 1
        bad_path = Path(d)                                                                # a directory, not a file
        assert sp.log_product_spreads(_frame(), bad_path, use_db=False, log=msgs.append) == 0
        assert sp.log_product_spreads(_frame(), f, use_db=False, log=lambda m: (_ for _ in ()).throw(OSError("log broken"))) == 2   # even a broken logger


def test_workflow_calls_it_after_the_fetch_inside_update_portfolio_and_guards_it():
    src = (ROOT / "src" / "workflow.py").read_text(); tree = ast.parse(src)
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "update_portfolio")
    seg = ast.get_source_segment(src, fn)
    i_fetch, i_log, i_build = seg.index("fetch_ko_certificates_from_onvista"), seg.index("log_product_spreads("), seg.index("from_onvista_scrape(")
    assert i_fetch < i_log < i_build and "Spread logging failed" in seg and "product_spreads.csv" in seg


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("ok", n)
