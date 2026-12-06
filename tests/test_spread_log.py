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


def test_rows_use_the_quote_implied_underlying_and_barrier_distance_for_both_directions():
    r = sp.build_spread_rows(_frame(), underlying_price=99999.0, run_id="R1")             # a stale series value must NOT be used
    assert list(r.columns) == sp.COLUMNS and len(r) == 2 and r.run_id.eq("R1").all()
    assert abs(r.spread_calc_pct[0] - (1.05 - 1.00) / 1.05 * 100) < 1e-9 and r.spread_pct[0] == 4.76
    assert abs(r.underlying_price[0] - 24000.0) < 1e-6 and abs(r.underlying_price[1] - 25000 / (1 + 1 / 8)) < 1e-6   # base/(1-1/lev), base/(1+1/lev)
    assert r.underlying_source.eq("quote_implied").all() and r.underlying_ts.eq(TS).all()          # quote time = scrape time
    assert abs(r.barrier_distance_pct[0] - 2000 / 24000 * 100) < 1e-6                              # long: underlying above the barrier
    assert abs(r.barrier_distance_pct[1] - 12.5) < 1e-6                                            # short: barrier above the underlying -> positive


def test_implied_underlying_inverts_the_leverage_definition():
    for direction, u, base, ratio in (("long", 24123.4, 23500.0, 0.01), ("short", 24123.4, 24800.0, 0.01)):
        price = ((u - base) if direction == "long" else (base - u)) * ratio                   # KO certificate price
        lev = u * ratio / price                                                              # Hebel = u / (price / ratio)
        assert abs(sp.implied_underlying([direction], [base], [lev])[0] - u) < 1e-6
    assert np.isnan(sp.implied_underlying(["long"], [22000.0], [1.0])[0]) and np.isnan(sp.implied_underlying(["long"], [np.nan], [5.0])[0])


def test_fallback_to_the_series_with_its_timestamp_then_to_none():
    thin = _frame().assign(base_price=np.nan)
    r = sp.build_spread_rows(thin, underlying_price=24000.0, underlying_ts="2026-12-04 17:30:00")
    assert r.underlying_source.eq("series_last_bar").all() and r.underlying_ts.eq("2026-12-04 17:30:00").all() and r.underlying_price.eq(24000.0).all()
    assert abs(r.barrier_distance_pct[0] - 2000 / 24000 * 100) < 1e-9 and abs(r.barrier_distance_pct[1] - 1000 / 24000 * 100) < 1e-9
    n = sp.build_spread_rows(thin, underlying_price=None)
    assert n.underlying_source.eq("none").all() and n.barrier_distance_pct.isna().all() and n.underlying_ts.eq("").all()


def test_missing_columns_degrade_and_run_id_defaults_to_one_timestamp():
    thin = _frame().drop(columns=["spread_pct", "issuer", "scrape_timestamp"])
    r2 = sp.build_spread_rows(thin, 24000.0, now=datetime(2026, 12, 7, 16, 55))
    assert r2.spread_pct.isna().all() and r2.scrape_timestamp.iloc[0] == "2026-12-07 16:55:00" and r2.run_id.nunique() == 1 and r2.run_id[0] == "2026-12-07 16:55:00"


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
    rows = sp.build_spread_rows(_frame(), 24000.0, run_id="RUN1")
    sp.write_db(rows, eng); sp.write_db(rows, eng)                                         # same scrape twice: no duplicates
    sp.write_db(sp.build_spread_rows(_frame("2026-12-08 16:55:10"), 24000.0), eng)       # new scrape: new rows
    with eng.connect() as c:
        n, nts = c.execute(text("SELECT COUNT(*), COUNT(DISTINCT scrape_timestamp) FROM ko_spreads")).fetchone()
        v = c.execute(text("SELECT spread_pct, barrier_distance_pct FROM ko_spreads WHERE isin='DE000AAA0001' LIMIT 1")).fetchone()
    assert (n, nts) == (4, 2) and abs(v[0] - 4.76) < 1e-9 and abs(v[1] - 2000 / 24000 * 100) < 1e-6
    with eng.connect() as c:
        assert c.execute(text("SELECT underlying_source, run_id FROM ko_spreads LIMIT 1")).fetchone() == ("quote_implied", "RUN1")


def test_db_stores_nan_as_null():
    from sqlalchemy import text
    eng = _sqlite()
    sp.write_db(sp.build_spread_rows(_frame().assign(base_price=np.nan), None), eng)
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



def test_csv_is_git_ignored_and_the_other_scrape_logs_are_not():
    import subprocess
    r = subprocess.run(["git", "check-ignore", "-q", "data/scrape_tracking/product_spreads.csv"], cwd=ROOT)
    assert r.returncode == 0
    r2 = subprocess.run(["git", "check-ignore", "-q", "data/scrape_tracking/some_other_report.csv"], cwd=ROOT)
    assert r2.returncode == 1


def test_db_engine_for_spreads_has_a_connect_timeout_and_price_db_is_untouched():
    src = (ROOT / "src" / "pipeline" / "spread_log.py").read_text()
    seg = src[src.index("def _spread_engine"): src.index("def write_db")]
    assert '"connect_timeout": 5' in seg and "engine = _spread_engine()" in src
    assert "connect_timeout" not in (ROOT / "src" / "pipeline" / "price_db.py").read_text()


def test_workflow_passes_one_run_id_per_call_and_the_series_fallback_timestamp():
    src = (ROOT / "src" / "workflow.py").read_text(); tree = ast.parse(src)
    seg = ast.get_source_segment(src, next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "update_portfolio"))
    assert seg.count("run_id = datetime.now()") == 1 and "run_id=run_id" in seg and "underlying_ts=" in seg


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("ok", n)
