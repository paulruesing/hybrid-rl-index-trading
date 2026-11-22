"""
Pinned tests for W1: the daily wikifolio snapshot (src/pipeline/wikifolio_record.py, workflow.snapshot_wikifolio) and
the recommended-vs-held comparison (src/dashboard/wikifolio_compare.py). No network, no browser, no pytest dependency:
run with `python tests/test_wikifolio_record.py`.
"""
import ast
import json
import re
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.pipeline import wikifolio_record as wr
from src.dashboard import wikifolio_compare as wc

MON = datetime(2026, 11, 23)


# ---------------------------------------------------------------- writer
def test_append_writes_header_once_and_drops_zero_positions():
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "sub" / "wikifolio_snapshots.csv"
        wr.append_snapshot(p, 100.0, 1000.0, {"A": 5, "Z": 0}, {"A": 9.5, "Z": None}, now=MON.replace(hour=21, minute=30))
        wr.append_snapshot(p, 90.0, 990.0, {"A": 5}, {"A": 9.0}, now=MON.replace(day=24, hour=21, minute=30))
        df = pd.read_csv(p)
        assert list(df.columns) == wr.SNAPSHOT_COLUMNS and len(df) == 2
        assert json.loads(df.loc[0, "holdings_json"]) == {"A": 5.0}          # zero positions dropped
        assert json.loads(df.loc[0, "prices_json"]) == {"A": 9.5, "Z": None}  # unknown price kept as null
        assert df.loc[0, "source"] == "daily"


def test_snapshot_allowed_blocks_only_weekday_trading_window():
    ok = lambda d, h, m: wr.snapshot_allowed(datetime(2026, 11, d, h, m))
    assert not ok(23, 16, 0) and not ok(23, 16, 59) and not ok(23, 17, 29)      # Monday
    assert ok(23, 15, 59) and ok(23, 17, 30) and ok(23, 21, 30) and ok(23, 6, 0)
    assert ok(21, 16, 30) and ok(22, 17, 0)                                     # Saturday / Sunday: no chain


# ---------------------------------------------------------------- orchestration
class _Driver:
    def __init__(self): self.quit_called = False
    def quit(self): self.quit_called = True


def test_take_snapshot_closes_browser_and_writes_row():
    drv = _Driver()
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "s.csv"
        row = wr.take_snapshot(p, login=lambda: drv, scrape=lambda d: (10.0, 100.0, {"A": 2.0}, {"A": 5.0}),
                               now=MON.replace(hour=21, minute=30))
        assert drv.quit_called and row["cash"] == 10.0 and len(pd.read_csv(p)) == 1


def test_scrape_failure_closes_browser_writes_nothing_and_propagates():
    drv = _Driver()

    def boom(d): raise RuntimeError("table not found")
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "s.csv"
        try:
            wr.take_snapshot(p, login=lambda: drv, scrape=boom, now=MON.replace(hour=21, minute=30))
            raise AssertionError("expected RuntimeError")
        except RuntimeError:
            pass
        assert drv.quit_called and not p.exists()


def test_inside_trading_window_no_login_no_write():
    calls = []
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "s.csv"
        r = wr.take_snapshot(p, login=lambda: calls.append("login"), scrape=lambda d: calls.append("scrape"),
                             now=MON.replace(hour=16, minute=30))
        assert r is None and calls == [] and not p.exists()


# ---------------------------------------------------------------- workflow wiring (static: workflow.py is not importable)
def _workflow_tree():
    return ast.parse((REPO / "src" / "workflow.py").read_text())


def test_workflow_schedules_snapshot_outside_the_trade_chain_and_never_trades():
    src = (REPO / "src" / "workflow.py").read_text()
    m = re.search(r"snapshot_wikifolio: \[None, \[0, 1, 2, 3, 4\], (\d+), (\d+)\]", src)
    assert m and (int(m.group(1)), int(m.group(2))) == (21, 30)
    assert wr.snapshot_allowed(datetime(2026, 11, 23, 21, 30))
    w = re.search(r"snapshot_wikifolio: pd\.Timedelta\(hours=(\d+)\)", src)
    assert w and 21.5 + int(w.group(1)) <= 24 + 6.5, "catch-up must end before 06:30, long before 16:00"
    fn = next(n for n in _workflow_tree().body if isinstance(n, ast.FunctionDef) and n.name == "snapshot_wikifolio")
    body = ast.unparse(fn)
    assert "login_to_wikifolio" in body and "scrape_portfolio_holdings_from_wikifolio" in body
    for forbidden in ("add_products_to_wikifolio", "safe_click", ".click(", "send_keys", "trade_implementor"):
        assert forbidden not in body, f"snapshot must be read-only, found {forbidden}"
    # defined before function_schedule (module-level dict references the function object)
    order = {n.name: n.lineno for n in _workflow_tree().body if isinstance(n, ast.FunctionDef)}
    sched = next(n.lineno for n in _workflow_tree().body if isinstance(n, ast.Assign)
                 and getattr(n.targets[0], "id", "") == "function_schedule")
    assert order["snapshot_wikifolio"] < sched


# ---------------------------------------------------------------- comparison
def _snaps(rows):   # rows: [(date str, {isin: shares})]
    return pd.DataFrame([{"snapshot_timestamp": f"{d} 21:30:00", "cash": 0.0, "value": 0.0,
                          "holdings_json": json.dumps(h)} for d, h in rows])


def _recs(rows):    # rows: [(date, isin, amount, action)]
    return pd.DataFrame([{"timestamp": pd.Timestamp(f"{d} 17:10:00"), "isin": i, "amount": a, "action": act}
                         for d, i, a, act in rows])


def _status(cmp, day, isin):
    r = cmp[(cmp["Tag"] == pd.Timestamp(day)) & (cmp["ISIN"] == isin)]
    assert len(r) == 1, (day, isin, cmp)
    return r.iloc[0]["Status"]


def test_compare_statuses():
    snaps = _snaps([("2026-11-23", {}), ("2026-11-24", {"A": 100.0, "C": 7.0}), ("2026-11-25", {"A": 100.0, "C": 7.0, "D": 30.0}),
                    ("2026-11-26", {"A": 100.0, "C": 7.0, "D": 30.0, "E": 100.0}), ("2026-11-27", {"C": 7.0, "D": 30.0, "E": 100.0})])
    recs = _recs([("2026-11-24", "A", 100, "buy"),      # bought in full on the day
                  ("2026-11-24", "B", 50, "buy"),       # not bought at all
                  ("2026-11-25", "D", 100, "buy"),      # only 30 of 100 -> partial
                  ("2026-11-26", "A", 100, "sell"),     # sold the NEXT day -> later
                  ("2026-11-23", "A", 10, "buy")])      # first snapshot day: nothing to compare with
    cmp = wc.compare(recs, snaps)
    assert _status(cmp, "2026-11-24", "A") == wc.STATUS_FULL
    assert _status(cmp, "2026-11-24", "B") == wc.STATUS_NO
    assert _status(cmp, "2026-11-25", "D") == wc.STATUS_PARTIAL
    assert _status(cmp, "2026-11-26", "A") == wc.STATUS_LATER
    assert _status(cmp, "2026-11-23", "A") == wc.STATUS_NO_SNAPSHOT
    assert _status(cmp, "2026-11-24", "C") == wc.STATUS_UNRECOMMENDED           # held something nobody recommended
    assert _status(cmp, "2026-11-26", "E") == wc.STATUS_UNRECOMMENDED
    s = wc.adherence_summary(cmp)
    assert s["n_judged"] == 4 and s["n_followed"] == 3 and s["n_no_snapshot"] == 1 and s["n_unrecommended"] >= 2


def test_compare_wrong_direction_is_not_followed_and_no_snapshots_at_all():
    snaps = _snaps([("2026-11-23", {"A": 100.0}), ("2026-11-24", {"A": 150.0})])
    assert _status(wc.compare(_recs([("2026-11-24", "A", 50, "sell")]), snaps), "2026-11-24", "A") == wc.STATUS_NO   # bought instead
    none = wc.compare(_recs([("2026-11-24", "A", 50, "buy")]), None)
    assert list(none["Status"]) == [wc.STATUS_NO_SNAPSHOT]


def test_compare_module_stays_pure():
    src = (REPO / "src" / "dashboard" / "wikifolio_compare.py").read_text()
    imports = [l for l in src.splitlines() if l.startswith(("import ", "from "))]
    assert not any("streamlit" in l or "src.pipeline" in l for l in imports), imports


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn(); print(f"PASS {name}")
        except Exception as e:
            failed += 1; print(f"FAIL {name}: {e!r}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
