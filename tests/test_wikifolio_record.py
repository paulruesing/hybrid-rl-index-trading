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
from unittest import mock

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.pipeline import wikifolio_record as wr
from src.pipeline import web_interaction as wi
from src.dashboard import wikifolio_compare as wc

MON = datetime(2026, 11, 23)


# ---------------------------------------------------------------- writer
def test_append_writes_header_once_and_drops_zero_positions():
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "sub" / "wikifolio_snapshots.csv"
        wr.append_snapshot(p, 100.0, 1000.0, {"A": 5, "Z": 0}, {"A": 9.5, "Z": None}, now=MON.replace(hour=17, minute=35))
        wr.append_snapshot(p, 90.0, 990.0, {"A": 5}, {"A": 9.0}, now=MON.replace(day=24, hour=17, minute=35))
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
                               now=MON.replace(hour=17, minute=35))
        assert drv.quit_called and row["cash"] == 10.0 and len(pd.read_csv(p)) == 1


def test_scrape_failure_closes_browser_writes_nothing_and_propagates():
    drv = _Driver()

    def boom(d): raise RuntimeError("table not found")
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "s.csv"
        try:
            wr.take_snapshot(p, login=lambda: drv, scrape=boom, now=MON.replace(hour=17, minute=35))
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


def test_workflow_schedules_snapshot_after_the_chain_and_never_trades():
    src = (REPO / "src" / "workflow.py").read_text()
    m = re.search(r"snapshot_wikifolio: \[None, \[0, 1, 2, 3, 4\], (\d+), (\d+)\]", src)
    assert m and (int(m.group(1)), int(m.group(2))) == (17, 35)
    assert wr.snapshot_allowed(datetime(2026, 11, 23, 17, 35)) and not wr.snapshot_allowed(datetime(2026, 11, 23, 17, 29))
    w = re.search(r"snapshot_wikifolio: pd\.Timedelta\(hours=(\d+), minutes=(\d+)\)", src)
    end_min = 17 * 60 + 35 + int(w.group(1)) * 60 + int(w.group(2))
    assert w and end_min <= 23 * 60 + 59, "catch-up must end the same day (no midnight crossing)"
    assert "until 06:30" not in src and "21:30" not in src[src.index("def snapshot_wikifolio"):src.index("def log_trade_recommendations")]
    fn = next(n for n in _workflow_tree().body if isinstance(n, ast.FunctionDef) and n.name == "snapshot_wikifolio")
    body = ast.unparse(fn)
    assert "login_to_wikifolio" in body and "scrape_portfolio_holdings_from_wikifolio" in body
    assert "page_load_timeout_s=45" in body, "explicit 45 s page-load timeout"
    for forbidden in ("add_products_to_wikifolio", "safe_click", ".click(", "send_keys", "trade_implementor"):
        assert forbidden not in body, f"snapshot must be read-only, found {forbidden}"
    order = {n.name: n.lineno for n in _workflow_tree().body if isinstance(n, ast.FunctionDef)}
    sched = next(n.lineno for n in _workflow_tree().body if isinstance(n, ast.Assign)
                 and getattr(n.targets[0], "id", "") == "function_schedule")
    assert order["snapshot_wikifolio"] < sched


# ---------------------------------------------------------------- failure guard (no daily retries of a failing login)
def test_guard_stops_after_three_consecutive_failures_and_alerts_once():
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "state.json"
        g = wr.FailureGuard(p)
        assert not g.disabled
        assert [g.record_failure() for _ in range(3)] == [False, False, True]     # alert exactly on the 3rd
        assert wr.FailureGuard(p).disabled                                         # persisted across processes
        assert g.record_failure() is False                                         # no second alert
        p.unlink()
        assert not wr.FailureGuard(p).disabled                                     # delete the file to re-enable


def test_guard_success_resets_and_bad_state_file_fails_open():
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "state.json"
        g = wr.FailureGuard(p)
        g.record_failure(); g.record_failure(); g.record_success()
        assert wr.FailureGuard(p).failures == 0
        p.write_text("garbage")
        assert wr.FailureGuard(p).failures == 0


def test_workflow_uses_guard_before_login_and_resets_on_success():
    body = ast.unparse(next(n for n in _workflow_tree().body if isinstance(n, ast.FunctionDef) and n.name == "snapshot_wikifolio"))
    assert body.index("guard.disabled") < body.index("take_snapshot")
    assert "guard.record_failure()" in body and "guard.record_success()" in body and "raise" in body


# ---------------------------------------------------------------- login: driver closed on failure, explicit timeout
def test_login_quits_the_driver_when_it_fails_and_sets_the_timeout_first():
    drv = mock.MagicMock()
    drv.get.side_effect = RuntimeError("net down")
    with mock.patch.object(wi.webdriver, "Chrome", return_value=drv), mock.patch.object(wi, "Service"), \
         mock.patch.object(wi, "get_driver_options"):
        try:
            wi.login_to_wikifolio("u", "p", page_load_timeout_s=45)
            raise AssertionError("expected RuntimeError")
        except RuntimeError:
            pass
    drv.set_page_load_timeout.assert_called_once_with(45)
    drv.quit.assert_called_once()
    names = [c[0] for c in drv.method_calls]
    assert names.index("set_page_load_timeout") < names.index("get")


def test_login_default_sets_page_load_and_command_timeouts():
    drv = mock.MagicMock()
    drv.get.side_effect = RuntimeError("x")
    with mock.patch.object(wi.webdriver, "Chrome", return_value=drv), mock.patch.object(wi, "Service"), \
         mock.patch.object(wi, "get_driver_options"):
        try:
            wi.login_to_wikifolio("u", "p")
        except RuntimeError:
            pass
    drv.set_page_load_timeout.assert_called_once_with(45)        # defaults since 2026-12-08: never unbounded
    assert drv.command_executor.client_config.timeout == 60     # per-instance ClientConfig, not the deprecated class-wide set_timeout
    drv.quit.assert_called_once()


# ---------------------------------------------------------------- comparison
def _snaps(rows):   # rows: [(date str, {isin: shares})]
    return pd.DataFrame([{"snapshot_timestamp": f"{d} 17:35:00", "cash": 0.0, "value": 0.0,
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
    assert (s["n_full"], s["n_partial"], s["n_later"], s["n_not"]) == (1, 1, 1, 1)         # four separate counts
    assert "n_followed" not in s, "no single 'followed' figure"
    assert s["n_no_snapshot"] == 1 and s["n_unrecommended"] >= 2


def test_next_day_change_is_not_counted_twice():
    # Day1 rec buy 100 not done; Day2 rec buy 100 and the 100 shares arrive on day 2: same-day claim wins, day-1 rec stays "nicht"
    snaps = _snaps([("2026-11-23", {}), ("2026-11-24", {}), ("2026-11-25", {"A": 100.0})])
    cmp = wc.compare(_recs([("2026-11-24", "A", 100, "buy"), ("2026-11-25", "A", 100, "buy")]), snaps)
    assert _status(cmp, "2026-11-24", "A") == wc.STATUS_NO
    assert _status(cmp, "2026-11-25", "A") == wc.STATUS_FULL
    # and a "later" claim removes the change from "ohne Empfehlung": no leftover row for it
    cmp2 = wc.compare(_recs([("2026-11-24", "A", 100, "buy")]), snaps)
    assert _status(cmp2, "2026-11-24", "A") == wc.STATUS_LATER
    assert not (cmp2["Status"] == wc.STATUS_UNRECOMMENDED).any(), cmp2
    # one change cannot satisfy two earlier recommendations
    snaps3 = _snaps([("2026-11-23", {}), ("2026-11-24", {}), ("2026-11-25", {}), ("2026-11-26", {"A": 100.0})])
    cmp3 = wc.compare(_recs([("2026-11-24", "A", 100, "buy"), ("2026-11-25", "A", 100, "buy")]), snaps3)
    assert _status(cmp3, "2026-11-24", "A") == wc.STATUS_NO and _status(cmp3, "2026-11-25", "A") == wc.STATUS_LATER, cmp3


def test_small_next_day_change_is_not_lost():
    # buy 100 recommended on the 24th; only +30 arrives on the 25th (< 50%): stays "nicht umgesetzt" and the +30 is reported
    snaps = _snaps([("2026-11-23", {}), ("2026-11-24", {}), ("2026-11-25", {"A": 30.0})])
    cmp = wc.compare(_recs([("2026-11-24", "A", 100, "buy")]), snaps)
    assert _status(cmp, "2026-11-24", "A") == wc.STATUS_NO
    left = cmp[cmp["Status"] == wc.STATUS_UNRECOMMENDED]
    assert len(left) == 1 and left.iloc[0]["ISIN"] == "A" and left.iloc[0]["Veränderung"] == 30.0 and left.iloc[0]["Tag"] == pd.Timestamp("2026-11-25"), cmp
    # at exactly 50% it IS "später" and nothing is left over; a sell recommendation behaves the same way
    snaps2 = _snaps([("2026-11-23", {"A": 100.0}), ("2026-11-24", {"A": 100.0}), ("2026-11-25", {"A": 50.0})])
    cmp2 = wc.compare(_recs([("2026-11-24", "A", 100, "sell")]), snaps2)
    assert _status(cmp2, "2026-11-24", "A") == wc.STATUS_LATER and not (cmp2["Status"] == wc.STATUS_UNRECOMMENDED).any(), cmp2
    snaps3 = _snaps([("2026-11-23", {"A": 100.0}), ("2026-11-24", {"A": 100.0}), ("2026-11-25", {"A": 80.0})])
    cmp3 = wc.compare(_recs([("2026-11-24", "A", 100, "sell")]), snaps3)
    assert _status(cmp3, "2026-11-24", "A") == wc.STATUS_NO and cmp3[cmp3["Status"] == wc.STATUS_UNRECOMMENDED].iloc[0]["Veränderung"] == -20.0


def test_previous_snapshot_must_be_the_prior_trading_day():
    # Monday and Wednesday snapshots, Tuesday missing: the Wednesday change spans two days -> cannot be judged
    snaps = _snaps([("2026-11-23", {}), ("2026-11-25", {"A": 100.0})])
    cmp = wc.compare(_recs([("2026-11-25", "A", 100, "buy")]), snaps)
    assert _status(cmp, "2026-11-25", "A") == wc.STATUS_NO_SNAPSHOT
    assert not (cmp["Status"] == wc.STATUS_UNRECOMMENDED).any()
    # Friday -> Monday is consecutive trading days and is judged
    snaps2 = _snaps([("2026-11-27", {}), ("2026-11-30", {"A": 100.0})])
    assert _status(wc.compare(_recs([("2026-11-30", "A", 100, "buy")]), snaps2), "2026-11-30", "A") == wc.STATUS_FULL


def test_same_day_duplicate_recommendations_take_the_last_not_the_sum():
    snaps = _snaps([("2026-11-23", {}), ("2026-11-24", {"A": 100.0})])
    recs = pd.DataFrame([{"timestamp": pd.Timestamp(f"2026-11-24 {h}"), "isin": "A", "amount": 100.0, "action": "buy"}
                         for h in ("16:59:00", "17:20:00")])
    cmp = wc.compare(recs, snaps)
    assert len(cmp[cmp["ISIN"] == "A"]) == 1 and cmp.iloc[0]["Empfohlen"].endswith(" 100")   # not 200
    assert cmp.iloc[0]["Status"] == wc.STATUS_FULL
    last_wins = pd.DataFrame([{"timestamp": pd.Timestamp("2026-11-24 16:59:00"), "isin": "A", "amount": 100.0, "action": "buy"},
                              {"timestamp": pd.Timestamp("2026-11-24 17:20:00"), "isin": "A", "amount": 400.0, "action": "buy"}])
    assert wc.compare(last_wins, snaps).iloc[0]["Status"] == wc.STATUS_PARTIAL           # judged against the LAST (400)


def test_caption_states_the_limits_and_page_has_no_single_followed_number():
    page = (REPO / "src" / "dashboard" / "pages" / "performance.py").read_text()
    # implicit string concatenation splits sentences across source lines: compare against the real string constants
    text = " ".join(n.value for n in ast.walk(ast.parse(page)) if isinstance(n, ast.Constant) and isinstance(n.value, str))
    assert "Knock-out" in text and "kein Verkauf" in text                                          # (e) KO/expiry is not a sale
    assert "Gleiche Richtung in anderer ISIN zählt nicht als gefolgt" in text                       # (f)
    assert "beurteilbaren Empfehlungen wurden" not in text and "n_followed" not in page
    card = page[page.index("3b. recommended vs actually held"):page.index("# ------------------------------------------------------------------ 4.")]
    for k in ("n_full", "n_partial", "n_later", "n_not"):
        assert k in card


def test_compare_wrong_direction_is_not_followed_and_no_snapshots_at_all():
    snaps = _snaps([("2026-11-23", {"A": 100.0}), ("2026-11-24", {"A": 150.0})])
    cmp = wc.compare(_recs([("2026-11-24", "A", 50, "sell")]), snaps)                       # he BOUGHT 50 instead
    rec_row = cmp[cmp["Empfohlen"] != "–"].iloc[0]
    assert rec_row["Status"] == wc.STATUS_NO and rec_row["Veränderung"] == 0.0
    extra = cmp[cmp["Status"] == wc.STATUS_UNRECOMMENDED].iloc[0]                           # and the purchase is reported
    assert extra["ISIN"] == "A" and extra["Veränderung"] == 50.0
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
