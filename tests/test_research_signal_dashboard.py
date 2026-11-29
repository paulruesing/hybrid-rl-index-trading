"""ADR-0016: dashboard reads research_signal_log.csv; Heute page renders the 'Forschungssignal' card. Run: python tests/test_research_signal_dashboard.py"""
import sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dashboard import data_access as da


def test_load_research_signal_parses_timestamp_and_action():
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "research_signal_log.csv"
        f.write_text("signal_timestamp,agent_action,avg_potential_pct,simulated_trades\n"
                     "2026-11-27 16_59_20,Buy long 4.0x - 5.0x,3.43,[]\n")
        da.RESEARCH_SIGNAL_CSV = f
        r = da.load_research_signal.__wrapped__() if hasattr(da.load_research_signal, "__wrapped__") else da.load_research_signal()
        assert r.ok and r.data.iloc[-1]["agent_action"] == "Buy long 4.0x - 5.0x" and str(r.data.iloc[-1]["timestamp"]).startswith("2026-11-27 16:59")


def test_heute_page_mentions_forschungssignal():
    src = (Path(__file__).resolve().parents[1] / "src" / "dashboard" / "pages" / "heute.py").read_text()
    assert "Forschungssignal" in src and "ADR-0016" in src


def test_load_production_plan_and_heute_uses_it_not_trade_log():
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "production_plan_log.csv"
        f.write_text("plan_timestamp,strategy,status,target_isin,leverage,exposure,balance,target_shares,trades_json,note\n"
                     "2026-11-27 16_59_20,1x long (ADR-0016 B),hold,DE000X,1.2,1.0,10000,800,[],already there\n")
        da.PRODUCTION_PLAN_CSV = f
        r = da.load_production_plan.__wrapped__() if hasattr(da.load_production_plan, "__wrapped__") else da.load_production_plan()
        assert r.ok and r.data.iloc[-1]["status"] == "hold" and r.data.iloc[-1]["strategy"].startswith("1x long")
    src = (Path(__file__).resolve().parents[1] / "src" / "dashboard" / "pages" / "heute.py").read_text()
    section = src[src.index("2. recommendation"):src.index("2b. research signal")]
    assert "load_production_plan" in section and "load_trade_log" not in section


def test_heute_renders_no_data_plan_with_its_reason():
    from streamlit.testing.v1 import AppTest
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "production_plan_log.csv"
        today = __import__("datetime").datetime.now().strftime("%Y-%m-%d %H_%M_%S")
        f.write_text("plan_timestamp,strategy,status,target_isin,leverage,exposure,balance,target_shares,trades_json,note\n"
                     f"{today},1x long (ADR-0016 B),no_data,,,,,0.0,[],No 1x recommendation today: wikifolio cash/holdings could not be fetched\n")
        da.PRODUCTION_PLAN_CSV = f
        try: da.load_production_plan.clear()
        except Exception: pass
        at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "src" / "dashboard" / "pages" / "heute.py"), default_timeout=120).run()
        html = " ".join(str(m.value) for m in at.markdown)
        assert not at.exception, [str(e.value)[:150] for e in at.exception]
        assert "Keine Daten" in html and "could not be fetched" in html and "Keine Trades nötig" not in html
        assert "Keine Empfehlung" in html and "▲ LONG" not in html


def test_telegram_headline_has_no_long_header_for_no_recommendation_statuses():
    from src.pipeline.production_sizing import recommendation_message, no_data_plan
    for plan in (no_data_plan("x failed"), dict(status="no_product", note="No long product"), dict(status="no_price", note="no price")):
        m = recommendation_message("DEVELOPMENT", plan)
        assert m.startswith("[DEVELOPMENT] Keine Empfehlung.") and plan["note"] in m and "1x long" not in m and "LONG" not in m
    m = recommendation_message("DEVELOPMENT", dict(status="hold", note="1x long via X"))
    assert "Recommendation: 1x long (ADR-0016 B)" in m

if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("ok", n)
