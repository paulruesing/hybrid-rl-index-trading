"""R11 hotfix: the research block of predict_and_trade is isolated from the 1x recommendation. The behavioural test is
scripts/smoke_workflow.py check c7 (agent raises -> tagged message, 1x plan still sent), which needs the full workflow
import; this file pins the structure so the isolation cannot be undone silently. Run: python tests/test_research_guard.py"""
import ast
from pathlib import Path

SRC = (Path(__file__).resolve().parents[1] / "src" / "workflow.py").read_text()


def _func(name):
    return next(n for n in ast.parse(SRC).body if isinstance(n, ast.FunctionDef) and n.name == name)


def test_agent_and_env_step_live_only_in_the_research_function():
    pt = ast.get_source_segment(SRC, _func("predict_and_trade"))
    rs = ast.get_source_segment(SRC, _func("run_research_signal"))
    assert "agent.predict(" not in pt and "env.step(" not in pt
    assert "agent.predict(" in rs and "env.step(" in rs and "Forschungssignal" in rs


def test_research_call_is_inside_try_and_failure_is_tagged():
    fn = _func("predict_and_trade")
    tries = [n for n in ast.walk(fn) if isinstance(n, ast.Try)
             and any("run_research_signal" in ast.get_source_segment(SRC, b) for b in n.body)]
    assert tries, "run_research_signal() must be called inside try/except"
    handler = ast.get_source_segment(SRC, tries[0].handlers[0])
    assert "[RESEARCH SIGNAL FAILED]" in handler and "except Exception" in ast.get_source_segment(SRC, tries[0])


def test_plan_is_sent_before_the_research_block_runs():
    pt = ast.get_source_segment(SRC, _func("predict_and_trade"))
    assert pt.index("send_one_x_recommendation(") < pt.index("run_research_signal()")
    assert "one_x_long_plan(" in ast.get_source_segment(SRC, _func("send_one_x_recommendation"))
    # latest bar for the sizing, one bar earlier for the research step
    seg = pt[pt.index("production recommendation FIRST"):]
    assert seg.index("env.total_steps - 1") < seg.index("send_one_x_recommendation(") < seg.index("env.total_steps - 2") < seg.index("run_research_signal()")


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("ok", n)
