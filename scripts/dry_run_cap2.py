"""
Dry run of the live env step's sizing with the production exposure cap (FINDINGS_LEDGER.md #74, cap 2.0), on the
latest portfolio snapshot. Sending is impossible by construction: it uses the exposure-cap test fixture's
in-memory env and a recording callback, no chatbot, no network, no live data.

What it answers: with the cash/holdings of the newest row of data/prediction_tracking/portfolio_snapshots.csv, does
ANY action in the agent's action space produce trim-sells (sells the agent didn't ask for) at the first step, and
what would a drifted position look like? What it does NOT cover: real certificate prices/leverages (the fixture has
three synthetic legs), the predictor/agent decision itself, or today's real wikifolio holdings (unknown: the snapshot
is only as fresh as the last successful predict_and_trade).

Run: python scripts/dry_run_cap2.py [path-to-snapshots.csv]
"""
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
spec = importlib.util.spec_from_file_location("cap_fx", REPO / "tests" / "test_env_exposure_cap.py")
fx = importlib.util.module_from_spec(spec); spec.loader.exec_module(fx)


def latest_snapshot(path: Path) -> dict:
    row = pd.read_csv(path, header=None if "cash" not in open(path).readline() else 0).iloc[-1]
    return {"timestamp": row.iloc[0], "cash": float(row.iloc[1]), "value": float(row.iloc[2]),
            "holdings": json.loads(row.iloc[3]) if isinstance(row.iloc[3], str) else {}}


def run(snapshot: dict, cap: float = 2.0):
    results = []
    probe = fx._env(cap=cap, cash=snapshot["cash"])
    for label in probe.action_enum_dict.values():
        env = fx._env(cap=cap, cash=snapshot["cash"])
        orders = []
        # first live step: trim check (what step() runs before the action), then the action itself
        for direction in ("long", "short"):
            env._trim_direction_exposure(direction, lambda **kw: orders.append(("TRIM", kw)))
        env.take_action(fx._action(env, label), trade_implementation_callback=lambda **kw: orders.append(("ACT", kw)))
        results.append((label, orders, env.direction_exposure("long"), env.direction_exposure("short")))
    return results


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "data" / "prediction_tracking" / "portfolio_snapshots.csv"
    snap = latest_snapshot(path)
    print(f"snapshot {snap['timestamp']}: cash={snap['cash']:.2f} value={snap['value']:.2f} holdings={snap['holdings']}")
    res = run(snap)
    trims = [(l, o) for l, orders, *_ in res for o in orders if o[0] == "TRIM"]
    print(f"actions evaluated: {len(res)}; actions producing TRIM sells at the first step: "
          f"{len({l for l, _ in trims})}; max exposure after any single action: "
          f"long {max(r[2] for r in res):.2f}, short {max(r[3] for r in res):.2f} (cap 2.0)")
    # what trims look like once a position has drifted past cap*1.25 (cap 2 -> trims above 2.5x):
    env = fx._env(cap=2.0, cash=snap["cash"])
    env.shares_per_product["L45"] = snap["cash"] * 3.0 / (4.5 * 100)   # 3.0x long exposure from drift
    env.cash = snap["cash"] - env.shares_per_product["L45"] * 100
    orders = []
    env._trim_direction_exposure("long", lambda **kw: orders.append(kw))
    print(f"drifted long position at 3.0x exposure -> trims: {orders}; exposure after: {env.direction_exposure('long'):.2f}")
    return 1 if trims else 0


if __name__ == "__main__":
    sys.exit(main())
