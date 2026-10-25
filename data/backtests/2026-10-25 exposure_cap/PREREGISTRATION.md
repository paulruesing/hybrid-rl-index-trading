# Pre-registration — exposure cap on the production agent (follow-up to #73)

Written 2026-10-25 **before any capped run exists**. The legacy (uncapped) results in
`../2026-10-24 long_history_agent_benchmark/results_nested/` have been seen; that is why this test exists.
None of the parameters below were tuned on capped results.

## Question

#73: the production agent ruins in 4/4 seed×segment cells. Each Buy invests 50% of balance, positions pyramid,
nothing is rebalanced, and KO leverage drift pushes exposure to 23-193x before a knock-out wipes the book.
Does the opt-in per-direction exposure cap (`RLTradingEnv(max_direction_exposure=..., exposure_trim_tolerance=0.25)`,
`tests/test_env_exposure_cap.py`) remove the ruin? And with sizing equalised, does the agent's timing add
anything over a constant top-tier long under the **same** cap?

This is a **risk-control** test. It cannot establish an edge. The upstream signal is known-degenerate: under
nested selection 56-89% of folds collapse (#72/#73). A null on timing is therefore "production as configured has
no timing value", not evidence about the timing mechanism (CLAUDE.md degenerate-signal rule).

## Fixed inputs (unchanged from the #73 benchmark, ed21eb6 + amendment 2 ced85d1)

- Nested-selection walk-forward replays in `data/research_models/2026-10-24_long_history_benchmark/nested_control/`, both seeds.
- Segments L (daily, scored 1996-01..last full month) and S (hourly, 2020-11..2026-07).
- Product generation, barrier modes, financing, thresholds, `ENV_KW` (incl. `trading_quantity_per_leverage_factor=2.5`).
- Scorer `analyse_lh.py` conventions: month-end-to-month-end equity, rf 2.78%, 3-month block bootstrap, signed exposure per step with KO'd legs = 0.

## Arms (env-based, same `backtest_lh.py --nested` machinery, new flag `--cap X`)

| arm | agent | cap |
|---|---|---|
| A_cap | production MultiProductAgent, equal weights, c1 c2 d1 d2 d3 (S: also B/C as in #73) | X |
| D4_cap | always "Buy long 4.0x - 5.0x" | X |
| D1 | always "Buy long 1.0x - 2.0x", uncapped (buy & hold reference) | none |

`X = 2.0` is **primary**; it is about the legacy env's average realised exposure (~2.09x), i.e. the risk the
system was apparently designed to take. Sensitivities are `X = 1.0` and `X = 3.0`. Trim tolerance is fixed at 0.25.
The primary setting is lowhigh barrier with 2.5% financing; `X = 2.0` also runs the four #73 sensitivity settings.
D3/D5 (analytic) are re-matched to **A_cap's** realised exposure/vol by the existing scorer convention.

## Primary outcomes and decision rules

1. **Safety (primary):** the ruin count (equity < 1% of start at any step) of A_cap, X = 2.0, over the 4 seed×segment
   cells at the primary setting. **Pass = 0/4.** Max drawdown, its date and the worst-month return are reported
   next to legacy A.
2. **Timing (primary comparison, expected null):** ΔSharpe A_cap − D4_cap (identical sizing mechanics), paired
   3-month block bootstrap, per cell. Report D3/D5 too; same verdict vocabulary as #73.
3. **Decision:** if (1) passes and A_cap's max drawdown is below legacy A's in every cell, I recommend the user
   adopt `max_direction_exposure=2.0` in `src/workflow.py` as risk control. That change needs the user's OK.
   It is a safety change, not an edge claim. If (1) fails at X = 2.0, nothing ships and the failing mechanism is
   written up (e.g. single-step gap through the barrier).
   - (2) does not gate adoption. If A_cap < D4_cap is established, that is recorded as "agent timing destroys
     value even at equal risk".

## Not pre-registered (descriptive only, if reported)

Cap values other than 1/2/3, months with ≤2 of 5 members collapsed, and per-crisis tables.
