# Long-history agent benchmark: result under nested checkpoint selection (2026-10-25)

**Headline.**
- **Ruin:** the production agent, as configured, RUINS in 4 of 4 seed×segment runs. The cause is the env's sizing, not the signal:
  - each Buy pyramids another 50% of remaining cash;
  - positions are never rebalanced;
  - the KO products' leverage drifts upward as the barrier nears, reaching 193×.
- **Timing:** the primary timing test (A vs D3/D5) is null, and the point estimates are negative in all 4 cells.
- **Live impact:** none. Paul executed 0 of the 17 live recommendations.
- **Next step:** trading-chief owns the sizing fix, an opt-in exposure-targeting mode that is OFF by default. It will be tested on these nested replays.

Pre-registration: `PREREGISTRATION.md`, which includes amendment 2. Amendment 2 changed only how checkpoints are selected, after the #72 leak (`LEAK.md`).
- Scored outputs are in `results_nested/` (`RESULTS.txt`, `analysis.json`).
- The leaked first scoring stays in `results/` for the record. It is **void**.

## Verification of what ran
- All 14 nested walk-forwards (b1, b2, c1, c2, d1, d2, d3 × seeds 0/1) completed every fold. Each used `input_representation='returns'`, `dropout=0.0`, no volume and the preset RW/FH. Each one's `meta['nested_selection']` has an entry for every fold.
- The leak is gone (`results_nested/LEAK_DIAGNOSTIC_nested.txt`):
  - correlation of the fold-mean prediction with that fold's own mean target: c 0.01 to 0.11, d -0.19 to 0.07, b -0.49 to 0.27 (16 folds, noisy). Under the leak, d was 0.83 to 0.94;
  - pooled IC: -0.04 to +0.06.
- The lookup lag is 0 sessions for every preset (`resolved_config.json`).

## Collapsed folds (pred_std_ratio < 0.1), nested selection vs the leaked run, seed 0 / seed 1
| preset | nested | leaked |
|---|---|---|
| b1 (of 16) | 15 / 13 | 16 / 13 |
| b2 (of 16) | 15 / 14 | 14 / 13 |
| c1 (of 63) | 58 / 56 | 54 / 56 |
| c2 (of 63) | 43 / 42 | 40 / 42 |
| d1 (of 32) | 24 / 22 | 24 / 27 |
| d2 (of 32) | 23 / 21 | 23 / 18 |
| d3 (of 32) | 20 / 22 | 21 / 18 |

Collapse is genuine and not an artefact of the leak.

Collapse inside arm A's ensemble, as the share of the 5 presets collapsed at each step:

| | L seed 0 | L seed 1 | S seed 0 | S seed 1 |
|---|---|---|---|---|
| mean share collapsed | 0.76 | 0.74 | 0.69 | 0.69 |
| steps with all 5 collapsed | 0.37 | 0.28 | 0.17 | 0.18 |

## Primary verdicts
Setting: lowhigh KO, 2.5% financing. The ΔSharpe CIs are paired circular block bootstraps with 3-month blocks. "Established" requires the CI to exclude 0 in both seeds.

| | Sharpe A (s0 / s1) | ΔSharpe A − D3 (const exposure) | ΔSharpe A − D5 (vol target) | verdict vs D3/D5 |
|---|---|---|---|---|
| **L** 1996-01..2026-08 | 0.09 / −0.22 (B&H 0.36) | −0.15 [−0.54, +0.26] / −0.32 [−0.67, +0.09] | −0.20 [−0.58, +0.21] / −0.51 [−0.87, −0.07] | not established |
| **S** 2020-11..2026-07 | 0.00 / −0.32 (B&H 0.78) | −0.75 [−1.65, +0.04] / −0.71 [−1.49, +0.17] | −0.65 [−1.53, +0.15] / −0.79 [−1.59, +0.18] | not established |

- **Primary timing test (A vs D3/D5):** null, with negative point estimates in all four cells. Read it as **production as it runs today has no timing value.** It is not a verdict on the mechanism, because the input signal is collapsed in about 70-75% of preset-steps; see the #26 lesson.
- **Other comparisons:**
  - A vs buy-and-hold, MA and D4: not established in L.
  - In S, A − D4 is **established negative**.
  - Arms B (all 7 equal) and C (all 7 min-var), S only: not established against any baseline.
- **Sensitivities** (close KO; financing 0%, 2% and 4%) change no verdict.

## Ruin: the operative finding
Arm A loses more than 99% of its equity in **all four** primary runs. B also does in S seed 0.

| run | peak (× start) | below 1% of start |
|---|---|---|
| L seed 0 | 16.4× on 2000-03-07 | 2001-09-17 |
| L seed 1 | 8.0× | 2001-09-20 |
| S seed 0 | 2.0× | 2022-03-07 |
| S seed 1 | 1.5× | 2022-03-07 |

**Mechanism.** It is the env's sizing rule, not a bug.
1. A picks a top tier (4-5×) on 92% of steps.
2. Each Buy invests 50% of the remaining cash, and nothing is ever rebalanced. A few consecutive Buys therefore leave it almost fully invested in 4-5× longs.
3. In a drawdown the products' leverage rises toward the barrier, so exposure goes 5× → 23× → 193× (2001-09-14). A KO then wipes the account.
4. The step returns are consistent with this. On 9/11 the step return was −0.69, which is 7.4× exposure times the −9.7% DAX move. KO is absorbing.

**Consequences for reading the table.**
- After ruin the monthly returns are exactly 0. The 2014-end sub-period Sharpe is therefore −inf, and the full-period Sharpe and bootstrap understate how bad A is.
- D3 and D5 are matched, as pre-registered, to A's whole-period mean exposure and monthly volatility. Those figures include the dead post-ruin years (L D3 E = 0.51 / 0.33), so D3 and D5 are easier benchmarks than A's live exposure would imply. I did not re-match them post hoc.

## Exposure distribution (primary, L s0 / s1 / S s0 / S s1)
| arm | median | mean | max | min |
|---|---|---|---|---|
| A | 0 / 0 / 0 / 0 | 0.51 / 0.33 / 0.83 / 0.30 | 193 / 41 / 23.5 / 23.4 | −4.7 / −8.7 / −4.6 / −5.7 |
| D3 | constant = A's mean | | | |
| D5 | 1.74 / 1.95 / 5.00 / 3.94 | 1.86 / 2.08 / 4.67 / 3.76 | 5 (cap) | |

## Descriptive (NOT pre-registered)
Months with at most 2 of 5 presets collapsed: L n = 64 / 44, S n = 16 / 6. In those months A's Sharpe sits below D3, D5 and B&H in every cell. With these sample sizes the comparison is uninformative.

## Implications
- The #63 verdict ("edge not established") now holds on 30 years of data under a leak-free harness.
- The binding problem is not the signal alone. Under the current sizing rule, an agent that sits in the top tier is ruin-prone on any long horizon. This is a property of `rl_environments.py`/agent sizing, which trading-chief owns. It is flagged, not changed.
- Collapse (58-92% of folds for c/d) remains the top predictor blocker.
- The c/d switch to the as-of 1987+ daily series is **not** licensed by this benchmark. No arm shows timing value, so no comparison can favour the switch.
