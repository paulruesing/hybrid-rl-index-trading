# Exposure-cap test: results (2026-10-25)

Pre-registration: `PREREGISTRATION.md` (81d8102, trading-chief), committed before any capped run.
- **Runs:** `backtest_lh.py --nested --cap X`. A, B, C and D4 are capped; D1 and D2 (MA) are uncapped.
- **Scoring:** the unchanged #73 scorer, run on each `results_cap{X}/`, plus `scripts/analyse_cap.py` → `CAP_RESULTS.txt`, `cap_analysis.json`.
- **Grid:** 28 cells.
  - Cap 2: all 5 settings × 2 segments × 2 seeds.
  - Caps 1 and 3: the primary setting only.
- **Configs verified:** each `resolved_config.json` records the cap per arm and is asserted by both scripts.

## Headline
- **Safety (primary): PASS.** A_cap at cap 2 ruins in **0/4** cells, against 4/4 for legacy A. A_cap's max drawdown is below legacy A's in every cell. **No ruin in any of the 28 cells**, at any cap, setting or arm.
- **But the drawdowns over 30 years are still near-total.** In L at cap 2, A_cap's max drawdown is **−93.6% / −95.6%**: from the 2000-03 peak to a trough on 2023-10-27, so it is still below its 2000 peak 23 years later. At cap 3 it is −99.3% / −99.8%, at cap 1 −83.5% / −88.4%. D4_cap at cap 2 also falls 93% (2000-03 to 2003-03), but recovers to 21× its start.
  - Removing ruin is not the same as making the agent safe to run. "maxDD below legacy" is a weak bar when legacy is −100%.
  - The pre-registered rule is met. Whether a −94% drawdown is acceptable risk control is Paul's call, not something this test settles.
- **Timing (primary comparison):** A_cap − D4_cap, same sizing mechanics.
  - **L:** −0.26 [−0.65, +0.13] / −0.32 [−0.71, +0.08]. Not established.
  - **S:** −0.77 [−1.55, −0.23] / −0.80 [−1.37, −0.39]. **ESTABLISHED NEGATIVE.** In the pre-registered wording: **agent timing destroys value even at equal risk** (S, 2020-11..2026-07).
  - A_cap − D3 is also established negative in S; A_cap − D5 is not established in either segment.
  - S arm B − D4 is established negative; C − D4 is not established.
  - Caps 1 and 3 point the same way. At cap 1 in L, A − D4 and A − D5 are established negative.

## Primary cells (cap 2, lowhigh KO, 2.5% financing)
| cell | A_cap Sharpe | D4_cap Sharpe | A_cap maxDD (peak → trough) | legacy A maxDD | A_cap worst month | A_cap mean / max exposure |
|---|---|---|---|---|---|---|
| L s0 | 0.13 | 0.39 | −0.936 (2000-03 → 2023-10) | −1.000 (ruin 2001-09-17) | −39% (2008-10) | 1.23 / 2.49 |
| L s1 | 0.07 | 0.39 | −0.956 (2000-03 → 2023-10) | −1.000 (ruin 2001-09-20) | −38% (2011-08) | 1.26 / 2.50 |
| S s0 | −0.01 | 0.76 | −0.649 | −0.999 (ruin 2022-03-07) | −26% (2022-06) | 0.91 / 2.50 |
| S s1 | −0.04 | 0.76 | −0.687 | −0.999 (ruin 2022-03-07) | −26% (2022-06) | 1.33 / 2.49 |

D3 and D5 are re-matched to A_cap's realised exposure and volatility (L D3 E = 1.23 / 1.26), following #73's convention.

## Cap check (realised exposure vs cap · 1.25 between trims)
- **Pre-trim exposure** is each direction's exposure as the env computes it at the start of a step, before that step's trim. In every primary cell it peaked at 2.53-2.79 against a 2.50 trigger. Post-action exposure never exceeds 2.50. No step had unknown (inf) leverage.
- **One exceedance in all 28 cells** (caps 1-3): cap 3, L seed 1, **2020-03-12**.
  - Long exposure went from 3.64 to **5.75** within one step, when the DAX fell **−12.2%** in a single session.
  - The legs' leverage drift outran the once-per-step trim. There was **no knock-out** that step; the next trim brought exposure back to 2.88.
  - This is the single-step gap the pre-registration asked about. It is reported, not fixed.
- **Knock-outs still occur under the cap:** 10 in L s0 and 12 in L s1 at cap 2. Single top-tier legs get knocked out (e.g. two on 2001-09-11 with long exposure 0.12). The cap bounds the loss rather than preventing KOs.
- **Full list:** every step above 1.5·cap and every KO step of a capped arm is in `CAP_RESULTS.txt`.

## Caveats
- The upstream signal is collapsed in about 70-75% of preset-steps (#73). The timing null and the S negative say production as configured has no timing value. They say nothing about the timing mechanism.
- D2 (MA) stays uncapped. Its rows in the `results_cap*/RESULTS.txt` tables are legacy-sized references, not capped comparisons.
- The trim runs once per step at the step close (16:00). Within-day moves are not trimmed, which is how the 2020-03-12 exceedance happened.
