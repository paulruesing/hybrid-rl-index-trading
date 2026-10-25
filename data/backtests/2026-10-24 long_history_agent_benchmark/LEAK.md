# Early-stopping label leak in `walk_forward_validate` (found 2026-10-24)

## What was seen
The pre-registered long-history benchmark (ed21eb6) was scored with `scripts/analyse_lh.py`, giving
`results/RESULTS.txt`.
- **Segment L:** arm A reached Sharpe 1.01/1.03 vs 0.36 for buy-and-hold, about +60%/yr over 1996-2026.
  2008-09 returned +320%/+1,296%. "ESTABLISHED +" came out against every baseline, including the matched-exposure D3
  and the matched-vol D5.
- **Segment S** (2020-11..2026-07): A reached 0.95/1.01, established only against MA. On the same window,
  #63 had A at 0.24/0.35 under the old price definition.

That result was not believed. Checks:
1. **IC.** The ensemble potential correlates +0.11 with the next-day DAX return (seeds 0/1). That is an
   implausible daily IC for an index. For c1/c2 it does not decay at the forecast horizon: it is still +0.04 to +0.06 at
   6-8 sessions out, beyond FH 3 and 5. A fold-level component is the signature.
2. **Fold-mean decomposition** (`scripts/leak_diagnostic.py` → `results/LEAK_DIAGNOSTIC.txt`):

   | preset | corr(fold-mean pred, fold's OWN mean target) s0/s1 | corr(fold-mean pred, PREVIOUS fold's mean target) s0/s1 |
   |---|---|---|
   | c1 | 0.64 / 0.73 | 0.11 / -0.05 |
   | c2 | 0.56 / 0.67 | 0.04 / 0.01 |
   | d1 | 0.94 / 0.88 | -0.08 / -0.15 |
   | d2 | 0.89 / 0.83 | -0.26 / -0.01 |
   | d3 | 0.83 / 0.87 | 0.01 / -0.04 |
   | b1 / b2 | 0.21-0.46 | -0.48..-0.30 |

   A model trained only on data before the fold cannot know the coming fold's drift at r ≈ 0.9. It does
   not track the previous fold's drift, which is the information it legitimately has.
3. **#63's walk-forwards show the same pattern** (`results/LEAK_DIAGNOSTIC_63.txt`): d 0.86-0.97,
   c 0.47-0.80, b 0.31-0.52.

## Mechanism
`walk_forward_validate` scores each fold on a validation block. Checkpoint selection runs on that same
block:
- `run_training` always restores the best-val-loss `state_dict` (`predictors.py` ~1910-1931);
- early stopping uses the block's val loss;
- the plateau LR scheduler steps on val loss.

`stitch_fold_predictions` then stitches exactly that block into the "OOS" series. For a near-collapsed
model, the epochs differ mainly in their output level. "Best val loss" then means "the constant that best
fits this window's drift": a per-fold directional bias chosen with the labels. The agent turns that into
4-5x short through 2001/2008 and long in bull years. The docstring calls this "mildly optimistic". It is
not mild.

## Scope
- **Affected:** every result scored on `walk_forward_validate` folds or on ReplayPredictors stitched from them.
  - #63 (agent benchmark): its "edge not established" **stands a fortiori**.
  - #71 (d-volume AUCs, inflated across all arms).
  - This benchmark's L/S results.
  - Older rows built on the Stage C / walk-forward harness:
    - #1 (collapse counts/PSR);
    - #6 (lambda_vol fold re-check);
    - #14 (its "drift-tracking" gain is this leak);
    - #17;
    - #18 (d3 dir_auc 0.636);
    - **#27, the "second independent gate pass", scored on these ReplayPredictor stand-ins.**
- **Not affected by this mechanism:** #25, which used the real deployed checkpoints.
- **Production:** live fine-tunes also select on their tail, but they then predict on later, unseen data.
  So the mechanism does not leak live. It does mean the skill and collapse estimates we used to judge
  production were optimistic.

## Control and fix
`scripts/wf_nested_control.py` is identical to `walk_forward_lh.py` except for checkpoint selection, which runs on an inner
slice:
- placed at the end of each fold's training data;
- the same length as the val window;
- separated by forecast_horizon samples so no targets overlap.

The scored window is never seen. Run on d1/d2/d3 seed0; results are appended below.

## Control result (d1/d2/d3 seed0, `results/LEAK_DIAGNOSTIC_nested_control.txt`)
| | leaked (val-block selection) | nested (inner-slice selection) |
|---|---|---|
| corr(fold-mean pred, own target) d1 / d2 / d3 | 0.94 / 0.89 / 0.83 | **-0.19 / 0.01 / 0.07** |
| pooled IC d1 / d2 / d3 | 0.22 / 0.24 / 0.32 | -0.03 / 0.04 / 0.06 |
| mean fold hit rate | 0.62-0.65 | 0.54-0.56 (≈ the up-share) |
| mean dir AUC | 0.53-0.55 | 0.49-0.52 |
| collapsed folds (of 32) | 24 / 23 / 21 | 24 / 23 / 20 |

- **The mechanism is proven.** Once the scored window is isolated, the fold-level drift fit disappears.
- **Collapse is not an artefact of the leak.** Rates are unchanged, so it stays the top blocker.
- **The apparent d skill was the leak.** Nested AUC is about 0.5.
- **Previous-fold correlation** under nested selection is +0.43 for d1/d2. That is expected and
  legitimate: the inner selection slice is the period just before the fold, so the chosen level tracks
  recent drift.

## Fix in the harness (2026-10-25)
`evaluation.walk_forward_validate` now defaults to `selection='nested'`, using the same inner-slice scheme as the control. The scheme is implemented in `_nested_selection_class`.
- `selection='same_window'` keeps the old, leaky behaviour, so earlier results can still be reproduced.
- `FoldResult.selection` records which scheme each fold used.
- Regression test: perturbing the scored window must leave a nested fold's trained weights bit-identical. Under `same_window`, the same perturbation changes them.
