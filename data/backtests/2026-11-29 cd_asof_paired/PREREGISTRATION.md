# Paired old-vs-as-of c/d predictor test — pre-registration (2026-11-29, before any run)

**Question.** Does training/evaluating c1, c2, d1, d2, d3 on the as-of daily-close definition
(`cd_price_definition='asof_daily_close'`, #65) predict direction better than on the production definition
(`'interpolated_intraday'`)? #65 only showed more samples; #71/#73 ran as-of alone. Plan: `docs/CD_ASOF_FLIP_PLAN.md`.
Authorised by trading-chief on conditions: read-only on live data and `data/saved_models`, outputs only under
`data/research_models/2026-11-29_cd_asof_paired/` in the agent-01 worktree, `nice`, no job started 15:35-17:45 on weekdays.

**Arms** (config = production's resolved config read from the live checkpoint: `returns`, dropout 0, 3x64, preset RW/FH;
harness = `evaluation.walk_forward_validate`, selection `nested` (ADR-0005), 200 epochs, patience 10, fresh init per fold):
- **O** old definition, production as it runs: c price-only; d with volume (`use_volume_feature=True`, `d_interp_volume`, old definition).
- **N** as-of definition, price-only, full history (1988+). This is what #71's rule selected for d; c is price-only anyway.
- **NV** (d only, secondary) as-of with volume, 1999-11+ (arm C of #71).

Presets c1, c2, d1, d2, d3 x seeds 0, 1, 2. Runs: O 15, N 15, NV 9 = 39. n_configs_evaluated = 3 (O, N, NV).

**Folds (identical in all arms).** c: 8 folds x 182-day validation windows; d: 5 folds x 365-day windows, anchored at the common end.
Both series of a pair are first truncated to the same final timestamp T (c: latest timestamp present in both; d: latest row of each
series at or before min(both ends), which can differ by up to 6 days because the weekly grids differ). The analysis asserts per fold that
`val_start`/`val_end` of the arms agree within 1 day (c) / 7 days (d); a run set that fails this is invalid, not "negative".

**Metric.** Per-fold `dir_auc`, averaged over the 3 seeds -> paired fold-level difference `N - O` (unit = preset x fold: 16 c units +
15 d units = 31). 95% CI by bootstrap over units (20k, seed 0). Computed pooled and per category (c: 16 units, d: 15 units).
Also reported, not decisive: `NV - O` (d), `N - NV` (d), per preset, collapse counts, `pred_std_ratio`.

**Decision rule (fixed in advance).**
1. *Interpretability.* A category's AUC comparison is interpreted only if collapse (`collapsed` flag) is <= 25% of folds in BOTH arms
   (#71 rule 4). Otherwise it is reported descriptively and counts as "no evidence of benefit".
2. *Flip is recommended only if* in at least one interpretable category the mean `N - O` is > 0 with the 95% CI lower bound > 0,
   AND no category has a CI upper bound < 0, AND N's collapse rate in that category is <= O's.
3. *Otherwise: no flip.* The production definition stays and the flip question is closed until new evidence (an equal result is not
   a reason to take the risks listed in the plan).
4. Whatever the outcome, flipping production needs the reviewer and trading-chief; this test does not change production.

**Stated in advance.** Fold AUCs are very noisy (#63: SE ~0.08 per fold for d); units are not independent (presets share folds and the
market), so the CI is optimistic. A null result means "not resolvable at this n", and under rule 3 it is still "no flip".
c-type collapse was 43-58% of folds in #73, so rule 1 will probably make c descriptive; the test is then decided by d alone.
Cost estimate: ~3-5 h CPU in total, 2 workers at nice 19, outside the production window.
