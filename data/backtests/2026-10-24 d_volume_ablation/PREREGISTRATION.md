# d-preset volume ablation on the as-of daily-close series — pre-registration (2026-10-24, before any run)

**Question.** Under `cd_price_definition='asof_daily_close'` the d presets can train on price from
1988 (2,009 weekly samples for d1) or on price+volume from 1999-11 (1,391; yfinance volume is 0
before ~2000). Keep the volume feature, or drop it for the longer history?

**Arms** (everything else = production's resolved d config, read from the live checkpoint:
`returns`, dropout 0, 3x64; same harness as #63, `evaluation.walk_forward_validate`, 200 epochs,
patience 10):
- **A** price-only, full history 1988+
- **B** price-only, 1999-11+ (B shares C's start, isolating the feature effect)
- **C** price+volume, 1999-11+ (volume = as-of yfinance daily exchange volume, cleaned)

Presets d1, d2, d3 × seeds 0-4 × 3 arms = 45 runs. Folds: 8 × 365-day validation windows anchored
at the series end. They are identical across arms, which is checked and asserted.
n_configs_evaluated = 3.

**Metric.** Per-fold `dir_auc`, averaged over seeds → fold-level paired differences pooled over the
3 presets (24 fold units). 95% CI by bootstrap over fold units (20k).

**Decision rule (fixed in advance).**
1. Volume effect = C − B. Keep the volume feature only if its CI excludes 0 on the positive side.
2. History effect = A − B (same feature set, 2.4x the history).
3. If (1) fails, d drops volume and trains price-only on A (the full history).
   If (1) passes, compare C vs A. Pick C only if C − A ≥ 0 (point estimate) — the extra history
   is free, the feature has to beat it.
4. Report collapse counts per arm (`collapsed` flag) alongside. If an arm collapses in >25% of
   folds, its AUC is not interpreted.

**Caveat stated in advance.** d's fold AUCs are very noisy (#63: 0.16-0.77 across folds, ~52
weekly val samples each → SE ≈ 0.08 per fold). A null result here means "not resolvable at this
n", not "volume is useless".
