# Insight & Action Log

**Purpose.** A single consolidated, chronological, two-column-scannable record of every finding,
decision, and open item ever produced across this project's research docs (`RESEARCH_ROADMAP.md`,
`FINDINGS_LEDGER.md`, `ARCHITECTURE_IMPROVEMENT_PROPOSAL.md`, `DIRECTION_SIGNAL_INVESTIGATION.md`,
`B1PRIME_VALIDATION_AND_B2_DESIGN.md`, `STAGE_B_VALIDATION_AGENDA.md`, `STAGE_C_WALK_FORWARD_AGENDA.md`,
`TRANSFORMER_DIRECTION_HEAD_AGENDA.md`, `TRANSFORMER_SANITY_ASSESSMENT.md`,
`VOLATILITY_AUXILIARY_HEAD_AGENDA.md`, `MULTI_FEATURE_VOLUME_AGENDA.md`, `PHASE1_IMPLEMENTATION_AGENDA.md`,
`PHASE2_IMPLEMENTATION_AGENDA.md`, `PHASE3_1_INTRADAY_DATA_AGENDA.md`, `AGENT_BENCHMARK_AGENDA.md`,
`SCRAPER_MIGRATION_AGENDA.md`, `DASHBOARD_AGENDA.md`).

Built 2026-07-26 by reading every doc in full (8 parallel extraction passes, ~9,100 lines of source
material) specifically to answer one question: **which past findings were measured under conditions
that a *later* fix changed, and were they ever re-checked?** `FINDINGS_LEDGER.md` already tracks
individual validated findings going forward; this doc adds the backward-looking, full-history pass
and the explicit staleness cross-referencing `FINDINGS_LEDGER.md` doesn't attempt.

**Columns.** *Insight* = what was found/decided, with numbers. *Action/Status* = adopted / rejected /
deferred / validated-not-adopted / open-question, plus why. **⚠ STALE** = this row's result was
measured under a condition a later fix changed, and (unless noted otherwise) **has not been
re-checked since**.

---

## 0. Read this first: the critical re-evaluation items

This is what the time-ordered pass in §2 actually surfaces. Ranked by how much it changes what you'd
trust.

### 0.1 The production predictor checkpoints have never received ANY of this project's fixes — confirmed by reading the actual files, not just the docs

**RESOLVED 2026-07-26, same day.** See `FINDINGS_LEDGER.md` #21. Fixing this surfaced an additional,
previously-unknown bug: `LSTMPredictor`/`TransformerPredictor`'s model-object setters restored
`dropout` from the loaded checkpoint but never restored `input_representation` — so simply deploying
`returns`-trained checkpoints, without this fix, would have silently corrupted inference (the
production path builds `LSTMPredictor` instances via `instantiate_predictor`, which never passes
`input_representation` explicitly). Fixed in `predictors.py`, verified via a full round-trip through
the real production reconstruction path, then all 7 presets retrained and deployed. Read on for the
original problem statement (kept for the historical record):

Every checkpoint in `data/saved_models/` (the directory `PredictorManager` recursively scans for
production) is dated **2026-07-05, 19:53–20:03** — one sitting, one day before the collapse diagnosis:

```
data/saved_models/lstm/b_hourly_data/2026-07-05 19_53_04 ... SR60 RW42 FH14 ... ValHR0.5385.pt
data/saved_models/lstm/b_hourly_data/2026-07-05 20_01_32 ... SR60 RW70 FH14 ... ValHR0.5387.pt
data/saved_models/lstm/c_daily_data/2026-07-05 20_01_56 ... SR840 RW15 FH3 ... ValHR0.5414.pt
data/saved_models/lstm/c_daily_data/2026-07-05 20_03_08 ... SR840 RW40 FH5 ... ValHR0.5543.pt
data/saved_models/lstm/d_weekly_data/2026-07-05 20_03_16 ... SR4200 RW16 FH2 ... ValHR0.5593.pt
data/saved_models/lstm/d_weekly_data/2026-07-05 20_03_23 ... SR4200 RW24 FH3 ... ValHR0.5603.pt
data/saved_models/lstm/d_weekly_data/2026-07-05 20_03_31 ... SR4200 RW48 FH6 ... ValHR0.6937.pt
```

These are exactly "the 7 honest checkpoints" referenced everywhere from 2026-07-22 onward. They
predate: the F1 bias-only-collapse diagnosis (2026-07-06), the `returns`/`dropout=0` representation
fix (2026-07-07/09), the P1 multi-step rollout-feedback fix (2026-07-16→18), and P2 seed-ensembling
(2026-07-16→18). **No checkpoint trained under any of those fixes has ever been deployed here.**

Worse: `LSTMPredictor`/`TransformerPredictor`'s own constructor defaults are still
`input_representation='ratio', dropout=0.3` (`predictors.py` L2091/L2099, L2340/L2350 — checked live,
2026-07-26), and `workflow.py`'s scheduled `fine_tune_predictors()` call (L476-493) passes no override
for either. Production fine-tuning warm-starts from whatever's currently in `SAVED_MODELS` (the
collapse-prone 07-05 checkpoints) and would keep training in the same collapse-prone representation
even fresh. **Every improvement this project has validated since 2026-07-06 exists only in scratch
benchmarks (`ReplayPredictor` stand-ins, ad hoc scripts) — none of it has ever reached the live system.**

**Action needed (not yet done, not currently anyone's assigned task):** retrain-and-deploy fresh
checkpoints with `input_representation='returns', dropout=0.0` into `SAVED_MODELS` via
`train_fresh_predictors`, and change `workflow.py`'s `fine_tune_predictors` call (or the class
defaults) so future scheduled fine-tuning doesn't silently regress back to `ratio`/`dropout=0.3`.

### 0.2 Confirmed example of the exact pattern you asked about: the patience-mechanism sweep

- **2026-07-22**: `weighting_scheme`/`signal_smoothing_halflife_days`/`min_holding_days` swept against
  the 7 pre-everything checkpoints' near-flat signal → **"zero effect"** (`FINDINGS_LEDGER.md` #11-12;
  weighting a constant by anything is still a constant).
- **2026-07-25**: the *identical* mechanism swept against a walk-forward-retrained ensemble using the
  `returns`/`dropout=0` fix (still just in a scratch benchmark, not deployed) → best config **Mean
  +2.16%, Sharpe 0.237**, beating the MA baseline on both axes for the first time in the whole
  investigation (`FINDINGS_LEDGER.md` #19).
- The 2026-07-22 "no effect" conclusion wasn't wrong given its inputs — it was measuring a mechanism
  against a signal that had no real variance to smooth or hold. It wasn't re-run until the signal was
  fixed, three days later, in-session, on the same day this ledger discipline was created.

### 0.3 Transformer's negative verdict is unconfirmed at the one config that matters — directly answers your "Transformer vielleicht doch besser?" question

**RESOLVED 2026-07-26.** See `FINDINGS_LEDGER.md` #23. Re-ran at the corrected `dropout=0.0` (3 seeds
each, c and d, same B2-winner geometries as the original confounded sanity check): **collapse got
worse, not better** — 6/6 runs fully collapsed (PSR 0.000002–0.000011, ~10,000× smaller than the
confounded run's own max of 0.067–0.124), Dir AUC at chance (~0.47–0.48 per category). Removing
dropout did not unlock hidden skill the way it did for the LSTM; dropout=0.3 appears to have been
acting as a beneficial regularizer, not the cause of collapse. **The Transformer's negative verdict is
now confirmed at the one previously-unconfirmed config axis — this closes the question, and the answer
is no, the Transformer does not deserve reconsideration on this basis.** Also notably expensive to
re-verify: a single run at this geometry took 720–1925s (12–32 min) vs. the LSTM's 5–57s for comparable
presets — the Transformer's fixed 256-hidden/6-layer/8-head architecture is not scaled down for these
small datasets, unlike the LSTM's 64/3 preset-matched sizing. Original problem statement, kept for the
record:

- `ARCHITECTURE_IMPROVEMENT_PROPOSAL.md` §0.3 (2026-07-14) states the Transformer shows "no
  seed-robust directional skill at any tested geometry" after a dropout-confound catch, 8-seed
  confirmation, and a geometry×dropout sweep — read by later docs as a closed, well-tested negative.
- But the *only* Transformer run in any doc that states its `input_representation`/`dropout`
  explicitly (`TRANSFORMER_SANITY_ASSESSMENT.md`, 2026-07-11/12) used an **unintended default
  `dropout=0.3`** — never passed, absent from the grid axes, sidecar, and CSV columns. The assessment
  doc's own bottom line: *"the sanity check as run cannot support 'the direction-head fix doesn't
  unlock the Transformer' — ran with 0.3 dropout through parameter omission, not decision."* A cheap
  `dropout=0.0` re-run was proposed (~6 runs, 2-3 min) and, per the extraction, **never executed.**
- Separately: every Transformer document (R3 audit, direction-head port, sanity check) is dated
  2026-07-11/12, **before** the P1 rollout-feedback fix (2026-07-16→18) — the same bug the LSTM had,
  confirmed present in the Transformer's decoder feedback too (`ARCHITECTURE_IMPROVEMENT_PROPOSAL.md`
  §2). The Transformer's own "no skill" verdict was never re-measured after that fix either.
- **Net: the Transformer negative verdict rests on a confounded run, at a pre-fix code state, and the
  cheap fix to re-check it was written down but never run.** This is worth doing before treating the
  Transformer as closed.

### 0.4 Volume-feature rejection measured on pre-P1-fix code

**RE-CHECKED 2026-07-26.** See `FINDINGS_LEDGER.md` #22. Result: **d's effect flipped from fragile
(+0.022±0.048, 2/5 seeds positive) to robust (+0.062±0.029, 5/5 seeds positive, effect/SE≈4.8)** — a
second confirmed instance of the exact pattern this whole audit was built to catch (alongside the
patience-mechanism sweep, §0.2). c's previous confident rejection (−0.051±0.028, 3/3 negative)
weakened to ambiguous (−0.017±0.028, 1/3 positive) — not resolved either way with only 3 seeds. d's
volume feature is now a real candidate for the next predictor-training iteration; not yet wired into
the checkpoints deployed in §0.1 (those were trained without it). Original problem statement, kept for
the record:

`MULTI_FEATURE_VOLUME_AGENDA.md`'s decisive experiment ran 2026-07-13 — three days *before* the P1
rollout-feedback fix (2026-07-16→18) — using the same buggy recursive-feedback path the doc itself
flags as a known, unfixed issue at the time ("every B2/Stage C `'returns'` model was trained under
this inconsistency," §1.2 item 6). Result: c rejected (−0.051±0.028 AUC), d fragile/not-adopted
(+0.022±0.048, 2/5 seeds wrong-signed). Both arms of this ablation used the buggy rollout. Not
re-tested since. Given d's result was already borderline, this is a plausible candidate for a cheap
re-check post-P1-fix, though lower priority than 0.1-0.3 above.

### 0.5 Already flagged and tracked in `FINDINGS_LEDGER.md`'s own open questions — both RESOLVED same day

- ~~P2 seed-ensembling never combined with the representation fix~~ **RESOLVED**: combined for d3,
  ensembled fold-mean Dir AUC 0.662 vs single-seed 0.593 (+0.069) — compounds positively
  (`FINDINGS_LEDGER.md` #28). Not yet wired into a deployed multi-seed predictor.
- ~~Whether a finer threshold/smoothing grid can close the attribution-arm patience-sweep's remaining
  Sharpe-margin gap~~ **RESOLVED**: yes — a 140-config finer grid found threshold `(0.004,0.012,0.03)`/
  halflife=20d/holding=5d clearing the gate on both mean and Sharpe (`FINDINGS_LEDGER.md` #27), the
  second independent gate pass the same day (after #25's real-checkpoint pass, tempered by #26's
  robustness check).

### 0.6 Confirmed NOT stale (checked live)

The F7 bug (`b_interp_prices` filtered by the wrong sampling-rate attribute, discovered
2026-07-06) **is fixed** in current code — `preprocessing.py` L349 now filters by
`self.b_sampling_rate_str`, the correct attribute. No action needed here.

### 0.7 A landmine, not yet triggered

`PHASE3_1_INTRADAY_DATA_AGENDA.md` §7.2's example code for the planned b1/b2 real-vs-synthetic-data
comparison sweep hardcodes `dropout=0.3, input_representation='ratio'` — the collapse-prone config —
despite being written 2026-07-21, twelve days after the representation fix was already validated. This
sweep has not been run yet (Phase 3.1 is still gated on months/years of intraday-archive accumulation
per its own §7.1 estimate), so nothing is corrupted yet — but if run as literally specified, it would
reproduce the exact mistake this whole log exists to catch. Fix the example before executing it.

---

## 1. Legend / how the codebase's fix chronology actually nests

Two structurally different "fixes" get referenced constantly and are easy to conflate:

- **P1 / rollout-feedback fix** (proposed 2026-07-14, merged 2026-07-16→18, commit `d20ef6e`) — a
  **code-level bug fix** (recursive multi-step rollout fed ratio-space predictions into returns-space
  input windows). Applies automatically to any training run using current code, regardless of config.
- **The representation/dropout fix** (`input_representation='returns', dropout=0.0` vs. the class
  default `'ratio'`/`0.3`) — a **config choice**, not a code fix. Never applied unless a caller
  explicitly passes both kwargs. Origin: hypothesized in `DIRECTION_SIGNAL_INVESTIGATION.md` F5
  (2026-07-06) → empirically confirmed in the B1′ sweep (`B1PRIME_VALIDATION_AND_B2_DESIGN.md`,
  2026-07-07) → re-confirmed at production preset geometries in the Stage C "attribution arm"
  (2026-07-09) → **lost for two weeks** → rediscovered and finally acted on 2026-07-25.

Any result computed before 2026-07-16 has NOT received the P1 fix. Any result using default
predictor kwargs (nearly everything except the deliberately-named "attribution"/B2-candidate/B1′
`'returns'` arms) has NOT received the representation fix. Both conditions still hold for
**production** as of today (§0.1).

---

## 2. Chronological master log

### Phase 1 — normalisation/split-leakage, checkpoint, batch-loss, gradient-clip fixes (pre-2026-07-05)

| Insight | Action/Status |
|---|---|
| Global `Normaliser` fit on the full series caused normalisation leakage; per-window ratio normalisation (each window ÷ its own last value) removes it. | adopted |
| Random shuffle split leaked ~97% of each validation window into training via overlapping rolling windows. | adopted (fix: temporal split + gap) |
| Training kept weights from `patience` epochs past the loss optimum instead of the true best checkpoint; `state_dict()` returns live tensor references, so a checkpoint without `copy.deepcopy()` would keep mutating — both fixed together. | adopted |
| Epoch loss wasn't divided by batch count, so early-stopping/LR-scheduler behaviour changed with batch size. | adopted (fix: batch-average) |
| No gradient clipping existed; added `clip_grad_norm_(max_norm=1.0)`. | adopted |
| `WeightedMSELoss` is numerically fragile in ratio space (targets cluster ~0.995–1.010); fixed by scaling `(ratio-1)*100` inside the loss only, not in `prepare_data()` (would silently break `HitRateMetric`'s sign check otherwise). | adopted |
| Walk-forward validation harness proposed but explicitly excluded from the Phase 1 batch, pending fold/gap parameter decisions. | deferred → later built in Stage C (2026-07-09) |
| Two-stage pretrain+fine-tune design (recency-weighted loss, 12-month fine-tune window) drafted as a roadmap decision. | **decision recorded as adopted, but per a 2026-07-22 correction, never actually implemented in code** — `fine_tune_predictors` does no window truncation at all; the entire section describes a plan, not a shipped behaviour |
| Existing `.pt` checkpoints ruled incompatible for three independent reasons (z-scored weights, instance-local normaliser state, leakage-inflated filename ValHRs) → archived outside the scan tree, fresh bootstrap retrain required. | adopted |
| D3 decided: drop a-presets (15-min, synthetic-interpolation-only, no real data source) rather than wait for a real intraday source. | adopted — see §0.7-adjacent note: the analogous b-preset/60min synthetic-interpolation exposure was flagged by the same sentence but left unaddressed until Phase 3.1 (2026-07-21) |

### 2026-07-05 — Phase 1 bootstrap run (these are the checkpoints still live in production today, §0.1)

| Insight | Action/Status |
|---|---|
| 7 fresh checkpoints trained (b1,b2,c1,c2,d1,d2,d3), ValHR 53.8–69.4%, read at the time as "timid but directionally skilled." | **⚠ STALE — fully retracted the next day** (F1, below). Val HR exactly equals the always-up base rate; not model skill. |
| Val loss barely beats naive "no-change" for b/c (0.2–1.3% better), worse than naive for all three d-presets. | validated (real, becomes the honest post-leakage-fix baseline) |

### 2026-07-06 — `DIRECTION_SIGNAL_INVESTIGATION.md`: the collapse diagnosis (F1–F8)

| Insight | Action/Status |
|---|---|
| **F1 CONFIRMED**: every Stage A model is a bias-only constant emitter — output variance 3–4 orders below target variance, zero response to time-reversed/flat/ramp adversarial probes. The 2026-07-05 "54–69% skill" reading is retracted; it equals the base rate to float precision. | confirmed — root cause of the entire investigation |
| F2: base-rate skew is real (0.52–0.69 up-share) but not what forced the collapse (regression-toward-drifting-mean, not classifier imbalance). | confirmed as context |
| F3: simple TA baselines (linear regression, MA-rule, momentum) find ≈nil conditional signal too — val AUC 0.480–0.531 — sets the project's honest ceiling (low 0.5x). | confirmed |
| F4: horizon/compounding ruled out as the primary cause — a fresh FH=1 model collapses identically. | rejected as primary explanation |
| F5 **CONFIRMED (mechanism)**: the λ_dir hinge merely relocates the collapsed constant; nothing in the loss rewards input-dependence. Kills the hinge-loss lever. | confirmed — superseded by the later BCE-head design |
| F5 **amplifier hypothesis (plausible, untested at this point)**: ratio-space inputs are ~1.0±0.01 DC-dominated, forcing tiny-deviation amplification; `dropout=0.3` between LSTM layers injects noise orders of magnitude larger than informative signal, making bias-only variance-minimizing. | **this is the hypothesis that becomes the returns/dropout=0 finding one day later** — flagged here only as a hypothesis, confirmed empirically in the B1′ sweep (2026-07-07, below) |
| F6: per-window ratio normalisation does NOT destroy signal; real limitation is window-horizon context truncation. | confirmed, not actionable as "fix normalisation" |
| **F7 bug**: `b_interp_prices` filtered by the wrong sampling-rate attribute (`env_sampling_rate_str` instead of `b_sampling_rate_str`) — all post-Phase-1 b-category training ran on mislabeled 15-min data (4× oversampled, ~97%-overlapping windows). | fixed as P0 — **confirmed still fixed in current code, checked 2026-07-26** (§0.6) |
| F8: weak but real subset edge on MA-flip transition days (c1: 63.8% vs 49.2% continuation) and elevated large-move-subset AUC (0.62–0.73, individually insignificant, n=23-24). | validated-not-adopted — doesn't rescue collapsed models, but changes what future evaluation should measure |
| `input_representation ∈ {'ratio','returns'}` added as a cheap ablation axis, explicitly framed as "one sweep axis, not a commitment — retire it if B1′ shows nothing." | adopted (infra), provisional at time of writing |
| Direction-classification-head architecture (BCE, reads pre-feedback encoder state), class balancing via inverse-prior `pos_weight`, post-hoc logit-shift recalibration — all designed. | adopted (infra-built) |
| Decision: Stage B is answered for λ_dir (no effect at any value); do not proceed to a geometry sweep (B2) under the still-collapse-prone objective. | adopted — gates B2 on B1′ first |

### 2026-07-06/07 — Stage B loss-design infra + the B1′ sweep (origin of the representation/dropout fix)

| Insight | Action/Status |
|---|---|
| `DirectionalWeightedMSELoss(lambda_dir=0)` built as a byte-identical pass-through; seeding added to the sweep harness (none existed before — prior d-category comparisons were unreproducible). | infra-built |
| Latent crash bug found in `PredictorManager.add_predictor` (`.lower()` on a possible `None`) — 3-line defensive fix. | fixed |
| Grid-detection gap found: `isinstance(v, list)` treats scalars/tuples as constants that never become CSV columns — root cause of a later silent-corruption bug (below). | flagged, later caused real damage |
| **B1′ empirical result — the actual origin of the finding**: ratio block collapsed everywhere across the whole sweep (max PSR per preset 0.0069–0.0346, Pred-Up Share pinned at 0/1 in 62/64 rows). Returns block: b1 shows nothing; c1 stays under the 0.1 tripwire but PSR rises 30-100× over ratio; d1 partially breaks collapse (max PSR 0.171); **d3 fully breaks collapse (10/12 rows ≥0.1, max PSR 0.472, best AUC 0.632±0.057)**. Within returns, dropout=0.0 is confirmed a real secondary lever (d1 only crosses the tripwire at dropout=0.0). | **validated — this is finding #1's true origin, three days before the "2026-07-09" date usually cited** |
| Two compounding CSV-corruption bugs found and fixed: (1) 10 rows corrupted by a column-shift bug that could silently pollute a real config group's averaged Val HR by +15pp if ranked as-is; (2) `input_representation` never recorded in either the CSV or its sidecar (three independent compounding causes) — B1′'s own ratio/returns split had to be manually reconstructed from raw values, not read off a column. | fixed — harness hardened (commit `32fbe0f`) before B2 launch |
| b-category excluded from B2: no cell in either representation reaches PSR≥0.1 (max 0.054). | rejected — b excluded going forward (until Phase 3.1's real-data track, 2026-07-21) |
| B2 gate verdict: **GO** — d3 passes strong (4.2×SE), d1 passes eligible (1.3×SE), c1 included on the bet that its bottleneck is short geometry rather than dead representation. | adopted — B2 sweep launched |

### 2026-07-07/09 — B2 geometry sweep + Stage C attribution arm (the finding gets re-confirmed, then lost)

| Insight | Action/Status |
|---|---|
| B2 winners: **c** — RW90/FH8, returns, dropout=0.0, Dir AUC 0.594, PSR≈0.18, no collapse. **d** — RW24/FH6, returns, dropout=0.0, Dir AUC 0.635, PSR≈0.29, no collapse. | validated ⚠ **measured pre-P1-fix** (see §1 legend) — later superseded numerically by the post-P1 addendum figures below |
| `STAGE_C_WALK_FORWARD_AGENDA.md` designs the "attribution arm" (`returns`/dropout=0 at the *existing production preset geometries* c1/c2/d1/d2/d3, distinct from B2's new geometries) specifically to isolate representation from geometry before crediting a Stage-C winner. | adopted (design) |
| **2026-07-09 Stage C run — "the forgotten finding"**: attribution arm vs. incumbent (`ratio`/dropout=0.3) at matched geometry: collapsed-fold count roughly halved-to-quartered for every preset (c1 8/8→5/8, c2 8/8→7/8, d1 4/4→1/4, d2 4/4→1/4, d3 4/4→2/4); PSR 100–250× higher (c1 0.0006→0.094; d1 0.0092→0.126, crossing the collapse threshold). | validated — **then sat in a code comment and one CSV, never carried into any later work, for two weeks** (this is the incident `FINDINGS_LEDGER.md` and this doc exist to prevent recurring) |

### 2026-07-11/12 — Transformer direction-head port + confounded sanity check

| Insight | Action/Status |
|---|---|
| R3 audit (closed 2026-07): Transformer forward/training path is not fundamentally broken; `use_start_token=True` trains without crashing (default), `False` hard-crashes on a batch/sequence-dim slicing bug (deferred, unfixed). Verdict: only the direction head was missing. | adopted — becomes the port's scope |
| Direction head added: mean-pool `encoder_output` over the sequence dim, chosen over last-timestep pooling (no structural justification) and a learnable CLS query (deferred as a future architecture axis). `walk_forward_validate` needed zero changes to support it. | adopted |
| **Sanity sweep run 2026-07-11 silently used the default `dropout=0.3`** — never passed, absent from grid axes, sidecar, and CSV columns. c: 12/12 collapsed. d: 11/12 collapsed but Dir AUC 0.571–0.689 (above chance, same "collapsed-but-ranking" signature as the LSTM's own dropout=0.3 cells). | **⚠ STALE by omission, self-flagged by the assessment doc itself the next day** |
| 2026-07-12 assessment: "the sanity check as run cannot support 'the direction-head fix doesn't unlock the Transformer' — ran with 0.3 dropout through parameter omission, not decision." Cheapest decisive next step proposed: re-run d block with `dropout=[0.0]` only (~6 runs, 2-3 min). | open-question — **per this consolidation's extraction pass, never executed.** See §0.3. |
| `TransformerModel`'s docstring claim of an "attention pooling" layer is false — no such layer exists anywhere in the class; aspirational leftover text. | fix wording only, don't build the layer |

### 2026-07-13 — Volume feature (`MULTI_FEATURE_VOLUME_AGENDA.md`)

| Insight | Action/Status |
|---|---|
| Real `'5. volume'` column exists in raw CSVs back to 2014, silently discarded by `downloaded_prices`; DAX volume is heavy-tailed (skew 33.8) but near-symmetric after log1p (skew −0.38), with a real level break from mixed row semantics (daily-sum medians ≈4.6k pre-2024 vs ≈31.5k after). | infra finding |
| Four latent multi-feature plumbing bugs found and fixed: hardcoded LSTM input-dim=1 without the pre-FC layer, a 2D→4D dataset-expansion crash, a flattened `torch.roll` silently rolling by feature slot instead of timestep, and `TransformerModel` reusing one projection layer for two incompatible purposes. | fixed |
| **Decisive experiment** (paired, at the post-B2 `returns`/dropout=0 configs): c Dir AUC delta **−0.051 ± 0.028** (3 seeds, all negative, ~3× SE — real regression); d **+0.022 ± 0.048** (5 seeds, 2/5 negative — technically crosses a 1-SE gate but explicitly "not a confident finding"). | **⚠ STALE — run 3 days before the P1 rollout-feedback fix**, using the same buggy recursive-feedback path the doc itself names as a known, unfixed issue at the time. rejected for c / validated-not-adopted for d. Not re-tested since (§0.4). |
| Explicitly flagged (not fixed this pass): the ratio-space-fed-into-returns-window rollout bug — recorded as a known issue three days before it was actually fixed elsewhere (P1). | this row IS the pre-fix state P1 (below) resolves |

### 2026-07-14 — `ARCHITECTURE_IMPROVEMENT_PROPOSAL.md`: P1–P5 proposed (stale within days of being written)

| Insight | Action/Status |
|---|---|
| §0.1 "what is validated": c (6/8 folds collapsed, AUC≈0.59-0.61), d (1/4 folds collapsed, AUC≈0.58) — presented as the current best-known state. | **⚠ STALE 3 days after being written** — superseded by the P1-fix numbers below (c 6/8→2/8, d 1/4→0/4 collapsed), recorded only in a companion doc's addendum, never back-edited into this file |
| Honest AUC ceiling for price-only next-day direction on a liquid index stated as low-0.5x to ~0.6 — validated configs already at that ceiling. | adopted as project-wide expectation |
| Bigger-architecture sweep: 256×4 scored *below chance*; no capacity lever helps. | rejected — closes the "bigger" lever |
| Transformer: "no seed-robust directional skill at any tested geometry" after dropout-confound catch, 8-seed confirmation, geometry×dropout sweep. | rejected / well-tested negative **per this doc's own framing — but see §0.3 above: the actual sanity-check evidence for this claim used an unintended dropout=0.3, and the geometry×dropout sweep's own representation/dropout choice is not confirmable from either doc** |
| **P1 proposed**: fix the multi-step rollout feeding ratio-space predictions into returns-space input windows — "every 'returns' model ever trained in this repo, including both validated candidates, trained under this bug." | adopted-as-proposal, highest priority |
| **P2 proposed**: seed-ensemble (k≈5) direction scores to attack measured seed noise directly. | adopted-as-proposal |
| **P3 proposed**: volatility-auxiliary head (anti-atrophy gradient; vol clustering is robustly learnable per F6). | adopted-as-proposal |
| **P4 proposed**: two untested loss-composition cells — λ_cls at the current validated geometries, and a pure-classification arm. | adopted-as-proposal |
| P5 (causal-conv front-end) proposed with an explicitly weak prior — the patterns it would extract are exactly F3's TA features, which scored ≈nil. | proposed, weakest priority |
| Explicitly not proposed: backbone growth, new raw features beyond volume, Gaussian-NLL loss, sample re-weighting, deeper/regularised head, Transformer revisit (except a cheap 1-cell re-probe *if* P1 dramatically un-collapses the LSTM), calibration work. | rejected/deferred (explicit non-goals) |

### 2026-07-16→18 — `DIRECTION_SIGNAL_INVESTIGATION.md` Addendum: P1–P4 outcomes

| Insight | Action/Status |
|---|---|
| **P1 CONFIRMED, merged (`d20ef6e`)**: d fold-mean AUC 0.556→**0.587** (1/4→**0/4** folds collapsed); c 0.564→**0.592** (6/8→**2/8** folds collapsed) — despite a misleadingly-flat single-split read. | **adopted** — this is the current code-level state (applies to any training from this point forward, regardless of representation config) |
| **P2 CONFIRMED, merged (`42f8da9`)**: seed-ensembled direction scores, c +0.028 AUC (effect/SE 2.62), d +0.019 (effect/SE 5.64). | validated, infra-built — **production seed-committees never implemented; not combined with the representation fix either** (open question, §0.5) |
| **P3: merged but did NOT survive fold validation.** Single-split c gain (+0.023 AUC) reversed under the 8-fold recheck (−0.022, only 3/8 folds positive); d never passed the single-split gate either, though the head does measurably learn volatility (Vol Corr 0.07–0.44), confirming the anti-atrophy mechanism works even without a durable AUC gain. | **rejected** — code kept as reusable infra, not shipped |
| **P4: informative null.** Classifier-head-logit direction score beat regression-micro-variation control on mean AUC for c but was ~3× less stable across seeds; worse on both mean and stability for d. | validated-not-adopted — confirms head structure was never the bottleneck |
| P5 not run — stopped after P1-P4 gave clear, fold-checked answers. | deferred |
| Net best-known config after this addendum: c RW90/FH8, d RW56/FH6, both `returns`/dropout=0/λ_cls=0/λ_vol=0 — **this is the config that has never been deployed** (§0.1). | adopted as production-candidate, **never actually put into production** |

### 2026-07-17 — `VOLATILITY_AUXILIARY_HEAD_AGENDA.md`: full P3 engineering (post-P1, not stale)

| Insight | Action/Status |
|---|---|
| Vol target = log(std of per-step log-returns) over the forecast horizon; no train-derived normalisation (head's own bias absorbs the unconditional mean); `lambda_vol>0` guarded to require `forecast_horizon>=2`. | adopted (infra) — this design underlies the P3 result already recorded in the addendum above; not itself stale, since it postdates P1 |
| `TransformerPredictor` gets symmetry-only `lambda_vol` threading plus a mandatory hard `NotImplementedError` guard (model-level head not implemented for Transformer) — without the guard, `lambda_vol` would be silently inert. | adopted (anti-footgun) |
| Gaussian-NLL and vol-based sample re-weighting variants both explicitly rejected (new degenerate attractor risk; contradicts F8's finding that skill concentrates in exactly the samples re-weighting would down-weight). | rejected |

### 2026-07-21 — Design-only docs: Phase 3.1 intraday data, scraper migration, dashboard, agent-benchmark spec

All four are planning passes; almost nothing in them was executed as of writing. Condensed (full
detail in each source doc):

| Insight | Action/Status |
|---|---|
| **Root cause of a ~4-4.5 month real production outage found**: `input/chromedriver` is a quarantined, unsigned binary Gatekeeper silently hangs on, combined with a bare `except: continue` in `update_portfolio` — 4+ months of silent zero-success certificate scrapes with no signal anywhere. Independently corroborated by both the scraper-migration doc's code analysis AND the dashboard doc's on-disk staleness check (portfolio CSV 2026-03-06, prediction plot 2026-03-26). | root-caused; **fix (Playwright migration) designed but not yet merged — confirmed via grep, no `playwright`/new fetch functions exist in current code** |
| `PHASE3_1_INTRADAY_DATA_AGENDA.md` **critical finding**: `RLTradingEnv` never reads any per-preset interpolated file at live-inference time — every predictor's live window is re-strided from one shared 15-min synthetic series. Real-intraday-archive work therefore only affects *training* data, not the live path, until separately wired (§4, explicitly deferred). | validated — reshapes the whole migration's scope |
| Phase A gate example code for the b1/b2 real-vs-synthetic comparison hardcodes `ratio`/dropout=0.3. | **landmine, not yet triggered** — see §0.7 |
| `AGENT_BENCHMARK_AGENDA.md` fully specifies the `weighting_scheme`/smoothing/holding-period mechanism and the gate-verdict formula (ML best must beat MA best by ≥2×`cross_config_std` of the MA grid's own spread, on *both* mean-alpha and Sharpe simultaneously) — this formula is load-bearing for every later "pass/fail/ambiguous" verdict in the project. | spec'd, then built and used throughout 2026-07-22 onward |
| Dashboard: read-only, localhost-only Streamlit app design (Tier-1: Stage B/C leaderboards, backtest DB, portfolio snapshot, prediction gallery, checkpoint inventory; Tier-2: drift/scrape-health placeholders). | designed; **not yet built — confirmed via grep, `src/dashboard/` exists per `CLAUDE.md` but panels not verified implemented in this pass** |
| Structural gap found (not a dashboard-scoping issue): `predict_and_trade` never writes a structured row anywhere; current open positions have no on-disk representation at all. | open — cannot be solved by a read-only dashboard alone |

### 2026-07-22 — Checkpoint contamination, full-history synthetic certs, first flat-signal benchmark

| Insight | Action/Status |
|---|---|
| A threshold sweep unknowingly ingested 95 pre-leakage-fix checkpoints (ValHR 0.850-1.000) contaminating `working_dir_pred_manager/`; top result (27% return, Sharpe 1.49) was driven entirely by this contamination. | rejected — invalidated. **Durable fix**: `PredictorManager.IMPLAUSIBLE_VAL_HR_THRESHOLD=0.75` guard added; separately, the archived checkpoints were found **repopulated mid-session by iCloud sync**, falsifying the "moved outside the scan tree" fix — a directory move alone is not durable against resync in this iCloud-synced repo. |
| Corrected re-run against the 7 honest (2026-07-05, i.e. **pre-collapse-diagnosis, pre-every fix** — see §0.1) checkpoints only: 22/29 threshold tuples byte-identical (mean alpha ≈+0.043%/month, Sharpe ≈0.026 monthly). | validated-not-adopted — "no exploitable edge found," not treated as a negative requiring action |
| Full-history synthetic `KOCertificateSet` (2014-2025, ~11yr, zero issuer premium/spread) built to escape the real scraped portfolio's ~321-day window. | infra-built — **caveat applies to every run using it since**: answers "does the signal have legs," not "what would real trading costs have been" |
| `MultiProductAgent` sweep byte-identical across all 16 configs — confirmed not a wiring bug: the 7 honest predictors' averaged potential is essentially constant over 11 years (std/mean ratio ~0.001-0.03), reconfirming F1 at an 11-year horizon. | validated |
| **Patience-mechanism sweep (weighting/smoothing/holding) → zero effect.** | **⚠ this is the exact "vor dem Kollaps-Fix" case** — see §0.2. Measured against the near-constant, pre-every-fix signal; superseded by the 2026-07-25 re-run once the signal was fixed |
| Gate: `fail` — ML best mean −0.82% vs MA best +0.13%, missing the required margin widely on both axes. | rejected |
| Same-day correction: the "checkpoints were fine-tuned on a recent window" caveat retracted — `fine_tune_predictors` does no window truncation at all (confirms the Phase-1-era design item was never implemented, §Phase-1 row above). The 7 checkpoints are `train_fresh_predictors` bootstrap outputs, not fine-tuned ones. | rejected (retraction) — corrects the causal story, not the fail verdict |

### 2026-07-23 — Walk-forward retrain with the incumbent (still collapse-prone) config

| Insight | Action/Status |
|---|---|
| `stitch_fold_predictions`/`ReplayPredictor`/`FoldResult.dates_val` infra built to replay a genuine walk-forward-retrained series through the agent-benchmark machinery. | infra-built |
| Bug found: exact-date lookup matched only 20% of env dates for weekly (d-preset) stitched series — silently dropped that predictor ~80% of the time. Fixed via as-of/forward-fill lookup. | fixed |
| **Per-fold diagnostics, incumbent config (`ratio`/dropout=0.3)**: 135/136 fold×seed rows (99.3%) collapsed; overall Dir AUC averages 0.520 — statistically indistinguishable from no-skill. | validated — no candidate shows reliable per-fold skill |
| Agent benchmark: ML best mean +3.01%/period, Sharpe +0.175 vs MA best mean +1.02%, Sharpe +0.130 — ML numerically wins both raw metrics (opposite sign vs. the fixed-checkpoint run) but neither clears the required margin. | validated-not-adopted, gate `fail` |
| Most defensible reading: walk-forward retraining lets a still-collapsed per-fold constant re-bias to each era's realised drift (regime-adaptive re-biasing, a laggier cousin of trend-following) — narrows the gap to MA with **no per-fold evidence of real forecasting skill**. | validated-not-adopted, read as suggestive not conclusive |

### 2026-07-25 — The finding gets rediscovered, `FINDINGS_LEDGER.md` created, attribution arm finally tested

| Insight | Action/Status |
|---|---|
| **"Forgotten finding" identified live in conversation**: the 2026-07-09 attribution-arm result had never been carried into any of the above work. `FINDINGS_LEDGER.md` created; `CLAUDE.md` amended to require checking it before new architecture/config work. | adopted — process fix |
| Attribution-arm fold diagnostics at full-history fold coverage: c1 19/32 collapsed (was 32/32 incumbent-equivalent... via #14's 135/136 comparison base), d3 **3/24 collapsed, Dir AUC 0.636** — the most encouraging single-predictor result of the whole investigation. | validated — collapse materially reduced |
| First agent-benchmark pass (2 threshold tuples only): ML mean +0.41%, Sharpe 0.175 vs MA mean +1.20%, Sharpe 0.154 — split result (ML wins Sharpe, loses mean). | validated-not-adopted, gate `fail` |
| Missed the tail-truncation precondition (predictors' stitched series end at different dates by forecast horizon) on the first attempt → all-NaN result; root-caused and fixed. | infra bug, fixed |
| **Full patience-mechanism sweep re-run against the fixed signal** (§0.2): best config Mean **+2.16%**, Sharpe **0.237** — first ML config to beat MA (+1.20%/0.154) on both axes; gate still `fail` but the Sharpe margin gap is roughly half the prior run's. | validated-not-adopted — strongest result of the investigation so far, still not a statistically robust pass |
| Vol-regime leverage-cap mechanism built and tested: mechanically can only hurt `MultiProductAgent` (caps an already-flat-at-that-point signal); `MovingAverageAgent` shows a real but narrow, non-robust Sharpe gain only at its already-best window pair (6/12, 7/12 wins in matched comparisons). | rejected — not a validated win, multiple-comparisons risk |
| Single-predictor (no ensembling) check: best individuals (c2, d1, d3) show Sharpe up to 0.153, but d3's own walk-forward fold diagnostics (pre-attribution-fix) show it 24/24 collapsed — the apparent edge is very likely the same drift-riding artifact as the 2026-07-23 ensemble result, not real skill. | informative null |

---

## 3. Non-ML infra tracks (condensed — see source docs for full detail)

**Scraper migration** (`SCRAPER_MIGRATION_AGENDA.md`, 2026-07-21): root-caused the chromedriver/Gatekeeper
outage, validated new Playwright selectors live against onvista/Deutsche Börse, designed a full
fallback/monitoring architecture and a redesigned two-point base-price calibration (fixing a bug where
every successful scrape discarded real calibration history in favor of a fixed 3%/annum assumption).
**Design complete, nothing merged** — confirmed via grep, no Playwright code exists in the repo yet.

**Dashboard** (`DASHBOARD_AGENDA.md`, 2026-07-21): read-only Streamlit ops dashboard, Tier-1/2/3 panels
scoped, explicit non-goals (no trade execution, no auth beyond localhost binding). Design complete,
build status not independently re-verified in this pass.

**Both docs are tightly coupled**: the dashboard's "scrape health" panel is a designed-but-not-built
consumer of the scraper migration's designed-but-not-built `scrape_run_log.csv`.

---

## 4. Meta-notes on the source docs themselves (found while extracting)

- `RESEARCH_ROADMAP.md` is **not append-only** — several entries are same-day corrections-in-place of
  earlier entries in the same file (e.g. the 2026-07-22 full-history run's methodological caveat,
  retracted later the same day). Read forward-to-backward within a session's entries, not purely top
  to bottom.
- A citation in `AGENT_BENCHMARK_AGENDA.md` to a specific `RESEARCH_ROADMAP.md` line number
  (L211-212, "22/29 configs identical, +0.043%/month") could not be located at that line by the
  extraction pass, but a result matching that description verbatim exists elsewhere in the same file
  — looks like a stale line-number reference after edits, not a missing finding. Worth a quick
  reconcile if anyone relies on that specific citation again.
- "Fundamental vs Cyclical Price Distinction" appears twice in `RESEARCH_ROADMAP.md` with identical
  content (roadmap item 4.4 and again as a Deferred Bucket).
- `ARCHITECTURE_IMPROVEMENT_PROPOSAL.md`'s §0.1 table was never back-edited after the P1 fix
  superseded its numbers three days later — the correct numbers exist only in
  `DIRECTION_SIGNAL_INVESTIGATION.md`'s Addendum. Anyone reading only the Architecture doc would see
  stale numbers with no pointer to the correction.

---

## 5. What this doc is not

This is a backward-looking consolidation, built once (2026-07-26). It will go stale itself unless
maintained. Going forward, use `FINDINGS_LEDGER.md` for new findings (per `CLAUDE.md`'s documentation
discipline) — this doc is the one-time full-history audit that fed into building that discipline, not
a replacement for it.
