# Architecture Improvement Proposal — price predictors, post-investigation

Elaborated by Fable (research/design pass, 2026-07-14). This is the **"should we, and why"
pass**, not an implementation agenda: each proposal is specified only to the level a future
agenda pass needs to pick it up. Companions: `DIRECTION_SIGNAL_INVESTIGATION.md` (F1–F8, P0–P3),
`B1PRIME_VALIDATION_AND_B2_DESIGN.md`, `STAGE_C_WALK_FORWARD_AGENDA.md`,
`TRANSFORMER_SANITY_ASSESSMENT.md`, `MULTI_FEATURE_VOLUME_AGENDA.md`, plus the volume
experiment CSVs of 2026-07-14 (result summarised in §0.3 — not yet written into any doc).

Scope requested: (1) direction-classification-head refinement, (2) local pattern recognition /
convolutional front-end, (3) volatility forecasting / heteroscedasticity-aware modeling — plus
anything else well-justified. Verdict up front: the two highest-value items are **not** any of
the three named directions — they are a correctness fix in the recursive rollout (§2) and
seed-ensembled direction scores (§3), both of which add zero capacity. Of the three named
directions, the volatility-auxiliary head (§4) is the only one with a mechanism-level argument;
head refinement (§5) reduces to two untested loss-composition cells (the head's *structure* is
not the bottleneck); the conv front-end (§6) is defensible only in one parameter-neutral form
and carries the weakest signal-availability case.

---

## §0. Ground rules this proposal must respect (the accumulated record, condensed)

### 0.1 What is validated, exactly

| | c candidate | d candidate |
|---|---|---|
| Geometry | RW90 / FH8 | RW56 / FH6 |
| Representation | 'returns' | 'returns' |
| Architecture | LSTM 32×4, dropout 0 | LSTM 64×3, dropout 0 |
| Loss | plain WeightedMSELoss (**λ_cls = 0**) | same |
| Fold-validated Dir AUC | ≈ 0.59–0.61 | ≈ 0.58 |
| Fold collapses (PSR < 0.1) | **~6/8 folds** | 1/4 folds |
| Train samples (fold-dependent) | ~1,700–2,800 | ~300–500 |

Two facts about this table are under-appreciated and drive everything below:

1. **The direction head is dormant in both validated configs.** λ_cls = 0 means
   `direction_scores_val` falls back to `predictions_val[:, -1] − 1.0` (predictors.py L1436–1440)
   — the direction signal production would consume is the *regression rollout's final step*,
   not the head the P2 fix built.
2. **c's fold-validated AUC therefore rides mostly on collapsed-emitter micro-variation.** In
   ~6/8 folds the c candidate is under the F1 tripwire, yet its AUC holds ≈ 0.6 — the exact
   "collapsed but ranking" signature B1′ §1.4.3 and the Transformer assessment §3c documented.
   The signal is real (it survives folds), but it lives in micro-fluctuations of a near-constant
   output: unthresholdable, uncalibratable, and dependent on whatever numerical accident keeps
   those fluctuations correlated with the target.

### 0.2 The honest ceiling

F3's calibration stands: price-only next-days direction on a liquid index tops out around
AUC low-0.5x to ~0.6 with honest evaluation. The validated configs are already *at* that
ceiling. The default expectation for every proposal below is therefore **"no AUC gain"** —
proposals are justified by robustness (collapse elimination, seed-variance reduction,
calibratability), and any claimed AUC gain must clear the same paired-SE gates as before. A
null is a valid outcome of every experiment proposed here.

### 0.3 The 3-of-3 pattern (the burden of proof)

Three consecutive "add something" experiments came back negative or fragile:

- **Bigger architecture (c/d sweeps):** 32×4 beat 64×3, 128×4; a 256×4 spot-check scored
  *below chance*. d showed no improvement over 64×3.
- **Second architecture (Transformer):** mechanically works, escapes collapse at dropout 0,
  but a λ×seed sanity sweep, a dropout-confound catch and re-run, an 8-seed confirmation at the
  most promising cell, and a geometry×dropout sweep found **no seed-robust directional skill at
  any tested geometry** — a genuine, well-tested negative.
- **Second feature (volume, 2026-07-14 paired experiment):** c: Dir AUC delta **−0.051 ± 0.028**
  across 3 paired seeds, all three negative (~3× effective SE) — a real regression. d:
  **+0.022 ± 0.048** across 5 seeds, 2 of 5 negative — technically crosses the agenda's 1-SE
  gate, but fragile; not a confident finding.

Read together with the sample counts (d trains ~100k parameters on ~400 samples already; only
early stopping keeps that honest), the constraint is real: **capacity and raw inputs are not
where improvement lives.** Every proposal below is scored against this pattern explicitly.

### 0.4 The dominant noise source is seeds, not architecture

Measured across-seed Dir-AUC spread: d ≈ 0.02–0.07 (typ. ~0.05), c ≈ 0.01–0.03; the Transformer
bounced from below-chance to above-chance on seeds alone. The honest edge being hunted (1–3pp
AUC) is the *same size* as single-run seed noise. Any proposal that adds variance (more
hyperparameters, more stochastic layers) is fighting the tide; anything that reduces variance
at fixed bias is pushing with it.

---

## §1. Summary and priority ranking

| Pri | Proposal | Kind | Params added | Cost to validate | Risk of harm | Why it can win where 0.3's failures lost |
|---|---|---|---|---|---|---|
| **P1** | §2 Fix returns-space rollout feedback | correctness fix | 0 | ~½ day + 15 min compute | low (paired re-validation required) | not an addition at all; removes a known wrong computation from every validated model |
| **P2** | §3 Seed-ensembled direction scores | inference/system | 0 | hours (mostly post-processing) | ~nil | attacks §0.4's measured noise directly; provably variance-reducing, adds no capacity |
| **P3** | §4 Volatility-auxiliary head (λ_vol) | objective | ~130–200 | ~1 day + 15 min compute | low–medium | gives the encoder a *learnable* input-dependent gradient (anti-F1-atrophy) without new inputs or backbone growth |
| **P4** | §5 Head/objective re-guard: λ_cls at final configs + pure-classification arm | objective | 0 (head exists) | ~½ day compute-light | low | closes the two cells the sweeps never tested; head *structure* changes are explicitly rejected |
| **P5** | §6 Causal-conv replacement of `linear_1` | structure | ≈ +130–260 net | ~1 day | medium | the only "local pattern" form that is parameter-neutral; weakest signal-availability case (F3) |
| — | §7 Explicit rejections (NLL now, vol-reweighting, deeper head, consistency loss, any backbone/feature growth) | — | — | — | — | — |

Ordering constraint: **P1 lands first** — P2–P5 all consume the rollout's outputs, and
validating them on top of a known-inconsistent rollout bakes the bug into their baselines.
P2 is independent of P3–P5 and composes with whichever of them survive.

---

## §2. P1 — Fix the returns-space recursive-feedback inconsistency (correctness, not capacity)

### What exactly would change

`LSTMModel.forward`'s recursive rollout (predictors.py L611–622) feeds the previous step's
prediction back into the input window: `x[:, -1] = outputs[:, i−1]`. Predictions are
**ratio-space** (~1.00 ± 0.01). Under `input_representation='returns'`, the window contains
**per-step returns ×100** (~0 ± 1). The inserted value is therefore in the wrong space: a
ratio ~1.002 reads as a "+1.002% move" token. Because returns×100 have ~unit std, this is not
garbage-scale — it is worse: a *plausible-magnitude, systematically wrong, near-constant*
"+1σ up-move" token injected at every rollout step, with the genuinely informative part of the
prediction (±0.2%) surviving only as a third-decimal modulation on it. The volume agenda found
and flagged this (§1.2.6) but correctly deferred it to preserve its byte-identical baseline.
The fix: when `input_representation == 'returns'`, insert the **implied step return**,
`(outputs[:, i−1] − outputs[:, i−2]) × 100` (anchor `outputs[:, −1] ≡ 1.0` for i = 1), i.e.
the same transform `prepare_data` applies to real data. The Transformer's decoder feedback
(teacher-forced and autoregressive paths) has the same issue in the same space and gets the
same treatment — including the teacher-forcing branch, where the *ground-truth* Y values fed
back are also ratio-space.

### Why it's plausible, grounded in the observed failure modes

- **Mechanism for the residual collapses.** With `use_hidden_states_across_forecast_steps=True`,
  rollout steps 2…FH process *only* the fed-back token (L639). Given a near-constant input
  token, each recurrent step is a fixed map contracting toward its fixed point — variance decay
  over FH−1 steps. The c candidate (FH8: seven corrupted feedback steps) collapses in ~6/8
  folds; d (FH6) in 1/4. The final-step move — which *is* the λ_cls=0 direction score — is
  read out after the full contraction. This is a concrete, code-level candidate mechanism for
  why the returns fix (P3 of the original investigation) restored variance only partially, and
  it was never tested because it was never separated from the representation change: **every
  'returns' model ever trained in this repo, including both validated candidates, trained and
  validated under this inconsistency.**
- It is the only known defect whose fix could *reduce* effective noise rather than add
  parameters — the opposite profile of the three failed "more" ideas (§0.3).

### What could go wrong

- The models *adapted to* the wrong token during training (it is train/val-consistent), so the
  fix changes the learned task: all returns-config numbers must be re-established, and the
  paired comparison could come back neutral or even slightly negative (the constant token may
  have acted as an accidental step-counter/positional signal). That outcome would still leave
  the fix in place — correctness wins ties — but would demote the "fixes c's collapses" hope.
- Scope discipline: fix must be gated on `input_representation` so 'ratio' models stay
  byte-identical (the incumbents and every legacy checkpoint are ratio-space; their feedback is
  already in the correct space).

### First validation experiment (single-variable, paired)

Mirror the volume experiment exactly: one `run_stage_b_sweep` call per category at the two
validated configs, axis = `feedback_space ∈ [legacy, fixed]` (a constructor kwarg recorded per
B2 §2.3's all-lists rule), c: 3 repeats, d: 5 repeats, base_seed 0, epochs 60/80, patience 10.
~15 min compute. Read paired per-seed Dir AUC delta *and* PSR delta. Gate: adopt the fix
unconditionally unless it *loses* AUC by ≥ 1 effective SE (correctness default-on, the reverse
of the usual gate); if PSR rises materially on c, run the 8-fold Stage C chain on the fixed c
candidate (~35 min) to see whether the 6/8 fold collapses recede — that, not AUC, is the
headline metric for this fix.

---

## §3. P2 — Seed-ensembled direction scores (attack the measured noise, add nothing)

### What exactly would change

Train k (≈ 5) seed-replicates of a validated config and use the **mean of their per-sample
direction scores** (final-step move today; head logits if §5 revives λ_cls > 0) as the
production direction signal. No model, loss, or data change — a `PredictorManager`-level
composition (it already manages multiple models per preset and keeps 30-day fine-tune cycles;
this generalises "one model per preset" to "one *committee* per preset"). Research-side, an
`ensemble_direction_scores(list_of_predictors)` helper plus a Stage-C aggregation mode.

### Why it's plausible, grounded in the record

- §0.4: seed spread (~0.03–0.05 AUC on d) is the same order as the entire edge. Averaging k
  independent-init scores shrinks the seed-noise component ~√k while leaving the (shared)
  signal component intact. This is the one intervention in this document with a *guaranteed*
  direction of effect on the variance term.
- Every recent negative result was ultimately a seed-variance verdict (Transformer: "bounced
  across seeds"; volume-d: "2 of 5 seeds wrong direction"). An ensemble score also makes
  *future* experiments cheaper to read: gates currently need 3–5 repeats to average out seed
  noise; a committee is that averaging, promoted from evaluation-time to inference-time.
- Cost reality: d trains in ~10–20 s, c in ~2 min. A k=5 committee costs minutes per weekly
  fine-tune — negligible against the existing schedule.

### What could go wrong

- Seed-replicates share data, architecture, and training path — their errors are correlated,
  so the realised gain will be well below √k. If the measured seed spread is mostly *shared*
  regime error (folds where everyone is wrong), ensembling gains ~nothing. That is exactly what
  the first experiment measures before any plumbing is built.
- Averaging near-constant collapsed outputs (c's 6/8 folds) averages micro-variation — the
  ensemble inherits P1's problem rather than fixing it, which is why P1 precedes.
- Production complexity: k checkpoints per preset, filename/metadata schema, chatbot
  reporting. Deliberately out of scope until the research gate passes.

### First validation experiment

Nearly free: the Stage C `.npz` sidecars (`output/stage_c_walk_forward/…_{candidate}.npz`)
persist per-fold predictions; seeds were paired by design. If per-seed arrays are recoverable
from the existing files, this is a numpy post-processing job: per fold, average the k seed
prediction arrays, recompute `direction_auc`, and compare fold-mean AUC of the *averaged score*
vs the mean of individual-seed AUCs (paired per fold). If the stored arrays turn out to be
seed-aggregated, re-run the d chain at 5 seeds (~2 min per config) and the c chain at 3
(~50 min). Gate: ensemble fold-mean AUC ≥ best individual-seed treatment by ≥ 1 paired SE, or
— the weaker but still valuable outcome — fold-std reduced by ≥ ~30% at equal mean.

---

## §4. P3 — Volatility-auxiliary head (named direction 3, the well-motivated half)

### What exactly would change

A second auxiliary head (a single linear layer, ~130–200 params, same encoder-state input as
the direction head) predicting **realized volatility over the forecast horizon** — e.g.
log-std of the FH target-path steps, a quantity computable from the existing `Y` windows with
zero new data plumbing. Loss becomes `MSE + λ_vol · MSE_vol` (composing with
`DirectionBCEWeightedMSELoss` exactly as λ_cls does; same stateless-loss, per-category-λ
conventions). The vol prediction itself is a by-product (usable later for position sizing /
Stage D cost lens); the *purpose* is what it does to the shared encoder.

### Why it's plausible — this is the only named direction with a mechanism-level argument

- **F1's confirmed mechanism is input-pathway atrophy**: under homoscedastic MSE, no
  input-dependent gradient direction reduces loss, so the network stops reading the input
  entirely. The BCE head was built as the therapeutic input-dependent gradient — but direction
  is a ~nil-signal target (F3), so the BCE gradient points somewhere real only weakly and
  noisily, and the sweeps duly found λ_cls ≈ inert. **Volatility is the one target in this data
  that is strongly learnable from price history alone** (volatility clustering — persistence of
  |returns| — is the most robust stylized fact there is, and it survives per-window
  normalisation since F6 showed within-window shape is preserved). A vol head therefore
  provides what F5 said the objective never had: a *reliable* reward for input-dependence. The
  encoder cannot satisfy the vol loss with a bias-only solution; the atrophy attractor stops
  being loss-minimal for the shared trunk, for reasons independent of whether direction signal
  exists.
- **It connects to F8**, the one hint of *where* direction skill lives: elevated subset AUC on
  transition/large-move days. If direction skill concentrates in vol-regime transitions, an
  encoder forced to represent local vol state is the natural substrate for the direction head
  to lever — a specific, testable route by which the auxiliary task helps the primary one.
- It respects §0.3: no new raw inputs (volume's failure mode), no backbone growth (the
  architecture sweep's failure mode). ~200 parameters and one loss term.

### The heteroscedastic-loss variants, honestly assessed

- **(b) Full Gaussian NLL (predict mean + variance, replace MSE):** deferred, not proposed now.
  It shares the anti-atrophy virtue (the variance path uses the input), but it *also* rescales
  the mean-path gradient by 1/σ² and opens the exact escape hatch the prompt suspects: a model
  can "explain away" hard samples by widening σ instead of fitting their mean — a new
  degenerate attractor of precisely the flavour F5 taught us to fear, with known small-sample
  instabilities (early variance collapse/blow-up needing σ-floors and warmup schedules). Worse,
  in the λ_cls=0 configs the direction score *is* the mean path — NLL perturbs the thing being
  scored in several ways at once. The auxiliary head isolates the one mechanism we actually
  want (input-dependent gradient) from the one we don't (residual reweighting). If §4's gate
  passes and §5 revives the head, NLL becomes a legitimate follow-up with the aux-head result
  as its control.
- **(c) Vol-based sample re-weighting (down/up-weight by local vol):** rejected. No observed
  failure mode says high-vol samples corrupt training; F8 suggests the opposite — the only
  subsets with elevated AUC are the large-move/transition ones, so down-weighting them would
  discard the one place skill has been glimpsed, and up-weighting them shrinks the effective
  sample count d cannot spare. This is Phase 2 §3f item 3's gated idea in a new coat; it stays
  gated.

### What could go wrong

- **Multi-task shortcut:** with ~400 d samples, the shared encoder may spend its capacity on
  the easy task (vol) and leave direction at the prior — total loss down, Dir AUC unmoved. This
  is the most likely failure, and it is cheap to see: the gate below reads Dir AUC, not vol-MSE.
  Even then the run is informative — "encoder demonstrably non-atrophied (vol head works) yet
  direction unmoved" would be the strongest evidence yet that F3's ceiling, not optimisation,
  binds; that reframes the whole roadmap toward data (Phase 3) rather than objectives.
- λ_vol adds a hyperparameter with category-dependent scale (the λ_dir/λ_cls lesson): sweep a
  coarse {1, 4} only, per category, and resist tuning beyond it.

### First validation experiment

Paired single-split at both validated configs, one sweep call per category, axes
`lambda_vol ∈ [0, 1, 4]` (λ_cls stays 0 for the first pass so exactly one thing changes),
c: 3 repeats, d: 5, standard caps. ~20 min compute. Gate (volume-agenda discipline): a λ_vol
cell must beat its paired λ_vol=0 arm by ≥ 1 effective SE on Dir AUC without collapse flags in
at least one category → Stage C fold check; else record the null and stop. Secondary read-outs
worth recording either way: PSR (does the anti-atrophy effect alone reduce collapse?), and the
F8 subgroup columns (does any gain concentrate on ma_flip/large-move subsets, as the mechanism
predicts?).

---

## §5. P4 — Direction-head refinement (named direction 1): it's the objective, not the head

### What is actually left to improve about the head — and what is misattribution

The head already did its job: it decouples direction from the collapsed magnitude rollout
(encoder-state input, pre-feedback — §4a/§4b of the investigation), and the Transformer runs
showed head logits scoring as well as or better than micro-variation. The measured failures
were never "the head is too simple": they were (i) the shared encoder under-trained toward
input-dependence (F1/F5 — an *objective* problem), and (ii) seed noise (§0.4 — a *variance*
problem, addressed by §3). Structural head changes do not touch either mechanism:

- **Deeper head / head-local dropout:** acts on ~200 of ~34k–100k parameters; the failure lives
  in the other 99.5%. Also runs straight into §0.3's bigger-hurts pattern at d's sample size.
  Rejected.
- **Head-specific learning rate / optimizer state:** a per-parameter LR cannot change the
  *ratio of loss gradients flowing into shared encoder weights* — MSE (scale ~0.2–17,
  category-dependent) vs BCE (~0.69·λ_cls) compete inside the same weights regardless of what
  the head's own 200 parameters do. The only lever on that ratio is the loss weighting itself.
  Rejected as structure; absorbed into the λ experiment below.
- **Consistency loss between head logit and magnitude-path direction:** re-couples the head to
  the very path whose collapse the head exists to escape — anti-motivated by F1. Rejected.

What *is* left are two loss-composition cells the record never tested:

1. **λ_cls at the final validated configs.** The λ_cls sweeps ran at B1′'s geometries and B2's
   64×3 d-guard; the c candidate has since moved to **32×4 at RW90** — λ_cls has never been
   probed there. And the single best non-collapsed cell of the entire B1′ sweep was d3
   λ_cls=4/dropout 0 (0.632, ~1.5× SE) — suggestive, never followed up at the final geometry.
   With P1's rollout fix landed, the λ_cls=0 fallback score (final rollout step) and the head
   logit are for the first time both clean; the question "is the head's logit a more
   fold/seed-stable direction score than regression micro-variation?" becomes answerable. For
   c specifically this matters beyond AUC: a working head is the designed exit from §0.1's
   embarrassment (production direction signal = micro-variation of a collapsed emitter) —
   thresholdable, prior-recalibratable (§4f machinery already shipped), and honest.
2. **The pure-classification arm (MSE weight → 0).** λ_cls=16 was tested, but at d3's MSE scale
   (~17) that is only parity — **the objective with the mean-attractor removed entirely has
   never been run.** If F5's attractor is what starves the encoder, deleting the MSE term is
   the cleanest possible test of it (research probe only: it abandons the magnitude output, so
   the RL env's potential contract breaks — a winner here opens a product-design question, not
   a deployment).

### What could go wrong

The strong prior from B1′/B2 is that λ_cls stays inert (it won 6/8 within-block comparisons
for the *control*). The pure-classification arm may simply reproduce a noisier logistic
regression (F3 measured LR val AUC ≈ 0.49–0.53 — below the current models). Both nulls are
cheap and close the head question durably, which has its own value: it ends the recurring
temptation to re-litigate head structure.

### First validation experiment

One sweep call per category at the validated configs (post-P1): cells
(λ_cls=0 control) / (λ_cls=4, MSE on) / (λ_cls=4, MSE off — a `magnitude_loss_weight=[1.0, 0.0]`
kwarg or equivalent), c: 3 repeats, d: 5. ~25 min compute. Score by Dir AUC *from the head
logit* with the collapsed-logit tripwire (logit std) active; gate at 1 effective SE paired
against control, plus the stability read-out (across-seed AUC std of the logit score vs the
regression score — the head can "win" by being no better on mean but tighter on spread).

---

## §6. P5 — Convolutional front-end (named direction 2): one defensible form, honestly weak

### What exactly would change

Not a conv stack in front of the LSTM — a **replacement of `linear_1`**. The current pre-LSTM
layer (`use_pre_lstm_fc_layer=True` in both validated configs) maps each scalar timestep
independently to `hidden` dims via `relu(w·x + b)` — a pointwise fan-out that adds no
cross-time information whatsoever. Replacing it with a causal `Conv1d(1 → hidden,
kernel_size ≈ 5)` puts learnable *local* context (multi-day motifs: momentum bursts, reversal
shapes, local-vol changes via rectified pairs of kernels) at exactly the same place in the
network, at near-parameter-parity: c 32-hidden: 64 → 192 params (+128); d 64-hidden:
128 → 384 (+256). Against ~34k–100k backbone parameters this is noise — structurally unlike the
architecture sweep's failed "wider/deeper" moves, because kernel weights are shared across all
window positions (every window position is a training example for the kernel; parameter count
grows with kernel width, not with RW or hidden size).

### Why it might help — and the honest verdict

- The single most effective intervention of the whole investigation — the 'returns'
  representation — **is itself a fixed width-2 convolution** ([−1, +1]·100). The proposal asks
  only: do *learnable, slightly wider* local filters add anything beyond that one hand-fixed
  filter? Framed that way it is a modest, continuous extension of the P3 fix, not a new
  architecture family (the Transformer's failure mode).
- The recurrence does not subsume this cheaply: an LSTM *can* represent local motifs, but must
  learn them through its state dynamics from a few hundred samples; a width-5 kernel encodes
  the same hypothesis class with ~5 numbers and translation-equivariant reuse.
- **The honest verdict on signal availability, though, is unfavourable.** The nameable patterns
  a small conv would extract — short momentum, MA-relationships, local vol, slope — are
  precisely F3's seven logistic-regression features, which scored ≈ nil val AUC at every frame
  tested. The fold-validated LSTM already beats that linear probe, so *some* nonlinear local
  extraction is happening; the conv is a second route to a feature class with direct evidence
  of near-emptiness, not a route to new signal. This is mostly a "another way to overfit at
  ~460 samples" candidate whose saving graces are parameter-neutrality and cheapness — hence
  P5, worth one pre-registered probe and nothing more.

### What could go wrong

- Multiple-comparison creep: kernel width, bank-vs-single, channel counts — every knob is a new
  seed-noise lottery ticket (§0.4). Discipline: **one pre-registered config** (single width-5
  causal conv, hidden channels, everything else frozen), no rescue sweeps on a null.
- Implementation friction, flagged now: the hidden-state-carry rollout reprocesses only the
  last timestep per forecast step (L639); a conv front-end needs the last `kernel_size`
  timesteps to embed the new step. Solvable (keep a small input tail), but it means the conv is
  *not* a pure drop-in for `linear_1` in the multi-step path — a real implementation-agenda
  cost to weigh against P5's weak prior.

### First validation experiment

Paired single-split at both validated configs (post-P1): `front_end ∈ [pointwise_fc, conv5]`,
c: 3 repeats, d: 5. ~20 min compute. Standard 1-effective-SE paired gate on Dir AUC, collapse
tripwires on. On a null: record it beside the volume null and close the "local patterns"
question; the conv bank / wider kernels are explicitly *not* the follow-up (that would be the
geometry-sweep-under-noise mistake Stage B §3d warned about).

---

## §7. Explicitly not proposed (and why, one line each)

- **Any backbone growth or third architecture family** — §0.3, three direct negatives; the
  256×4 below-chance result is as clear as such evidence gets.
- **Any additional raw input feature** (VIX, other indices, calendar, OHLC spreads) — volume
  was the best-motivated, zero-cost candidate and it *hurt* c significantly; the feature lever
  is de-prioritised until the d-volume fragile positive is either confirmed in folds or dies.
- **Gaussian NLL / predicted-variance loss now** — deferred behind §4's aux-head result; it
  confounds anti-atrophy with residual re-weighting and installs a new F5-shaped escape hatch
  (§4's variants discussion).
- **Vol- or difficulty-based sample re-weighting** — contradicts F8 (skill concentrates in
  exactly the samples it would down-weight) and shrinks d's effective n; stays gated as in
  Phase 2 §3f.
- **Deeper/regularised direction head, per-path optimizers, logit-magnitude consistency loss**
  — none touches a measured mechanism (§5's misattribution analysis).
- **Transformer revisit** — the negative is well-tested (dropout confound was caught and
  controlled, 8-seed confirmation ran); nothing in P1–P5 changes its evidence base except P1,
  and *if* P1 dramatically un-collapses the LSTM, a one-cell Transformer re-probe with the
  fixed feedback is a legitimate cheap footnote — after, not before.
- **Platt scaling / calibration work** — still Stage-C-fold-fed and pointless until a λ_cls>0
  config (§5) is actually adopted.
- **Cross-index Transformer pretraining (2026-07-21, deferred, not rejected).** Idea: pretrain
  the Transformer on other indices' own return sequences (S&P 500, Nasdaq, other European
  indices — `get_data_from_yahoo` in `preprocessing.py` already parametrises the ticker, e.g.
  `^GSPC`/`^IXIC`) before fine-tuning on DAX, to give the attention mechanism a larger effective
  sample count; keep the LSTM DAX-only as the simpler baseline it's benchmarked against. This is
  mechanistically distinct from the already-rejected "additional raw input feature" bullet above
  (that added a noisy *parallel channel*, e.g. volume, to the same DAX sequence; this adds more
  *training sequences* of the same univariate shape) and it targets the actual diagnosed
  Transformer failure mode directly: §0.4 found the Transformer's problem was seed-to-seed
  variance at fixed (small) sample count, not capacity — more effective pretraining data is the
  one lever in this document that addresses that mechanism head-on rather than fighting it.
  Not started because (a) it's a genuine engineering lift (multi-index data acquisition,
  cross-market normalisation/calendar alignment, a pretrain-then-fine-tune training loop) far
  larger than a sweep cell, and (b) per §0.3's 3-of-3 burden-of-proof discipline, any "add
  something" proposal should clear a cheap gate before a large investment. Recommended cheap
  gate before committing: pretrain on just one other index (e.g. S&P 500 via yfinance) at the
  existing best-known Transformer geometry, dropout=0, then fine-tune on d (cheapest to
  iterate); only extend to more indices / start real design work if that one cell beats the
  DAX-only Transformer baseline by more than seed noise (§0.4's ~0.02–0.07 AUC spread).

  **Update 2026-07-26** (`INSIGHT_ACTION_LOG.md` §0.3, `FINDINGS_LEDGER.md` #23): the dropout
  confound this bullet's diagnosis rested on has since been corrected — re-running at
  `dropout=0.0` (the config this bullet already assumed) did not reveal hidden seed-variance-only
  skill; it collapsed *more* completely (Pred Std Ratio ~0.00001, down from the confounded run's
  0.067–0.124) with Dir AUC at flat chance (~0.47–0.48). This is more consistent with a genuine
  **capacity/sample-size mismatch** (the fixed 256-hidden/6-layer/8-head architecture, unscaled
  per preset, vs. c/d's few-hundred-to-low-thousand training samples — the same "bigger hurts"
  region the 256×4 LSTM already failed in, §0.3 above) than with pure seed variance at adequate
  capacity. This doesn't invalidate cross-index pretraining as an idea (more effective training
  sequences would help a capacity/data mismatch too, not just variance) but it does add an even
  cheaper diagnostic gate that should run *before* the pretraining gate above: **re-run this same
  dropout=0/returns check at an LSTM-comparable Transformer geometry** (e.g. hidden size ~64,
  2–3 layers, 2–4 heads, no architecture change otherwise) — if a right-sized Transformer stops
  collapsing on DAX-only data, that's the cheapest possible fix and pretraining may not be needed
  at all; if it still collapses, that's stronger evidence the attention mechanism itself needs
  more effective samples than recurrence does at this data scale, strengthening the case for
  pretraining. Not run yet — queued as an agenda item, not executed this session.
  **Foundation-model fine-tuning (2026-07-26, deferred, not rejected)**: a further-out variant of
  the same "the Transformer needs more effective training data than DAX alone provides" idea —
  instead of pretraining a from-scratch Transformer on other indices, fine-tune (or zero-shot
  evaluate) an existing pretrained time-series foundation model (e.g. Chronos/TimesFM/Moirai-style
  architectures) on DAX. Would need its own feasibility investigation before any implementation
  work: a new dependency, licensing/local-inference-cost considerations, and adapting the model's
  native forecasting interface to this project's specific short-horizon KO-certificate direction-
  prediction task. Larger lift than cross-index pretraining; sequence after it, not before, and
  only if the pretraining gate itself shows promise.

## §8. Suggested sequence

1. **P1** rollout-feedback fix → paired gate → Stage C re-fold of the c candidate if PSR moves.
   Everything downstream inherits the fixed rollout.
2. **P2** ensemble post-processing on existing Stage C artifacts (can start same day; free).
3. **P3** λ_vol paired probe; **P4** λ_cls/pure-classification probe — both are ~half-day,
   compute-light, and independent given P1; run in either order or together (they share the
   sweep-call pattern but must not share a grid — one question per CSV, per the B1′ lesson).
4. **P5** conv probe last, only if appetite remains after 1–4's results are in — its prior is
   the weakest and its implementation friction the highest.
5. Whatever survives its single-split gate goes through the standard Stage C fold check before
   any production/preset conversation — no exceptions, per the Validation Hierarchy.

Every gate result — positive or null — gets one paragraph in
`DIRECTION_SIGNAL_INVESTIGATION.md`'s running record. Three clean nulls here would themselves
be a finding: with objectives, variance, structure, and inputs all probed to their cheap
limits, the honest next lever is data (roadmap Phase 3.1 real intraday / 3.2 exogenous
context), not architecture.
