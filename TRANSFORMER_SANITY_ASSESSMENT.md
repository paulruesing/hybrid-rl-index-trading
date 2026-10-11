# Transformer Sanity-Check Assessment (2026-07-12)

Assessment of the 2026-07-11 Transformer direction-head sanity runs
(`output/stage_b_sweeps/2026-07-11 21_36_22 Transformer sanity {c RW90 FH8, d RW56 FH6}.csv`),
written after re-verifying the CSVs, the shipped `db1b7a5` code, and the LSTM precedent documents.
This is an opinion document, not an agenda.

**Verdict in one paragraph:** Do not conclude anything about the Transformer architecture yet —
the sanity check has an uncontrolled confound that the LSTM investigation specifically identified
as a collapse lever. The runs silently used `TransformerPredictor`'s default **`dropout=0.3`**
(it was never passed, so it appears in neither the grid axes, the constants sidecar, nor any CSV
column), while every LSTM conclusion these runs are being compared against — including "'returns'
escapes collapse" itself — was established at **`dropout=0.0`**, and `B1PRIME_VALIDATION_AND_B2_DESIGN.md`
§1.4.1 explicitly found dropout=0.0 to be a real secondary collapse lever (d1 crosses the PSR
tripwire *only* in its dropout=0.0 cells; dropout=0.0 gives equal-or-higher PSR in 5 of 6
comparisons; mechanism = F5, dropout noise burying weak input-conditional gradients). The
architecture questions (8 dims/head, 1× feedforward ratio) are legitimate but secondary: they
should not be probed until the one variable that was supposed to be controlled and wasn't has been
re-run at 0.0. That re-run costs about three minutes.

---

## 1. What the runs actually were (verified)

Shipped code (`db1b7a5`, read directly, matches `TRANSFORMER_DIRECTION_HEAD_AGENDA.md`): mean-pooled
encoder head (`predictors.py` L261–262, L318–326), criterion dispatch in `run_epoch` (L379–384),
`use_direction_head=self.lambda_cls > 0` wiring (L2240). The CSV numbers in the task summary check
out exactly, including the earlier single-seed reproduction (d λ=4/seed 0: AUC 0.5839, PSR 0.0458).

| | c (RW90/FH8) | d (RW56/FH6) |
|---|---|---|
| Runs collapsed (PSR < 0.1) | 12/12, max 0.067 | 11/12, exception 0.124 (λ=0/seed 0) |
| Dir AUC range | 0.450–0.625, seed-noise around ~0.5 | 0.571–0.689, all above chance |
| Epoch budget / patience | 30 / 10 | 40 / 10 |
| Runs that hit the epoch cap | **4/12** (best epochs 21–27) | **0/12** (all early-stopped, max ran 37) |
| Runtime per run | ~78–148 s | ~11–19 s |

Two things the summary didn't flag, both verified against the CSVs and code:

1. **`dropout` was never passed.** `dropout` is in `STAGE_B_CONFIG_KEYS`, so had it been passed
   even as a constant it would have been backfilled into every row; it is absent from the CSVs and
   from `_constants` in both sidecars. Therefore the class default applied: `TransformerPredictor`
   `dropout: float = 0.3` (predictors.py L2082). This also violates B1′'s own recorded convention
   ("every Stage-B-relevant parameter is passed as a singleton list, never omitted") — the sweep
   configs are not self-describing on the one axis the LSTM history says matters second-most.
2. **The d runs were not epoch-starved; some c runs were.** All 12 d runs early-stopped before the
   40 cap, so raising the d budget changes nothing under patience 10. In c, 4/12 runs hit the
   30 cap with best epoch inside the patience window (LSTM's c budget was 60) — mild, real, but
   secondary.

## 2. The dropout confound dominates everything else

The comparison the sanity check is implicitly making is "Transformer at the LSTM winners'
geometry/representation/λ grid". But the LSTM baselines it's compared to ran at dropout 0.0
(verified: the B2 geometry sweeps pin `dropout=[0.0]` in their sidecars), and the LSTM evidence is
direct, not analogical:

- B1′ §1.4.1: within 'returns', **d1 crosses the collapse tripwire only at dropout=0.0** (PSR
  0.117/0.120 vs 0.073/0.075 at dropout=0.3). Note how closely the Transformer d-numbers
  (0.046–0.124) resemble the LSTM's *dropout=0.3* cells, not its dropout=0.0 cells.
- The winning configs (c 32×4, d 64×3) are both dropout=0.

And the confound is *worse* for a Transformer than the raw 0.3 suggests: `LSTMModel`'s dropout is
applied only between stacked LSTM layers, whereas `nn.TransformerEncoderLayer`/`DecoderLayer` apply
`dropout=0.3` at the attention weights, after self-attention, inside the FFN, and after the FFN —
in every one of the 2 encoder + 2 decoder layers. At d_model=32 with `dim_feedforward=32`, that is
a very large noise injection into a very narrow model, on top of an MSE objective whose bias-only
solution is already a strong attractor (F5). The observed outcome — regression output variance
crushed while the representation still carries ranking signal (§4 below) — is exactly the signature
that mechanism predicts.

For same-split context (LSTM B2 geometry sweep, λ=0, dropout=0, 64×3):

| Split | LSTM Dir AUC | LSTM PSR | Transformer λ=0 Dir AUC | Transformer PSR |
|---|---|---|---|---|
| c RW90/FH8 returns | 0.582–0.606 | 0.069 / 0.226 / 0.251 (1/3 collapsed) | 0.450–0.576 | 0.020–0.067 (3/3 collapsed) |
| d RW48 & RW64, FH6 returns (nearest to RW56) | 0.481–0.619 | 0.114–0.493 (mostly clear) | 0.576–0.601 | 0.050–0.124 (2/3 collapsed) |

On AUC the d-Transformer is already *competitive with the LSTM at matched conditions it didn't get
to run under*. On PSR it looks like the LSTM's dropout-0.3 cells. That is not what "architecture
fundamentally can't do this" looks like; it is what "ran with the regularisation the LSTM already
ruled out" looks like.

## 3. The specific questions

### 3a. Is 8 dims/head the bottleneck? Plausible secondary suspect, unproven, don't probe it first

Read against the code: `d_model = hidden_layer_size = 32`, 4 heads → 8 dims/head (the
`n_heads = d_model` fallback at L127–130 doesn't trigger since 32 % 4 == 0 — note that fallback
would give 1 dim/head, so never rely on it). The genuinely anomalous number is less the 8 dims/head
than **`dim_feedforward = hidden_layer_size`** (L140/L156): a 1× FFN ratio where the standard is
4×. So the per-layer capacity is well below what "a d_model=32 Transformer" usually means. Also
note these two are entangled by construction — widening `hidden_transformer_layer_size` to 64
widens d_model, dims/head (16 at 4 heads), *and* the FFN together; there is no independent FFN knob
without a code change. That entanglement is worth recording for the eventual sweep agenda, but it
also means a single "hidden=64" probe is a clean *joint* capacity probe.

Why not first, though: the LSTM's winners are themselves tiny (c winner is 32 hidden), the
d-Transformer's encoder demonstrably extracts above-chance signal at this width (AUC 0.57–0.69),
and capacity was a *controlled* variable while dropout was an *uncontrolled* one. Experiment design
says fix the uncontrolled one first.

### 3b. Too few epochs? For d, demonstrably no; for c, mildly yes

d: all 12 runs early-stopped (max 37 of 40); under patience 10 a bigger budget is unreachable —
more epochs cannot be d's problem as configured. c: 4/12 runs hit the 30 cap with the best epoch
still inside the patience window, and the LSTM's own c budget was 60 — so c was somewhat
under-budgeted *relative to the LSTM's own regime*, before even invoking "Transformers need more".
Practical consequence: any c re-run should use `n_train_epochs=60` to remove the objection cheaply,
but epochs is not the primary suspect anywhere, and for d it is ruled out.

### 3c. Is d's "collapsed but real AUC" informative? Yes — and it argues *against* fundamental rethinking

This is precisely the collapsed-'ratio'-LSTM signature (B1′ §1.4 caveat 3: d3 ratio models at PSR
0.001–0.035 ranked AUC 0.643–0.644 via micro-variation). The precedent's meaning transfers: the
model's representation contains genuine ranking signal; the failure is confined to *output
variance* on the regression path. Two refinements specific to this run:

- At λ=0 the AUC is scored from regression micro-variation (`direction_scores_val` falls back to
  `predictions_val[:, -1] - 1.0`); at λ>0 it is the head logit. So the d-table says *both* channels
  find signal: micro-variation tightly at ~0.58–0.60 (seed std 0.013), the head more noisily but
  reaching higher (0.655–0.689 at λ∈{1,4,16}). The mean-pooled head is not dead — it is at least as
  good a scorer as the micro-variation, just higher-variance across seeds.
- The precedent also says what this pattern is *not* evidence for: it does not suggest pushing
  λ_cls harder (the LSTM's λ sweep never rescued PSR either; λ_cls shapes the classifier, not the
  regression variance), and B1′ deliberately kept λ=0 as default with a cheap guard. Same posture
  applies here.

So: informative, not a red herring — it localises the failure to the known F5 variance-attractor
mechanism rather than to "no signal", and that mechanism's strongest known aggravator in this
codebase is dropout. It converges on the same next step as §2.

### 3d. The single cheapest decisive experiment

**Re-run the d sanity block with exactly one change: `dropout=[0.0]`** (passed as a singleton list
so it lands in the CSV, per B1′'s convention).

- Config: d frame (RW56/FH6, `sampling_rate_minutes=4200`), `input_representation=['returns']`,
  `hidden_transformer_layer_size=[32]`, `n_transformer_layers=[2]`, `n_transformer_heads=[4]`,
  `lambda_cls=[0.0, 4.0]`, `dropout=[0.0]`, `class_balanced=[True]`, `weight_decay=[0.0]`,
  `lambda_dir=[0.0]`, `n_train_epochs=40`, `early_stopping_patience=10`, `n_repeats=3`, `base_seed=0`.
- Cost: 6 runs × ~11–19 s ≈ **2–3 minutes** (d runtimes from the CSV). Dropping λ∈{1,16} keeps it
  single-question; they added nothing in the sanity data.
- **"Worth a full sweep":** ≥ 2 of 3 seeds in either λ cell cross PSR ≥ 0.1 (ideally into the LSTM-
  like 0.15–0.45 band) with Dir AUC holding ≥ ~0.57. Then dropout was the blocker, the Transformer
  is behaving like the LSTM one lever behind, and the B1′/B2-analog sweep is justified — with
  dropout pinned to 0.0 (plus a 0.3 guard cell) and architecture (hidden 32/64, heads 2/4) as sweep
  axes, not sanity-check assumptions.
- **"Rethink before investing":** still ≤ 1 of 3 seeds above PSR 0.1 at dropout=0.0. Then the
  variance failure is not the shared F5 mechanism, and the architecture becomes the prime suspect —
  the *next* single-variable probe is `hidden_transformer_layer_size=[64]` (16 dims/head + 64-wide
  FFN in one move, ~same runtime class), and only if that also stays collapsed does "fundamental
  rethinking" (pooling variant §1b-4, teacher-forcing interaction, decoder-free variant) become the
  honest conclusion. A full geometry sweep is not worth running while every cell collapses.

The c re-run (dropout 0, 60 epochs) is the natural *second* probe if d un-collapses — at ~2 min/run
it is ~25 minutes and combines two changes, which is exactly why it shouldn't be the first probe.

## 4. Bottom line

The sanity check, as run, cannot support the conclusion "the direction-head fix doesn't unlock the
Transformer". It ran with 0.3 dropout in every attention and FFN sublayer — a condition under which
the *LSTM* also fails the tripwire — through parameter omission, not decision, and it is invisible
in the CSVs. The d-category evidence actively suggests the Transformer is one controlled variable
away from the LSTM's behaviour: real, seed-stable ranking signal (AUC up to 0.69) trapped under
collapsed output variance, the exact F5 signature. Spend three minutes on the dropout=0 re-run
before spending any opinion on architecture.
