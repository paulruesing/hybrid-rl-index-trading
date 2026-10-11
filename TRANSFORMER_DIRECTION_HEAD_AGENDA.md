# Transformer Direction-Head Agenda — porting the §4 fix to `TransformerModel`

Elaborated by Fable (design pass, 2026-07-11) for direct handoff to a coding agent. Companion to
`DIRECTION_SIGNAL_INVESTIGATION.md` (the design reference — §4 is what gets ported here),
`B1PRIME_VALIDATION_AND_B2_DESIGN.md` (LSTM geometry conclusions, not touched), and
`STAGE_C_WALK_FORWARD_AGENDA.md` / `src/pipeline/evaluation.py` (the fold harness this unlocks).

**Trigger (R3 audit, closed 2026-07):** the roadmap's long-deferred R3 item ("what's the current
state of the Transformer training code — what fails and why?") was answered by a real smoke run
against current code:

1. `use_start_token=False` **hard-crashes on the first training step** — `TransformerModel.forward`'s
   `decoder_input = encoder_output[: -1:, :]` slices the batch dimension, not the sequence dimension
   (marked `BUG(R3)` in-source, predictors.py ~L235), so the decoder positional-encoding add fails on
   shape. Irrelevant in practice: `use_start_token=True` is the constructor default and the only path
   in use. **Stays broken; out of scope here** (see §7).
2. `use_start_token=True` **trains without crashing** and reproduces the pre-fix LSTM pathology
   exactly (c1 geometry RW15/FH3, hidden=32, 2 layers, 4 heads, 8 epochs): `'ratio'` representation →
   Pred Std Ratio ≈ 0.0003 (full F1-style collapse, Val HR == always-up base rate); `'returns'` →
   Pred Std Ratio ≈ 0.119 (barely above the 0.1 tripwire — not the clear escape the LSTM achieved
   *with* the direction head).
3. **Verdict: the Transformer's forward/training path is not fundamentally broken.** The one missing,
   well-scoped piece is the §4 direction-classification head + composed BCE loss. `lambda_cls` /
   `class_balanced` are already threaded through `TransformerPredictor.__init__` (signature symmetry
   only); `TransformerModel.run_epoch` currently raises `NotImplementedError` the moment a
   `DirectionBCEWeightedMSELoss` arrives. This agenda removes that gate.

This is a **port of an already-validated design, not new invention**. Everywhere the LSTM pattern
transfers symbol-for-symbol, transfer it symbol-for-symbol; the single genuine design decision (§1)
is how to pool the encoder's *sequence* output into the single feature vector the head needs.

Signatures below are **normative**; code bodies are **illustrative** (match surrounding style, keep
the load-bearing comments). Line numbers are as of this writing — navigate by symbol once they drift.

---

## §0. Scope in one paragraph

Add `use_direction_head` to `TransformerModel` (`nn.Linear(d_model, 1)` fed by mean-pooled encoder
output), add `return_direction_logits` to its `forward` and `predict`, replace `run_epoch`'s
`NotImplementedError` with the LSTM's criterion-dispatch branch, and wire
`use_direction_head=self.lambda_cls > 0` into `TransformerPredictor.transformer_model`. Everything
above the model class (`NNPredictor` properties, `pt_metrics`, `evaluation.py`) is verified below
(§4) to be already architecture-agnostic, with exactly two small predictor-level edits: delete the
now-stale `except TypeError` shim in `NNPredictor.predictions_val` and update three stale "R3-gated"
comments. `lambda_cls=0` remains byte-identical to today's behaviour.

---

## §1. The design decision: pooling the encoder output for the head

### 1a. Why the LSTM analog does not transfer 1:1

LSTM (§4a/§4b of the investigation): the head is fed `encoder_features = temp_x` stashed at
`output_sequence_ind == 0` (LSTMModel.forward ~L593) — a single `(B, features)` vector, the hidden
state after ingesting the input window, captured **before** any recursive prediction feedback. Two
properties of that choice matter for the port:

- **Timing:** captured pre-feedback, so the direction logit cannot inherit collapse from the
  recursive magnitude rollout (F1/F4).
- **Sharing:** `encoder_features` is the *identical* tensor that feeds `linear_2`'s first-step
  magnitude prediction — the BCE gradient flows through the whole shared trunk (linear_1 + LSTM),
  which is the therapeutic mechanism (F5: give the input pathway a gradient that MSE never provided).

The Transformer's encoder produces `encoder_output` of shape `(B, seq_len, d_model)` — a sequence,
not a vector. Something must pool it. Note the Transformer actually makes the *timing* property
easier, not harder: `encoder_output` is computed once, **before** the decode loop, and the
autoregressive feedback (`decoder_input = torch.cat([...])`) and teacher forcing only ever mutate
`decoder_input` — they can never touch `encoder_output`. Any pooling of `encoder_output` is
decoupled from the recursive path *by construction*, a strictly stronger guarantee than the LSTM's
(where encoder and rollout share the same recurrent weights and only the capture point separates them).

### 1b. Options weighed

| Option | Verdict | Reasoning |
|---|---|---|
| **(1) Mean-pool `encoder_output` over the sequence dim** | **CHOSEN** | One line, no new parameters, no positional privilege, works for every RW (4–48 across presets), provably independent of decoder/BOS/teacher-forcing/rollout. BCE gradient flows into `linear_1` + encoder — exactly the input pathway F5 says atrophies. Standard practice for encoder classification heads. |
| (2) Last time-step `encoder_output[:, -1, :]` | Rejected | The encoder is full (non-causal) self-attention, so the last token *can* attend everywhere — but nothing structurally makes it a summary token; the model must *learn* to route a summary there (an extra burden, with learnable positional encodings init'd at std 0.05). Mean-pool gets the same information with zero learning burden. No advantage identified. |
| (3) Learnable CLS/attention-pooling query (new parameter) | Rejected for this pass | More invasive (new parameter, new init, checkpoint asymmetry), and it is an *architecture axis* — precisely the kind of thing the future Transformer sweep (the B1′/B2 analog, §7) should measure, not something to bake in before a baseline head exists. Also see 1c: this would make the class docstring true, but that is not a reason to add capacity. |
| (4) Decoder step-0 pre-projection features (`out[:, -1, :]` at `output_sequence_ind == 0`) | Rejected, designated fallback | The most literal port of the LSTM's "same tensor that feeds the first magnitude prediction". Verified: it *does* satisfy the timing argument — at step 0, `decoder_input` is only the BOS token; teacher forcing / feedback first alter `decoder_input` when building step 1, after step 0's `out` is already computed. So it is validly pre-recursive. Rejected anyway because (a) the decoder's *only* source of information about `x` is cross-attention over `encoder_output` — so decoder-step-0 features are themselves just a learned, attention-weighted pooling of `encoder_output` filtered through BOS-token + decoder self-attention machinery; option (1) is the same information with fewer moving parts and fewer failure modes (e.g. a degenerate constant-BOS query); (b) BCE gradients would flow through decoder weights that also serve every later rollout step, blurring the decoupling story the LSTM fix was built on; (c) the capture point sits inside the loop and is easier to break in future edits. If the mean-pooled head ever measures worse than the LSTM head at matched geometry, this is the first alternative to try — record that in the sweep agenda when it exists. |

**Normative choice: option (1).** `direction_features = encoder_output.mean(dim=1)` → `(B, d_model)`,
head `nn.Linear(self.d_model, 1)`. Computed only when `return_direction_logits=True` (no cost on the
default path).

One honest delta vs the LSTM to record in the code comment: the LSTM head shares the trunk *up to
and including* the features of the step-0 magnitude prediction; the Transformer head (option 1)
shares `linear_1` + encoder but **not** the decoder. The therapeutic mechanism is preserved — the
input pathway gets an input-dependent gradient — and the decoder benefits indirectly (its
cross-attention memory stops being a collapsed representation). This is a deliberate design
difference, not an oversight.

### 1c. The "attention pooling" docstring claim — reconciliation (do not silently ignore)

`TransformerModel`'s class docstring (predictors.py L65) claims *"Transformer model class with
attention pooling and learnable positional encoding."* **Verified against the current forward pass:
there is no attention-pooling layer anywhere in the class.** The only attention-based aggregation is
the decoder's cross-attention over `memory=encoder_output` — presumably what the docstring loosely
meant, or an aspirational leftover. Required edit: rewrite that line to describe what actually
exists after this change, e.g. *"Encoder-decoder Transformer with learnable positional encodings,
learnable BOS start token, autoregressive multi-step decoding with optional teacher forcing, and an
optional mean-pooled direction-classification head (§4b-T)"* — and do **not** implement a dedicated
attention-pooling layer to make the old claim true (option 3 above, future sweep axis).

---

## §2. `TransformerModel` changes (predictors.py, class at L63)

### 2a. `__init__` (L89)

New parameter, threaded after `use_start_token` (mirror `LSTMModel.__init__`'s placement discipline):

```python
use_direction_head: bool = False,
```

Docstring entry: copy `LSTMModel`'s `use_direction_head` entry (L432–437), adapting the mechanism
sentence: fed by the **mean-pooled encoder output** (computed before the autoregressive decode loop,
hence structurally independent of prediction feedback and teacher forcing), not by the recursive
magnitude rollout. Construction, placed **before** the `if init_weights:` call so `init_weights()`'s
`self.apply(_init_fn)` Xavier-initialises it like every other `nn.Linear` (verify this happens — it
does, `_init_fn` matches on `isinstance(module, nn.Linear)`):

```python
# optional direction-classification head (DIRECTION_SIGNAL_INVESTIGATION.md §4b, ported per
# TRANSFORMER_DIRECTION_HEAD_AGENDA.md §1): fed by mean-pooled encoder output (B, d_model):
self.use_direction_head = use_direction_head
self.direction_head = nn.Linear(self.d_model, 1) if use_direction_head else None
```

### 2b. `forward` (L192)

Normative signature (append-only — existing positional call sites `self(x, y, tf)` in `run_epoch`
and `self(x)` in `predict` stay valid unchanged):

```python
def forward(self, x: torch.Tensor, y: torch.Tensor = None, teacher_forcing_ratio: float = 0.5,
            return_direction_logits: bool = False) -> torch.Tensor:
```

Two insertions:

1. Immediately after `encoder_output = self.transformer_encoder(x)` (L227), before the decoder part:

```python
# §1 (agenda): pool the encoder sequence into the head's feature vector HERE -- before the
# decoder/BOS/teacher-forcing/autoregressive machinery below, so the direction logit is
# independent of the recursive magnitude rollout by construction (the Transformer analog of
# LSTMModel.forward's output_sequence_ind == 0 stash; here the decode loop cannot even reach
# encoder_output, a strictly stronger guarantee):
if return_direction_logits:
    direction_features = encoder_output.mean(dim=1)          # (B, seq_len, d_model) -> (B, d_model)
```

2. At the return (L284), the exact LSTM tail contract (LSTMModel.forward L602–610) including the
   legacy-checkpoint `getattr` guard and its explanatory comment:

```python
if return_direction_logits:
    head = getattr(self, 'direction_head', None)   # getattr: Transformer .pt files pickled before
    # this attribute existed have no `direction_head` submodule; nn.Module.__getattr__ raises
    # AttributeError on plain access, which would crash every legacy checkpoint the moment
    # return_direction_logits=True was requested (same guard as LSTMModel.forward):
    if head is None:
        raise RuntimeError("Model has no direction head (use_direction_head=False or legacy checkpoint).")
    return outputs, head(direction_features).squeeze(-1)      # ((B, n_forecast_steps), (B,))
return outputs
```

Return-shape note: `outputs` is `(B, n_forecast_steps)` by construction (L249) — same as LSTM after
its squeeze fix; the logit is `(B,)`. The tuple contract must match LSTM's exactly, since
`NNPredictor.predict` (L1728) and `predictions_val` consume it generically.

**Timing-argument flag (the structural difference the port must respect):** in the LSTM, "before
recursive feedback" is a *capture-point* property inside a loop over shared weights. In the
Transformer, the recursive/teacher-forced decode loop grows `decoder_input` but never writes to
`encoder_output`; pooling before the loop makes the timing property topological. The one place a
future editor could silently break this is moving the pooling inside the decode loop or deriving it
from `out`/`decoder_input` — the comment in insertion 1 exists to prevent exactly that.

### 2c. `run_epoch` (L286)

Delete the `NotImplementedError` block (L331–339) and replace with the LSTM dispatch
(LSTMModel.run_epoch L661–671), keeping the Transformer's y/teacher-forcing plumbing intact in both
branches:

```python
# the criterion decides the forward path (§4b): a composed DirectionBCEWeightedMSELoss needs the
# direction logit alongside the regression output; every other criterion uses the unchanged
# single-output forward, so legacy behaviour is untouched:
if isinstance(loss_criterion, metrics.DirectionBCEWeightedMSELoss):
    out, logits = self(x, y, teacher_forcing_ratio if is_training else 0, return_direction_logits=True)
    loss = loss_criterion(out.contiguous(), y.contiguous(), direction_logits=logits)
else:
    out = self(x, y, teacher_forcing_ratio if is_training else 0)
    loss = loss_criterion(out.contiguous(), y.contiguous())
```

Notes: (i) the composed branch runs for **both** training and validation epochs when
`lambda_cls > 0` — that is the deliberate §4d asymmetry already implemented architecture-agnostically
in `NNPredictor.run_training` (L1587–1604, `val_criterion = self.train_loss_criterion if
self.lambda_cls > 0 else self.loss_criterion`); nothing to re-decide here. (ii) The validation
epoch passes `teacher_forcing_ratio=0` (existing behaviour), so validation logits come from the same
pre-loop pooled features either way — teacher forcing cannot influence the logit at all (§2b). (iii)
`DirectionBCEWeightedMSELoss` is confirmed architecture-agnostic: pt_metrics.py L146–155 operates
purely on `(predictions, targets, direction_logits)` tensors, builds labels from `targets[:, -1] >
1.0`, and moves its BCE buffer to `direction_logits.device` — zero changes needed.

### 2d. `predict` (L355)

`TransformerModel` has its **own** `predict`, separate from `LSTMModel.predict` (L686) — confirmed;
they do not share code. Port the kwarg and tuple contract exactly (LSTMModel.predict L686–730):

```python
def predict(self, dataloader, device='cpu', return_direction_logits: bool = False):
```

Body: inside the existing `no_grad` loop, mirror the LSTM's branch — `out, logits = self(x,
return_direction_logits=True)` when requested (keyword form; `y` stays absent ⇒ no teacher forcing at
inference), accumulate `direction_logits` alongside `predictions`, return `(predictions,
direction_logits)` when requested, plain `predictions` otherwise. Copy the docstring Returns section
from the LSTM verbatim. (Style note: LSTMModel.predict uses the `np.concat` alias at L725; use
`np.concatenate` here, matching the Transformer method's existing line 382 — do not propagate the
alias.)

---

## §3. `TransformerPredictor` changes (predictors.py, class at L2005)

1. **`transformer_model` property (L2184–2194):** add `use_direction_head=self.lambda_cls > 0,` to
   the `TransformerModel(...)` construction — the exact mirror of `LSTMPredictor.lstm_model` L1958.
   This is the *only* functional line; `lambda_cls`/`class_balanced`/`input_representation`/
   `lambda_dir`/`weight_decay` are all already accepted and forwarded to `NNPredictor` by
   `TransformerPredictor.__init__` (verified L2042–2074 — nothing to add to the signature).
2. **Constructor comment (L2043–2046):** the "threaded for constructor-signature symmetry only …
   R3-gated … raises NotImplementedError" comment becomes false. Replace with the LSTM-style plain
   parameter comments (`# direction-classification-head BCE weight (training objective only)` etc.).
3. **`transformer_model` setter (L2204):** no change — it infers `use_start_token`/heads/size/layers
   from a loaded module and never touches `direction_head`; legacy checkpoints stay loadable, and the
   §2b `getattr` guard covers the only path that could reach the missing attribute. (Optional, cheap:
   also infer `self._use_direction_head`-equivalent state — **don't**; the predictor has no such
   attribute, `lambda_cls` is the single source of truth, same as the LSTM side.)

---

## §4. `NNPredictor`-level audit — what is already architecture-agnostic (verified symbol-by-symbol)

Claim-by-claim verification of the plumbing, against the current code. "Agnostic" = written entirely
against `self.` properties / `self.nn_model.predict(...)` / tensors, with no LSTM-specific reach-ins
(nothing accesses `self.nn_model.direction_head` directly anywhere — confirmed by grep).

| Symbol (predictors.py) | Verdict | Notes |
|---|---|---|
| `predictions_val` (L1230–1247) | **Needs one edit** | The generic call `self.nn_model.predict(..., return_direction_logits=True)` is agnostic, but the `try/except TypeError → NotImplementedError("...R3-gated")` wrapper (L1237–1244) exists *only* because `TransformerModel.predict` lacked the kwarg. After §2d it is dead code — worse, it would relabel any genuine `TypeError` raised inside a forward pass as a misleading "R3-gated" error. **Delete the try/except; keep the plain call.** |
| `direction_scores_val` (L1347–1361) | Agnostic, zero changes | Branches on `self.lambda_cls`, reads `self._direction_logits_val` / `self.predictions_val` only. The decoupling seam works for a Transformer logit unchanged. |
| `dir_auc_val` (L1364) / `balanced_accuracy_val` (L1369) | Agnostic, zero changes | Pure calls into `evaluation.direction_auc` / `balanced_accuracy`, which are generic over `scores`/`labels` (evaluation.py — numpy-only, no model types). |
| `prediction_std_ratio_val` (L1376) | Agnostic, zero changes | numpy over `predictions_val`/`Y_val`. |
| `_direction_threshold` (L1388) / `train_prior` (L1180) / `pos_weight_used` (L1192) | Agnostic, zero changes | All route through `lambda_cls`/`train_loss_criterion`/`Y_train`. |
| `train_loss_criterion` (L1272–1303) | Agnostic, zero changes | Builds `DirectionBCEWeightedMSELoss` from `Y_train` + `class_balanced`; no model reference. |
| `run_training` (L1543) incl. the §4d `val_criterion` asymmetry (L1599) | Agnostic, zero changes | Dispatches through `self.nn_model.run_epoch(**run_epoch_kwargs)`; the Transformer's extra `teacher_forcing_ratio` kwarg keeps its default. Checkpoint/early-stop selection on the composed loss therefore applies to the Transformer automatically — intended. |
| `NNPredictor.predict` (L1678), head branch L1725–1732 | Agnostic **after §2b**, zero changes | Calls `self.nn_model(input_tensor, return_direction_logits=True)` by keyword — valid against the new forward signature (`y=None` ⇒ no teacher forcing). §4f recalibration, `tendency`, and the tuple-append contract all transfer. |
| `pt_metrics.DirectionBCEWeightedMSELoss` (L116–155) | Agnostic, zero changes | Tensors only (§2c note iii). |
| `evaluation.direction_auc` / `auc_se` / `balanced_accuracy` | Agnostic, zero changes | Generic `scores`/`labels`; consume a Transformer logit unchanged. |

Net predictor-level work beyond §3: **one deletion** (`predictions_val`'s shim) and stale-comment
cleanup (§3.2 plus the `run_epoch` gate comment removed in §2c). The prompt-level summary that "only
the model-level wiring is missing" is confirmed, with the `predictions_val` shim as the one
correction — it is not merely unnecessary post-port, it must be removed.

---

## §5. Verification & smoke-test plan

Throwaway scripts (like the B1/Stage-C probes — do not commit); pinned assertions where exactness is
claimable. Cheap geometry throughout: **c1 frame** (`sampling_rate_minutes=60*14`,
`daily_prediction_hour=16`, `predict_before_daily_prediction_hour=True`, RW15/FH3), small
architecture (`hidden_transformer_layer_size=32`, `n_transformer_layers=2`, `n_transformer_heads=4`),
8 epochs — the exact R3-audit probe, so the audit's numbers are the before-picture.

1. **`lambda_cls=0` identity regression (byte-identical claim):** seeded (fixed `torch.manual_seed` +
   `np.random.seed`) 3-epoch `TransformerPredictor` run on pre-change vs post-change code, `'ratio'`,
   `lambda_cls=0`: final `loss_train`/`loss_val` floats and `predictions_val` arrays must be exactly
   equal (`np.array_equal`). This holds by construction — the default path adds only an untaken
   `if return_direction_logits:` branch and an untaken isinstance branch; `use_direction_head=False`
   ⇒ no new parameters ⇒ identical RNG consumption at init. If it does **not** hold, the likeliest
   culprit is accidental head construction changing parameter-init RNG order — fix, don't rationalise.
   Also assert `train_loss_criterion is loss_criterion` (identity, §4g.1's tripwire).
2. **Composed loss trains without crashing, both representations:** `lambda_cls=4`,
   `class_balanced=True`, × `input_representation ∈ {'ratio', 'returns'}`, 8 epochs. Assert training
   completes, and record (not assert) `dir_auc_val`, `balanced_accuracy_val`,
   `prediction_std_ratio_val`, logit std `np.std(direction_scores_val)`. Sanity bounds only:
   AUC ∈ [0, 1] and not NaN (val block has both classes at c1), Bal Acc ∈ [0, 1],
   `pos_weight_used == (1-π)/π` with `π = train_prior ∈ (0.5, 0.6)` at c1. **Expectation setting
   (investigation §0): the head may still find ≈ nil signal — AUC ≈ 0.5 reported honestly is a valid
   outcome; the pass/fail here is "computes, composes, doesn't collapse silently", not "beats
   anything".** If the `'ratio'` regression side still shows `Pred Std Ratio < 0.1`, that mirrors the
   LSTM finding and is a *finding*, not a failure.
3. **Metric-stack round trip:** for run 2, also compute `hit_rate_val`, `loss_val` (must recompute on
   the **plain** criterion — cross-config comparability contract, §4d), and one
   `predict(return_tendency=True)` call on a fresh RW-sized window: returns
   `(predictions, dates, direction_probability, tendency)` with `direction_probability ∈ (0, 1)`.
   Under `'returns'`, feed `rolling_window_size` raw prices (the diff happens inside — L1704–1706).
4. **Legacy-checkpoint compatibility:** `data/saved_models/transformer/` is empty as of this writing,
   so synthesise the legacy case: build a `TransformerModel(use_direction_head=False)`, additionally
   `del m.use_direction_head; del m.direction_head` (simulating a pre-attribute pickle),
   `torch.save`/`torch.load` the full module, wrap in a `TransformerPredictor` via
   `load_model_from_pt_file`, and (a) run plain `predict()` — must not raise (default path never
   touches the attribute); (b) call `forward(..., return_direction_logits=True)` — must raise the
   clean `RuntimeError`, not `AttributeError`. Also re-run the LSTM side's existing check once
   (`PredictorManager.add_predictors_from_dir` over `data/saved_models/` + one `predict()` each) to
   confirm nothing regressed for the mixed-architecture manager path.
5. **Gate removal is total:** grep — no remaining `NotImplementedError`/"R3-gated" strings tied to
   `lambda_cls` in `predictors.py`; the two docstring/comment sites in `evaluation.py` (L412) and
   `TransformerPredictor.__init__` are updated per §3/§6.
6. **Collapse tripwire discrimination (the §4g.5 analog):** one c1 Transformer with `lambda_cls=0`
   `'ratio'` (known collapser per the R3 audit) must show `prediction_std_ratio_val < 0.1`; the
   `lambda_cls=4` runs' logit std is recorded against the `collapsed-logit` threshold (0.05) from
   investigation §7.

Cost: all six items are minutes each at the probe architecture; the whole plan is < 1 hour.

---

## §6. Walk-forward harness claim — verified, with one flagged caveat

Claim to verify: *"once this head lands, Transformer becomes usable in the Stage C harness with zero
harness changes."*

- **`walk_forward_validate` (evaluation.py L378): TRUE.** `architecture='Transformer'` dispatches
  `predictor_cls = TransformerPredictor` (L459); `config` is a passthrough `**config` into the
  constructor; every recorded metric routes through architecture-agnostic predictor properties
  (L510–537: `predictions_val`, `direction_scores_val`, `hit_rate_val`, `prediction_std_ratio_val`,
  `balanced_accuracy_val`, `loss_val`, …). No code change needed. The docstring line L411–412
  ("Threaded for signature symmetry only; the Transformer path is R3-gated -- do not run it") must be
  updated (doc-only) to "supported since TRANSFORMER_DIRECTION_HEAD_AGENDA.md landed".
- **Caveat (flagged, do not fix in this pass):** the CSV persistence layer around it is
  **LSTM-keyed**. `_fold_row`/`_error_row` (evaluation.py L628–654) iterate `STAGE_B_CONFIG_KEYS`
  (predictors.py L2989), which includes `hidden_lstm_layer_size`/`n_lstm_layers` and does
  `row[key] = config[key]` — a Transformer config dict (which instead carries
  `hidden_transformer_layer_size`, `n_transformer_layers`, `n_transformer_heads`, `use_start_token`)
  would `KeyError` in the CSV drivers, and its own architecture kwargs would go unrecorded. So:
  **direct `walk_forward_validate` calls work with zero changes; the Stage-C CSV driver needs a
  small per-architecture key-list touch before the first *persisted* Transformer walk-forward run.**
  That touch belongs to the future Transformer sweep agenda (§7), not here — record it there.

---

## §7. Explicit non-goals

- **No fix for `use_start_token=False`** — the `BUG(R3)` batch-dim slice stays broken and commented;
  `True` is the default and the only used path. Fixing it without a sweep that would exercise it is
  untestable dead-code work.
- **No Transformer geometry/architecture/loss-design sweep** — no λ_cls grid, no dropout/representation
  crossing, no pooling-variant comparison (options 2–4 of §1b), no d_model/heads/layers exploration.
  That is the B1′/B2-analog *next* step, gated on this head existing, and gets its own agenda with
  cost anchors measured on the post-port code.
- **No changes to the walk-forward harness code** (`walk_forward_validate` verified zero-change in
  §6); the STAGE_B_CONFIG_KEYS/CSV caveat is explicitly deferred to the sweep agenda.
- **No attention-pooling layer** — the stale docstring is corrected (§1c), not fulfilled.
- **No production/`preset_type_dict` changes** — the head ships default-off (`lambda_cls=0` ⇒
  byte-identical legacy behaviour, verified §5.1); nothing deploys from this change.
- **No LSTM-side changes** — `LSTMModel`/`LSTMPredictor` and `pt_metrics.py` are untouched
  (`DirectionBCEWeightedMSELoss` confirmed agnostic as-is).
- **No b-category runs** — b stays quarantined per investigation F7/§8 regardless of architecture.

## §8. Order of operations (commit-sized)

1. §2a/§2b/§2d `TransformerModel` head + forward + predict; §1c docstring fix (commit).
2. §2c `run_epoch` dispatch (gate removal) + §3 `TransformerPredictor` wiring/comments + §4's
   `predictions_val` shim deletion + evaluation.py L412 doc note (commit).
3. §5 verification suite run; paste the six results into the commit message or a short note in this
   file's header (commit, code-free unless a defect surfaced).
