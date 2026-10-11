# B1′ Validation and B2 Design

**Date:** 2026-07-07. **Inputs:** the four `output/stage_b_sweeps/2026-07-07 * Stage B1prime * sweep.csv` files (+ `.constants.json` sidecars), `src/pipeline/predictors.py` @ `b959b6a`, `DIRECTION_SIGNAL_INVESTIGATION.md` (F1–F8, §6–§7), `STAGE_B_VALIDATION_AGENDA.md` (§3a–3e, §4).

**Verdict in one paragraph:** The hasty analysis' *directional* conclusion survives independent re-derivation — `input_representation='returns'` is the lever that breaks the F1 collapse for the d-category, 'ratio' never escapes anywhere, b1 shows nothing and stays out of B2. But four of its supporting claims are wrong or incomplete: (1) the corruption count is **10 rows, not 8** (3 per d-file, not 2), and the first corrupted row per file is *not* visually identifiable; (2) worse, **the corrupted rows pass `rank_stage_b_results`' filters** and would sit at the *top* of any ranking of these CSVs — nobody flagged this; (3) "lambda_cls=0 was never beaten" is **false in detail** — the single best non-collapsed cell in the entire sweep is d3 λ_cls=4/dropout=0.0 (Dir AUC 0.632); (4) "regardless of dropout" understates dropout's *secondary* role: within the returns representation, d1 only crosses the collapse tripwire in its dropout=0.0 cells. There is also an honest caveat the hasty analysis missed entirely: on Dir AUC, the *collapsed* ratio models already rank at 0.59–0.64 on d — 'returns' restores output variance (the necessary condition for tradeable predictions) but has **not yet demonstrated more ranking signal** than the collapsed models' micro-variation. B2 is a GO under §7's gate (via d3, strong; d1, eligible), designed below.

---

## Part 1 — Independent re-derivation

### 1.0 Row provenance (established independently of the row-position heuristic)

Each CSV is the concatenation of three calls to `run_stage_b_sweep` sharing one `results_csv_path`:

| Block | b1 / c1 (n_repeats=2) | d1 / d3 (n_repeats=3) | Identified by |
|---|---|---|---|
| 'ratio' base grid, λ_cls {0,1,4,16} × dropout {0.3,0.0} | rows 0–15 | rows 0–23 | `lambda_cls` column runs 0,0,…,1,1,…,4,…,16 in exactly grid-product order with Repeat cycling 0..n−1 |
| class-balance probe (no grid axes) | rows 16–17 | rows 24–26 | column-shifted garbage (see 1.1); `lambda_cls` column contains 0,1,2… = the *Seed* values |
| 'returns' block, λ_cls {0,4} × dropout {0.3,0.0} | rows 18–25 | rows 27–38 | matches the sidecar's `_grid_axes` (`lambda_cls` [0,4] × `dropout` [0.3,0]) and `_constants.input_representation: "returns"` — the sidecar is overwritten per call, so it describes the **last** call |

Cross-checks beyond position: (a) the sidecar fingerprints the last call exactly as described; (b) b1's `n Train Samples` = 2,374 matches §7's predicted "true b1 has ~2,374 train samples" — confirming the F7 60-min-data fix was live; (c) the Pred Std Ratio distribution is bimodal precisely at the block boundary; (d) Seed/Repeat cycle 0..n−1 within each block, resetting at block boundaries. Provenance is solid; the hasty analysis' split points were **correct** (no off-by-one).

### 1.1 Bug 1 (positional-append corruption): fix verified, but the claim's details are wrong

**The fix is real and in the code.** Commit `b959b6a` ("Fix silent CSV column misalignment on multi-call sweep appends"), `_write_incremental` in `predictor_parametrisation_loop` (`src/pipeline/predictors.py` L2798–2813): before appending, the row is `reindex`ed to the existing file's header (`pd.read_csv(path, nrows=0).columns`); columns in the row but not in the header are dropped with a printed warning.

**Soundness assessment:**
- Column absent from a later row (param constant in that call) → reindex fills NaN. Correct; `rank_stage_b_results` groups with `dropna=False`, so NaN-keyed groups survive.
- Column entirely **new** in a later call → **dropped** (with a console warning only). This is safe against misalignment but *lossy*: the first call to a fresh CSV fixes the schema forever. Consequence for callers: the first call must already carry every column you will ever want (another reason for the all-lists rule, §2.3).
- Crucially, **the fix does not solve Bug 2**: if two calls pass `input_representation` as a bare string constant, both produce identical key sets, reindex is a no-op, and the rows remain indistinguishable. The fix removes *corruption*; it does not make rows *self-describing*.
- The commit message claims "Verified against the exact failure pattern" — there is **no committed unit test** (`tests/` contains only `test_evaluation.py`); the verification was ad hoc. Acceptable, but the claim overstates.

**Corrections to the summary's description of the damage:**
- Count: **2 rows in b1 and c1, 3 rows in d1 and d3** (= n_repeats each), i.e. **10 corrupted rows total, not "exactly 2 per preset" (8)**. The fix's own commit message repeats the wrong count.
- "Visually identifiable via impossible dropout values": only partially. The probe rows' `dropout` column actually contains the **Repeat** value (the probe call had no grid axes, so its rows start at `Seed`, shifting everything left by two columns). Repeat 0 → `dropout=0.0`, a *perfectly plausible* value — rows 16 (b1, c1) and 24 (d1, d3) look legitimate at a glance. Only Repeat ≥ 1 rows show the impossible 1.0/2.0. `dropout=2.0` exists only in the d-files.

### 1.2 NEW FINDING (unflagged so far): the corrupted rows would poison any ranking of these CSVs

The corrupted rows have `Error = NaN` (the shifted row had two fewer fields than the header, so the trailing `Runtime s`/`Error` cells are empty) and `Val HR` ≈ 0.93–1.00 (actually the shifted *Naive Val Loss*). `rank_stage_b_results`' row filter (L3032–3035) keeps rows where Error is `''` **or `'nan'`** and `Val HR` is non-NaN — **all 10 corrupted rows pass**. Consequences if these CSVs are ranked as-is:

- Fake configs `(lambda_cls, dropout)` = (1,1) and (2,2) appear, with `HR edge` up to **+0.29** (d3: "Val HR" 0.9285 vs "Always-Up" 0.639 — both garbage) — they would **sort to rank #1**.
- Worse, the Repeat-0 probe row keys to **(0.0, 0.0) — a real config group** — and its garbage `Val HR` ≈ 0.97–1.00 gets averaged in: e.g. b1's real (0,0) group mean Val HR would move from 0.5305 to ≈ 0.687.

**Action required:** never feed these four CSVs to `rank_stage_b_results` without first dropping rows 16–17 (b1, c1) / 24–26 (d1, d3). A robust filter (works for any similarly-damaged legacy file): drop rows where `Runtime s` is NaN. Snippet in §2.7.

### 1.3 Bug 2 (input_representation never recorded): mechanism verified, contamination real

- **Grid-detection rule confirmed:** L2766, `grid_params = {k: v ... if isinstance(v, list)}`; constants are folded into `model_kwargs` (L2837–2839) but the row skeleton is `dict(params)` + Seed/Repeat only (L2833–2835) — constants never become CSV columns.
- **Column absent confirmed:** none of the four CSVs has an `input_representation` (or `class_balanced`) column — verified directly against the headers.
- **Groupby exclusion confirmed:** `STAGE_B_CONFIG_KEYS` (L2976–2978) *does* include `input_representation`, but `rank_stage_b_results` groups by `[c for c in STAGE_B_CONFIG_KEYS if c in df.columns]` (L3039) — absent column, silently excluded.
- **Overlap confirmed, not just theoretical:** the returns block used (λ_cls, dropout) ∈ {0,4}×{0.3,0.0} — all four pairs are also cells of the ratio block's {0,1,4,16}×{0.3,0.0} grid. Ranking as-is would merge, e.g., d3's (0, 0.0) group into a mean Pred Std Ratio of (0.0026, 0.0031, 0.0069, 0.1230, 0.3804, 0.4602)/6 ≈ **0.163** — an aggregate describing no model that exists.
- **Two additional latent traps found while verifying (new):**
  1. **Sidecar overwrite:** the `.constants.json` is rewritten on every call to the same path (L2794), so after a multi-call session it describes only the last call — all four sidecars now claim `input_representation: "returns"` for files that are ~62% ratio rows. And `rank_stage_b_results`' sidecar-backfill (L3019–3027) would inject `class_balanced=True` into **every** row, including the class_balanced=False probe rows.
  2. **The string guard at L3024** (`not isinstance(consts[key], str)`) means the sidecar backfill can **never** inject `input_representation` even from a clean single-call CSV — string-valued config keys are unrecordable by *both* mechanisms unless passed as lists. This makes the hardening in §2.6 more than nice-to-have.

### 1.4 The corrected finding, re-derived from the clean per-block rows

Per-config aggregates (repeats averaged; PSR = Pred Std Ratio, collapse tripwire < 0.1; "n≥0.1" = repeats at/above tripwire):

**Ratio block — collapsed everywhere. Confirmed.** Max PSR per preset over *all* 8 configs × repeats: b1 **0.0253**, c1 **0.0177**, d1 **0.0346**, d3 **0.0069**. Every row < 0.1; Pred-Up Share pinned at 1.0 (or 0.0 — b1's λ16/drop0 seed-1 emits constant-down) in 62 of 64 rows. No dropout or λ_cls value rescues it. The hasty claim ("below ~0.03–0.05 across the board") is correct.

**Returns block — the picture per preset:**

| Preset | config (λ, drop) | PSR mean (max) | n≥0.1 | Dir AUC mean ± seed-std | HR edge |
|---|---|---|---|---|---|
| b1 | 0, 0.3 | 0.008 (0.011) | 0/2 | 0.514 ± 0.005 | 0.000 |
| b1 | 0, 0.0 | 0.011 (0.015) | 0/2 | 0.481 ± 0.020 | 0.000 |
| b1 | 4, 0.3 | 0.008 (0.012) | 0/2 | 0.516 ± 0.018 | 0.000 |
| b1 | 4, 0.0 | 0.042 (0.054) | 0/2 | 0.533 ± 0.008 | 0.000 |
| c1 | 0, 0.3 | 0.063 (0.076) | 0/2 | 0.537 ± 0.015 | +0.010 |
| c1 | 0, 0.0 | 0.068 (0.070) | 0/2 | 0.539 ± 0.002 | +0.003 |
| c1 | 4, 0.3 | 0.049 (0.050) | 0/2 | 0.532 ± 0.006 | −0.002 |
| c1 | 4, 0.0 | 0.069 (0.070) | 0/2 | 0.517 ± 0.018 | +0.012 |
| d1 | 0, 0.3 | 0.075 (0.098) | 0/3 | 0.551 ± 0.021 | −0.017 |
| d1 | 0, 0.0 | **0.117** (0.153) | 2/3 | 0.530 ± 0.029 | −0.025 |
| d1 | 4, 0.3 | 0.073 (0.092) | 0/3 | 0.492 ± 0.061 | −0.028 |
| d1 | 4, 0.0 | **0.120** (0.171) | 2/3 | 0.540 ± 0.032 | −0.040 |
| d3 | 0, 0.3 | **0.333** (0.420) | 3/3 | 0.576 ± 0.057 | −0.087 |
| d3 | 0, 0.0 | **0.321** (0.460) | 3/3 | 0.573 ± 0.024 | −0.096 |
| d3 | 4, 0.3 | **0.129** (0.247) | 1/3 | 0.542 ± 0.069 | −0.060 |
| d3 | 4, 0.0 | **0.330** (0.472) | 3/3 | **0.632 ± 0.057** | −0.066 |

**Confirmed:** 'returns' breaks the collapse for d3 (10/12 rows ≥ 0.1, max 0.472) and partially for d1 (4/12, max 0.171); c1 stays under the tripwire everywhere (max 0.076) but its PSR rises 30–100× over ratio and Pred-Up Share comes off the 1.0 pin (0.55–0.99) with small positive HR edges; b1 shows essentially nothing (max 0.054, every Val HR still exactly = Always-Up).

**Corrections and additions:**
1. **"Regardless of dropout" is too strong.** Within the returns block, d1 crosses the tripwire *only* in its dropout=0.0 cells (PSR 0.117/0.120 vs 0.073/0.075 at dropout=0.3), and dropout=0.0 gives equal-or-higher PSR in 3 of 4 d-config comparisons and 2 of 2 c1 λ-cells. Representation is the primary lever; dropout=0.0 is a real *secondary* one — consistent with F5's mechanism (dropout noise burying weak input-conditional gradients). This feeds the B2 design (§2.1).
2. **"One d1 seed shows AUC below 0.5" undercounts:** two d1 rows (0.483, 0.435 — both λ_cls=4, dropout=0.3) plus one d3 row (0.463, same cell). That specific cell is noisy in both d-presets.
3. **The missed caveat: collapsed ratio models out-rank the returns models on Dir AUC for d.** d1 ratio λ=0: AUC 0.591/0.599 (dropout 0.0/0.3); d3 ratio λ=0: 0.644/0.643 — at PSR 0.001–0.035. AUC is threshold-free, so a near-constant output whose *micro*-variation correlates with the target still ranks. The honest statement of the finding is therefore: **'returns' restores output variance — the necessary condition for a usable, thresholdable signal (Pred-Up Share off the pin, PSR above tripwire) — but has not yet shown *more* ranking signal than the ratio models' latent micro-signal (d3: 0.632 best non-collapsed vs 0.644 collapsed).** B2's actual question is whether geometry improves AUC *in a non-collapsed representation*. This also independently justifies keeping 'ratio' as a B2 axis rather than going returns-only: if longer windows un-collapse ratio models, their latent signal is at least competitive.
4. **HR edge is ≤ 0 in every d returns cell** (d1 −1.7 to −4.0pp, d3 −6.0 to −9.6pp): un-collapsed models currently *lose* hit-rate versus always-up. Expected (they traded the drift-following bias for actual variance), but it means nothing in B1′ is shortlist-worthy on the legacy HR metric — the B2 case rests entirely on the §7 AUC gate.

### 1.5 The λ_cls sub-claim: "control never beaten" is false in detail, right in substance

- **Ratio block:** λ_cls=0 is clearly the best cell in b1 (0.531/0.529 vs ≤0.508), d1 (0.591/0.599 vs ≤0.527), d3 (0.644/0.643 vs ≤0.546). In c1 the differences are noise (best λ=0 cell 0.509 vs best λ>0 cell 0.503). So *within ratio*, confirmed.
- **Returns block:** λ_cls=4 **beats** λ=0 in b1 (0.533 vs 0.514) and — most importantly — **d3's λ=4/dropout=0.0 cell is the best non-collapsed cell of the entire sweep** (AUC 0.632 ± 0.057, PSR 0.330; its best single row: AUC 0.693, PSR 0.380). The λ=0 best on d3 is 0.576. The gap (~0.056) is ≈ 1.5× the effective SE (~0.037 combining per-row AUC SE 0.055/√3 with seed spread) — suggestive, not significant. λ=0 wins returns-c1 (0.539 vs 0.532) and returns-d1 (0.551 vs 0.540), both within noise.
- **Verdict for B2:** fixing `lambda_cls=0` for the main sweep is defensible (simplest model; λ=0 won 6 of 8 within-block comparisons; nowhere beaten significantly) **but** discarding the sweep's single strongest cell on a "never beaten" claim that is factually wrong would be sloppy. B2 therefore runs at λ_cls=0 **plus a mandatory cheap λ/dropout guard** on the top d-geometries (§2.4, ~20 min) — the same pattern as the agenda's B3 λ-guard.

### 1.6 b-category exclusion: confirmed

No b1 cell in either representation reaches PSR ≥ 0.1 (max 0.054); every returns-block Val HR is *exactly* Always-Up (0.5305) — the models still emit one direction. The one honest footnote: b1's λ4/drop0 returns cell has AUC 0.533 at eff. SE 0.0166 (≈2 SE above 0.5) — the same faint sub-tripwire pattern as c1. That is not enough to buy into the most expensive category (~140–200 s/run, and b's data history only became clean with the F7 fix). **b stays out of B2**; revisit after c/d results if the c-pattern (borderline PSR, AUC ~1.5–2 SE) turns out to be geometry-fixable.

### 1.7 The §7 B2 gate: GO

§7's rule: proceed if any config reaches Dir AUC ≥ 0.5 + 1·SE **non-collapsed** on c or d. Using the harness' effective SE (mean per-row SE/√n):

- **d3 (4, 0.0):** 0.632, edge 4.2×SE → *strong*, PSR 0.330 ✓. Also (0, 0.3): 2.3×SE, (0, 0.0): 2.2×SE, both PSR ≈ 0.32–0.33 ✓.
- **d1 (4, 0.0):** 0.540, edge 1.3×SE → *eligible*, PSR 0.120 ✓. ((0, 0.0) misses at 0.98×SE.)
- **c1:** passes the AUC gate only on cells still flagged `collapsed-output` (best: (0,0) 0.539 at 2.4×SE, PSR 0.068). c is included in B2 on the explicit bet that its bottleneck is geometry (RW=15 *days* is the shortest context of any preset; F6: ratio/returns windows must re-derive all structure from that window) — if c's B2 rows stay sub-tripwire at RW 60–90, retire the category to Phase-3 data work.

### 1.8 The class-balance probe, recovered from the shifted columns

The corruption is a deterministic 2-column left shift, so the probe's true values are readable: true `Dir AUC` sits under `Always-Up Val HR` (b1 0.476/0.515; c1 0.482/0.486; d1 0.468/0.574/0.595; d3 0.639/0.635/0.652) and true `Pred Std Ratio` under `Dir AUC SE` (0.0003–0.012 everywhere). So the class_balanced=False probe (ratio representation, per §7 the λ_cls=4 cell) was **also collapsed** — the balancing question is moot for the dead representation and gets carried into B2 as a constant (`class_balanced=[True]`), not an axis.

---

## Part 2 — B2 design: geometry × representation, corrected

### 2.1 Decisions and evidence

| Decision | Value | Evidence (Part 1) |
|---|---|---|
| Categories | **c and d only** | §1.6: b never left collapse in either representation; costliest category |
| Axes | **geometry (RW × FH) × `input_representation` ∈ {ratio, returns}** | §1.4: returns is the collapse lever; ratio kept as control *and* live candidate (its collapsed micro-signal ranks at 0.59–0.64 on d — if geometry un-collapses it, it competes) |
| `dropout` | **fixed 0.0** (main sweep) + 0.3 re-checked in the guard | §1.4.1: dropout=0.0 equal-or-higher PSR in 5 of 6 comparisons; d1's tripwire crossing requires it; F5 mechanism. Counter-evidence (d1 (0,0.3) AUC 0.551 vs 0.530) is within seed noise and covered by the guard |
| `lambda_cls` | **fixed 0.0** (main sweep) + λ=4 in the guard | §1.5: λ=0 won 6/8 within-block comparisons, never significantly beaten — but d3's best cell was λ=4/drop0, so the guard is mandatory, not optional |
| `class_balanced` | True (constant, as list) | §1.8: probe moot; presumed-on per §4e |
| `weight_decay`, `lambda_dir` | 0.0, 0.0 (constants, as lists) | B1 verdict (λ\*, wd\*) = (0, 0), unaffected by either bug |
| Architecture | 64×3 default (as lists) | unchanged from agenda §3c staging |
| Repeats | **c: 3, d: 5** | §2.2 below — measured seed spread, not the old numbers |
| Epoch cap | c: 60, **d: 80** | d3 returns (0, 0.3) seed-0 hit Best Epoch **49 with Epochs Ran 60** — the cap truncated it (49+patience 10 > 60). Returns-d3 best epochs run 8–49 vs ratio's 1–18; 60 is no longer safely above the ceiling for d. c1 max observed: 22 → 60 fine |

**Repeat counts from the measured SEs (not the old anchors).** Per-config across-seed Dir AUC std in the returns block: d3 0.024–0.069 (typ. ~0.05), d1 0.021–0.061 (~0.03), c1 0.002–0.018 (~0.01). Repeats share one val block, so for *comparing configs on the same block* the operative noise is seed spread: d at n=3 → seed-SE ≈ 0.05/√3 ≈ 0.029, the same size as the geometry effects we want to resolve (d3's λ gap was 0.056); **n=5 → ≈ 0.022**, adequate and still cheap at d runtimes. c: per-row AUC SE 0.0235 dominates its tiny seed spread; **n=3** (up from B1′'s 2 — with 2 repeats a single bad seed flips a config's rank and the std estimate is meaningless) gives eff. SE ≈ 0.0136. `base_seed=0` throughout, as before (harness seeds base_seed + repeat).

### 2.2 Geometry grids (verbatim from `STAGE_B_VALIDATION_AGENDA.md` §3a; incumbents bold)

| Category | RW grid (rows of the category series) | FH grid | Cells |
|---|---|---|---|
| c (daily) | 8, **15**ᶜ¹, 25, **40**ᶜ², 60, 90 | 2, **3**ᶜ¹, **5**ᶜ², 8 | 24 |
| d (weekly) | 8, **16**ᵈ¹, **24**ᵈ², 36, **48**ᵈ³, 64 | 1, **2**ᵈ¹, **3**ᵈ², **6**ᵈ³ | 24 |

Notes carried over from §3a: every incumbent is a grid point (reference rows, §4.7); FH winners ≠ incumbent FH change product semantics and must be flagged in the shortlist for a human decision, not silently adopted. New note: with `input_representation='returns'` the effective input length is RW−1 (§6's `np.diff`), so the RW=8 cell trains on 7 return steps — legitimate (it is exactly the "is most of the window dead weight?" probe) but expect it to be capacity-starved.

### 2.3 THE RULE (do not recreate Bug 2)

> **Every Stage-B-relevant parameter is passed as a `list`, even singleton constants** — `input_representation=['ratio', 'returns']`, `lambda_cls=[0.0]`, `dropout=[0.0]`, `class_balanced=[True]`, `weight_decay=[0.0]`, `hidden_lstm_layer_size=[64]`, `n_lstm_layers=[3]` — never bare scalars/strings. `isinstance(v, list)` is what makes a value a recorded CSV column; a singleton list costs nothing and makes every row self-describing. This matters even with the `b959b6a` fix in place (the fix prevents *misalignment*, not *unrecorded constants*), and doubly so for string-valued keys, which the sidecar backfill in `rank_stage_b_results` (L3024) refuses to inject even when present. Exceptions that must **stay non-list**: `price_series` (pd.Series) and any loss-weight-range *tuples* — per the harness docstring, a list there would be swept element-wise and crash.

Additional operational rules, from Part 1's findings: **one call per CSV path** (fresh timestamped filename per invocation — makes the sidecar trustworthy and the append-alignment question moot), and **never rank a multi-call legacy CSV without quarantining rows with `Runtime s` NaN** (§1.2).

### 2.4 Ready-to-run invocation

```python
# B2 geometry x representation sweep -- run from repo root (rl_env), e.g. via
#   caffeinate -i python run_b2_sweep.py
from pathlib import Path
from src.pipeline.preprocessing import StockPriceDataManager
from src.pipeline.predictors import run_stage_b_sweep, rank_stage_b_results
import src.utils.file_management as filemgmt

# --- data manager exactly as src/workflow.py L75 builds it (ticker, dirs, AV key,
#     env_sampling_rate_minutes=15, is_etf_price_data=True, non_etf_time_price_tuples=[...]) ---
data_manager = StockPriceDataManager(...)  # copy the workflow.py L75-83 kwargs verbatim

OUT = Path('output/stage_b_sweeps')

# RULE (see B1PRIME_VALIDATION_AND_B2_DESIGN.md sec 2.3): every config-relevant
# param below is a LIST, including singletons, so it lands in the CSV as a column.

COMMON = dict(
    input_representation=['ratio', 'returns'],
    lambda_cls=[0.0], class_balanced=[True], dropout=[0.0],
    lambda_dir=[0.0], weight_decay=[0.0],
    hidden_lstm_layer_size=[64], n_lstm_layers=[3],
)

# --- c: 24 geometries x 2 representations = 48 configs x 3 repeats = 144 runs ---
run_stage_b_sweep('c', data_manager,
                  OUT / filemgmt.file_title('Stage B2 c geometry sweep', '.csv'),
                  rolling_window_size=[8, 15, 25, 40, 60, 90],
                  forecast_horizon=[2, 3, 5, 8],
                  n_repeats=3, base_seed=0,
                  n_train_epochs=60, early_stopping_patience=10,
                  **COMMON)

# --- d: 24 geometries x 2 representations = 48 configs x 5 repeats = 240 runs ---
# epoch cap 80: d3-returns hit Best Epoch 49 under the old cap of 60 (truncation).
run_stage_b_sweep('d', data_manager,
                  OUT / filemgmt.file_title('Stage B2 d geometry sweep', '.csv'),
                  rolling_window_size=[8, 16, 24, 36, 48, 64],
                  forecast_horizon=[1, 2, 3, 6],
                  n_repeats=5, base_seed=0,
                  n_train_epochs=80, early_stopping_patience=10,
                  **COMMON)

# --- ranking (per category; input_representation is now a real groupby column) ---
ranked_c = rank_stage_b_results(OUT / '<the c CSV just written>', category='c')
ranked_d = rank_stage_b_results(OUT / '<the d CSV just written>', category='d')

# --- MANDATORY post-B2 guard (sec 1.5, 2.1): top-3 d geometries by Dir AUC,
#     'returns' representation, lambda_cls x dropout re-checked. ~20 min. ---
GEO_D_TOP3 = [(48, 6), (16, 2), (24, 3)]   # placeholder -- take from ranked_d
for rw, fh in GEO_D_TOP3:
    run_stage_b_sweep('d', data_manager,
                      OUT / filemgmt.file_title(f'Stage B2 d guard RW{rw} FH{fh}', '.csv'),
                      rolling_window_size=[rw], forecast_horizon=[fh],
                      input_representation=['returns'],
                      lambda_cls=[0.0, 4.0], dropout=[0.0, 0.3],
                      class_balanced=[True], lambda_dir=[0.0], weight_decay=[0.0],
                      hidden_lstm_layer_size=[64], n_lstm_layers=[3],
                      n_repeats=5, base_seed=0,
                      n_train_epochs=80, early_stopping_patience=10)
```

Guard decision rule: if a (λ=4 and/or dropout=0.3) cell beats the winner's λ=0/drop=0 cell by ≥ 2× effective SE on Dir AUC without a collapse flag, the loss/regularisation choice reopens (red-flag finding to surface, per §3d's convention) — otherwise λ_cls=0/dropout=0.0 stands for Stage C.

### 2.5 Cost estimate — from the measured B1′ runtimes, not the agenda's stale anchors

Measured means per run (returns block / ratio block): c1 (RW15) **23.1 s / 25.0 s**; d1 (RW16) **4.0 s / 4.9 s**; d3 (RW48) **21.4 s / 11.6 s**. Runtime scales roughly with RW (LSTM sequence length) × epochs-to-stop; sample counts are ~fixed per category (c ≈ 2,400 train, d ≈ 390–460).

- **c:** grid-mean RW ≈ 40 (2.6× the measured RW15 point, dampened by fixed eval overhead) → ~45–55 s/run typical, RW90×FH8 cells up to ~2.5 min. 144 runs ≈ **1.8 h (range 1.2–2.7 h)**.
- **d:** interpolating the RW16→RW48 measurements over grid-mean RW ≈ 33, plus the 80-epoch cap letting long-training returns cells run further → ~12–18 s/run. 240 runs ≈ **1.0 h (range 0.6–1.6 h)**.
- **Guard:** 3 × 4 × 5 = 60 runs × ~20 s ≈ **20 min**.

**Total ≈ 3–4.5 h — one evening/overnight**, sequential, `caffeinate`d, crash-safe via the incremental CSVs. (The agenda's B2 estimate of 4.5 h was for b+c+d on the old pipeline; dropping b and adding the representation axis roughly cancel.)

### 2.6 Harness hardening: recommendation — YES, do it before B2 (it is ~5 lines)

**Recommendation: make `predictor_parametrisation_loop` record every `STAGE_B_CONFIG_KEYS` constant into every row**, e.g. immediately after the row skeleton (L2833–2835):

```python
row = dict(params)
for key in STAGE_B_CONFIG_KEYS:            # structural fix for the Bug-2 class
    if key not in row and key in constant_params:
        row[key] = constant_params[key]
row['Seed'] = seed
row['Repeat'] = r
```

Why "always use lists" is *not* sufficient discipline on its own, on the evidence of this exact session: (a) three mistakes have now been found in sequence in this workflow, two of them of the silent-data-corruption kind — the base rate for "callers remember the convention" is empirically not good enough; (b) two *independent* mechanisms already exist that were each supposed to compensate and don't: the sidecar is overwritten per call (§1.3) and its backfill refuses string constants (L3024's guard) — `input_representation` specifically, the axis this whole investigation turned on, is invisible to both unless the caller uses a list; (c) the `b959b6a` fix makes the *first* call schema-dominant, so a first call that forgot a key silently locks later calls out of recording it (dropped with a console warning nobody reads in an overnight run). The row-level recording closes all of this structurally: rows become self-describing regardless of calling convention, at zero cost to legacy CSVs (`rank_stage_b_results` already handles both presence and absence of every config column). Keep the all-lists rule anyway as belt-and-braces — it also fixes column *ordering* and the sidecar's `_grid_axes` documentation.

Two smaller hardenings, lower priority but cheap: (1) in `rank_stage_b_results`, additionally drop rows with `Runtime s` NaN (quarantines the 10 legacy corrupted rows and any future short-row damage — currently they would rank #1, §1.2); (2) stop overwriting the sidecar when the CSV already exists (append a numbered `_call2` sidecar or merge keys) — moot under the one-call-per-CSV rule but removes a documented lie from multi-call files.

### 2.7 Post-processing notes

- **Quarantine snippet for the legacy B1′ CSVs** (before any `rank_stage_b_results` / cross-file concat):
  ```python
  df = pd.read_csv(b1prime_csv)
  df = df[df['Runtime s'].notna()].copy()          # drops the column-shifted probe rows
  df['input_representation'] = ['ratio'] * (len(df) - n_returns) + ['returns'] * n_returns
  # n_returns = 8 for b1/c1, 12 for d1/d3 (block boundaries per sec 1.0)
  ```
- B2 ranking is `Dir AUC`-primary with the `collapsed-output` flag as the hard eligibility gate (§7); `HR edge` will be negative for most non-collapsed d cells (§1.4.4) — that is expected and not disqualifying at this stage; Stage C's fold validation is where positive economic edge must appear.
- Shortlist per category: top-3 geometries per representation *neighbourhood-diverse* (agenda §3f) + all incumbents as reference rows; FH ≠ incumbent flagged for the product-semantics decision (§3a).
- If **no** c-cell exits collapse across the whole geometry grid: retire c from further sweeps and write that into `STAGE_B_SHORTLIST.md` — per §7, a null is a valid result, and the next lever for c is Phase-3 data work, not more geometry.
