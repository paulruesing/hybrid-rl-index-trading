# Agent Benchmark Agenda — predictor weighting, a moving-average baseline, and the gate that decides whether the ML decision layer is worth further investment

Elaborated 2026-07-22 for direct handoff to a coding agent. Ground truth below is re-verified against
the actual current files this session (not trusted from memory or from the briefing that commissioned
this document); line numbers are current-session snapshots — navigate by symbol once they drift, same
convention as `MULTI_FEATURE_VOLUME_AGENDA.md` and `SCRAPER_MIGRATION_AGENDA.md`, whose rigor/structure
this document mirrors.

**Verdict in one paragraph.** The flat `MultiProductAgent` backtest (mean alpha ≈ +0.043%/month, Sharpe
≈ 0.026 monthly, `RESEARCH_ROADMAP.md` L212) is inconclusive about whether the predictors' real
directional edge (Dir AUC ~0.58–0.60 at the fold-validated best configs) exists — it has never been
compared against a non-ML baseline, and the one already-flagged decision-layer gap (`get_decision`'s
bare `np.mean` over predictor potentials, `rl_agents.py` L163) has never been touched. This pass adds
exactly three things, each designed precisely enough to hand to a coding agent without further judgment
calls: **(1)** a `weighting_scheme` axis on `MultiProductAgent` (§2) that replaces the bare mean with a
`np.average(..., weights=...)` call — byte-identical by construction when `weighting_scheme='equal'`
(the default) — with a `'skill'` scheme driven by plain `{predictor_name: float}` data the caller
resolves from whichever source it trusts (ValHR from `PredictorManager`, or a manually-verified Stage C
Dir AUC mapping), keeping `rl_agents.py` decoupled from `predictors.py` exactly as it is today (zero
imports beyond `typing`/`numpy`); **(2)** a new `MovingAverageAgent` (§3), built by **composition**, not
subclassing, that delegates its actual action selection to a real `MultiProductAgent.get_decision` call
(guaranteeing bit-for-bit the same action-space encoding, not a parallel reimplementation that could
drift) and solves the one genuinely hard problem in this pass — giving a no-price-history,
no-timestamp `predict(observation)` call a private, correctly-aligned trailing price window — via a
shared, extracted step-timestamp helper and an explicit `align_to()` handshake with the environment,
rather than a fragile independent step counter that would silently desync the moment
`step_timestamp_list` contains a gap (§3.3, the concrete hazard this design avoids); **(3)** a comparison
driver and an explicit, numeric decision gate (§4) that runs both agents over the identical
`env_price_series`/`env_product_set`/cost assumptions and states plainly what "the ML layer beats the
MA baseline" means in Sharpe/alpha terms, not just a side-by-side table. Per explicit user steering, the
MA agent's window-length grid is deliberately widened past the fast-crossover range this project has
implicitly lived in so far, out to genuinely slow (60–250 trading day) momentum windows drawn from the
time-series-momentum literature — with an explicit, load-bearing caveat that the ~321-day
certificate-portfolio backtest window is underpowered to say anything conclusive about the slow end of
that grid, and a recommended (but out-of-scope-for-this-pass) separate raw-DAX sanity check using the
full 2014–2026 price history to check the slow-momentum signal exists at all before trusting a
short-window certificate-backtest read of it.

---

## §0. Scope in one paragraph

This pass touches exactly: `src/pipeline/rl_agents.py` (new `weighting_scheme`/`predictor_weights`/
`predictor_names`/`predictor_skill_scores` constructor parameters on `MultiProductAgent`, the
`get_decision` averaging line, and a new `MovingAverageAgent` class in the same file), and
`src/pipeline/rl_environments.py` (a small, backward-compatible generalisation of
`env_parametrisation_loop`'s existing "pull agent-only kwargs out of `env_kwargs`" mechanism, §2.3; a
new, extracted `step_timestamp_list`-equivalent helper reused by both `RLTradingEnv` and
`MovingAverageAgent`, §3.3; and a new comparison-driver function, §4). It does **not** touch
`stable_baselines3`/DQN (explicitly the user's own next, later topic — §6.1), `evaluation.py`'s Stage D
transaction-cost functions (already merged — reused, not redesigned, §1.7), `PredictorManager`'s
`IMPLAUSIBLE_VAL_HR_THRESHOLD` guard (reused/respected, not modified), the certificate scraper, or any
new data source. This is a design/planning pass only — no backtests, sweeps, or model loading were run
to produce this document; every code-level claim below was checked by reading the actual current files,
and every project-history claim (the flat-sweep result, the 7 honest checkpoints, the backtest window)
was checked against `RESEARCH_ROADMAP.md`'s own running log rather than re-derived.

---

## §1. Ground truth, verified against current code (2026-07-22)

### 1.1 `MultiProductAgent.get_decision`'s averaging gap — confirmed, precisely

`rl_agents.py` L141–174, full method read. The relevant line is L163:
`avg_potential = np.mean(potential_estimates)`, directly preceded (L162) by the already-existing
`# todo: consider weighting here`. No weighting scheme of any kind exists anywhere in the class today.
`potential_estimates` (built in `predict()`, L195–207, from `observation` by iterating
`zip(self.observation_types, self.observation_horizons_minute, observation)` and appending every
`'potential'`-typed entry in order) is a flat `np.ndarray` with **no predictor identity attached** —
by the time `get_decision` runs, the agent already doesn't know which array entry came from which
predictor. Any weighting design must therefore either (a) attach identity at `predict()`/construction
time (this agenda's choice, §2), or (b) never need identity at all (irrelevant here — skill-based
weighting is identity-dependent by definition).

### 1.2 Observation-order ↔ predictor-order correspondence — confirmed, and its one hidden precondition

`RLTradingEnv.observation_types` (`rl_environments.py` L907–913) and `.observation_horizons_minutes`
(L899–905) are both built by iterating `self.predictor_instances` **in list order**. The array consumed
by `MultiProductAgent.predict()` (`potential_estimates`, built at L195–207 the same way) is populated
from `current_observation` (L1000–1007) → `current_potential_estimates` (L988–998) →
`compute_predicted_potentials` (L915–934), which iterates `compute_predicted_prices`'s **dict**
(L936–972) — keyed by `predictor.name`, built by iterating `self.predictor_instances` in order and
inserting one key per predictor. Python dict insertion order is preserved, so the potentials array's
order is guaranteed equal to `predictor_instances`' list order, **provided every predictor in the list
has a distinct `.name`** — a `dict` key collision (two predictors sharing a `.name`) would silently
drop one predictor's contribution and desync any position-based weight vector against the wrong
predictor. This is a real, if narrow, precondition: `PredictorManager.instantiate_predictor`
(`predictors.py` L2806–2849) sets `name=name` from its own dict keys, which are unique by construction
(`self.predictors: dict`, L2696), so this holds for any `predictor_instances` list built via
`PredictorManager` — but not for a hand-assembled list. §2.5 makes this an explicit constructor-time
assertion, not an assumed invariant.

### 1.3 `env_parametrisation_loop`'s grid/constant mechanics — confirmed

`rl_environments.py` L1470–1621. Grid parameters are detected by `isinstance(v, list)` (L1537); all
other kwargs are constants (L1538). Both land in `env_kwargs` (L1552–1558) except for one already
special-cased key: `abs_potential_threshold_steps` is popped out of `env_kwargs` and moved into
`agent_kwargs` (L1567–1571, a bare `try/except KeyError`) **because `RLTradingEnv.__init__` has no such
parameter** — passing it straight into `RLTradingEnv(**env_kwargs)` would raise `TypeError`.
`temp_agent = MultiProductAgent(**agent_kwargs, observation_types=temp_env.observation_types, ...)`
(L1576–1582) constructs a **fresh** agent per grid point, inferring `observation_types`/
`observation_horizons_minute`/`n_leverage_categories`/`include_open_leverage_category`/
`potential_treshold_horizon_days` from the just-built `temp_env` — but **never passes
`predictor_instances` (or anything else about predictor identity) to the agent.** This is the second
precondition the weighting design must satisfy: any new agent-only kwarg needs the exact same
pop-into-`agent_kwargs` treatment (§2.3), and `predictor_names` needs to be *derived* by the loop from
`env_kwargs['predictor_instances']` (which stays in `env_kwargs`, still required by `RLTradingEnv`),
not popped.

`predictor_instances` itself is already usable as a grid axis today, exactly as the commissioning
briefing described: passing `predictor_instances=[[p1, p2], [p1, p3], ...]` (a list of lists) satisfies
`isinstance(v, list)` and is recognised as a grid parameter; each grid point receives one list entry
(itself a list of `LSTMPredictor` instances), which flows straight into `RLTradingEnv(predictor_instances=...)`
unchanged. No code change is needed to keep sweeping ensemble composition — only to *also* thread
identity through to the agent (§2.3).

### 1.4 The observation vector genuinely carries no price history or timestamp — confirmed

`run_env_backtest`'s main loop (`rl_environments.py` L1121–1130):
```python
for ind in tqdm(range(self.current_step, self.total_steps)):
    action, _ = agent.predict(obs)                      # L1122 — obs only, no env reference
    ...
    obs, _, done, truncated, info = self.step(action, ...)
```
`agent: Union[MultiProductAgent, DQN]` is the declared type on `run_env_backtest`'s signature (L1062,
confirming the briefing's claim precisely). `obs` is exactly `current_observation` (L1000–1007):
potentials, cash, holding — nothing price-history- or timestamp-shaped. `MultiProductAgent.predict`
(`rl_agents.py` L176–211) parses `observation` purely positionally against `self.observation_types`;
it holds no reference to `RLTradingEnv` and receives none. Confirmed exactly as the briefing described:
a moving-average agent needs its own, independent access to price history and to "what day it is."

### 1.5 The step-timestamp None-skip hazard — the actual mechanism a naive step counter would break on

`RLTradingEnv.step` (`rl_environments.py` L333–432) increments `self.current_step += 1` unconditionally
(L389) — a plain `+1`, nothing more — then later, while building the `info` dict, calls
`self.current_step_timestamp` (L431). That property (L813–820) is where the real stepping logic lives:
```python
candidate = self.step_timestamp_list[self.current_step]
while candidate is None:            # timestamp list has None entries at spots with no data
    self.current_step += 1
    candidate = self.step_timestamp_list[self.current_step]
return candidate
```
`step_timestamp_list`'s own docstring (L792) states plainly it "has nan[/None] values for spots without
data." So a single call to `env.step()` can silently advance `self.current_step` by **more than one**,
whenever the next scheduled slot(s) have no price data. `init_start_step` (L674–692) has the same
shape: it increments `self.current_step` in a loop until every predictor's rolling window fits (via
repeated `get_predictor_input` calls wrapped in `try/except ValueError`), so the very first
`current_step` a backtest starts at is *also* not simply 0 or `long_window`. **Any external agent that
tracks "which day is it" via a private counter incremented by exactly 1 per `predict()` call will
silently desync from the environment's real day the first time either of these skips fires** — this is
the concrete failure mode behind the task's "off-by-one or misaligned window... worse than an obvious
failure" warning, and §3.3 designs around it directly rather than assuming it won't happen.

### 1.6 Predictor skill-score sources — three candidates, checked, one rejected on a concrete instability

Three ways to attach a skill number to a predictor were considered; only two are viable defaults.

1. **`PredictorManager`'s filename-parsed `validation_hit_rate` ("ValHR")** — `predictors.py`
   `add_predictor` (L2637–2706) regex-parses `TrainHR{...} ValHR{...}` out of the `.pt` filename
   (parsing itself at L2994, confirmed) and stores it in `self.predictors[name]['validation_hit_rate']`
   (L2700). This is **static** (fixed at training-save time) and is already the metric this project's
   own selection logic uses today (`get_predictors_by_type_sorted` sorts by exactly this key,
   L2793). Available uniformly for all 7 current checkpoints (§1.8).
2. **Stage C's fold-averaged `Dir AUC fold-mean`**, e.g.
   `output/stage_c_walk_forward/2026-07-18 11_18_18 Stage C P3 c lambdavol4 refold_summary.csv`
   (header confirmed this session: `Candidate, Role, Category, Repr, RW, FH, n Folds, n Runs,
   Dir AUC fold-mean, Dir AUC fold-std, ...`). Base-rate-insensitive (unlike HR) and multi-fold-averaged
   (more robust than a single split) — but keyed by **`Candidate`** (a *config* identifier such as
   `c_winner_vol4` or `c1_incumbent`), **not** by a specific saved checkpoint file. There is no
   guaranteed 1:1 mapping from a Stage C `Candidate` row to one of the 7 `.pt` files in
   `data/saved_models/` — the saved checkpoints are single fresh training runs
   (`train_fresh_predictors`/`fine_tune_predictors`), not necessarily the identical run Stage C
   fold-validated, even when RW/FH nominally match. Using this source requires a **manually
   constructed and manually verified** `{checkpoint_name: dir_auc}` mapping — not something to
   automate blindly.
3. **Live-recomputed `NNPredictor.dir_auc_val`/`hit_rate_val`** (`predictors.py` L1606–1609,
   L1564) — both are lazy properties, cheap to call on any instantiated predictor (loaded checkpoint
   or fresh) since they trigger `prepare_data()`/`predictions_val` on demand. **Rejected as a weight
   source**, for a concrete, checked reason: `create_train_validation_split`
   (`preprocessing.py` L969–1032) computes the validation block as the **chronologically last
   `validation_split` fraction of whatever samples the currently-bound `price_series` produces**
   (`n_val = int(n * validation_split)`, L1014; "Using last {100*validation_split}% of data for
   validation (chronological, no shuffling)", L1032). A predictor instantiated for a *backtest* is
   typically bound to a long, still-growing production price series (`data_manager.c_interp_prices`
   etc.), not the exact historical slice it was trained/validated on at save time — so recomputing
   `dir_auc_val` live, at agent-construction time, silently measures a **different, backtest-run-
   dependent held-out window** each time, not the stable, fold-validated number the project actually
   trusts. This is exactly the kind of "quietly wrong" instability the task warned about for §3's
   design problem, just showing up in §2 instead — flagged here so it isn't rediscovered the hard way.

**Decision: `'skill'` scheme's weight source is caller-supplied, plain `{name: float}` data — not
resolved inside `MultiProductAgent` at all** (§2.2). This sidesteps the choice entirely at the class
level: `rl_agents.py` stays decoupled from `predictors.py` (it imports nothing from it today — only
`typing`/`numpy`, `rl_agents.py` L1–2 — and should stay that way), and the *driver* (§4) is free to
source the dict from (1) `PredictorManager.predictors[name]['validation_hit_rate']` (recommended
default — static, uniform, zero extra plumbing) or (2) a manually-verified Stage C mapping (documented
as an alternative, not automated) — but never from (3).

### 1.7 The 7 honest checkpoints and the already-recorded flat-sweep result

`data/saved_models/lstm/{b_hourly_data,c_daily_data,d_weekly_data}/` contain exactly 7 `.pt` files,
all dated 2026-07-05:

| preset | file (ValHR) |
|---|---|
| b1 | `... SR60 RW42 FH14 ... ValHR0.5384615659713745.pt` |
| b2 | `... SR60 RW70 FH14 ... ValHR0.5386831164360046.pt` |
| c1 | `... SR840 RW15 FH3 ... ValHR0.5413907170295715.pt` |
| c2 | `... SR840 RW40 FH5 ... ValHR0.5542570948600769.pt` |
| d1 | `... SR4200 RW16 FH2 ... ValHR0.5593220591545105.pt` |
| d2 | `... SR4200 RW24 FH3 ... ValHR0.5603448152542114.pt` |
| d3 | `... SR4200 RW48 FH6 ... ValHR0.6936936974525452.pt` |

`RESEARCH_ROADMAP.md` L212 ("2026-07-22, same day, corrected re-run") already records the result this
agenda is responding to, precisely: a 29-tuple `abs_potential_threshold_steps` sweep over these 7
checkpoints, 321-day backtest (2025-08-01 to 2026-06-18, "the 'Scraped' portfolio's actual coverage
window"), 22/29 configs byte-identical at mean alpha ≈ +0.043%/month, Sharpe ≈ 0.026 monthly
(≈0.09 p.a.), 5 configs never trading at all. **The literal 29-tuple grid is not persisted in a reusable
form anywhere in this repo** (checked: not in `RESEARCH_ROADMAP.md`, `DASHBOARD_AGENDA.md`, or the
untracked `data/backtests/*.csv` snapshots, which predate the 2026-07-05 checkpoints and reflect the
earlier contaminated run instead). §4.2 proposes a fresh grid rather than assuming the old one is
recoverable; if the original sweep script still exists outside this repo snapshot, reusing its exact
grid is preferable and should be checked for first.

### 1.8 Stage D cost model — what's reused, confirmed unmodified

`evaluation.py` L959 onward: `derive_premium_curve`, `premium_for_leverage`, `evaluate_signal_after_costs`,
`transaction_cost_report` (Stage D, already merged per `PHASE2_IMPLEMENTATION_AGENDA.md` item 2.4).
These operate on raw prediction arrays (a Dir-AUC-style "does this signal survive costs" analysis) —
they are **not** in `RLTradingEnv`'s own execution path. The env's actual, already-active cost
mechanism is its own `commission_rate` (buys at `price * (1 + commission_rate)`, sells at
`price * (1 - commission_rate)` — cited in `evaluation.py`'s own Stage D comment, L971–973, confirming
the mechanism). Both agents in this benchmark run through the same `RLTradingEnv.step`/`take_action`,
so both are subject to the identical cost mechanism automatically — no new cost code is needed. Stage
D's `premium_for_leverage`/`derive_premium_curve` may optionally inform *what `commission_rate` value*
is realistic to plug in (calibration), but nothing in `evaluation.py` needs to change.

---

## §2. Predictor weighting: a new, sweepable `MultiProductAgent` parameter

### 2.1 Constructor changes

```python
def __init__(self,
             observation_types: [...],
             observation_horizons_minute: [int],
             n_leverage_categories: int,
             include_open_leverage_category: bool = False,
             abs_potential_threshold_steps: (float, float, float) = (.0025, .0075, .015),
             potential_treshold_horizon_days: int = 90,
             weighting_scheme: Literal['equal', 'explicit', 'skill'] = 'equal',   # NEW
             predictor_weights: [float] = None,        # NEW -- required iff weighting_scheme == 'explicit'
             predictor_names: [str] = None,             # NEW -- required iff weighting_scheme == 'skill'; ordered
                                                          #        to match the 'potential' entries of observation_types
             predictor_skill_scores: dict = None,       # NEW -- required iff weighting_scheme == 'skill';
                                                          #        {predictor_name: positive float}, caller-resolved
             ):
```

Resolution logic in `__init__` (after the existing threshold setup, before `describe`):

```python
self.weighting_scheme = weighting_scheme
if weighting_scheme == 'equal':
    self._predictor_weights = None                      # np.average(x, weights=None) == np.mean(x): byte-identical
elif weighting_scheme == 'explicit':
    if predictor_weights is None:
        raise ValueError("weighting_scheme='explicit' requires predictor_weights.")
    self._predictor_weights = np.asarray(predictor_weights, dtype=float)
elif weighting_scheme == 'skill':
    if predictor_names is None or predictor_skill_scores is None:
        raise ValueError("weighting_scheme='skill' requires both predictor_names and predictor_skill_scores.")
    if len(set(predictor_names)) != len(predictor_names):
        raise ValueError("predictor_names must be unique -- a duplicate name would silently misalign "
                          "weights against potential_estimates (agenda §1.2).")
    missing = [n for n in predictor_names if n not in predictor_skill_scores]
    if missing:
        raise ValueError(f"predictor_skill_scores missing entries for: {missing}")
    raw = np.array([predictor_skill_scores[n] for n in predictor_names], dtype=float)
    if not np.all(np.isfinite(raw)) or np.any(raw <= 0):
        raise ValueError("predictor_skill_scores must be finite and strictly positive (they are averaging weights).")
    self._predictor_weights = raw
else:
    raise ValueError(f"Unknown weighting_scheme: {weighting_scheme}")
```

`predictor_names`, for `weighting_scheme == 'skill'`, must be given in the **same order** as the
`'potential'`-typed entries of `observation_types` (§1.2's confirmed correspondence to
`predictor_instances` order) — this is a per-agent-construction contract the driver enforces (§2.3),
not something the agent can independently verify beyond the length check below.

### 2.2 The averaging line itself (`get_decision`, `rl_agents.py` L163)

```python
# was: avg_potential = np.mean(potential_estimates)
if self._predictor_weights is not None and len(potential_estimates) != len(self._predictor_weights):
    raise ValueError(
        f"potential_estimates has {len(potential_estimates)} entries but predictor_weights/"
        f"predictor_names resolved to {len(self._predictor_weights)} -- ensemble composition changed "
        f"without updating the weight vector (agenda §1.2/§2.3).")
avg_potential = np.average(potential_estimates, weights=self._predictor_weights)
```

`weighting_scheme='equal'` (the default) passes `weights=None` into `np.average`, which numpy documents
as falling back to a plain, unweighted mean — identical to the current `np.mean` call for every input,
including the empty-array edge case (verify in §5.1 rather than assert from memory). No existing
caller of `MultiProductAgent` (production `workflow.py`, `notebooks/agent_dev.ipynb`,
`env_parametrisation_loop`) passes `weighting_scheme` today, so every one of them keeps today's exact
behaviour with zero code change on their part.

### 2.3 `env_parametrisation_loop` integration (`rl_environments.py` L1567–1571)

The existing bespoke `abs_potential_threshold_steps` pop (a single `try/except KeyError`) generalises
to a small loop over all agent-only keys, plus one derived key:

```python
# was:
#   agent_kwargs = {}
#   try:
#       agent_kwargs['abs_potential_threshold_steps'] = env_kwargs['abs_potential_threshold_steps']
#       del env_kwargs['abs_potential_threshold_steps']
#   except KeyError:
#       pass
#
# becomes:
agent_kwargs = {}
AGENT_ONLY_KEYS = ['abs_potential_threshold_steps', 'weighting_scheme', 'predictor_weights',
                   'predictor_skill_scores']
for key in AGENT_ONLY_KEYS:
    try:
        agent_kwargs[key] = env_kwargs.pop(key)
    except KeyError:
        pass
# predictor_names is DERIVED, not user-supplied -- read (not popped: RLTradingEnv still needs it):
if 'predictor_instances' in env_kwargs:
    agent_kwargs['predictor_names'] = [p.name for p in env_kwargs['predictor_instances']]
```

This makes `weighting_scheme=['equal', 'skill']` a normal grid axis (a plain list of strings, satisfying
`isinstance(v, list)` at L1537 automatically) that composes freely with the existing
`predictor_instances` and `abs_potential_threshold_steps` axes — a 3-way Cartesian sweep
(ensemble × threshold-tuple × weighting-scheme) with zero further harness changes.
`predictor_skill_scores` should be passed as a **constant** (a single `{name: float}` dict covering
every predictor that might appear in any swept ensemble — extra keys are harmless, §2.1's length check
only inspects the names actually resolved for a given grid point).

### 2.4 Recommended skill-score source for the driver (§4)

Per §1.6's decision: build `predictor_skill_scores` once, before the sweep, from
`PredictorManager.predictors[name]['validation_hit_rate']` for each of the 7 checkpoints — e.g.
`{name: pred_manager.get_predictor(name)['validation_hit_rate'] for name in [...]}`. This is static,
uniform across all 7, and already the metric this codebase ranks predictors by elsewhere
(`get_predictors_by_type_sorted`, `predictors.py` L2793). A Stage C Dir-AUC-based alternative
(§1.6 option 2) may be substituted **only after** manually verifying which `Candidate` row in which
`stage_c_walk_forward` summary CSV corresponds to which of the 7 saved checkpoints (matching
`Category`+`Repr`+`RW`+`FH` against the checkpoint's own filename-encoded SR/RW/FH is a necessary but
not sufficient check — Stage C's winner and the saved checkpoint may still be different training runs).
Do not wire this mapping automatically; it is not defensible without a human eyeballing it (agenda's
own §1.6 finding).

### 2.5 Non-goals for this section

No change to `abs_potential_threshold_steps`' own semantics, no change to the action-space construction
(`self.lower_thresholds`/`self.actions`, `rl_agents.py` L62–82), no per-leverage-category weighting
(only per-predictor), no learned/adaptive weighting (a future RL-adjacent idea, explicitly out of scope
per §6).

---

## §3. `MovingAverageAgent`: a technical baseline, built by composition

### 3.1 Composition, not subclassing — decided, justified

`MovingAverageAgent` does **not** subclass `MultiProductAgent`. Reasoning: `MultiProductAgent.predict()`
(`rl_agents.py` L176–211) is built entirely around parsing a *predictor-shaped* observation vector via
`self.observation_types`/`self.observation_horizons_minute` (potential estimates that arrive already
scaled by predictor-specific `horizon_minutes`, L198–201) — none of that applies to a signal computed
from an agent-held price window. Subclassing would mean overriding `predict()` entirely and inheriting
nothing but `get_decision`'s threshold table and `describe()` — at which point subclassing buys
nothing over holding a `MultiProductAgent` instance and calling its `get_decision` directly, while
composition additionally avoids implying (via `isinstance`) that `MovingAverageAgent` shares
`MultiProductAgent`'s observation-parsing contract, which it explicitly does not.

### 3.2 Reusing the real action-space encoding via delegation

`MovingAverageAgent` constructs a private, throwaway `MultiProductAgent` instance purely to get its
`lower_thresholds`/`actions` arrays and `get_decision` method — the *exact* production
threshold-to-action table (`rl_agents.py` L62–82), not a reimplementation:

```python
class MovingAverageAgent:
    def __init__(self,
                 price_series: pd.Series = None,
                 price_csv_path: Union[str, Path] = None,
                 daily_prediction_hour: int = 16,             # must match the paired env's anchor predictor(s)
                 short_window_days: int = 20,
                 long_window_days: int = 60,
                 n_moving_averages: Literal[2, 3] = 2,         # 3 => an additional mid_window_days crossover leg
                 mid_window_days: int = None,                 # required iff n_moving_averages == 3
                 signal_scale: float = 1.0,                    # calibrates the crossover gap into potential_treshold_horizon_days-return units
                 n_leverage_categories: int = 5,
                 include_open_leverage_category: bool = False,
                 abs_potential_threshold_steps: (float, float, float) = (.0025, .0075, .015),
                 potential_treshold_horizon_days: int = 90,
                 ):
        ...
        self._threshold_agent = MultiProductAgent(
            observation_types=['potential'], observation_horizons_minute=[1],   # dummy; only __init__'s
                                                                                  # own validation reads these --
                                                                                  # get_decision() is called
                                                                                  # directly below, bypassing predict()
            n_leverage_categories=n_leverage_categories,
            include_open_leverage_category=include_open_leverage_category,
            abs_potential_threshold_steps=abs_potential_threshold_steps,
            potential_treshold_horizon_days=potential_treshold_horizon_days,
        )
```

`predict(observation)` extracts `cash`/`holding` from the **last two entries** of the real observation
vector it is handed (mirroring `MultiProductAgent.predict`'s own parsing, `rl_agents.py` L204–207 —
`current_observation`'s shape is `[...potentials..., cash, holding]` regardless of which agent consumes
it, `rl_environments.py` L1000–1007), computes its own crossover-derived potential (§3.4), and calls
`self._threshold_agent.get_decision(potential_estimates=[my_signal], tendency_estimates=None,
cash=cash, holding=holding)` directly — **not** `predict()`, deliberately: `predict()`'s
horizon-rescaling (`obs / horizon_minutes * potential_treshold_horizon_days * 24 * 60`, `rl_agents.py`
L200) is a real-predictor-specific unit conversion that doesn't apply to an already-scaled MA signal;
calling `get_decision` directly reuses only the reusable part (threshold lookup → action), which is
exactly what "directly comparable, not a different action space" requires.

### 3.3 The alignment problem: shared helper + explicit handshake, not an independent counter

Per §1.5, a private `predict()`-call counter would desync the first time `step_timestamp_list` contains
a gap. The fix: **extract** the date-stepping logic `RLTradingEnv.step_dates_list`/`step_timestamp_list`
already contain (`rl_environments.py` L773–803) into a shared, pure, module-level function —
a composition sibling in the same spirit as `MULTI_FEATURE_VOLUME_AGENDA.md`'s
`create_rolling_window_views_aligned` (existing, untouched function reused, not forked):

```python
def compute_daily_step_timestamps(price_series: pd.Series, daily_prediction_hours: set) -> [pd.Timestamp]:
    """
    Extracted verbatim from RLTradingEnv.step_dates_list/step_timestamp_list (rl_environments.py
    L773-803) so RLTradingEnv and any external, price-history-holding agent (MovingAverageAgent, §3)
    derive an IDENTICAL per-trading-day timestamp sequence from the same (price_series,
    daily_prediction_hours) inputs -- by construction, not by two independently-written loops that
    happen to agree today and could silently drift later.
    """
    # body: byte-identical port of L777-803's grouped-by-day + product(dates, hours) + None-fill logic
```

`RLTradingEnv.step_dates_list`/`step_timestamp_list` are refactored to call this helper internally
(no behavioural change — verify via a smoke-test asserting the pre/post-refactor sequences are
identical, §5.1). `MovingAverageAgent` calls the **same** helper at construction time with its own
`price_series` and a **single-element** `{daily_prediction_hour}` set (matching whichever predictor(s)
anchor the paired env's own stepping — the driver, §4, is responsible for keeping these consistent,
e.g. by using an env with exactly one predictor for pure-baseline runs, or by passing the anchor
predictor's own `daily_prediction_hour`), producing its own private `self._step_timestamp_list`.

**Time-alignment, not index-value-alignment, is the actual correctness requirement.** The driver never
assumes the agent's internal index equals `env.current_step`; instead, right after resetting the paired
environment, it hands the agent the environment's *current calendar timestamp* to align to:

```python
def align_to(self, start_timestamp: pd.Timestamp) -> None:
    """
    Locate start_timestamp in self._step_timestamp_list and set the internal cursor there. Called by
    the comparison driver (agenda §4) immediately after env.reset(), using env.current_step_timestamp
    as the anchor -- this is what actually guarantees lock-step with the environment, not a shared
    starting INDEX (the two agents' own "window ready" starting points can differ arbitrarily; only
    the calendar timestamp at each step must match).
    """
    self._step_ind = self._step_timestamp_list.index(start_timestamp)   # raises ValueError loudly if
                                                                          # the two timestamp sequences
                                                                          # were built from different
                                                                          # price_series/hours -- a
                                                                          # misconfiguration, not silently
                                                                          # tolerated
```

`predict(observation)` reads `self._step_timestamp_list[self._step_ind]` as "today," slices its own
`price_series` for the trailing window ending at that timestamp (mirroring
`RLTradingEnv.get_predictor_input`'s slicing pattern, L622–672, but for a plain trailing window rather
than a rolling-window-view), computes the crossover signal, delegates to `get_decision` (§3.2), **then**
advances its own cursor exactly like `current_step_timestamp` does — one `+= 1`, followed by skipping
any `None` entries:

```python
    self._step_ind += 1
    while self._step_ind < len(self._step_timestamp_list) and self._step_timestamp_list[self._step_ind] is None:
        self._step_ind += 1
```

Because this stepping rule is copied verbatim from `current_step_timestamp` (`rl_environments.py`
L813–820) and both sequences are built by the identical shared helper from inputs the driver keeps in
sync, the two cursors are provably in lock-step for the whole backtest, not just "expected to agree in
practice." **The driver never calls `run_env_backtest(reset_environment=True)` directly for this
agent** — instead: `env.reset()` (which internally calls `init_start_step`, resolving the true starting
step per §1.5), then `agent.align_to(env.current_step_timestamp)`, then
`env.run_env_backtest(agent, reset_environment=False, ...)`. This requires **zero changes** to
`run_env_backtest`'s own loop (L1113–1130) — the reset/align sequencing lives entirely in the new
comparison driver (§4), keeping the blast radius of this whole agenda smaller.

**Per-config freshness**: since `env_parametrisation_loop`-style drivers already construct a fresh agent
instance per swept grid point (`rl_environments.py` L1573–1582's existing pattern), a fresh
`MovingAverageAgent` per config starts with `self._step_ind` unset until the driver's `align_to()` call
— there is no stale state to reset between configs, matching the existing pattern exactly.

### 3.4 The crossover signal and window-length grid (widened per explicit steering)

Signal, in `potential_treshold_horizon_days`-return units (matching what `get_decision` expects,
`rl_agents.py` L148–149's docstring convention):

```python
short_ma = window[-short_window_days:].mean()
long_ma  = window.mean()                          # window itself is long_window_days long
signal   = signal_scale * (short_ma - long_ma) / long_ma
# n_moving_averages == 3: average the (short,mid) and (mid,long) gap signals, or use the caller's
# own combination rule -- left as a documented, sweepable extension point, not fully specified here
# since the 2-MA case is the primary benchmark and the 3-MA case is a secondary robustness arm.
```

**Window-length grid, deliberately widened past a fast-crossover-only design** (explicit user steering,
incorporated in full): a short-window-only grid (e.g. 5/20/50-day pairs) would only re-probe the same
short-horizon regime this project's b/c/d predictor presets already occupy (top out around d3's ~6
trading weeks), and would not speak to the momentum literature's actual documented edge, which sits at
3–12 **month** horizons (Jegadeesh/Titman cross-sectional momentum; Moskowitz/Ooi/Pedersen time-series
momentum) — a materially slower signal than any predictor preset in this codebase tests. The proposed
default grid spans both regimes explicitly:

| `short_window_days` | `long_window_days` |
|---|---|
| 5, 10, 20 | 20, 42, 60, 120, 250 |

(valid pairs only, `short < long`; 250 trading days ≈ 12 months, 120 ≈ 6 months, 60 ≈ 1 quarter —
the slow end deliberately reaches into the literature's documented regime, not just this project's
existing horizons). `n_moving_averages ∈ {2, 3}` is a secondary, optional sweep axis.

**Explicit, load-bearing caveat (do not paper over in the report, §4.4):** the certificate-portfolio
backtest window is ~321 days (2025-08-01 to 2026-06-18, `RESEARCH_ROADMAP.md` L212). A
`long_window_days=250` configuration needs 250 trading days of history just to produce its *first*
signal — leaving only ~70 trading days of the 321-day window in which it can actually trade, likely
observing only a handful of independent trend segments. **Any result from the 120/250-day end of this
grid, on this backtest window specifically, must be reported as suggestive/underpowered, not
conclusive** — it is a statement about one or two market regimes, not a statistically meaningful sample.
This is a limitation to *flag*, not to solve in this pass (§6).

**Recommended (but out-of-scope-for-this-pass) companion check:** before trusting any slow-window
result from the certificate-constrained backtest, run the same crossover signal directly against the
raw DAX price series (`data_manager.non_etf_env_interp_prices`, spanning 2014-10-23 to present — 11+
years, independent of the certificate portfolio's much shorter coverage), with no certificate/leverage
mechanics and no cost model — purely "does a 60/120/250-day crossover correlate with subsequent returns
at all, over a sample long enough to say something." This is a genuinely separate, simpler artifact (a
plain price-series backtest, not an `RLTradingEnv` run) and is flagged here as a recommendation for
follow-up, not designed further in this pass (§6).

### 3.5 Constructor summary (sweepable parameters marked)

`short_window_days` (list-sweepable), `long_window_days` (list-sweepable, paired with the above via
the driver's own valid-pair filtering, §4.2), `n_moving_averages` (list-sweepable, `{2, 3}`),
`signal_scale` (list-sweepable calibration knob), `daily_prediction_hour` (constant, must match the
paired env's anchor predictor), `n_leverage_categories`/`include_open_leverage_category`/
`abs_potential_threshold_steps`/`potential_treshold_horizon_days` (constants, shared with the
`MultiProductAgent` runs for comparability — §4.3).

---

## §4. The comparison sweep and its gate

### 4.1 Driver function signatures

```python
def ma_agent_parametrisation_loop(env_price_sampling_rate_minutes: int,
                                  env_product_set: KOCertificateSet,
                                  anchor_predictor_instances: [LSTMPredictor],   # 1+ predictors, purely to anchor
                                                                                 # the env's day-stepping (§3.3) --
                                                                                 # their potentials are ignored by
                                                                                 # MovingAverageAgent
                                  env_price_file_path: Path = None,
                                  env_price_series: pd.Series = None,
                                  sort_metric: Literal['Mean', 'Median', 'StdDev', 'Min', 'Max', 'SharpeRatio'] = 'Mean',
                                  print_progress: bool = True,
                                  backtest_database_dir: Union[str, Path] = None,
                                  track_portfolio_exposure_every: int = 100,
                                  **param_grid_and_constants,   # short_window_days, long_window_days,
                                                                 # n_moving_averages, signal_scale, ... (§3.5)
                                  ) -> pd.DataFrame:
    """
    Mirrors env_parametrisation_loop's structure and grid/constant convention (rl_environments.py
    L1470-1621) exactly, but constructs (env, MovingAverageAgent) pairs instead of (env,
    MultiProductAgent), and runs the reset -> align_to -> run_env_backtest(reset_environment=False)
    sequence per §3.3 instead of a bare run_env_backtest(reset_environment=True) call. Returns a
    DataFrame with the same Mean/Median/StdDev/Min/Max/SharpeRatio columns as
    env_parametrisation_loop's output, for direct concatenation/comparison.
    """
```

```python
def run_agent_benchmark(env_price_sampling_rate_minutes: int,
                        env_product_set: KOCertificateSet,
                        env_price_series: pd.Series,
                        pred_manager: PredictorManager,
                        multi_product_grid: dict,     # {'abs_potential_threshold_steps': [...], 'predictor_instances': [...], 'weighting_scheme': [...]}
                        ma_agent_grid: dict,           # {'short_window_days': [...], 'long_window_days': [...], ...}
                        results_dir: Path,
                        ) -> (pd.DataFrame, pd.DataFrame, dict):
    """
    Top-level driver for this agenda's §4 deliverable. Runs env_parametrisation_loop(...,
    **multi_product_grid) and ma_agent_parametrisation_loop(..., **ma_agent_grid) against the
    IDENTICAL env_price_series/env_product_set/cost assumptions (same commission_rate,
    leverage_categories, starting_cash -- passed as shared constants into both grids, not
    independently re-specified), then applies the §4.4 gate. Returns (multi_product_results,
    ma_agent_results, gate_verdict_dict).
    """
```

### 4.2 Grid axes

- `MultiProductAgent`: `abs_potential_threshold_steps` (a fresh proposed grid, §1.7 — the original
  29-tuple grid is not recoverable from this repo snapshot; check for the original sweep script before
  reinventing one), `predictor_instances` (which of the 7 honest checkpoints, as list-of-lists — already
  proven feasible, §1.3), `weighting_scheme` (`['equal', 'skill']`, §2).
- `MovingAverageAgent`: `short_window_days`/`long_window_days` pairs per §3.4's table,
  `n_moving_averages` (`[2, 3]`).
- Both drivers receive the same `env_product_set`, `env_price_series`, `env_price_sampling_rate_minutes`,
  `commission_rate`/`leverage_categories`/`starting_cash` (passed as identical constants, not
  independently swept) — this is what "same cost assumptions" means concretely, and it costs nothing
  extra since both drivers already accept these as plain constants in `**param_grid_and_constants`.

### 4.3 Fairness constraints, explicit

1. Same `env_price_series` object (or an identical `env_price_csv_path`) passed to both drivers —
   asserted, not merely intended (§5.2).
2. Same `env_product_set` (same `KOCertificateSet`, same backtest date coverage) — the ~321-day window
   from §1.7/§3.4, unless a deliberate, explicitly-labelled longer-window arm is added later.
3. Same `commission_rate`/`leverage_categories`/`starting_cash`/`trading_quantity_per_leverage_factor`.
4. `MultiProductAgent`'s runs use whichever predictor ensemble the grid specifies; `MovingAverageAgent`'s
   runs use a **single-predictor anchor env** (§4.1's `anchor_predictor_instances`) purely for day-
   stepping — the anchor predictor's own potentials are never read by `MovingAverageAgent`. Document
   which specific checkpoint is the anchor (its `daily_prediction_hour` must match
   `MovingAverageAgent`'s own `daily_prediction_hour` constructor argument, §3.5).

### 4.4 The decision gate, defined numerically

Per the user's own framing: this benchmark is the bar that must be cleared before further investment
in the data basis (more intraday history, cross-asset signals). The gate, stated plainly:

**The ML approach ("`MultiProductAgent`, best config across the §4.2 grid, including the new
weighting axis") is judged to beat the MA baseline ("`MovingAverageAgent`, best config across its own
grid") if, and only if, both of the following hold on the identical §4.3 backtest:**

Both `run_env_backtest`'s returned `Mean`/`StdDev`/`SharpeRatio` (`rl_environments.py` L1214: the tuple
is `(mean_alpha, median_alpha, std_dev_alpha, min_alpha, max_alpha, sharpe_ratio)`, confirming
`env_parametrisation_loop`'s `'Mean'` column is **mean alpha vs. buy-hold**, not raw policy return, and
`'SharpeRatio'` is `(mean_policy - risk_free_rate_normalized) / std_dev_policy`, L1192 — a
**policy**-return Sharpe, not an alpha Sharpe) are *within-run, across-time-period* statistics for a
single config. The gate below additionally needs an *across-config* spread (how much the MA grid's own
results vary from one window-length choice to the next) — call this `cross_config_std(...)`, computed
by the driver as the plain `.std()` of a results column **across the rows of the MA grid's own results
DataFrame**, deliberately not to be confused with the existing per-row `'StdDev'` column (which is
alpha's temporal std *within* one config's backtest, an unrelated quantity):

1. **Mean alpha vs. buy-hold**: the ML best config's `'Mean'` value exceeds the MA best config's
   `'Mean'` value by **at least 2× `cross_config_std(ma_results['Mean'])`** (a noise-floor-relative
   margin, not an absolute percentage — mirroring the repeat-adjusted-SE gate style already used in
   `MULTI_FEATURE_VOLUME_AGENDA.md` §7.5, adapted here to a config-spread SE since this benchmark has no
   repeat-seed axis of its own).
2. **Sharpe**: the ML best config's `'SharpeRatio'` exceeds the MA best config's `'SharpeRatio'` by the
   same relative margin (at least 2× `cross_config_std(ma_results['SharpeRatio'])`), and is not itself
   driven by a near-zero-variance, rarely-trading config — cross-check `std_dev_policy` (the Sharpe
   denominator, L1192) is not itself near zero for the winning config, since a `never-trades` policy
   makes `sharpe_ratio` blow up to `±inf`/`NaN` (the exact "5 configs never trade... undefined/`-inf`
   Sharpe" pathology already recorded for `MultiProductAgent`, `RESEARCH_ROADMAP.md` L212) — such a
   config must be excluded from "best config" selection outright, not allowed to win the gate on a
   degenerate technicality.

**Both conditions must hold simultaneously** — a config that wins on mean alpha but not Sharpe (or vice
versa) is a **partial/ambiguous result**, reported as such, not silently resolved in either direction.
**If the gate fails** (ML does not clear the MA baseline on both metrics): the recorded conclusion is
"no case yet for further data/signal investment on the current honest predictor pool" — explicitly
distinguished, per §3.4's caveat, from "momentum itself doesn't work," since the MA grid's slow end is
underpowered on this backtest window and its own null result (if any) should be read the same way.
**If the gate passes**: proceed to whatever the user's own next-sequenced topic is (RL/DQN agent work,
explicitly out of scope here, §6.1).

---

## §5. Verification / smoke-test plan (throwaway scripts, not committed, unless stated otherwise)

1. **`np.average` byte-identical default, including the empty-array edge case.** Assert
   `np.average(np.array([]), weights=None)` and `np.mean(np.array([]))` behave identically (both `nan`
   with the same warning class) before relying on the "byte-identical default" claim in §2.2 — verify
   rather than assume.
2. **`weighting_scheme='skill'` end-to-end on a synthetic 3-predictor case.** Hand-construct
   `predictor_names=['a','b','c']`, `predictor_skill_scores={'a':0.6,'b':0.5,'c':0.55}`,
   `potential_estimates=[0.01, -0.02, 0.005]`; assert the weighted average matches a hand-computed
   `np.average` call, and assert the length-mismatch `ValueError` fires when `predictor_instances`
   (hence `predictor_names`) changes without a corresponding `predictor_skill_scores` update.
3. **`compute_daily_step_timestamps` refactor regression.** Before/after extracting the helper (§3.3),
   assert `RLTradingEnv.step_dates_list`/`step_timestamp_list` produce byte-identical output on a real
   `price_series` slice — this refactor must not change `RLTradingEnv`'s own behaviour at all.
4. **`MovingAverageAgent` alignment correctness, the core "did we get the tricky part right" check.**
   Construct a paired (env, agent) on the same short price slice deliberately containing at least one
   date with missing data (a `None` entry in `step_timestamp_list`, forcing the None-skip path, §1.5).
   Run `env.reset()`, `agent.align_to(env.current_step_timestamp)`, then step both manually for ~10
   iterations; assert at every iteration that `env.current_step_timestamp` (read right before calling
   `agent.predict`) equals `agent._step_timestamp_list[agent._step_ind]` — i.e., assert lock-step
   directly, not just plausible-looking output.
5. **`MovingAverageAgent` window-slicing correctness.** For one hand-picked timestamp, manually compute
   the expected trailing `long_window_days`-day window from the raw `price_series` and assert the
   agent's own slice matches exactly (no off-by-one at the window boundary).
6. **Action-space delegation correctness.** Assert `MovingAverageAgent`'s internal
   `self._threshold_agent.lower_thresholds`/`.actions` are literally the same arrays a directly
   constructed `MultiProductAgent` with the same `abs_potential_threshold_steps`/`n_leverage_categories`
   produces (`np.array_equal`) — confirms the delegation in §3.2 is genuine reuse, not an accidental
   divergent copy.
7. **Fairness-constraint asserts (§4.3).** In `run_agent_benchmark`, assert
   `multi_product_env.price_series.equals(ma_agent_env.price_series)` and
   `multi_product_env.product_set is ma_agent_env.product_set` (or an equivalent equality check) before
   running either sweep — fail loudly if a future edit accidentally lets the two drivers drift onto
   different data.
8. **Gate arithmetic on a synthetic result table.** Fabricate two small `Mean`/`SharpeRatio` result
   frames and hand-verify §4.4's gate function returns the expected pass/fail/ambiguous verdict for a
   clear-win case, a clear-loss case, and a split-result (wins on alpha, loses on Sharpe) case.
9. **Grid coverage sanity.** Before running anything, print the resolved Cartesian product sizes for
   both drivers' grids and eyeball them against expected runtime (mirrors the existing
   `env_parametrisation_loop`'s own `n_configs` progress print, L1546–1548) — this is a planning
   document, not a licence to launch an unbounded sweep unexamined.

---

## §6. Explicit non-goals

1. **No RL/DQN agent work** (`stable_baselines3`) — explicitly the user's own next, later-sequenced
   topic. This benchmark's gate (§4.4) is what determines whether that topic is worth starting, not
   part of it.
2. **No changes to Stage D** (`evaluation.py`'s transaction-cost functions) — reused for cost-realism
   calibration if relevant (§1.8), never redesigned or modified.
3. **No new data source acquisition** (cross-asset signals, macro data, options, more intraday history)
   — explicitly gated on this benchmark's own result, not part of this pass.
4. **No changes to the certificate scraper or Phase 3.1 intraday-data work** — separate, already-landed
   migrations, untouched here.
5. **No modification of `PredictorManager.IMPLAUSIBLE_VAL_HR_THRESHOLD`** beyond reading/respecting it
   when resolving skill scores (§2.4).
6. **No automated Stage C `Candidate` → checkpoint-file mapping** — §1.6/§2.4 require this to be
   manually verified if used at all; automating a fuzzy match is explicitly rejected as undefensible.
7. **No live-price-series-only sanity check implemented in this pass** — §3.4's recommended raw-DAX
   companion check is flagged for follow-up, not designed or built here.
8. **No 3-moving-average combination rule fully specified** — `n_moving_averages=3` is scoped as a
   secondary, optional axis; its exact signal-combination formula is left to the implementer as a
   documented extension point (§3.4), not gated on for the primary benchmark.
9. **No change to `workflow.py`/production scheduling** — this is a research/backtest-only pass; neither
   agent is wired into `predict_and_trade` or any live schedule.

---

## §7. Order of operations (commit-sized)

1. `rl_environments.py`: extract `compute_daily_step_timestamps` and refactor
   `step_dates_list`/`step_timestamp_list` to call it (§3.3) — pure refactor, run §5.1's item 3
   regression check before proceeding, nothing else in this agenda depends on behavioural change here.
2. `rl_agents.py`: `MultiProductAgent`'s `weighting_scheme`/`predictor_weights`/`predictor_names`/
   `predictor_skill_scores` constructor parameters + the `get_decision` averaging line change (§2.1–2.2).
   Run §5's items 1–2 before proceeding.
3. `rl_environments.py`: generalise `env_parametrisation_loop`'s agent-only-key extraction (§2.3).
   Run a quick regression: an existing `abs_potential_threshold_steps`-only sweep must still work
   unchanged.
4. `rl_agents.py`: `MovingAverageAgent` (§3.1–3.2, §3.5), using the §7.1 helper for its own timestamp
   list and `align_to` (§3.3). Run §5's items 4–6 before proceeding.
5. `rl_environments.py`: `ma_agent_parametrisation_loop` (§4.1) and `run_agent_benchmark` (§4.1, §4.4's
   gate function). Run §5's items 7–9.
6. Build the §2.4 `predictor_skill_scores` dict from `PredictorManager` for the 7 honest checkpoints;
   confirm the proposed §3.4/§4.2 grids resolve to a sane number of configs (print-and-eyeball, §5.9).
7. Run the actual comparison (separate from this planning pass, per §0) and record the §4.4 gate's
   verdict in `RESEARCH_ROADMAP.md`'s running log, in the same style as the L211–212 entries this
   agenda responds to — either way (pass or fail) is a valid, recordable outcome.
