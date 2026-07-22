# Dashboard Agenda — a read-only monitoring/visualization dashboard for the hybrid RL trading system

Elaborated 2026-07-21, the first design pass on this idea (previously only a one-line future-work
bullet in `README.md` L39 and a deferred infra-track note in `RESEARCH_ROADMAP.md` L212). Ground
truth below is re-verified against the actual files and on-disk data as of this writing, mirroring
the citation discipline of `MULTI_FEATURE_VOLUME_AGENDA.md` and `SCRAPER_MIGRATION_AGENDA.md`; line
numbers are current-session snapshots — navigate by symbol once they drift.

**Verdict in one paragraph.** Build a **read-only, localhost-only Streamlit app** (`src/dashboard/`)
that reads the CSV/JSON/PNG/`.pt` artifacts this project *already produces* directly off disk — no
FastAPI internal-API-layer rewrite, no changes to `RLTradingEnv`/`MultiProductAgent`/predictor
training, and no wiring into `workflow.py`'s `WorkflowProcess`/`ChatbotProcess` multiprocessing pair
(§2, §5). It ships as an independent third process, started and stopped separately
(`streamlit run src/dashboard/app.py --server.address=127.0.0.1`), never bound beyond localhost by
default (§6). The single most useful panel *today* is the Stage B/C hyperparameter-sweep leaderboard
(`output/stage_b_sweeps/`, `output/stage_c_walk_forward/`) — it is the most actively updated data on
disk (files from 2026-07-17/18, days before this writing) and directly serves the project's current
R&D loop; trading-recommendation and portfolio-state panels are real but currently **stale**
(last successful portfolio scrape 2026-03-06, last prediction plot 2026-03-26 — four-plus months
before this writing, independently corroborating the exact staleness window
`SCRAPER_MIGRATION_AGENDA.md` §1.1 diagnosed by other means), and drift-monitoring / scrape-health
panels are **fully blocked**: neither `PHASE2_IMPLEMENTATION_AGENDA.md`'s item 2.3 nor
`SCRAPER_MIGRATION_AGENDA.md`'s §6 has landed in code yet (verified by grep, §1.5–1.6) — the
dashboard designs placeholder panels for both now and wires them for real the moment those files
start appearing, at near-zero additional cost. One genuine structural gap, not a dashboard-scoping
gap: **current open positions are not persisted anywhere** (`env.open_positions` is a cached,
in-memory-only property of the live `RLTradingEnv`, §1.7) — v1 cannot show them from files alone,
and closing that gap needs a small, explicitly optional, separately-gated logging addition (§3.3)
that this agenda flags but does not bundle into v1.

---

## §0. Scope in one paragraph

This pass designs and specifies (but per the task's own instruction, does not build) a new
`src/dashboard/` Streamlit app plus one `environment.yml` dependency addition and one `CLAUDE.md`
documentation addition. It reads: `output/stage_b_sweeps/*.csv`+`.constants.json`,
`output/stage_c_walk_forward/*summary.csv`, `data/backtests/*.csv`, `data/portfolios/*.csv` (via the
existing `KOCertificateSet.load_from_csv`), `data/saved_models/` + `working_dir_pred_manager/` (via
the existing `PredictorManager`), `output/prediction_plots/*.png`, and (once they exist)
`data/prediction_tracking/drift_checks.csv` and `data/scrape_tracking/scrape_run_log.csv`. It does
**not** touch `RLTradingEnv`, `MultiProductAgent`, predictor training/evaluation logic, `web_interaction.py`,
`financial_products.py`'s pricing methods, or `workflow.py`'s scheduling/IPC machinery, and it adds no
write path to any of them (one small, optional, separately-gated exception is flagged in §3.3, not
part of v1). It is strictly read-only: no trade-triggering actions, no `do *` request-map entries, no
replacement of the Telegram/WhatsApp/Mail chatbot channels.

---

## §1. Ground truth: what actually exists to visualize today (verified against real files, 2026-07-21)

### 1.1 Stage B hyperparameter sweeps — most actively updated data source

`output/stage_b_sweeps/`: 33 sweep runs on disk (66 files: one `.csv` + one `.constants.json`
sidecar per run), most recent `2026-07-17 22_08_40 P4 lambda_cls d RW56 FH6.csv` — **4 days before
this writing**. CSV columns (header re-checked):
`rolling_window_size, forecast_horizon, input_representation, lambda_cls, class_balanced, dropout,
lambda_dir, weight_decay, hidden_lstm_layer_size, n_lstm_layers, Seed, Repeat, Train Loss, Val Loss,
Train HR, Val HR, Naive Val Loss, Val Loss vs Naive, Naive Val HR, Always-Up Val HR, Pred-Up Share,
Dir AUC, Dir AUC SE, Bal Acc, Pred Std Ratio, Train Prior, Pos Weight,` four `AUC/n/HR/Base/Edge`
subgroup blocks (`ma_flip`, `continuation`, `large_move`, `small_move`), `Val HR SE, n Train Samples,
n Val Samples, Val Start, Val End, Best Epoch, Epochs Ran, Runtime s, Error`. The `.constants.json`
sidecar (checked: `2026-07-08 09_26_38 Stage B2 c dropout sweep RW90 FH8.constants.json`) records
`_harness_settings`, `_grid_axes` (which columns were actually swept, as string lists), and
`_constants` (fixed config, including a truncated `repr` of `price_series` — matches
`MULTI_FEATURE_VOLUME_AGENDA.md` §6.1's documented truncated-repr convention). This is exactly the
kind of "which configuration is actually better" leaderboard this project's research docs
(`DIRECTION_SIGNAL_INVESTIGATION.md`, `STAGE_B_VALIDATION_AGENDA.md`) currently compile *by hand* from
these CSVs.

### 1.2 Stage C walk-forward validation — the fold-level "does it survive OOS" check

`output/stage_c_walk_forward/`: 85 files, most recent
`2026-07-18 11_18_18 Stage C P3 c lambdavol4 refold_summary.csv` — **3 days before this writing**. 9
`*_summary.csv` files (one row per candidate/role), columns (header re-checked):
`Candidate, Role, Category, Repr, RW, FH, n Folds, n Runs, Dir AUC fold-mean, Dir AUC fold-std,
Dir AUC min-fold, seed-spread Dir AUC, HR fold-mean, HR fold-std, HR-edge fold-mean, PSR fold-mean,
n Collapsed Folds, Collapsed Folds, Per-Fold Dir AUCs, Per-Fold HRs, Per-Fold PSRs, Error`. Produced
by `run_stage_c_validation` (`evaluation.py` L810) via `_summary_row` (L780); per-candidate `.npz`
files and non-summary `.csv` fold-detail files sit alongside (`_fold_row` L750, `_error_row` L768).
The `n Collapsed Folds` / `Collapsed Folds` columns are exactly the output-collapse tripwire this
project's investigation has repeatedly gated decisions on — worth its own visual flag, not just a
number in a table.

### 1.3 Backtest Database — portfolio-level backtest leaderboard (real, but stale)

`data/backtests/`: only 3 files exist —
`2025-09-16 16_00_02`, `2025-10-14 13_12_58`, `2025-11-03 13_40_47 Backtest Database.csv` — most
recent is **~8.5 months before this writing**. Columns (header re-checked): `predictor_instances,
abs_potential_threshold_steps, Mean, Median, StdDev, Min, Max, SharpeRatio,
trading_quantity_per_leverage_factor, sell_opposite_direction_if_no_cash,
sell_all_opposite_products_if_no_cash, include_open_leverage_category,
precalculate_predictor_observations, leverage_categories, date`. Written by `RLTradingEnv`'s backtest
harness (`rl_environments.py` L1620, `.to_csv(... file_title("Backtest Database", ".csv"))`), and
already read by `workflow.py`'s `describe_best_backtests` (L308–353) via
`filemgmt.most_recent_file(SAVED_BACKTESTS)` + `sort_values(by=criterion).iloc[:k_best]` — the
dashboard panel should reuse this exact sort/select logic (§3.1), not reinvent it.

### 1.4 RL training/backtest step logs — legacy, superseded by Stage B/C, lowest priority

`output/rl_training_logs/`: 29 files under two title conventions, `"Agent Training Log"` and
`"Environment Backtest Log"` (written by `rl_environments.py` L1178,
`log.to_csv(... file_title("Environment Backtest Log", ".csv"))`). Most recent file across both is
`2025-08-25 15_14_22 Environment Backtest Log.csv` — **~11 months before this writing**. Columns
(header re-checked, `Environment Backtest Log`): `Time, Step, Reward, Action,
Avg. Expected Potential / 90d, Cash, Total, Total Exposure, Time, Benchmark` — note the **duplicate
`Time` column** (one is the step timestamp, the other appears to be a second identical-named column
from the log-assembly code; pandas will silently rename the second to `Time.1` on `read_csv` — a
real parsing wrinkle for whichever panel reads this, flagged so it isn't rediscovered as a bug).
`"Agent Training Log"` has one fewer column (no duplicate `Time`). Given this data predates the
Stage B/C research workflow that now dominates development (per §1.1/1.2's freshness), this is
**not worth a v1 panel** — noted for completeness, recommend deferring to a low-priority "legacy
backtests" tab or skipping entirely (§3.4).

### 1.5 Drift monitoring (PHASE2 item 2.3) — designed, **not implemented**

`PHASE2_IMPLEMENTATION_AGENDA.md` §4 (L405–467) fully designs `log_live_predictions` (new function in
`evaluation.py`), a `PREDICTION_TRACKING = DATA / "prediction_tracking"` path constant, a
`live_predictions.csv` log, a `monitor_drift()` workflow function, `data/prediction_tracking/drift_checks.csv`
(schema: `check_date, preset_type, n_resolved_30d, live_hit_rate, live_mse, baseline_mean,
baseline_std, below_bound, consecutive_below`), a pure `evaluate_drift(live, baseline,
prev_consecutive) -> (below, consecutive, alert)` trigger function, and a `"describe drift status"`
`request_map` entry. **Verified this session: none of this exists in code.** `grep -n
"monitor_drift\|log_live_predictions\|evaluate_drift\|PREDICTION_TRACKING\|drift_checks\|
live_predictions" src/pipeline/evaluation.py src/workflow.py` returns nothing, and
`data/prediction_tracking/` does not exist as a directory. This is purely a design today.

### 1.6 Scrape health (SCRAPER_MIGRATION_AGENDA §6) — designed, **not yet merged**

`SCRAPER_MIGRATION_AGENDA.md` §6 (L577–647) designs `SCRAPE_TRACKING = DATA / "scrape_tracking"`, a
`scrape_run_log.csv` (schema: `run_timestamp, n_total_candidates, n_success, n_partial,
n_carried_forward_missing, n_failed, failed_isins, consecutive_zero_success_runs, alerted`), a pure
`evaluate_scrape_streak(n_success, prev_consecutive_zero_success) -> (bool, int, bool)` function, and
a `"describe scrape status"` `request_map` entry, all gated on a redesigned `update_portfolio` that
itself depends on new Playwright functions (`fetch_ko_certificates_from_onvista`,
`fetch_stammdaten_from_deutsche_boerse`) and a new `KOCertificateSet.from_onvista_scrape` classmethod.
**Verified this session: none of this exists in code.** `grep -n
"fetch_ko_certificates_from_onvista\|fetch_stammdaten_from_deutsche_boerse\|from_onvista_scrape\|
playwright" src/pipeline/web_interaction.py src/pipeline/financial_products.py src/workflow.py
environment.yml` returns nothing — the migration agenda itself is elaborated but not implemented, as
the task briefing stated. Also confirmed: `data/scrape_tracking/` does not exist.

### 1.7 Live trading recommendations and open positions — the one genuine structural gap

Traced `predict_and_trade` (`workflow.py` L541–613) end to end. It computes `action` via
`agent.predict(env.current_observation)` (L568), saves a prediction plot via
`env.plot_current_predictions(save_fig_directory=PREDICTION_PLOTS, ...)` (L569,
`output/prediction_plots/*.png`), steps the environment with a `TradeImplementor` callback (L579,
`trade_implementor = TradeImplementor()`), and sends the resulting recommendation as **chat text only**
(`chatter.send_message(...)`, L586; `trade_str_list`, L601–609) — **it never writes a structured row
to any file.** `TradeImplementor` (`rl_environments.py` L26–69) is a plain in-memory callback class
(`self.action_log = {}`, L52) instantiated fresh on every `predict_and_trade` call and discarded at
the end of the function — there is no persistence of "what did the agent recommend on day X" anywhere
on disk. Separately, `env.open_positions` (`rl_environments.py` L1025–1056) is a **cached, in-memory,
per-process property** of the live `RLTradingEnv` instance (reconstructed from wikifolio scrape state
held only inside the running `WorkflowProcess`) — there is no CSV, JSON, or any other artifact
recording "what is currently held" independent of that one running process's memory. Consequence: a
dashboard reading only files on disk can show the **most recent prediction plot** (§3.1 Tier 1) and
the **most recent certificate/portfolio snapshot** (§3.1 Tier 1, via `data/portfolios/*.csv` — but
note this is certificate *metadata*, not *held positions*), but it **cannot** show "current open
positions" or a "recommendation history" table without either (a) a small additive logging hook
inside `predict_and_trade` (§3.3, optional, deferred) or (b) a heavier IPC bridge into the running
`WorkflowProcess` (the roadmap's deferred FastAPI layer, or ad hoc `request_map` piggybacking) — both
out of scope for a read-only, file-reading v1.

### 1.8 Portfolio/certificate snapshots and model checkpoints — real, reusable via existing classes

`data/portfolios/*.csv`: 24 "Scraped Certificate Set" + "Artificial Certificate Set" files (header
re-checked: `isin, direction, issue_date, subscription_ratio, risk_premium,
date_base_price_tuple_0/1, date_base_price_tuple2_0/1`). Most recent scraped snapshot is
`2026-03-06 16_17_37 Scraped Certificate Set.csv` — **~4.5 months before this writing**, closely
tracking `output/prediction_plots/`'s most recent file (`2026-03-26`), independently corroborating
that `update_portfolio`/`predict_and_trade` have not run successfully in production for roughly the
same window `SCRAPER_MIGRATION_AGENDA.md` §1.1 diagnosed as the chromedriver-Gatekeeper outage — a
concrete, lived example of exactly the blind spot a dashboard closes. **Reuse, don't reparse:**
`KOCertificateSet.load_from_csv(file_path=..., underlying_price_series=...)` already parses this
schema and computes `leverage_series`/`price_series` correctly; `workflow.py` L95–101 shows the exact
call pattern (`filemgmt.most_recent_file(SAVED_PORTFOLIOS, ".csv", ["Scraped"])`). It needs an
`underlying_price_series`, which the dashboard can get for free and **without any network or scrape
call**: `StockPriceDataManager.__init__` (`preprocessing.py` L182–223) does no I/O at construction,
and `.non_etf_env_interp_prices` (L298–305)/`.env_interp_prices` (L289–295) just read the most recent
CSV in `interpolated_files_dir` via `read_price_csv` — only `.update()` (L490) or `.downloaded_prices`
touch Alpha Vantage. So the dashboard can build a throwaway, read-only `StockPriceDataManager`
exactly like `workflow.py`'s module-level one (L75–87) minus ever calling `.update()`, and get
byte-identical portfolio math to `describe_portfolio()` (L139–161) for free.

`data/saved_models/working_dir_pred_manager/`: ~95 unpruned `.pt` checkpoints (per
`RESEARCH_ROADMAP.md`'s own infra-track note, "currently 95+ unpruned fine-tune artifacts"),
filenames self-describing (`"LSTM Model SR840 RW15 FH3 Layers4 Size256 TrainL... ValL... TrainHR...
ValHR....pt"`). **Reuse, don't reparse:** `PredictorManager.add_predictors_from_dir`
(`predictors.py` L2687–2729) already parses this filename convention (date filter, hit rates,
RW/FH, architecture, preset inference) via `add_predictor` (L2627) — verified this parsing path
needs **no `data_manager`** (it only touches filenames, `Path.glob`, and string parsing; `data_manager`
is only consulted when constructing live `NNPredictor` instances via
`get_predictors_by_type_sorted(return_instances=True)`, which the dashboard never needs). So
`PredictorManager(data_manager=None, initialisation_dir=WORKING_DIR_PREDICTORS, recursive=True)` is a
safe, read-only, zero-network way to get a checkpoint inventory (count per preset, val hit rates,
what's within the 30-day retention window per `CLAUDE.md` L38/L62).

### 1.9 The existing "describe" convention and process/exposure model to mirror

`workflow.py` already has nine `describe_*` functions (L139–358: `describe_portfolio`,
`describe_agent`, `describe_open_positions`, `describe_env_predictors`, `describe_workflows`,
`describe_predictor_presets`, `describe_best_predictors`, `describe_best_backtests`,
`describe_predictors_to_include`) wired into `request_map` (L735–760) as the read-only half of the
chatbot's request vocabulary, alongside a `do *` half that triggers actions. The two-process design
(`CLAUDE.md` L34; `workflow.py` L918–936, `WorkflowProcess`/`ChatbotProcess`) communicates via
`multiprocessing.Array`+`Event` (`responsive_workflow_process`, L763–845). The chatbot's Flask app
(`src/utils/chatbot_app/`, `create_app`, `workflow.py` L913) is bound `app.run(host="0.0.0.0",
port=8000)` (L914) — necessary because it receives inbound webhooks (Telegram/WhatsApp) from the
public internet and is presumably tunneled (e.g. ngrok, per the Telegram setup comment at L128–133).
This is a **fundamentally different exposure need** than a dashboard (inbound webhook receiver vs.
an operator-facing UI) and should not be used to justify a default-open dashboard (§6).

---

## §2. Key decision 1 — v1 scope: lightweight local reader, not a FastAPI internal-API-layer rewrite

**Recommendation: a single Streamlit app reading files directly off disk, zero changes to
`workflow.py`'s IPC.** The roadmap's infra-track note (`RESEARCH_ROADMAP.md` L212) proposes replacing
the `multiprocessing.Array`+`Event` IPC with "a lightweight internal API (e.g. FastAPI) exposing
`describe_*` functions as GET endpoints and `do *` actions as POST with job-status polling for
long-running jobs" — explicitly because "each new consumer needs its own shared-memory wiring." That
problem is real for a consumer that needs to **call** `describe_*`/`do *` through the running
`WorkflowProcess` (as Telegram/WhatsApp do, because they need live in-memory state like
`env.open_positions` or `agent`'s config). But this pass's dashboard is explicitly read-only (§4) and,
per §1's survey, **every Tier-1 data source is already a flat file on the same disk** — it needs zero
access to the live process's memory and therefore never needs to go through that IPC channel at all.
Building the FastAPI layer now would mean solving the exact problem the roadmap flagged ("routing
`do`-action jobs with status polling") to serve a consumer that only ever does GETs on flat files —
premature generality for a need this pass doesn't have. This mirrors a pattern already established in
this repo's own roadmap: "**MLflow — deferred, not now** ... premature: integration cost ... competes
directly with Phase 1-3 work" (`RESEARCH_ROADMAP.md` L207) — same reasoning shape, applied here.
**Concrete trigger to revisit:** the day this project wants the dashboard (or any other new consumer)
to **trigger** an action — re-run a sweep, force a portfolio update, restart a fine-tune — rather than
just display state, that is exactly when the FastAPI layer earns its cost, and it should be designed
then, against the concrete set of actions actually wanted, not speculatively now.

**Why Streamlit specifically:** it renders sortable/filterable tables, simple charts, and image
galleries from a single Python script with `st.cache_data`-memoized reads, at a fraction of the code
of a Flask+Jinja page or a React+FastAPI stack, and it is the closest thing to "a notebook that stays
running" for a solo operator — appropriate for a supplementary, read-only ops view. `matplotlib` is
already a conda dependency (`environment.yml` L9); Streamlit's own charting or `st.pyplot` cover
everything needed here without adding a heavier viz stack. One new pip dependency (`streamlit`; see
§8 for whether a lightweight interactive-charting add like `plotly` is worth its own weight — treat
as optional, `st.line_chart`/`st.bar_chart`/`st.pyplot` likely suffice for v1's panels).

---

## §3. Key decision 2 — what to show, prioritized

### 3.1 Tier 1 — real data, zero new production code, ship in v1

Ranked by (a) how current the data actually is (§1's freshness survey) and (b) how directly it serves
work actually happening right now:

1. **Stage B/C sweep leaderboards** (§1.1, §1.2) — highest priority. Sortable table over the union of
   `output/stage_b_sweeps/*.csv` (group by run, show `Dir AUC`/`Dir AUC SE`/`Val HR`/`Pred Std Ratio`/
   collapse-adjacent columns, with the `.constants.json` sidecar's `_grid_axes` as filterable facets)
   and `output/stage_c_walk_forward/*summary.csv` (fold-mean/fold-std/min-fold Dir AUC, `n Collapsed
   Folds` flagged red if > 0). This is the most current data on disk (§1.1/1.2: within days of this
   writing) and replaces manually re-reading these CSVs during research sessions — the single highest
   value-per-effort panel.
2. **Backtest Database leaderboard** (§1.3) — reuse `describe_best_backtests`'s exact sort/select
   logic (`workflow.py` L327–336: `read_csv` the most recent file, `drop_duplicates`, sort by
   `criterion`, take `k_best`) rendered as a table plus a simple scatter (Sharpe vs. mean return,
   colored by `predictor_instances` composition). Stale (§1.3) but real and cheap; the freshness badge
   (§7.3) makes the staleness visible rather than silently misleading.
3. **Portfolio/certificate snapshot** (§1.8) — reuse `KOCertificateSet.load_from_csv` +
   read-only `StockPriceDataManager` to render the same fields `describe_portfolio()` shows
   (ISIN, direction, current leverage, base-price-change-per-annum), as a table. Explicitly label
   this "certificate metadata as of last successful scrape," not "current holdings" (§1.7's
   distinction) — mislabeling this would recreate exactly the kind of silent-staleness confusion that
   caused the original scraper outage.
4. **Prediction plot gallery** (§1.7) — display the N most recent `output/prediction_plots/*.png`
   files (already produced by `env.plot_current_predictions`) with their timestamps, newest first.
   Zero new code beyond a file lister + `st.image`.
5. **Model checkpoint inventory** (§1.8) — reuse `PredictorManager(data_manager=None,
   initialisation_dir=WORKING_DIR_PREDICTORS, recursive=True)` to show counts and best val hit rate
   per preset (b1/b2/c1/c2/d1/d2/d3), and how many checkpoints currently fall inside the 30-day
   retention window (`CLAUDE.md` L38) vs. the ~95 total unpruned artifacts the roadmap already flagged
   — directly useful for a solo operator sanity-checking "did fine-tuning actually run this week."

### 3.2 Tier 2 — blocked on other in-flight work, design the panel now, wire it when the data lands

6. **Drift-monitoring panel** (§1.5) — once `PHASE2_IMPLEMENTATION_AGENDA.md` item 2.3 ships,
   read `data/prediction_tracking/drift_checks.csv` (schema already fixed in that agenda) and render
   per-preset live hit-rate vs. walk-forward bound, with the `consecutive_below >= 2` alert state as a
   red banner mirroring the chatter alert text. Until then: an explicit "not implemented yet — see
   `PHASE2_IMPLEMENTATION_AGENDA.md` §4" empty state, not a silently-empty or crashing panel.
7. **Scrape-health panel** (§1.6) — once `SCRAPER_MIGRATION_AGENDA.md` §6 ships, read
   `data/scrape_tracking/scrape_run_log.csv` and render `n_success`/`n_partial`/`n_failed` per run as
   a small time series plus the `consecutive_zero_success_runs` counter. Same explicit empty state
   until then. Both panels cost near-zero incremental work once their source CSVs exist, because the
   schemas are already fixed by those agendas — the dashboard side is "point a table/chart at a CSV,"
   the same pattern as every Tier-1 panel.

### 3.3 Tier 3 — would require a small, additive production-code change; optional, deferred, separately gated

8. **Recommendation history** — per §1.7, `predict_and_trade` currently persists nothing structured
   about its own recommendations. A minimal fix: after `trade_implementor.action_log`/`info['Action']`/
   `potential_estimates` are already computed (`workflow.py` L579–594), append one row (timestamp,
   action, per-predictor potential estimates, proposed trades) to a new append-only
   `data/trading_recommendations/recommendation_log.csv` — the same append-only-CSV idiom used
   everywhere else in this codebase (`Backtest Database`, the designed `live_predictions.csv`/
   `scrape_run_log.csv`). This is the **one place in this whole agenda that would touch a production
   code path** (`workflow.py`'s `predict_and_trade`), and it is a pure additive log write with no
   effect on the decision/trade logic itself. Flagged as optional and explicitly **not part of v1** —
   ship the dashboard first with the panels §3.1/§3.2 support, and only add this if, after using v1,
   the user actually wants a recommendation-history table (rather than the already-available
   prediction-plot gallery).
9. **Open positions** — per §1.7, this needs either the same kind of additive logging hook as above
   (log `env.open_positions` alongside the recommendation row) or a heavier IPC bridge into the live
   process. Recommend deferring entirely; note it explicitly as unsupported by a pure file-reading
   design, rather than quietly shipping a panel that can only ever show stale or synthetic data.

### 3.4 Explicitly deprioritized for v1 (not a non-goal, just not worth building now)

10. **RL training/backtest step logs** (§1.4) — real, zero new code, but superseded by the Stage
    B/C workflow and ~11 months stale; skip for v1 or add as a low-effort "legacy" tab only if free
    time remains after §3.1's five panels.

---

## §4. Key decision 3 — strictly read-only (explicit boundary, not an assumption)

**The dashboard triggers no actions, ever, in this pass.** No button calls `update_portfolio`,
`predict_and_trade`, `fine_tune_predictors`, `back_test_predictors`, or any `agent`/`env` method; no
`request_map`-style `do *` entry is added anywhere for the dashboard. This is stated explicitly,
not left implicit, per this project's own hard-won lesson about blast radius: `SCRAPER_MIGRATION_AGENDA.md`
§1.1 traces a real four-month production outage to a scrape path nobody was watching, and
`PHASE2_IMPLEMENTATION_AGENDA.md` §4's drift-alerting design is itself careful to make `monitor_drift`
log-only and never auto-remediate. A dashboard that could *also* trigger trades or re-scrapes would be
a second, UI-shaped surface for exactly the same class of risk (an accidental click instead of an
accidental silent failure) — worse, arguably, because a UI invites casual interaction in a way a
scheduled cron job does not. §9 restates this as a formal non-goal; this section is the reasoning
behind it, verified against this project's own documented incidents, not asserted from general
caution.

---

## §5. Key decision 4 — process model: an independent third process, not wired into `workflow.py`

**Recommendation: `src/dashboard/app.py`, started with `streamlit run src/dashboard/app.py
--server.address=127.0.0.1`, run and stopped completely independently of `python src/workflow.py`.**
Not registered as a `multiprocessing.Process` alongside `WorkflowProcess`/`ChatbotProcess`
(`workflow.py` L918–936). Reasoning:

1. **Streamlit owns its own server/process lifecycle** (its own file-watcher, session state, rerun
   model) via the `streamlit` CLI entrypoint. Importing and driving it from inside a
   `multiprocessing.Process` target (rather than launching it via its own CLI) fights that model for
   no benefit — there is no shared state to synchronize, since every data source is a file.
2. **Independent failure domains.** The trading schedule (`function_schedule`, `workflow.py` L699–709)
   must keep running whether or not the dashboard is up, crashed, or being restarted for a code change
   — and vice versa. Two fully separate processes make that true by construction; folding the
   dashboard into `workflow.py`'s `__main__` would couple their lifecycles for no reason a read-only
   viewer needs.
3. **Zero risk to the existing IPC.** Not touching `workflow.py`'s `__main__`/`multiprocessing`
   block at all means this pass cannot regress `WorkflowProcess`↔`ChatbotProcess` communication,
   full stop — consistent with §0's stated boundary.
4. **"Near real time" is enough via polling, not push.** Since every panel reads a file, Streamlit's
   own periodic-rerun (or a manual refresh button, or `st.cache_data(ttl=...)`) is sufficient;
   no new IPC channel is needed to keep the dashboard "live enough" for a solo operator checking in
   periodically.

This is a dev-tool-adjacent, standalone app — closer in spirit to running Jupyter (`CLAUDE.md`'s
"Development: use Jupyter notebooks" line, L26–27) than to the production `WorkflowProcess`/
`ChatbotProcess` pair.

---

## §6. Key decision 5 — auth/exposure: localhost-only by default, remote access is a separate, deliberate decision

**Recommendation: bind to `127.0.0.1` only, no authentication layer, not reachable from outside the
machine.** Streamlit's own launch defaults are not guaranteed to be loopback-only across versions —
**do not rely on the default**; explicitly pass `--server.address=127.0.0.1` (or set
`server.address = "127.0.0.1"` in `.streamlit/config.toml`) so this is asserted, not assumed (§8 turns
this into a smoke test, not just a stated intention). This is a genuinely different tradeoff than why
Telegram/WhatsApp exist: those channels solve "get pushed a recommendation while away from the
machine," which fundamentally requires an internet-reachable inbound path (hence the chatbot Flask
app's `host="0.0.0.0"` at `workflow.py` L914, and the ngrok-tunnel precedent for Telegram's webhook,
L128–133). A dashboard the operator pulls up while sitting at the machine has no such requirement.
**If the user later wants to check the dashboard remotely** (e.g. from a phone), that is a real,
legitimate want but a **separate, explicit decision** — not something this pass should build in
silently, because Streamlit has no built-in authentication: binding it to `0.0.0.0` or tunneling it
without adding real auth in front (a reverse proxy with basic auth, a VPN/Tailscale-style private
network, or an SSH tunnel for on-demand access) would expose portfolio and model-performance data
(and, per §1.7, potentially recommendation history if §3.3 is ever added) to anyone who finds the
port. Recommend, if/when this is wanted: an SSH tunnel or a personal VPN (e.g. Tailscale) into the
already-localhost-bound dashboard, rather than opening the port directly — flagged here as the
tradeoff to make consciously later, not decided now.

---

## §7. Concrete design for v1

### 7.1 File layout

```
src/dashboard/
    app.py                 # Streamlit entrypoint; page nav / shared sidebar (freshness legend, etc.)
    data_access.py          # read-only loader functions, one per Tier-1/2 data source, st.cache_data-wrapped
    pages/
        1_sweep_leaderboards.py   # §3.1.1 — Stage B + Stage C summary tables
        2_backtests.py            # §3.1.2 — Backtest Database
        3_portfolio.py            # §3.1.3 — certificate snapshot (labeled "as of last scrape")
        4_predictions.py          # §3.1.4 — prediction plot gallery
        5_model_checkpoints.py    # §3.1.5 — checkpoint inventory
        6_drift_status.py         # §3.2.6 — placeholder until PHASE2 2.3 lands
        7_scrape_health.py        # §3.2.7 — placeholder until SCRAPER_MIGRATION §6 lands
```

`data_access.py` is the only module allowed to import project code
(`src.pipeline.financial_products.KOCertificateSet`, `src.pipeline.predictors.PredictorManager`,
`src.pipeline.preprocessing.StockPriceDataManager`, `src.utils.file_management`) — pages call it, not
the reverse, keeping the "which files does the dashboard actually import" audit in §8 mechanical.

### 7.2 Caching

Every loader in `data_access.py` wrapped in `st.cache_data(ttl=...)` (short TTL, e.g. 60s, for
frequently-changing sources like sweep CSVs during an active research session; longer, e.g. 300s, for
slow-changing ones like the checkpoint inventory) — avoids re-parsing large CSVs/re-globbing
directories on every Streamlit rerun while still surfacing new files within a minute or so. The
`StockPriceDataManager`/`KOCertificateSet` instances used for the portfolio panel go through
`st.cache_resource` instead (object identity, not data, should be cached) with the same TTL discipline
so a new portfolio scrape is picked up without a full app restart.

### 7.3 Freshness badge (shared utility, used by every panel)

Given §1's finding that several Tier-1 sources are silently stale (portfolio: 4.5 months; backtests:
8.5 months; RL logs: 11 months), every panel header shows a small "as of `<timestamp>`, `<N>` days
ago" badge, colored (green/amber/red) against a per-source staleness threshold appropriate to how
often that source is *supposed* to update (e.g. portfolio/predictions: red past ~3 days, since they're
scheduled daily on weekdays; sweep leaderboards: no fixed cadence, so just show the timestamp without
a red/green judgment). This directly operationalizes the dashboard's core value proposition: it should
make the exact kind of silent staleness `SCRAPER_MIGRATION_AGENDA.md` had to diagnose by hand
(§1.1: "no signal anywhere that anything was wrong") visible at a glance, by construction, for every
panel — not just the one the scraper migration happened to be fixing.

### 7.4 Empty/error states

Every panel must degrade to a clear, non-crashing message when its source is missing or malformed
(no `output/stage_b_sweeps/` yet on a fresh checkout, a `.csv` with an unexpected schema, a
`drift_checks.csv` that doesn't exist yet) — mirroring the "graceful degradation, never a crash"
discipline both template agendas establish (`SCRAPER_MIGRATION_AGENDA.md` §4.5). A crashing panel in a
multi-page Streamlit app should not take down the other pages; wrap each page's data load in a
try/except that renders `st.error(...)` with the underlying exception message, not an unhandled
traceback.

### 7.5 Dependencies

Add to `environment.yml`'s `pip:` list: `streamlit`. (Optional, evaluate at implementation time: a
lightweight interactive-charting library such as `plotly` if `st.line_chart`/`st.bar_chart`/`st.pyplot`
prove too limited for the sweep-leaderboard scatter/filter interactions in §3.1.1 — do not add it
speculatively.) Document the launch command in `CLAUDE.md`'s **Running** section, immediately after
the existing two-process/notebook block (L20–28):

```markdown
# Dashboard (read-only, localhost-only, independent of the two processes above):
streamlit run src/dashboard/app.py --server.address=127.0.0.1
```

and add `src/dashboard/` to `CLAUDE.md`'s **Key Paths** section (L59–65).

---

## §8. Verification / smoke-test plan

1. **Loader correctness, no Streamlit involved.** Call each `data_access.py` function directly in a
   throwaway script against the real on-disk data; assert no exceptions, row counts matching `ls |
   wc -l` per directory (§1's counts: 33 Stage B sweeps, 9 Stage C summaries, 3 Backtest Database
   files, 24 portfolio snapshots, ~95 checkpoints), and — for the portfolio loader specifically —
   assert its rendered ISIN/direction/leverage values match `describe_portfolio()`'s output
   byte-for-byte when both are run against the same `underlying_price_series` (this is the single
   most important "did the reuse actually work" check, mirroring the "reuse existing production
   classes for correctness" precedent in `SCRAPER_MIGRATION_AGENDA.md` §7.1).
2. **Empty-state / cold-start test.** Point each loader at an empty scratch directory (simulating a
   fresh checkout, or the pre-implementation state of the Tier-2 sources) and assert a clear "no data
   yet" message is produced, not an exception — for Tier-2 panels this is the actual current state, so
   this test should pass against `data/prediction_tracking/` and `data/scrape_tracking/` as they stand
   today (neither directory exists yet, per §1.5/1.6).
3. **Freshness-badge correctness.** Hand-craft a file with a known mtime (or CSV `date` column) and
   assert the badge crosses from green/amber to red exactly at the configured threshold.
4. **Streamlit launch + localhost-only exposure (the concrete check for §6's decision).** Launch
   `streamlit run src/dashboard/app.py --server.address=127.0.0.1 --server.headless=true` in the
   background; `curl http://127.0.0.1:8501` and assert HTTP 200; separately attempt to reach it via
   the machine's actual LAN-facing IP address (`ipconfig getifaddr en0` or equivalent) and assert the
   connection is refused/unreachable — this verifies the exposure decision actually holds in practice,
   not just that the flag was passed.
5. **Read-only verification, mechanical.** `grep -rn "\.to_csv(\|save_to_csv(\|open(.*['\"]w\|
   subprocess\.\|os\.system" src/dashboard/` and assert no matches, and `grep -rn "^import\|^from"
   src/dashboard/data_access.py` and assert no import of `web_interaction`, `rl_agents`, or any
   `RLTradingEnv`/`MultiProductAgent` write-capable method — a mechanical check that §4's read-only
   boundary is actually satisfied by the code, not just asserted in this document.
6. **No interference with production.** Run `python src/workflow.py` and the dashboard concurrently
   (or at minimum, import both modules in the same interpreter session) and confirm both operate
   normally — multiple readers of the same CSV/`.pt` files is safe by construction (no file locks
   taken by either side), but worth one concrete confirmation before calling this "supplementary, not
   disruptive."

---

## §9. Explicit non-goals

1. **No trade-execution/action endpoints from the dashboard in this pass** — strictly read-only;
   no button/control triggers `update_portfolio`, `predict_and_trade`, `fine_tune_predictors`,
   `back_test_predictors`, or any `agent`/`env` mutation (§4).
2. **No multi-user authentication system** — single-operator, localhost-only tool by default; remote
   access, if ever wanted, is a separate, explicit, later decision (§6), not built in now.
3. **No replacement of the existing Telegram/WhatsApp/Mail chatbot channels** — this is a
   supplementary, passive view; the chatbot remains the only channel that proactively pushes
   recommendations/alerts.
4. **No changes to `RLTradingEnv`, `MultiProductAgent`, predictor training/evaluation logic, or the
   RL/predictor pipeline** — the dashboard is a pure downstream reader of artifacts those systems
   already produce.
5. **No FastAPI internal-API-layer implementation in this pass** — per §2's analysis, it is not
   justified for a read-only v1; revisit only if/when a consumer needs to trigger actions or poll
   long-running jobs through it, and design that against the concrete actions wanted at that time.
6. **No wiring into `workflow.py`'s `WorkflowProcess`/`ChatbotProcess` multiprocessing pair or its
   `__main__` block** — the dashboard is a fully independent third process (§5).
7. **No new production-code logging beyond the explicitly optional, separately-gated Tier-3 items
   (§3.3)** — v1 does not modify `predict_and_trade`, `update_portfolio`, or any other scheduled
   workflow function; if the recommendation-log hook is wanted later, it is scoped and gated
   independently of shipping v1.
8. **No implementation or acceleration of the not-yet-built drift-monitoring (PHASE2 item 2.3) or
   scraper-migration (SCRAPER_MIGRATION §6) designs** — the dashboard only reads whatever those
   separate passes eventually produce; this agenda does not re-design or re-scope either one.

---

## §10. Order of operations (commit-sized)

1. `environment.yml`: add `streamlit` to the `pip:` list; `CLAUDE.md`: document the launch command
   (§7.5) and add `src/dashboard/` to Key Paths — pure config/docs, no code dependency, lands first.
2. `src/dashboard/data_access.py`: loader functions for the five Tier-1 sources (§3.1) — pure
   additions, touches no existing production file. Run §8 item 1 (loader correctness) before
   proceeding.
3. `src/dashboard/app.py` + `src/dashboard/pages/1_sweep_leaderboards.py` through
   `5_model_checkpoints.py`: the five Tier-1 pages, with the shared freshness-badge utility (§7.3) and
   empty/error-state wrapping (§7.4).
4. `src/dashboard/pages/6_drift_status.py` and `7_scrape_health.py`: Tier-2 placeholder pages showing
   the explicit "not implemented yet, see `<AGENDA>.md` §N" empty state (§3.2) — cheap to add now so
   the wiring is a one-line change once those CSVs exist.
5. Run §8 items 2–6 (empty-state, freshness-badge, launch/exposure, read-only, no-interference
   checks) against the real on-disk data and a locally-launched instance — fix anything before
   treating v1 as done.
6. Ship v1; use it for a few sessions before deciding whether the Tier-3 items (§3.3, recommendation
   history / open positions) are actually wanted enough to justify their one production-code change —
   revisit only then, as its own small, separately-reviewed follow-up.
7. Once `PHASE2_IMPLEMENTATION_AGENDA.md` item 2.3 and/or `SCRAPER_MIGRATION_AGENDA.md` §6 land
   (separately, via their own agendas), extend `data_access.py` with the two corresponding loaders and
   flip the Tier-2 pages from placeholder to real — near-zero incremental cost, per §3.2.
