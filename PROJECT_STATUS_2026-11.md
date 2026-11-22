# Project Status — November 2026 (holistic evaluation)

**Written 2026-11-22** (trading-agent-02, block E1, for trading-chief). Docs only: no code, config or
live-process change was made to produce this. It refreshes the chief evaluations of 2026-10-11 and
2026-10-25. Basis: `FINDINGS_LEDGER.md` #1–#75, `DATA_STRATEGY_PROPOSAL.md`, `RESEARCH_ROADMAP.md`,
`ARCHITECTURE_IMPROVEMENT_PROPOSAL.md`, `AGENTS_PLAN.md`, `INSIGHT_ACTION_LOG.md`. Every "in code"/"in
production" claim below was re-checked against the filesystem or `grep` on 2026-11-22 (§4 lists the checks).
Decisions now live in `docs/adr/` (introduced with this document).

> **Decisions taken 2026-11-22 (Paul via trading-chief, after this evaluation was drafted):**
> ADR-0012 **accepted as B**: recommendations stay on with a "DEVELOPMENT" flag (agent-01 implements).
> ADR-0013 **accepted, amended**: Phase 0/1 approved as a long-overweight base with vol-targeted leverage,
> leverage 0 (flat) allowed, momentum/trend candidates in scope (`PHASE1_PLAN.md`). ADR-0014 **accepted**:
> production cap 2.0. **Push after each reviewed batch.** Still open: ADR-0015 (move the repo out of iCloud).

---

## 1. Goal vs reality in one paragraph

**Goal** (README, CLAUDE.md): predict short-term DAX moves with LSTM/Transformer presets. Turn those
predictions into leveraged knock-out trades through a manual agent first and an RL agent later. Run it all
unattended, with recommendations sent by Telegram. **Reality:** the engineering stack exists end to end,
and the evaluation infrastructure is now honest (leak-free nested selection #72, pre-registration,
equal-risk baselines). That honesty has produced a clear negative:

- No timing edge over buy-and-hold has been found on 30 years of data (#63, #73).
- The production agent's sizing ruins 4/4 long-history runs (#73).
- Capping exposure at 2 removes the ruin, but drawdowns stay at −94/−96% (#74).
- In 2020–26, agent timing is established *negative* against a capped constant long (#74).
- Predictors collapse to the up-bias in 15–67% of folds, depending on preset (#63, #71, #73).

Production has also not delivered a successful recommendation since **2026-08-26** (`trade_log.csv`
mtime). It was dead for 6 weeks (#62), then for 4 more weeks (#75). The only defensible direction is the
one in `DATA_STRATEGY_PROPOSAL.md`: *risk, not direction* (Phase 0/1). Direction timing goes on top only
after a predictor stops collapsing. Paul executed 0 of 17 live recommendations (#73), so no real money has
been affected.

---

## 2. Scorecard by area

Status scale: 🟢 works and is evidenced · 🟡 works partially / unverified · 🔴 broken or negative.

| Area | Status | Evidence (ledger refs, paths) | Biggest risk |
|---|---|---|---|
| **Data** | 🟢 | Pure ^GDAXI in production (#61). Dukascopy hourly 2012+ with a validated backfill (#57) and as the primary live feed in code (#66, `src/workflow.py:130` `intraday_primary_source='dukascopy'`). ^GDAXI daily 1987-12-30→2026-10-23 on disk (`data/daily_price_downloads_dax/`) with as-of definition and tests (#65, `tests/test_daily_asof.py`). Postgres read and write path for 7 series (#36, #45, #48). Interpolation is only 0–1.9% manufactured (#61). | **No price update since 2026-10-24.** CSV and Postgres both end 2026-10-23 (#75e). Only ^GDAXI of the Phase 0.5 backfill exists: there is no VIX, EURUSD, Bund or foreign-index series under `data/`, so Phase 2's inputs are absent. |
| **Predictors** | 🔴 | Config fixed in production: `returns`/`dropout=0` (#1, #18, #21), with the checkpoint-metadata restore bug fixed (#21, #24). The pipeline itself learns synthetic signals (#16). But collapse to the up-bias is pervasive: b 15–16/16 folds (#63), d 58–67% of folds on the as-of series (#71), ~70–75% of preset-steps collapsed in the long-history replay (#73). Live hit rate of 63% = "always up" (DATA_STRATEGY §1). Capacity is 30–1900× overparameterised (#53). Transformer is rejected cleanly (#23). | There is no non-collapsing direction signal, so every downstream timing test is "untestable under this input" (CLAUDE.md rigor rule 2). Newest production checkpoint is **2026-10-11**, older than the 30-day load filter (§3, C1). |
| **Agent / sizing** | 🔴 | Threshold `MultiProductAgent`; the old gate passes #25/#27 are consistent with noise (#54). No edge vs B&H (#63, 30y: #73). Ruin 4/4 from env sizing (#73). The opt-in `max_direction_exposure` exists in code (`rl_environments.py:251`, test `tests/test_env_exposure_cap.py`) and gives 0/28 ruins, but maxDD stays −94/−96% in L, and timing is established negative vs D4_cap in S (#74). **Not enabled in production** (`grep max_direction_exposure src/workflow.py` → no hit). | If recommendations resume, they come from a configuration that ruins on long horizons (ADR-0012, ADR-0014). |
| **Evaluation infra** | 🟢 | Nested checkpoint selection is the default (`evaluation.py:644 selection: str = 'nested'`) with a regression test (#72). `holdout_protocol.py` gives the deflated-Sharpe hurdle (#54). Pre-registration plus paired and block bootstrap, and equal-risk baselines D3/D4/D5, were used in #73/#74 (DATA_STRATEGY §6, Phase 0.3 **done**). Drift monitor and baseline exist (#31, #45). | The baselines and benchmark harness live only as per-run scripts under `data/backtests/<run>/scripts/`, not in `src/`. Each new benchmark copies them, so drift between copies is likely. b has no drift baseline (#47). |
| **Production ops** | 🔴 | LaunchAgents loaded (`launchctl list`: workflow PID 25383 since 2026-10-24, last exit −15; dashboard PID 19958). Zero successful `predict_and_trade` since 08-26 (`trade_log.csv`), and no portfolio scrape since 08-25 (`data/portfolios/`). Causes (#75): sleep plus an exact-minute scheduler with no catch-up; iCloud eviction (2,181 dataless files incl. `input/` and 28 `src/pipeline/*.py`, despite root pinning); unbounded `update_portfolio` (15.7 h on 11-12). | **A restart is now a trap** (§3, C1). There is no out-of-process liveness alert (#62b, still open). **90 commits are unpushed** while 592 `.git/objects` are dataless (#75b), so the repo has a single, partly-evicted copy. |
| **Product universe** | 🟡 | onvista consent fix in code (#69). Short-KO absorption bug fixed (#68). Coverage check advances the env (#70, `workflow.py:961,1001`). But the short ~1x bucket stays uncovered: `DE000GW1P177` is re-picked daily and is not listed on Wikifolio (#75d). Legacy carried-forward certificates never expire (#69). | The agent's action space includes a bucket the account cannot trade. The KO-distance and cost-outlier checks are still unbuilt (AGENTS_PLAN §2). |
| **Dashboard** | 🟡 | Redesigned 2026-10-24 (German, mobile-first), served on the tailnet. `src/dashboard/health.py` checks the right things, including missed predict runs, price staleness, dataless `input/` files and checkpoint age vs 30 days. On today's state it should be red on several checks (not rendered in this pass). | It is pull-only: red on the dashboard notifies nobody, and that is how two outages went unnoticed for 4–6 weeks. The Performance page's live track record has been frozen since 08-26. |
| **Docs / process** | 🟡 | The ledger discipline works (75 rows, honest negatives). This document adds ADRs. | The living docs have drifted from each other and from code (§3). |

---

## 3. Stale or contradictory claims (verified 2026-11-22)

Ranked by consequence. "C" = contradiction with code or filesystem; "D" = contradiction between docs.

| # | Claim (where) | Reality (check) | Consequence |
|---|---|---|---|
| **C1** | CLAUDE.md "Running" and #62 imply that restarting the LaunchAgent recovers production. | `workflow.py:140` loads predictors with `not_older_than_n_days=30`, using the **filename date** (`predictors.py:2858-2880`). The newest `.pt` anywhere under `data/saved_models/` is `2026-10-11 21_11_47 …` (42 days old). `find data/saved_models -name '*.pt' -mtime -30` → 0. `fine_tune_predictors` has been failing with `OSError(11)` (workflow.log). | By inspection, not reproduced: a restart today loads **zero predictors**, and `workflow.py:175` indexes `get_predictors_by_type_sorted(...)` at import. That is the same `IndexError` crash loop as #62. **Fine-tune first, then restart.** (`health.py` already flags checkpoint age; the ledger and CLAUDE.md do not.) |
| **C2** | CLAUDE.md Key Paths: "`private/` — API keys, credentials, runtime config (`env_configuration.txt`), schedule diary." | `private/` holds only `Wikifolio key.txt`. API key, `chatbot.env`, `env_configuration.txt` and `schedule_diary.txt` are all in `input/` (both git-ignored). | Sessions look in the wrong place, and the dataless check must cover `input/`, which it does in `health.py` but not in the docs. |
| **C3** | `AGENTS_PLAN.md`: `experiment-validity-auditor` "not yet built", `production-health-watchdog` "not yet built". | Both definitions exist in `.claude/agents/` (with `data-quality-auditor`, `product-selection-auditor`, and the `rl-training-auditor` placeholder). `.claude/` is git-ignored, so **none of the agent definitions is versioned**. | The plan understates what exists. The agent prompts are also lost if the iCloud copy is lost. |
| **C4** | `RESEARCH_ROADMAP.md`'s latest section is 2026-10-11 (#63), and its "Next steps" say "fix the stride", "re-run benchmark". "Decision Issues" still lists D1–D5 as open. | Stride fixed (#64); re-run done on 30y with leak fix (#72–#74). D3 was decided (a-presets dropped), D1 was effectively resolved by XETRA hours (9,18) (#61), and D4 was overtaken by the Transformer rejection (#23). Nothing from #64–#75 is reflected. | The roadmap, which CLAUDE.md says to read first, points at finished work. |
| **C5** | `DATA_STRATEGY_PROPOSAL.md` header: "Nichts hiervon ist implementiert." Its Phase 0 table has no status column. | 0.1 stride **done** (#64); crash loop **recurred** (#75). 0.2 Dukascopy primary **done in code** (#66). 0.3 baselines **done** (#73/#74, per-run scripts only). 0.4 HAR-RV **was not started when this was written; corrected 2026-11-22**: `src/pipeline/vol_forecast.py` now exists (research code, not imported by `workflow.py`, commit 2775c0e) and gate 0.4 passed (#77). 0.5 backfill **partial** (^GDAXI 1987+ only). 0.6 d-volume **open**, with an inconclusive ablation (#71). | Approving "Phase 0/1" (ADR-0013) really means approving 0.4 + 0.5 + Phase 1. |
| **C6** | Ledger rows #64, #67, #68, #70 have **6 cells instead of 7**. The Status column is missing, so the Source paths sit in the Status column. | `awk -F'|'` column count on `FINDINGS_LEDGER.md`. | A table scan cannot tell whether these four fixes are adopted, in code or in production. They are in code (stride test, absorbing KO, resolution, env advance); production reach has not been verified (it has not run since). |
| **C7** | Ledger "Open questions" footer (last edited July) still lists #25/#27 gate passes and seed-ensemble deployment as the remaining open items. | #54 showed #25/#27 are consistent with noise; #51 did not adopt seed-ensembling. | Stale footer, misleading on a first read. |
| **C8** | CLAUDE.md, iCloud section: the durable fix is moving the repo. #62/#75 add "keep downloaded" as the mitigation. | #75b: the root is pinned, but 2,181 children are still dataless, including source files and `.git/objects`. | The mitigation demonstrably does not hold (ADR-0008 → ADR-0015). |
| **C9** | #66 "reaches production at the coordinated restart" / #69 "needs a workflow restart". | The restart happened on 10-24, but no `predict_and_trade` or `update_portfolio` has succeeded since (#75). | "In production" for #64–#70 means *loaded*, not *exercised*. Do not count them as verified live. |
| **C10** | README "Status": the RL agent is "under development". | RL is deliberately gated (RESEARCH_ROADMAP Deferred Buckets; DATA_STRATEGY §8.10; ADR-0001). No DQN/PPO call exists in `src/workflow.py`. | Minor. The external description overstates where the work stands. |

**Security note (not a contradiction):** `~/Library/Logs/hybrid_rl_trading/workflow.log` contains the
Telegram bot token in plain text, because `requests` exceptions print the full `api.telegram.org/bot<token>/…`
URL. The log is outside the repo and is not committed. Still, rotate the token if the log is ever shared, and
redact URLs in `chatbot.py`'s error path.

---

## 4. Verification commands used (re-runnable)

```
launchctl list | grep hybridrl                      # both agents loaded; workflow last exit -15
ls -la data/prediction_tracking/ data/portfolios/   # trade_log 08-26, live_predictions 10-24, scrape 08-25
find data/saved_models -name '*.pt' -mtime -30 | wc -l   # 0
grep -n not_older_than_n_days src/workflow.py       # 30
grep -n max_direction_exposure src/workflow.py      # no hit (cap not in production)
grep -n cd_price_definition src/workflow.py         # 'interpolated_intraday' (as-of not in production)
grep -n "selection: str = 'nested'" src/pipeline/evaluation.py   # nested is the default
ls src/pipeline | grep -i vol_forecast              # none when written; since 2026-11-22: vol_forecast.py exists (#76/#77)
ls -lO input/                                       # several files compressed,dataless
git branch -vv                                      # main ahead of origin/main by 90
```

---

## 5. Ranked plan: next work blocks

This extends `DATA_STRATEGY_PROPOSAL.md` §6 and does not replace it. Blocks are labelled with the
Phase / roadmap item they implement.

| Rank | Block | Maps to | Effort | Gate (pre-registered where it is research) | Decision needed from Paul |
|---|---|---|---|---|---|
| **1** | **Safeguard and stop misleading output.** Push the 90 commits (approved: push after each reviewed batch). Version `.claude/agents/`. Ship the DEVELOPMENT flag (ADR-0012-B) and cap 2.0 (ADR-0014) together. | Ops (new); ADR-0012, ADR-0014 | 2–3 h | `git status` clean vs origin; the flag is visible in the next Telegram message; `grep max_direction_exposure src/workflow.py` hits. | None left (decided 2026-11-22). |
| **2** | **Ops recovery, properly this time.** (a) Move the repo out of iCloud Drive, or run production from a non-iCloud clone. (b) Fine-tune before restarting (C1). (c) Catch-up for missed slots (`validate_executions(execute_missed_functions)` in the loop) plus a `pmset` wake schedule or `caffeinate` around 16:00–17:30. (d) Hard runtime bound on `update_portfolio`. (e) Blacklist Wikifolio-unlisted ISINs in `find_isin_for_leverage_gap`. (f) An out-of-process liveness push (#62b) and redacted Telegram URLs. Each code change goes through trading-reviewer. | DATA_STRATEGY 0.1 (recurred); #62/#75 open items | 1.5–2 days | 5 consecutive weekday `predict_and_trade` successes in `trade_log.csv`; 0 dataless files in the production tree; the liveness alert fires on a deliberate kill test. | **ADR-0015** (move the repo out of iCloud). |
| **3** | **Phase 0 remainder: HAR-RV and validated backfill.** `src/pipeline/vol_forecast.py` (RV from Dukascopy hourly; HAR d/w/m, expanding window; 1/5/22-day horizons; vs EWMA and GARCH). Backfill VIX, EURUSD, Bund and the 5 indices into Postgres behind the #57-style overlap gate. Move the D1–D5 baseline code from per-run scripts into `src/pipeline/` (the C5/scorecard risk). | DATA_STRATEGY 0.4, 0.5, 0.3-hardening | 2–3 days | 0.4: OOS R² (weekly log-RV) ≥ 0.4 and beats EWMA on QLIKE. 0.5: return correlation ≥ 0.999 vs Dukascopy on the overlap. | None left (ADR-0013 accepted). |
| **4** | **Phase 1: risk, not direction.** Arms D5 (vol-targeted B&H via HAR), A-VS (agent direction, HAR-sized leverage), A-KO (KO-distance rule), plus D1/D3/D4. Run on the 1995–2026 OOS window with a daily env mode (#65 series), nested selection, block bootstrap, `n_configs_evaluated` reported. | DATA_STRATEGY §6.2; E1/E2/E3/E5 | 1–2 weeks (the daily env mode is the 3–5-day item) | §6.2 as written, **plus a #74-derived condition**: maxDD in L better than −50% (to be fixed in the pre-registration before any run). Explicitly allowed outcome: "trade D5" (DATA_STRATEGY E5). | None left (ADR-0013 accepted, amended; detailed plan in `PHASE1_PLAN.md`). |
| **5** | **Predictor anti-collapse, research only.** Diagnose and gate collapse using the Brier skill score vs horizon-specific climatology. Re-run the d-volume contrast (#71) once d is not collapsed. Then flip c/d to the as-of definition (#65) with retrained checkpoints. | ARCH proposal §4/§5; #65/#71 "next"; RESEARCH_ROADMAP Phase 2 | 1–2 weeks | Collapse in < 25% of folds for ≥ 3 presets **and** Brier skill > 0 (CI lower bound) on nested folds. | None now. Paul only re-prioritises if Phase 1 ends in "trade D5". |
| **6** | **Docs hygiene (cheap, any time).** Fix ledger C6/C7. Add a "#64–#75" section and closed D1/D3/D4 to `RESEARCH_ROADMAP.md`. Add a status column to the DATA_STRATEGY Phase 0 table. Update AGENTS_PLAN statuses. Fix CLAUDE.md Key Paths (C2) and add the ADR pointer (see `docs/adr/README.md` §"CLAUDE.md pointer"). | CLAUDE.md doc discipline | 0.5 day | Every claim in C1–C10 resolved or explicitly re-dated. | Paul or the chief applies the CLAUDE.md edit (this session did not edit CLAUDE.md, see the report). |

**Not on the plan, on purpose** (consistent with DATA_STRATEGY §8 and ARCH §7): no new backbone or
Transformer revisit, no decision-layer grid search, no RL training before the Phase 2 gate, no pooling
as a sample multiplier, and no paid data above ~30 $/month.
