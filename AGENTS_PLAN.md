# Agent Plan

**Created 2026-08-12.** How agents get built here, and which ones this project actually needs —
derived from its own failure history in `FINDINGS_LEDGER.md`, not from a generic list.

---

## The pattern: two layers, and the split matters

Every agent here is **a deterministic core plus an LLM auditor**. They are not alternatives.

| | Deterministic core (`src/pipeline/*.py`) | LLM auditor (`.claude/agents/*.md`) |
|---|---|---|
| runs | in-path, on every event | out-of-path, periodically or on flag |
| cost/latency | microseconds, free | seconds, paid |
| output | pass / warn / fail + numbers | judgement, root cause, what to do |
| catches | the failures we have already encoded | the ones nobody encoded yet |

**Why the split is non-negotiable:** a gate that is slow, non-deterministic or expensive gets disabled
the first time it is inconvenient — and a gate that is off catches nothing. Equally, a pure-code gate
can only ever re-detect yesterday's bug. The code decides *whether to block*; the LLM explains *what
it means and what to do next*.

Concretely, `data_quality.py` computes `correlation = 0.805`; the auditor is what says *"~35% of what
every c/d predictor trains on is not the DAX, which plausibly explains the weak edge in #25–#54."*

## Build order for any new agent

1. **Mine the ledger for the real failures** in that domain. Every check should map to an incident
   that actually happened. This is what stops it becoming a generic checklist nobody reads.
2. **Write the deterministic checks first**, returning structured `fail`/`warn` with numbers.
3. **Replay the historical incidents through it.** If it does not catch the bugs we already had, it
   will not catch the ones we haven't. (`data_quality.py` was validated exactly this way — it blocks
   the ETF proxy, the synthetic 60min series, b1's 54 samples, and the train/deploy mismatch.)
4. **Wire it into the path it guards** — ingest, promotion, scheduled job.
5. **Write the agent `.md`** with the project's specific failure modes in the prompt, so it starts
   informed rather than discovering the ETF problem from scratch every session.

---

## The agents

### 1. `data-quality-auditor` — BUILT
Core: `src/pipeline/data_quality.py`. Fingerprints, fidelity-vs-reference, capacity, alignment,
freshness, integrity, and a **cross-stage registry** so train/backtest/deploy can be compared.
Validated against four real incidents.
**Gate points:** every download; before promoting a backfill; before training.

### 2. `product-selection-auditor` — BUILT (definition; core partly exists)
Reuses `check_current_leverage_coverage`, `derive_premium_curve`, `ensure_leverage_coverage`.
Judges coverage, cost, KO distance, currency/quanto, staleness.
**Still to build in code:** KO-distance and cost-outlier checks as first-class functions.
**Gate points:** after `update_portfolio`; before `predict_and_trade`.

### 3. `experiment-validity-auditor` — BUILT (definition, 2026-08-12; **highest value**)
*Status 2026-11-22: the agent definition exists in `.claude/agents/experiment-validity-auditor.md` (versioned in git since 2026-11-22). The deterministic core below is partly in `holdout_protocol.py`; the other checks are not yet first-class functions.*
This is the one that would have saved the most time. `FINDINGS_LEDGER.md` #50/#54 established that
**#25's headline Sharpe 0.244 sits BELOW the 0.2546 expected from 72 pure-noise configs**, and that
every decision-layer result measured to date lies inside a ±0.088 noise floor. Four separate levers
were investigated at length before anyone computed that hurdle.

Core checks (`holdout_protocol.py` already has `deflated_sharpe_hurdle` and the chronological split):
- multiple-comparisons hurdle vs. number of configs searched
- was the winner selected on the same data it is reported on?
- paired-bootstrap CI on any claimed improvement, not point estimates
- is the effect larger than the measured noise floor?
- is the signal it operates on non-degenerate? (#12: "smoothing a constant is still a constant")

**Gate point: before any result is written to the ledger as a finding.**

### 4. `production-health-watchdog` — BUILT (definition, 2026-08-12); core not built
*Status 2026-11-22: the agent definition exists in `.claude/agents/production-health-watchdog.md`. There is still no out-of-process liveness check (FINDINGS_LEDGER #62b, #75): `src/dashboard/health.py` is a read-only dashboard page (it shows file freshness and checkpoint age), not an out-of-process alert.*
This project's characteristic failure is **silent**, not loud: a 4-month scraper outage with zero
successes, `plt.show()` hanging the scheduler forever, `minute=59` locking a trigger out permanently,
Telegram 400s discarding messages, prediction logs frozen at 2015.
Core checks: process/tree liveness, scheduler last-fire vs. expected, artefact freshness
(`trade_log.csv`, `live_predictions.csv`, portfolio snapshots), message-delivery confirmation,
and **"is the production scan root clean of research artefacts"** — which has now recurred three times.
**Gate point:** hourly, and after every restart.

### 5. `research-librarian` — optional, later
Keeps `FINDINGS_LEDGER.md` coherent: flags a proposed experiment that has already been run, and
verdicts that were measured under a config since superseded. `CLAUDE.md` already mandates this
behaviour manually; an agent would enforce it.

---

## Priority

*Status 2026-11-22: items 1 and 2 have their agent definitions (above); `rl-training-auditor` also exists as a placeholder definition (RL is gated, ADR-0001), as do `data-quality-auditor` and `product-selection-auditor`. All five definitions live in `.claude/agents/` and are versioned.*

1. **`experiment-validity-auditor`** — everything else produces results; this decides whether they mean
   anything. Given #50/#54, it is the difference between building on evidence and building on noise.
2. **`production-health-watchdog`** — cheap, and the failure mode it guards is invisible by definition.
3. Finish `product-selection-auditor`'s code checks (KO distance, cost outliers).
4. `research-librarian` when the ledger outgrows manual discipline.
