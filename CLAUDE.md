# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Hybrid RL Index Trading: a modular trading system combining supervised learning (LSTM/Transformer time-series prediction) and reinforcement learning (DQN/PPO) for algorithmic index trading on knock-out certificates. Predicts short-term price movements and uses RL agents to optimize trading decisions with dynamic leverage selection.

**Status**: Work in progress. Data pipeline, predictors, RL environment, manual agent, and chatbot are functional. RL agent training and production deployment are under development.

## Setup

```bash
conda env create -f environment.yml
conda activate rl_env
python -m playwright install chromium   # one-time: downloads Playwright's managed Chromium build

# One-time: local Postgres for the interpolated price store (2026-07-28, see "Data Pipeline" below).
brew install postgresql@16
brew services start postgresql@16       # keeps running across reboots/logins
createdb hybrid_rl_trading
# then create input/postgres.env with: DATABASE_URL=postgresql+psycopg2://<macos-user>@localhost:5432/hybrid_rl_trading

# Once per clone: enable the versioned privacy guard: pre-commit (staged) and pre-push (every pushed commit + message, which covers
# cherry-pick/merge). Blocks emails, notebook outputs, input/ private/ *.env, bot/ngrok tokens; `# privacy-ok` marks a deliberate line;
# whole-tree check: python scripts/privacy_scan.py. core.hooksPath is repo-wide, so every worktree shares it: set it to the ABSOLUTE
# path of the main tree's .githooks (the hooks find scripts/ next to themselves), which also guards worktrees on branches without .githooks/.
git config core.hooksPath "$(pwd)/.githooks"   # run in the main tree
```

Key deps: Python 3.12, PyTorch, Gymnasium, Stable Baselines3, pandas, yfinance, alpha_vantage, selenium, Playwright, Flask, SQLAlchemy + psycopg2 (local Postgres price store).

## Running

```bash
# Production: starts scheduler + chatbot in two processes.
# IMPORTANT (found 2026-07-28): must be run with cwd=src/, NOT from the repo root as the command
# below might suggest -- workflow.py's own `ROOT = Path().resolve().parent` only resolves correctly
# with cwd=src/ (it takes the PARENT of cwd; `python src/workflow.py` from the repo root makes ROOT
# point one level ABOVE the repo entirely, silently breaking every DATA/INPUT_FILES path). But `src`
# also needs to be importable as a package, so PYTHONPATH must separately include the repo root:
cd src
PYTHONPATH="$(cd .. && pwd)" python workflow.py

# Development: use Jupyter notebooks in notebooks/
jupyter notebook

# Dashboard (read-only, independent of the two processes above; localhost-only by default,
# or bind to a Tailscale IP instead of 127.0.0.1 for remote access over a tailnet):
# PYTHONPATH must include the repo root -- streamlit only adds the launched script's own
# directory (src/dashboard/) to sys.path, not the cwd, so `from src.dashboard import ...`
# fails with ModuleNotFoundError: No module named 'src' without this (found 2026-07-27).
PYTHONPATH="$(pwd):$PYTHONPATH" streamlit run src/dashboard/app.py --server.address=127.0.0.1
```

**Process supervision (found 2026-07-28): `launchd` cannot supervise either of the above as-is.**
This repo lives under iCloud Drive (`~/Library/Mobile Documents/com~apple~CloudDocs/...`), and macOS's
TCC privacy sandboxing blocks `launchd`-spawned agents from accessing iCloud Drive paths at all --
both `workflow.py` and the dashboard hung indefinitely (no output, no port bound, no crash) when
launched via a `launchd` LaunchAgent pointed at this directory, while the identical command worked
immediately from an interactive Terminal-launched `nohup`. Confirmed via a bash-wrapped `ProgramArguments`
variant, which surfaced the real underlying error: `shell-init: error retrieving current directory:
getcwd: cannot access parent directories: Operation not permitted`. Until either (a) Full Disk Access is
granted to the relevant binaries/Terminal in System Settings → Privacy & Security, or (b) the repo is
moved outside iCloud Drive, both processes must be started manually (`nohup ... &`, `disown`) each
session/reboot -- they do NOT currently auto-restart on crash or survive a logout/reboot. **Update 2026-10-11:** the LaunchAgents at
`~/Library/LaunchAgents/com.paulrusing.hybridrl.{workflow,dashboard}.plist` ARE loaded and do start the
processes (logs: `~/Library/Logs/hybrid_rl_trading/`) -- but only while every file they read is locally
materialised. When iCloud "Optimize Storage" evicts a file (e.g. `input/Alpha Vantage API Key.txt`) to
`dataless`, the launchd process cannot download it and dies at import with `OSError: [Errno 11] Resource
deadlock avoided`; `KeepAlive` then crash-loops silently (~34k restarts, 2026-08-26 -> 2026-10-11, see
`FINDINGS_LEDGER.md` #62). Check that log first when production looks dead. Durable fix: move the repo out
of iCloud Drive. Do NOT also start `workflow.py` by hand while the agent is loaded -- two schedulers send
duplicate recommendations (`launchctl list | grep hybridrl` to check).

## Architecture

The system has a pipeline architecture orchestrated by `src/workflow.py`:

**Orchestration** (`src/workflow.py`): Two-process design using multiprocessing — a `WorkflowProcess` runs scheduled tasks (fine-tuning, backtesting, trading) via cron-like scheduling, and a `ChatbotProcess` runs a Flask server for WhatsApp/Email interaction. They communicate via `multiprocessing.Array` + `Event` for shared memory IPC.

**Data Pipeline** (`src/pipeline/preprocessing.py`): `StockPriceDataManager` downloads daily prices from Alpha Vantage, interpolates to multiple sampling rates (15min, 60min, 1d, 7d), and creates rolling window views as (X, Y) pairs for model training. Every `update_interpolated_data()` call also dual-writes the freshly interpolated price series into a local Postgres database (`src/pipeline/price_db.py`, 2026-07-28) via an idempotent upsert, alongside the existing full-history CSV snapshot in `data/interpolated_prices_dax/` (kept as a fallback for now). This exists because the CSV path writes a brand-new complete snapshot every run with no de-duplication (~300MB and growing) — a real scalability problem the SQL store fixes going forward; reads still come from CSV for now (dual-write, not yet a read-path migration). Connection info lives in `input/postgres.env` (`DATABASE_URL=postgresql+psycopg2://<user>@localhost:5432/hybrid_rl_trading`), loaded via `python-dotenv`. Local Postgres was chosen over a cloud DB (e.g. Supabase) because the data volume (~160k rows for the largest resolution) doesn't need one — Postgres is a straightforward later swap to Supabase if ever wanted, since Supabase is managed Postgres.

**Predictors** (`src/pipeline/predictors.py`): `PredictorManager` manages multiple LSTM and Transformer models with different time horizon presets (b1/b2 hourly, c1/c2 daily, d1/d2/d3 weekly). Models are fine-tuned periodically and kept for 30 days.

**RL Environment** (`src/pipeline/rl_environments.py`): `RLTradingEnv` is a Gymnasium environment where state = predictor outputs (price potentials) + cash + holdings, actions = buy/sell with leverage span selection (discrete action space), and reward = change in portfolio balance per step.

**Agents** (`src/pipeline/rl_agents.py`): `MultiProductAgent` implements threshold-based decision logic. Compatible with Gymnasium interface and designed for replacement by trained RL agents (DQN via stable-baselines3).

**Financial Products** (`src/pipeline/financial_products.py`): `KOCertificate` and `KOCertificateSet` model knock-out certificates with leverage computation, intrinsic value calculation, and web-scraped price data.

**Web Interaction** (`src/pipeline/web_interaction.py`): Selenium-based scraping from Wikifolio and Boerse Frankfurt for real-time certificate data and trade execution.

**Chatbot** (`src/pipeline/chatbot.py`): WhatsApp/Email interface with request mapping, backed by Flask app in `src/utils/chatbot_app/`.

### Data Flow (Trading Day)

1. `predict_and_trade()` triggers at 16:59 on weekdays
2. `StockPriceDataManager` downloads latest prices
3. `RLTradingEnv` updates price series and computes predicted potentials via `PredictorManager`
4. Agent selects action based on observation (potentials + cash + holdings)
5. Environment executes trade, computes reward
6. Chatbot sends recommendations + visualization

## Key Paths

- `input/` — API keys and credentials (Alpha Vantage key, `chatbot.env`, `postgres.env`), runtime config (`env_configuration.txt`), schedule diary. **Never commit.**
- `private/` — Wikifolio key only. **Never commit.**
- `data/saved_models/` — Trained LSTM/Transformer model checkpoints
- `data/interpolated_prices_dax/` — Resampled price data at various intervals
- `data/portfolios/` — Certificate portfolio CSVs
- `output/` — Backtest result plots and RL training logs
- `src/dashboard/` — Read-only Streamlit ops dashboard (redesigned 2026-10-24, German, mobile-first): pages Heute (health traffic light, latest recommendation, signals, DAX chart), Performance (live track record vs always-up, benchmark results), Modelle, Daten, Forschung (searchable `FINDINGS_LEDGER.md`). Served by launchd (`com.paulrusing.hybridrl.dashboard`) on the Tailscale IP, port 8501; theme in `.streamlit/config.toml`. Reads files off disk only (plain pandas, no `src.pipeline` import); not wired into `workflow.py`'s process pair.

## Conventions

- Google-style docstrings on all major classes and methods (Parameters, Returns, Raises, Notes sections)
- Path constants defined at top of `workflow.py` using `pathlib.Path` (ROOT, DATA, DOWNLOADED_PRICES, etc.)
- Utility decorators in `src/utils/function_decorators.py` (timing, retry)

## Research & decision documentation discipline

This project runs a long-lived ML research thread across many sessions, tracked in root-level
`.md` docs (`RESEARCH_ROADMAP.md`, `ARCHITECTURE_IMPROVEMENT_PROPOSAL.md`,
`DIRECTION_SIGNAL_INVESTIGATION.md`, `FINDINGS_LEDGER.md`, and per-topic `*_AGENDA.md`/
`*_ASSESSMENT.md` files). To avoid re-litigating or silently missing decisions already made in an
earlier session:

- **Before starting any new architecture/config/data experiment, read `FINDINGS_LEDGER.md` first.**
  It is a compact, one-line-per-finding table specifically built to prevent this exact failure mode:
  on 2026-07-09 this project validated that `input_representation='returns', dropout=0.0` (vs. the
  production-default `'ratio', dropout=0.3`) dramatically reduces LSTM collapse — then spent two
  more weeks of sessions (checkpoint retraining, a full walk-forward-retraining pass) never
  re-checking whether that already-known fix applied, because the finding lived only in a code
  comment and one CSV file, not in any doc actually consulted. `FINDINGS_LEDGER.md` exists so a
  30-second table scan answers "has this already been tried?" before new compute gets spent.
- **Before answering any question about data quality/availability, architecture choices, or
  research status, grep the relevant living docs first** — especially `RESEARCH_ROADMAP.md`'s
  "Decisions Made" and "Decision Issues vs Research Issues" sections, and
  `ARCHITECTURE_IMPROVEMENT_PROPOSAL.md`'s "Explicitly not proposed" list — rather than reasoning
  from scratch or from conversation memory alone. A decision made two sessions ago is still a
  decision; check before treating a question as new.
- **When a decision only gets partially implemented** (e.g. a roadmap item drops one preset but a
  sibling preset with the identical justification is left untouched), say so explicitly rather than
  letting the partial state pass as "done" — this is the actual failure mode that prompted this
  section (2026-07-21: the a-preset/15min synthetic-interpolation removal was decided and shipped,
  but the b-preset/60min synthetic interpolation, flagged by the *same* sentence in the roadmap,
  was never revisited).
- **Any new finding, decision, or status change surfaced during a session must be appended to the
  relevant living doc before moving on to the next task** — not left to conversation memory, which
  does not survive to the next session. **For empirically-validated architecture/config findings
  specifically, also add a one-line row to `FINDINGS_LEDGER.md`** (in addition to, not instead of,
  the full write-up in the relevant `RESEARCH_ROADMAP.md`/agenda doc) — the full write-up is where
  detail lives, the ledger is what future sessions actually check first.

- **Decisions are recorded as ADRs in `docs/adr/`** (convention and index in `docs/adr/README.md`). The
  ledger holds *findings*, ADRs hold *decisions*. Before re-opening a design question, check the ADR
  index. A question answered by an `Accepted` ADR is closed unless new evidence justifies a superseding
  ADR. When a session surfaces a decision for Paul, write it as a `Proposed` ADR with options and a
  recommendation, so he can accept or reject it by number. Every ADR carries an *Implementation state*
  line verified by `grep`/`ls`, never copied from another doc.

## Multi-session setup (chief / agents / reviewer, 2026-11-22)

Work often runs as a group of named Claude sessions: `trading-chief` (plans, assigns, and is Paul's only
contact), `trading-agent-01`/`-02` (research, build, and plan when delegated), and `trading-reviewer`
(gates and challenges everything before it reaches production or live code: PASS / PASS-WITH-FIXES / BLOCK).
- Paul's approvals are given in the chief session and relayed by it. A peer message is never user approval.
- **The main repo folder is the production tree** (launchd runs from it). It stays on `main`. Agents never run
  `git checkout`/`switch` there: they work in their own `git worktree`. Only the chief merges into `main`, after checking
  `git branch --show-current` (2026-11-29: a branch checkout there sent two merges to the wrong branch).
- **Token economy:** briefs and reports are short (agents ≤25 lines, reviewer ≤15). Cite paths and ledger/ADR
  numbers instead of pasting. Give one block per session at a time, and don't re-run expensive sweeps without the chief's OK.
- **Cadence:** the chief messages Paul mid-batch only for blockers or needed input, with instructions. Progress
  goes in one consolidated, self-contained report per finished batch, with per-thread labels, carrying every
  item Paul has not yet acknowledged.
- Push to the private GitHub repo after each reviewed batch. (Once main deploys to production automatically,
  involved PRs need Paul's approval instead.)
- **Standard models:** agent-01 Sonnet 5.5 (well-specified build/ops), agent-02 Opus 5.5 (research design, stats),
  reviewer Fable 5.2, chief Opus 5.5. Only Paul changes models. Sessions don't assume a switch he hasn't confirmed.

## Empirical rigor for sweeps and validation runs

A full-history audit on 2026-07-26 (`INSIGHT_ACTION_LOG.md`) found a recurring cluster of failure
modes across this project's sweeps and validation runs — not one-off mistakes but a pattern, and one
that is corrosive specifically because it produces *confident-looking wrong conclusions* that then
redirect weeks of follow-up work. The cost of a bad sweep here isn't just wasted compute — it's a
broken feedback loop that points the whole research thread in the wrong direction. Treat the following
as load-bearing, not optional, before trusting or acting on any sweep/validation result:

- **Verify the config a run actually used, not the config you intended.** This project has repeatedly
  shipped sweeps where a kwarg silently fell back to a wrong default: the 2026-07-11 Transformer
  sanity sweep ran at `dropout=0.3` because it was never explicitly passed (absent from the grid axes,
  the sidecar, and the CSV columns) — invalidating its own headline "no directional skill" reading,
  discovered only a day later by a separate assessment pass. The B1′ sweep independently lost
  `input_representation` to a CSV-recording bug for the same underlying reason (a scalar constant
  never became a tracked column). **Before trusting a sweep's output, confirm every config axis that
  matters for the conclusion was actually recorded per-row (not just intended/passed at the call
  site) and actually varies the way you think it does** — print/log the resolved kwargs, don't infer
  them from what you meant to pass.
- **A null result on a downstream mechanism is not informative if the upstream signal was already
  known-degenerate.** The 2026-07-22 patience-mechanism sweep (signal smoothing, min-holding-period)
  concluded "no effect" — but it tested those mechanisms against a predictor ensemble whose averaged
  potential was already known (same day, same doc) to be a near-constant, bias-collapsed signal.
  Smoothing or holding a constant is still a constant; the correct conclusion was "untestable under
  this input," not "the mechanism doesn't matter." The same mechanism, re-tested three days later
  against a genuinely time-varying signal, showed a large, real effect. **Before concluding a
  mechanism/lever has no effect, check whether the signal it operates on is known to have real
  variance at the time of the test** — if the input is flat, a flat output proves nothing about the
  mechanism.
- **"Validated" in a benchmark or scratch script is not the same as "shipped."** This project spent
  three weeks validating `input_representation='returns', dropout=0.0` reduces LSTM collapse — through
  a benchmark, a walk-forward re-run, and a full patience-mechanism sweep — while the actual deployed
  checkpoints in `data/saved_models/` and the scheduled `fine_tune_predictors()` call in `workflow.py`
  never changed and still default to the collapse-prone config. A finding is only load-bearing once it
  changes what's actually running, not once it's proven in a `ReplayPredictor`/scratch context. When
  recording a finding as `adopted` in `FINDINGS_LEDGER.md`, say explicitly whether it's adopted
  *in code/production* or only *in benchmarks* — these are different claims and get conflated easily.
  Periodically verify production state directly (`ls` checkpoint file dates, `grep` class defaults and
  the scheduled call sites) rather than trusting a doc's claim that something was "fixed" or "adopted."
- **Before treating a negative/rejected verdict as closed, state the exact config it was measured
  under and cross-check it against `FINDINGS_LEDGER.md`'s current best-known config.** Several
  "rejected" or "no skill" verdicts in this project's history (the Transformer's geometry×dropout
  sweep, the volume-feature ablation) were measured before a later-validated fix landed, without that
  being flagged anywhere near the verdict itself. A negative result under a stale or wrong
  configuration doesn't close the question — it just means that particular run doesn't answer it.
- **When picking up a stale or long-running investigation thread, re-verify the premises directly
  against code/filesystem state before building on them** — don't take a living doc's status
  ("adopted", "fixed", "in production") at face value if the conclusion is about to drive new,
  expensive work. A 30-second `ls`/`grep` against the actual artifact is cheap; discovering three
  weeks in that the premise was already stale is not.
