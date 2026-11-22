# Deploy / restart runbook (workflow process)

Written 2026-11-22, revised after reviewer R2 (FINDINGS_LEDGER #75). Nothing here restarts anything by itself;
every step that touches the live process needs Paul's approval relayed by trading-chief.

## Background: checkpoint age and what a restart does now

`workflow.py` prefers LSTM checkpoints younger than **30 days**. The weekly `fine_tune_predictors` (Mon 18:30)
looks at the last **60 days**, then reloads with 10. The checkpoint date is the first 10 characters of the file name.

Verified 2026-11-22 against `data/saved_models`: newest checkpoint is 2026-10-11 (28 files, 7 of them in that
newest generation). 30-day filter: 0/28. 60-day filter: 7/28, usable until **2026-12-10**.

Behaviour after the R2 change (ADR-0012, "no pause"):
- If a live preset has no checkpoint under 30 days, the process loads the **newest generation regardless of age**
  (newest date minus 3 days, so it is the latest fine-tune run, not an older checkpoint with a better hit rate),
  tags every Telegram message `[STALE MODELS (age Nd)]`, and sends a daily 08:00 alert while stale.
- It **holds** (one "STARTUP BLOCKED" alert, hourly re-check) only if a preset has no checkpoint file at all.
- The scheduled `fine_tune_predictors` and `scripts/fine_tune_predictors.py` fall back to the newest checkpoints
  when the 60-day window is empty, so they keep working after 2026-12-10.
- Stale is not fixed by restarting: only a fine-tune refreshes models. Predictions are still made, flagged.

## 1. The Telegram token in the old log: scrub (required), rotate (optional)

The bot token sits in `~/Library/Logs/hybrid_rl_trading/workflow.log` in plaintext: 12 lines, `NameResolutionError`
retries between 2026-11-12 and 11-17. New log output is redacted since commit 0451037; the old lines are not.
`~/Library/Logs` is outside iCloud Drive and outside git, so the exposure is **local to this Mac**.
- **Required:** scrub those 12 lines (step 3.3, done while the job is stopped). Redaction already keeps new output clean.
- **Optional:** rotate the token (@BotFather `/revoke`, then put the new one in `input/chatbot.env` as
  `TELEGRAM_BOT_TOKEN`; the process picks it up at the next start) **only if that log has ever left the machine**
  (shared, attached to a bug report, backed up somewhere off-device). If you rotate, do it before step 3 so the
  restart loads the new token.

## 2. Refresh the models (before the restart in step 3)

A restart still works with stale models (flagged), but fine-tune first whenever you can: stale predictions are the
thing the tag is warning about.

Order: **dry-run exit 0 -> real run -> `ls` new checkpoints for c1, c2, d1, d2, d3 -> restart.**

1. `python scripts/fine_tune_predictors.py --dry-run` (cwd = repo root, `PYTHONPATH=$(pwd)`). Reads file names only.
   Exit 0 = every preset has a source checkpoint; exit 1 = some preset has none (do not run for real until fixed).
2. Pick the window. Fine-tuning is **unseeded and uses data up to "now"**: running it again never reproduces the
   same checkpoints, so a bad run cannot be recreated, only redone. The last successful scheduled run (2026-08-24) took about 6 minutes,
   on the data of that day; budget more, and note it competes for CPU/RAM and for the same checkpoint directory. Therefore:
   - Run **after 17:45 on a weekday, or on a weekend**.
   - **Never between 16:00 and 17:15** (pre-trade chain + `predict_and_trade` + its data fetches).
   - **Not Monday 18:30 to midnight** (the scheduled `fine_tune_predictors` runs then).
   - First check that no other fine-tune is active: `pgrep -fl 'fine_tune_predictors'` and the Telegram log
     ("I am going to fine-tune the predictors...") must show nothing running.
3. `python scripts/fine_tune_predictors.py` (needs approval). It prints the checkpoint files written per preset and
   exits 1 if any requested preset wrote none. Do not restart on exit 1.
4. Verify with your own eyes: `ls -t data/saved_models/**/*.pt | head -20` must show new files dated today for
   c1, c2, d1, d2, d3 (the live presets: `predictors_to_include` in `input/env_configuration.txt`).
5. `find . -flags +dataless | wc -l` must be 0.

## 3. Stop, scrub the log, start (the restart)

Needs Paul's approval relayed by trading-chief, the optional token rotation (step 1) done if wanted, and the model refresh done or consciously
skipped (step 2; a restart with stale models is allowed but tagged `STALE MODELS`).

1. `launchctl list | grep hybridrl`: exactly one workflow job. Never also start `workflow.py` by hand.
2. Stop it (this also closes the log so nothing writes to it while scrubbing):
   `launchctl bootout gui/$(id -u)/com.paulrusing.hybridrl.workflow`
   then confirm `launchctl list | grep hybridrl.workflow` prints nothing (the dashboard job stays loaded).
3. Scrub the 12 old lines in place (required; nothing writes to the file while the job is stopped):
   `python3 -c "import re,sys; p=sys.argv[1]; t=open(p,errors='replace').read(); open(p,'w').write(re.sub(r'(?<!\d)(\d{8,10}):[A-Za-z0-9_-]{30,}', r'\1:<REDACTED>', t))" ~/Library/Logs/hybrid_rl_trading/workflow.log`
   Verify: `grep -cE 'bot[0-9]{8,10}:[A-Za-z0-9_-]{30,}' ~/Library/Logs/hybrid_rl_trading/workflow.log` prints 0.
4. `find . -flags +dataless | wc -l` must be 0 (iCloud eviction is what crash-looped the job in #62).
5. Start it (loads the new code, and the new token if you rotated):
   `launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.paulrusing.hybridrl.workflow.plist`
   If it reports "already loaded" or an I/O error, `launchctl print gui/$(id -u)/com.paulrusing.hybridrl.workflow` shows
   why; do not retry in a loop.
6. The first Telegram message is "Workflow started. Cap 2 active, trims possible ..." (sizing changed with ADR-0014);
   with stale models every message also carries `[STALE MODELS (age Nd)]`. A "STARTUP BLOCKED" alert instead means a
   preset has no checkpoint at all: go to step 2.
7. Watch `~/Library/Logs/hybrid_rl_trading/workflow.err.log`. `data/scheduler/slot_ledger.json` appears on first start
   (seeded: the deploy itself triggers no catch-up). A "Scheduler warning: slot ledger ..." message means the ledger
   could not be read or written; the scheduler keeps working from memory.

## 4. Keep it from recurring

The Mac must be awake around 16:00-17:30 on weekdays and Monday 18:30, or checkpoints age out again and the
afternoon chain is skipped. Catch-up (`CATCH_UP_WINDOWS` in workflow.py: predict_and_trade up to 90 minutes, tagged
`LATE, after close` from 17:30) softens a missed slot but does not replace a wake schedule (`pmset repeat wake`).

## 5. 2026-11-22 deploy: exact command list

Prerequisites (do not start without all three): trading-reviewer PASS on `fix/scheduler-robustness`, Paul's approval relayed
by trading-chief, and a time window per step 2 (a Sunday is fine; on a weekday only after 17:45, never Mon 18:30-24:00).

**Why the old process must be stopped first.** PID 25383 (started 2026-10-24 19:00:38, last exit -15) runs the code it loaded
then: no catch-up, no stale tags, no exposure cap (the live checkout has no `SlotRunLedger`/`message_tags`). Merging under it
could mix versions through lazy imports, and it is still polling: the Mac is currently kept awake by `caffeinate`, so on
Monday it would fire its own `fine_tune_predictors` at 18:30 (last real run 2026-08-24; the 10-12 and 10-19 runs died with
`OSError(11)`), and `ensure_leverage_coverage`/`update_portfolio`/`predict_and_trade` at 16:05/16:15/16:59 with the old code.
So: stop it, then merge, then everything else, then start.

```zsh
REPO="$HOME/Library/Mobile Documents/com~apple~CloudDocs/PR iCloud/Work/Personal/Programming/Github Repos/hybrid-rl-index-trading"
PY="$HOME/miniconda3/envs/rl_env/bin/python"
LOG="$HOME/Library/Logs/hybrid_rl_trading"
cd "$REPO"

# 0. Pre-flight (read-only). Expect: branch main, nothing tracked modified, one workflow job, dataless 0.
git branch --show-current
git status --short | grep -v '^??'
launchctl list | grep hybridrl
find . -flags +dataless | wc -l
git merge-tree --write-tree --name-only main fix/scheduler-robustness | head -3   # one tree id and no CONFLICT lines = clean (checked 2026-11-22)
pgrep -fl fine_tune_predictors                                                    # expect nothing

# 1. Stop the old process (the dashboard job stays loaded). Expect: second command prints nothing.
launchctl bootout gui/$(id -u)/com.paulrusing.hybridrl.workflow
launchctl list | grep hybridrl.workflow

# 2. Merge (local only; pushing is a separate step after the deploy checks).
git merge --no-ff fix/scheduler-robustness -m "Merge fix/scheduler-robustness: scheduler robustness, stale tags, cap 2, startup guard (#75)"
for t in tests/test_*.py; do PYTHONPATH="$REPO" "$PY" "$t" 2>&1 | grep -E 'FAIL|passed'; done   # no FAIL lines

# 3. Scrub the 12 old token lines (job is stopped, so nothing writes to the file). Expect: 0.
"$PY" -c "import re,sys; p=sys.argv[1]; t=open(p,errors='replace').read(); open(p,'w').write(re.sub(r'(?<!\d)(\d{8,10}):[A-Za-z0-9_-]{30,}', r'\1:<REDACTED>', t))" "$LOG/workflow.log"
grep -cE 'bot[0-9]{8,10}:[A-Za-z0-9_-]{30,}' "$LOG/workflow.log"
# (optional, only if the log ever left this Mac: rotate the token via @BotFather and update input/chatbot.env first)

# 4. Fine-tune. Dry-run first: must exit 0 and list c1..d3 (+ b1, b2) with a source checkpoint.
PYTHONPATH="$REPO" "$PY" scripts/fine_tune_predictors.py --dry-run; echo "exit $?"
PYTHONPATH="$REPO" "$PY" scripts/fine_tune_predictors.py --presets c1 c2 d1 d2 d3 > "$LOG/fine_tune_2026-11-22.log" 2>&1; echo "exit $?"
#    exit 0 and "5/5 presets wrote a checkpoint" in the log. On exit 1: do NOT start the job; read the log.
#    (The scheduled run fine-tunes b1/b2 too; the live presets are c1 c2 d1 d2 d3, so this is enough to remove STALE MODELS.)

# 5. Verify the new checkpoints with your own eyes: five files dated today, one per live preset.
ls -t data/saved_models/**/*.pt | head -8
find . -flags +dataless | wc -l          # still 0

# 6. Smoke the merged tree (about 4 minutes; fake credentials, nothing sent): must end "SMOKE: 20/20 checks passed".
PYTHONPATH="$REPO" "$PY" scripts/smoke_workflow.py --live-root "$REPO" | tail -3

# 7. Start. Loads the merged code and the fresh checkpoints.
launchctl bootstrap gui/$(id -u) "$HOME/Library/LaunchAgents/com.paulrusing.hybridrl.workflow.plist"
sleep 90
launchctl list | grep hybridrl                       # workflow row: a PID and exit status 0
```

Post-restart checks (within ~10 minutes, then again at the first weekday slots):
1. Telegram: first message is `Workflow started. Cap 2 active, trims possible ...`. With step 4 done there is **no**
   `[STALE MODELS ...]` prefix; with `[STALE DATA (last bar ...)]` appearing only after a `predict_and_trade` run on an old feed.
2. `tail -30 "$LOG/workflow.err.log"`: no `Traceback`, no `STARTUP BLOCKED`, no `Scheduler warning`.
3. `ls -l data/scheduler/slot_ledger.json` exists; `pgrep -fl workflow.py` shows exactly one parent plus its two children.
4. First weekday: Telegram shows the 16:05, 16:15 and 16:59 steps; the 16:59 message contains `[DEVELOPMENT]`;
   `data/prediction_tracking/trade_log.csv` and `live_predictions.csv` have fresh mtimes; `data/portfolios/` has a new
   `Scraped Certificate Set` file; no message ends in `raised`.
5. Prices must move again: `psql hybrid_rl_trading -Atc "select resolution, max(timestamp) from interpolated_prices group by 1"`
   should advance past 2026-10-23. If not, the feed is still frozen (#62/#66): messages will say `STALE DATA` and the cause is
   the data source, not this deploy.

6. After deploying the W1 branch (`snapshot_wikifolio`): at 21:30 on the first weekday evening Telegram shows
   "Wikifolio snapshot saved: cash ..., value ..., N position(s)." and `data/portfolios/wikifolio_snapshots.csv` gains a row
   (its first data row is the real test of the existing holdings scraper outside `predict_and_trade`). A
   `Scheduled function 'snapshot_wikifolio' raised ...` message means the wikifolio page layout or login failed;
   the trade chain is unaffected. The dashboard Performance page then fills "Empfohlen vs. tatsächlich gehalten"
   from the second snapshot day onwards.

Rollback (any failed step after 2): `launchctl bootout gui/$(id -u)/com.paulrusing.hybridrl.workflow`;
`git revert -m 1 <merge commit>`; `launchctl bootstrap ...` as in step 7. The old code works with the new checkpoints.
After the checks pass, trading-chief decides when to push (CLAUDE.md: push after each reviewed batch).
