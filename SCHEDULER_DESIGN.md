# Scheduler — is single-process right, and what should replace it

**Created 2026-08-18.**

## Short answer

Single-*process* is fine. Single-*threaded, in-memory, fire-on-exact-minute* is not — and every one of
its flaws has already produced a real incident here. The fix is not Airflow; it is a durable queue and
a dispatcher that never blocks.

## What we have

`responsive_workflow_process` runs one `while True` loop that polls `check_schedule` once per second,
executes the matched job **inline**, and then handles chatbot IPC in the same thread. Schedule state
(`was_executed`) lives in a Python list in memory.

## Why it breaks — each of these actually happened

| flaw | incident |
|---|---|
| **Fires only on an exact minute match** | `back_test_predictors` and `parametrize_predictors` sat at 17:00, one minute after `predict_and_trade` (16:59, ~15 min). While it blocked, their minute passed — **silently skipped on every colliding trading day** (#60). |
| **Unreachable reset condition** | `now.minute - 1 == minute` is impossible for `minute=59`, so `predict_and_trade` fired **once per process lifetime and never again** (#43). Same at hour 23, weekday 6, day 31. |
| **Inline execution blocks everything** | A hung `plt.show()` froze the entire scheduler indefinitely — no exception, so no retry could see it (#40). |
| **No timeout / liveness** | Same incident: a job that never returns is indistinguishable from a job still working. |
| **State in memory** | Restart loses `was_executed`; there is no catch-up for a slot missed while down. |
| **No dependencies** | `predict_and_trade` runs at 16:59 whether or not `update_portfolio` succeeded at 16:15. |
| **Busy-poll** | No sleep in the loop pegged one core at 100% permanently (#42). |

## Why multi-index makes it worse, not merely bigger

Today: 3 weekday jobs. With five regions the daily set becomes ~15 sequential jobs, several of them
minutes-long scrapes. Under inline execution they queue behind each other and push straight through
`predict_and_trade`'s 16:59 slot — which, under exact-minute matching, means the trading job is simply
skipped. **The current scheduler does not survive the multi-index plan.** That is the real forcing
function, more than elegance.

## Proposed design

Deliberately modest: a Postgres-backed queue (the DB already exists), a dispatcher thread, and a small
worker pool. No new infrastructure, no broker, no Airflow.

```
                    ┌───────────────┐
   schedule rows ──▶│  DISPATCHER   │  every 10s: which jobs are DUE and not yet
   (durable, in DB) │  (never runs  │  claimed for this scheduled slot?
                    │   a job)      │
                    └───────┬───────┘
                            │ enqueue (idempotency key)
                    ┌───────▼───────┐
                    │   job_runs    │  claimed → running → succeeded/failed/timed_out
                    │   (Postgres)  │  scheduled_for · started · ended · error · heartbeat
                    └───────┬───────┘
                     ┌──────┴──────┐
                 ┌───▼───┐     ┌───▼───┐
                 │worker │ ... │worker │  respects mutex groups & concurrency limits
                 └───────┘     └───────┘
```

**The six properties that matter**

1. **Window, not instant.** A job is due if `now ∈ [scheduled, scheduled + grace]` **and** no run
   exists for that `(job, scheduled_slot)`. A 15-minute grace window makes collision-skipping
   structurally impossible — the class of bug that produced #43 and #60 cannot recur.
2. **Idempotency key `(job_name, scheduled_for)`**, unique in the DB. Catch-up after downtime is then
   safe by construction: a slot can only ever run once, no matter how many dispatchers see it.
3. **Dispatch ≠ execute.** The dispatcher only enqueues, so a 15-minute job never delays the next
   tick. `predict_and_trade` stops being able to starve anything.
4. **Mutex groups + concurrency limits.** `{update_portfolio, ensure_leverage_coverage}` share a
   browser-automation lock; `{fine_tune, backtest, parametrize}` share a compute lock; per-region jobs
   run in parallel. This is what lets five regions fan out without a rewrite.
5. **Timeout + heartbeat.** A worker updates `heartbeat` while running; the dispatcher marks anything
   stale as `timed_out` and can retry. A `plt.show()`-style hang becomes a visible, actionable state
   rather than silent paralysis.
6. **Dependencies.** `predict_and_trade` declares `depends_on: [update_portfolio]` for the same
   trading day and refuses to run on stale inputs instead of trading on them.

**Retention:** `job_runs` is the watchdog's data source and the answer to "did it actually run?" —
today that question is answered by grepping a text diary.

## What this is not

Not Airflow, Prefect, Celery or Kubernetes. This is a single machine running ~15 low-frequency jobs a
day; a broker and a web UI would be more moving parts than the thing they schedule. APScheduler with a
SQLAlchemy jobstore would cover (1)–(3) off the shelf but not the mutex/dependency semantics, which
are the parts this project specifically needs.

## Migration path

1. Add `job_runs` + `job_schedule` tables; have the current loop **write** to them without changing
   behaviour. Immediately gives observability and a real answer to "did it run?".
2. Switch triggering to the window rule. Removes the whole missed-slot class.
3. Move execution to a worker pool; dispatcher becomes enqueue-only.
4. Add mutex groups and dependencies — required before the first extra region, not after.

Steps 1–2 are small and already fix the incidents we have had. Step 3–4 are what the multi-index plan
requires.
