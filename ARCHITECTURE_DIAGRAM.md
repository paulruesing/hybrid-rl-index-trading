# Agents, Data Flow, and Where Tokens Are Spent

## 1. Data flow with agent gate points

```mermaid
flowchart TB
    subgraph SRC["DATA SOURCES"]
        DUKA["Dukascopy (free, no key)<br/>DAX hourly 2012-07+<br/>24 indices incl. VIX"]
        YF["yfinance ^GDAXI<br/>daily 1987+<br/>⚠ HTTP 429 blocked"]
        AV["AlphaVantage DAX ETF<br/>⚠ corr 0.805 w/ index"]
        ONV["onvista (Playwright)<br/>KO certificates"]
        WF["wikifolio (Selenium)<br/>positions / cash"]
    end

    G1{{"🔍 GATE 1 · data_quality.py<br/>fidelity · capacity · alignment<br/>freshness · integrity"}}
    STORE[("Postgres price store<br/>+ CSV fallback<br/>price & volume, 4 resolutions")]

    subgraph TRAIN["TRAINING"]
        PRED["7 LSTM presets<br/>b1 b2 · c1 c2 · d1 d2 d3"]
    end
    subgraph EVAL["EVALUATION"]
        BT["backtest / sweeps<br/>walk-forward"]
    end
    subgraph LIVE["PRODUCTION (workflow.py)"]
        ENV["RLTradingEnv"]
        AG["MultiProductAgent<br/>(RL = placeholder)"]
        TG["Telegram recommendation"]
        HUMAN["👤 human executes<br/>2FA-gated"]
    end

    G2{{"🔍 GATE 2 · consistency<br/>train == backtest == deploy?"}}
    G3{{"🔍 GATE 3 · experiment validity<br/>noise floor · N-configs hurdle<br/>paired CI · held-out test"}}
    G4{{"🔍 GATE 4 · product selection<br/>leverage coverage · cost<br/>KO distance · quanto/FX"}}
    G5{{"🔍 GATE 5 · production health<br/>liveness · scheduler · artefacts"}}

    DUKA --> G1
    YF -.blocked.-> G1
    AV -.deprecate.-> G1
    G1 -->|pass| STORE
    G1 -->|fail| BLOCK["⛔ refuse promotion"]
    STORE --> PRED --> G2
    STORE --> ENV
    G2 --> BT --> G3
    G3 -->|real| LEDGER[["FINDINGS_LEDGER.md"]]
    G3 -->|noise| DISCARD["⛔ not a finding"]
    ONV --> G4 --> ENV
    WF --> ENV
    ENV --> AG --> TG --> HUMAN
    G5 -.monitors.-> LIVE
    LEDGER -.informs.-> G1 & G3 & G4
```

## 2. The two layers, and where tokens are spent

```mermaid
flowchart LR
    subgraph FREE["DETERMINISTIC CORE — zero tokens, always on"]
        direction TB
        C1["data_quality.py"]
        C2["holdout_protocol.py"]
        C3["check_current_leverage_coverage"]
        C4["scheduler / artefact checks"]
        Q[["audit_queue.jsonl<br/>(findings needing judgement)"]]
        C1 & C2 & C3 & C4 --> Q
    end

    subgraph PAID["LLM AUDITORS — tokens, on demand only"]
        direction TB
        A1["data-quality-auditor"]
        A2["product-selection-auditor"]
        A3["experiment-validity-auditor"]
        A4["production-health-watchdog"]
        A5["rl-training-auditor (placeholder)"]
    end

    Q -->|drained when a session runs| PAID
    PAID --> OUT["root-cause · recommendation<br/>ledger entries"]
```

**The cost answer:** every *gate* is deterministic Python — it blocks or passes with **no tokens at
all**. The LLM auditors never sit in the data path; they drain a queue when a session is open.

- **Subagents invoked inside an interactive Claude Code session bill to the subscription**, not the API.
- **`workflow.py` cannot call into a running session** — there is no listener. A scheduled job that
  wanted LLM reasoning would have to shell out to `claude -p "..."` headless, which uses whatever auth
  the CLI holds (subscription if logged in that way), **not** an `ANTHROPIC_API_KEY`.
- So the practical pattern, and what the diagram encodes: **the pipeline never calls an LLM.** It
  writes structured findings to a queue; you (or I, in session) drain that queue. Safety is always on
  and free; judgement is on-demand and on your plan.

## 3. Agent coverage vs. this project's failure history

| domain | agent | status | grounded in |
|---|---|---|---|
| data ingest & fidelity | `data-quality-auditor` | **built + validated** | #59 ETF 0.805, #53 capacity, #51 alignment |
| multi-index pooling | *(same agent, extended)* | **built** | timezone look-ahead, TR/PR, effective N |
| product universe | `product-selection-auditor` | definition built; some code TODO | leverage coverage, quanto/FX |
| result validity | `experiment-validity-auditor` | **built** | #50/#54 — noise floor, 0.244 < 0.2546 hurdle |
| live system health | `production-health-watchdog` | **built** | scraper outage, plt.show hang, minute=59 |
| RL training | `rl-training-auditor` | **placeholder** | deliberately gated behind manual agent |
| ledger hygiene | `research-librarian` | not built (optional) | CLAUDE.md's manual discipline |
