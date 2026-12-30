# ArthaQuant

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![PyPI](https://img.shields.io/badge/PyPI-nishanttyagi--agenteval-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![RAG](https://img.shields.io/badge/RAG-Cited-0EA5E9)

ArthaQuant is a quant equity, macro and earnings research system with two layers:

- **v3 research pipeline:** cached NSE/US/crypto market data, HMM regimes, GARCH
  volatility, walk-forward backtests, PyTorch PatchTST forecasts, a filing-text
  transformer, citation-grounded hybrid RAG, an AgentEval harness, a SHA-256
  hash-chained audit ledger, CPCV/PBO/DSR portfolio research, a FastAPI service, a
  DuckDB warehouse and Power BI star-schema marts.
- **v4 governance and simulation layer:** a bi-temporal point-in-time store with a
  leakage auditor, a causal strategy DSL and 8-gate Overfit Jail, a regime-switching
  war-game with reverse stress testing, an information-clock contagion radar, a
  deterministic adversarial investment committee, and a governed paper book with
  approve-exact receipts and a browser Cockpit.

Everything needed for the offline demos and tests is in the repository: cached prices
and a committed real 2020-2021 PIT fixture slice. No LLM server is required. If no LLM
is configured, the NL→DSL converter uses deterministic regex templates and the IC uses
its deterministic agents; the optional IC narrator is a separate callable that must pass
the same numeric grounding check.

## Demo Video (v3)

78-second 1080p walkthrough of live FastAPI `/docs` + `/health`, all four Streamlit tabs (Forecasts, Portfolio & CPCV, Research agent with citations and tool trace, Governance), and the live `eval_gate.py` (`1.00`) + `pytest` (`145 passed`) run: [Watch / download `docs/demo/arthaquant_v3_demo.mp4`](docs/demo/arthaquant_v3_demo.mp4).

## Demo Video (v4)

97-second 1080p live walkthrough of the v4 Cockpit at `/cockpit`: the P1 Time Machine scrubber with the hatched "NOT YET KNOWN" future and the leakage audit, P2 Overfit Jail gate table, P3 War-Game survival/CVaR scenarios and killer shock, P4 Contagion spillover heatmap, P5 calibrated IC debate graph with claim evidence and calibration leaderboard, and P6 governance receipts and paper book: [Watch / download `docs/demo/arthaquant_v4_demo.mp4`](docs/demo/arthaquant_v4_demo.mp4).

## Documentation map

- [v4 architecture and implementation spec](docs/ARTHAQUANT_V4_SPEC.md)
- [Causal strategy DSL grammar](arthaquant/dsl/GRAMMAR.md)
- [AgentEval gate notes](evals/agenteval/README.md)
- [Power BI star-schema reference](data/bi_marts/SCHEMA.md)

## Installation

Python 3.12+ is required (this workspace uses `.venv/bin/python`, Python 3.13, on
Linux; on Windows use `.venv\Scripts\python.exe`).

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"

# optional extras
.venv/bin/python -m pip install -e ".[eval]"    # nishanttyagi-agenteval CLI checks
.venv/bin/python -m pip install -e ".[ui]"      # legacy Streamlit client
.venv/bin/python -m pip install -e ".[kronos]"  # optional Kronos benchmark
```

## Quickstart

```bash
# 1. Build the v4 PIT store from the committed real fixture slice.
.venv/bin/python -m arthaquant.cli ingest --fixtures

# 2. Start FastAPI (v3 REST + v4 REST + WebSocket + Cockpit static files).
.venv/bin/python -m uvicorn arthaquant.api.app:create_app --factory --port 8000

# API docs:   http://localhost:8000/docs
# Health:     http://localhost:8000/health
# Cockpit UI: http://localhost:8000/cockpit  (redirects to /cockpit/)
```

`ingest --fixtures` writes `data/pit.duckdb` from `tests/fixtures/pit/*.parquet` and
prints the inserted row counts. The v4 API and demos work without the v3 warehouse; the
v3 warehouse is built separately when you need `/api/v1` data:

```bash
# v3 full pipeline: prices -> quant -> models -> RAG/evals -> ledger -> warehouse -> marts
.venv/bin/python -m arthaquant.pipeline

# legacy Streamlit UI (thin httpx client over the API; API_URL defaults to localhost:8000)
.venv/bin/python -m streamlit run ui/streamlit_app.py
```

A pipeline run prints its own summary and writes verified numbers to
`data/arthaquant.duckdb`, `data/bi_marts/*.csv`, `data/experiments.sqlite` and
`data/audit_ledger.sqlite`. This README does not hardcode live metrics; inspect the
summary or API from your run.

## ArthaQuant v4: the six pillars

Every v4 result is computed inside a frozen point-in-time snapshot. A `Snapshot`
(`as_of`, in-memory DuckDB connection, hash, `quality_mix`) contains only rows with
`known_at <= as_of`; the raw `data/pit.duckdb` store is detached before any analysis
runs. Hashing uses canonical JSON and rounds floats to 10 significant digits. All
timestamps are timezone-aware UTC; naive datetimes are rejected.

### P1. Bi-temporal PIT store and leakage prover

- `arthaquant/pit/` stores raw bars and corporate actions (`pit_bars`, `pit_actions`),
  XBRL facts (`pit_fund`), macro vintages (`pit_macro`), filing chunks (`pit_docs`),
  universe changes (`pit_universe`) and model artifacts (`pit_artifacts`) with both
  `event_time` and `known_at`, plus a `pit_quality` of `exact`, `vintage` or
  `lagged_proxy`. Rows are append-only and every insert is logged in `ingest_log`.
- `snapshot.freeze(as_of)` copies the latest vintage with `known_at <= as_of` into an
  in-memory DuckDB database, detaches the raw store, and computes a deterministic
  snapshot hash. `bars_tr()` rebuilds total-return closes from raw close and only the
  corporate actions with `ex_date <= as_of`, so future splits/dividends cannot leak
  backwards. `macro()` returns the latest known vintage; `revision_diff()` shows all
  vintages for one observation.
- `leakage.audit(signal, ...)` runs five probe families: truncation equivalence,
  future-scale poisoning, future-shuffle poisoning, future-NaN poisoning, and execution
  timing. A canary (`f` composed with a one-day forward shift) must be flagged; if the
  canary is missed the verdict is `INVALID_AUDITOR`. Verdicts are
  `ZERO_LEAKAGE_DETECTED`, `LEAKAGE_DETECTED` or `INVALID_AUDITOR`, with the first bad
  key and max absolute difference when a leak is found.
- Built-in audited signals are `momentum_20`, `naive_adjclose_momentum`,
  `centered_sma` and `global_zscore`. `naive_adjclose_momentum` is a scale-sensitive
  price-level momentum on `close_tr`; it trips on the split-vintage scale change.
  Audited DSL strategies are also supported.
- Certificates are persisted to `data/v4.sqlite` (`leakage_certs`) and appended to the
  v3 hash-chained `data/audit_ledger.sqlite`.
- **Limits:** the CLI ingests the committed fixture slice only. Online ingest helpers
  (`ingest_market_online`, `ingest_edgar_online`, `ingest_fredgraph`,
  `ingest_alfred_vintage`) accept an injectable `fetch` and are not wired to CLI flags.
  `pit_universe` and `pit_artifacts` exist in the schema but are not populated by
  `ingest --fixtures`. The certificate is a falsification test with seeded probes plus
  the structural guarantee that the snapshot connection has no path to future bytes; it
  is not a formal proof.

### P2. Causal strategy DSL and Overfit Jail

- `arthaquant/dsl/` parses a small typed text DSL (`universe`, `signal`, `long`,
  optional `short`, `size`, `rebalance`) into a Pydantic AST and compiles it to a
  deterministic CTE chain of DuckDB SQL. Every window is backward-looking
  (`ROWS BETWEEN n-1 PRECEDING AND CURRENT ROW`), positions are lagged one session, and
  `macro`/`fund` joins use `ASOF` on `known_at`. `assert_causal_sql` rejects
  `FOLLOWING`, `LEAD(` and any function outside the allowlist.
- Natural language goes through 12 deterministic templates in `arthaquant/dsl/nl.py`.
  If no template matches and `ARTHAQUANT_LLM_URL` is set, an OpenAI-compatible endpoint
  can be tried up to three times; every candidate is validated by `parse` and its
  unparsed DSL is returned, never executed raw. Without `ARTHAQUANT_LLM_URL`, unmatched
  text raises `NLUnmatched` with the top three template suggestions.
- `arthaquant/jail/` runs eight gates: G0 leakage certificate, G1 sample size
  (≥500 OOS bars and ≥30 position changes), G2 CPCV (median OOS Sharpe > 0 and ≥60% of
  paths positive), G3 PBO ≤ 0.30, G4 DSR ≥ 0.95 using the family's global trial count,
  G5 White Reality Check p ≤ 0.05 against the benchmark family, G6 Sharpe > 0 at 3×
  costs, and G7 parameter fragility (≥70% of ±25% numeric-literal variants keep Sharpe
  ≥ 0.5× base). The result is `PROMOTED` or `JAILED` with an autopsy naming the primary
  cause and gate values.
- Trials are stored in `data/v4.sqlite` (`trials`) with OOS returns in
  `data/jail_oos/<trial_id>.parquet`. A trial is idempotent by `(ast_sha256,
  snapshot_hash)`. Expect most ideas to be `JAILED` on a small fixture slice; that is
  the intended outcome, not an error.

### P3. War-game shock simulator

- `arthaquant/wargame/` refits a three-state Gaussian HMM (with an empirical fallback
  for short samples), Ledoit-Wolf per-state covariances and a fitted Student-t degrees
  of freedom inside the snapshot. `montecarlo.simulate` runs regime-switching
  multivariate-t paths, applies square-root market-impact liquidation costs with an ADV
  floor and spread proxy, and reports survival with a Wilson 95% CI, MC standard error,
  CVaR95, CVaR99, liquidation probability, median time to ruin and mean terminal return.
- Six scenarios are calibrated at runtime from snapshot windows, with `provenance`
  recording the window and data hash: `gfc_2008_liquidity`, `covid_2020`,
  `rate_plus_100bp`, `corr_snap_0_9`, `btc_weekend_gap_30`, `india_us_spillover`.
  When a requested history window is absent, the scenario falls back to a labelled
  proxy window; the provenance string says so.
- `reverse.killer_shock` returns the minimum-Mahalanobis-distance shock vector that
  reaches loss `L`, with Student-t tail odds in both calm and crisis covariance states.
  `hedge.cvar_hedge` solves the Rockafellar-Uryasev CVaR LP over available hedge
  instruments (`^NSEI`, `SPY`, `TLT`, `GLD` when present in the snapshot).
- **Limits:** the CLI runs scenarios or the killer shock; the CVaR hedge is exposed by
  the HTTP API (`/api/v4/wargame/hedge`), the Cockpit war-game payload and
  `scripts/demo_w3.py`. Hedge availability depends on instruments present in the
  snapshot.

### P4. Information-clock contagion radar

- `arthaquant/contagion/align.py` builds returns on an information clock indexed by
  each bar's `known_at`, so a US close cannot be used by an earlier NSE session on the
  same calendar date. `spillover.py` fits a VAR(2), implements generalized FEVD
  directly (not Cholesky-ordered), and computes total, directional (TO/FROM) and NET
  Diebold-Yilmaz spillover indices plus rolling series.
- Spillover feeds the war-game `india_us_spillover` calibration, the DSL
  `spillover()` operator, the CLI, the API and the Cockpit contagion panel.

### P5. Calibrated adversarial investment committee

- `arthaquant/ic/` has four deterministic agents: `Bull` (momentum/trend and PIT
  revenue growth), `ForensicShortSeller` (accruals, receivables vs revenue growth,
  252-day drawdown, filing red-flag hits), `RegimeTail` (HMM crisis probability, GARCH
  volatility percentile, regime-conditional hit rate) and `Skeptic` (PIT climatology
  base rate plus rule-based attacks on weak Newey-West evidence).
- Every claim cites either SQL evidence (ordered read-only query, SQL text hash,
  result hash and stored result) or a filing span (`chunk_id`, offsets, span sha256)
  resolved inside the snapshot. `verifier.py` re-executes SQL or resolves the span and
  rejects uncited, tampered, mismatched, ungrounded or future-dated evidence with
  explicit reasons such as `UNCITED`, `SQL_HASH_TAMPER`, `NUMBER_NOT_IN_RESULT` and
  `FUTURE_DOC_SPAN`.
- The debate is deterministic: openings, rule-based rebuttals, verification, Hedge
  weights learned only from predictions resolved before `as_of`, log-opinion pooling
  with a capped fractional-Kelly suggestion, a dissent list and a debate hash. Weekly
  backfill stores predictions in `data/v4.sqlite` (`ic_debates`, `ic_claims`,
  `ic_predictions`) and resolves outcomes from later bars. Calibration reports Brier,
  log loss, Murphy reliability/resolution/uncertainty, ECE and Brier Skill Score vs the
  Skeptic.
- **Limits:** the optional narrator (`arthaquant/ic/narrator.py`) is a separate helper
  that takes an injectable `llm` callable and drops any sentence failing numeric
  verification; it is not in the CLI/API decision path, and the committee never uses an
  LLM to produce probabilities. There is no default LLM configuration. Calibration is
  empty until you run `ic backfill`, and with a short fixture window the sample is
  small; skill over climatology is often small or negative and is reported as computed.

### P6. Governed paper book and Cockpit

- `arthaquant/paper/` stores promotion receipts, orders, positions, cash, NAV,
  kill-switch events and idempotency state in `data/v4.sqlite`. `propose` refuses a
  dirty git tree and requires `git_sha` to match HEAD. `approve_exact(hash, approver,
  confirm)` requires `confirm == receipt_hash` and re-verifies: clean git tree, HEAD ==
  receipt `git_sha`, certificate row exists and hashes/verdict match, trial row is
  `PROMOTED` with matching AST/snapshot/cert and gate values, and the snapshot hash
  recomputes at the certificate `as_of`. It also requires `agenteval_passed`. Proposal
  and approval events are appended to the audit ledger.
- `book.rebalance` requires an `APPROVED` receipt; otherwise it raises v3
  `PolicyViolation` (CLI prints `error=...` and exits 1; HTTP returns 409). Order
  weights come from the receipt unless supplied; if the receipt has a target-weights
  hash, supplied weights must match it. Orders fill at the first session open with
  `open_known_at > decided_known_at` visible by the tick's `as_of`, using 10 bps
  transaction cost. Tick reports are idempotent per `session_date`, and order inserts
  are unique by `(receipt_hash, ticker, decided_known_at)`.
- Kill-switches cover drawdown (default 0.20), CUSUM alpha decay (threshold 5.0,
  slack 0.5) and stale data (>2 business sessions), with events written to
  `killswitch_events` and the ledger. A triggered event sets the book status to
  `HALTED`.
- **Limits:** PSI/drift and spillover de-gross kill-switch rules from the early design
  are not implemented in `paper/killswitch.py`. `agenteval_report_sha256` is stored in
  the receipt and `agenteval_passed` must be true, but approval does not re-hash a
  report file on disk.
- **Cockpit:** `cockpit/` is static ES modules plus vendored ECharts 5.5.1 with no
  build step, served by FastAPI at `/cockpit/`. It has six tabs (one per pillar):
  time machine with hatched "∅ NOT YET KNOWN" future and revised-later marker,
  Overfit Jail gate table/autopsy, war-game survival/CVaR and killer chart, contagion
  heatmap/rolling line, IC graph with clickable claim details and calibration
  leaderboard, and receipts/paper book/kill-switch/NAV panel. The time scrubber spans
  the fixture interval 2020-01-01 to 2021-12-31. A WebSocket at `/ws/cockpit` accepts
  `scrub`, `run_audit`, `run_jail`, `run_killer`, `run_wargame`, `run_contagion`,
  `run_ic` and `run_paper`; every panel message includes `snapshot_hash` and the client
  drops messages whose hash does not match the current header.

## Architecture

```mermaid
flowchart LR
  subgraph ING["Ingest (offline fixtures)"]
    FX["tests/fixtures/pit/*.parquet"] --> CMD["cli ingest --fixtures"]
    CMD --> PITDB[("data/pit.duckdb append-only")]
  end

  subgraph P1["P1 pit/"]
    PITDB --> SNAP["snapshot.freeze(as_of): in-memory DuckDB, raw DETACHed, Snapshot(as_of, con, hash, quality_mix)"]
    SNAP --> LEAK["leakage.audit: probes + canary -> Certificate"]
    SNAP --> REV["snapshot.revision_diff"]
  end

  subgraph P2["P2 dsl/ + jail/"]
    SNAP --> DSL["parse -> AST -> compile_sql (causal SQL)"]
    LEAK --> JAIL["jail.evaluate G0..G7 -> TrialReport + autopsy"]
    DSL --> JAIL
  end

  subgraph P4["P4 contagion/"]
    SNAP --> ALIGN["align.info_clock_returns"]
    ALIGN --> DY["spillover: VAR(2) + GFEVD, rolling DY"]
  end

  subgraph P3["P3 wargame/"]
    SNAP --> SCEN["scenarios.library (runtime calibrated)"]
    DY --> SCEN
    SCEN --> MC["montecarlo.simulate: regime HMM + t paths + liquidation"]
    MC --> KILL["reverse.killer_shock"]
    MC --> HEDGE["hedge.cvar_hedge LP"]
  end

  DY --> DSL

  subgraph P5["P5 ic/"]
    SNAP --> AG["agents: Bull, ForensicShortSeller, RegimeTail, Skeptic"]
    AG --> VER["verifier: re-execute SQL / resolve doc span"]
    SNAP --> VER
    VER --> DEB["debate: Hedge weights + log pool + graph"]
    DEB --> BACK["backfill weekly -> ic_predictions"]
    BACK --> CAL["calibration + Hedge weights"]
    CAL --> DEB
  end

  subgraph P6["P6 paper/ + cockpit/"]
    REC["receipts propose / approve_exact"] --> BOOK["book.rebalance (APPROVED receipt) -> tick next-open fills"]
    BOOK --> KS["killswitch: drawdown / CUSUM / stale"]
    SNAP --> BOOK
  end

  JAIL --> REC
  MC --> REC
  CAL --> REC

  V4[("data/v4.sqlite")]
  LED[("data/audit_ledger.sqlite SHA-256 chain")]
  LEAK --> V4
  LEAK --> LED
  JAIL --> V4
  JAIL --> LED
  DEB --> V4
  CAL --> V4
  REC --> V4
  REC --> LED
  BOOK --> V4
  BOOK --> LED
  KS --> V4
  KS --> LED

  subgraph SRV["FastAPI + Cockpit"]
    API["/api/v4/* + /api/v1/*"]
    WS["/ws/cockpit (snapshot_hash checked)"]
    UI["cockpit/ static ES modules + ECharts 5.5.1"]
    API --> WS --> UI
  end

  SNAP --> API
  LEAK --> API
  DSL --> API
  JAIL --> API
  MC --> API
  DY --> API
  DEB --> API
  BOOK --> API

  subgraph V3["v3 pipeline"]
    PIPE["arthaquant.pipeline -> data/arthaquant.duckdb + data/bi_marts/*.csv"] --> LED
  end
```

For one cockpit scrub (`{"type":"scrub","as_of":"2020-03-11T21:00:00Z"}`), the server
waits 150 ms, freezes the snapshot, sends a `snapshot` message with as-of, hash and row
counts, then a `timetravel` panel message with bars, PAYEMS points and revisions.

## CLI reference (verified against `--help` and source)

All commands use `.venv/bin/python -m arthaquant.cli`. For multiline DSL strings in
bash, use ANSI-C quoting `$'...'` with `\n` newlines; plain double-quoted `\n` is sent as
a literal backslash and fails to parse.

```bash
# P1: build the PIT store and inspect frozen snapshots
.venv/bin/python -m arthaquant.cli ingest --fixtures
.venv/bin/python -m arthaquant.cli ingest --fixtures --pit-path /tmp/pit.duckdb
.venv/bin/python -m arthaquant.cli freeze --as-of 2020-03-11T21:00:00+00:00

# P1: leakage auditor (built-ins: momentum_20, naive_adjclose_momentum,
#     centered_sma, global_zscore); optional --n-probes and --seed
.venv/bin/python -m arthaquant.cli audit --signal naive_adjclose_momentum \
  --as-of-end 2022-01-02T00:00:00+00:00
.venv/bin/python -m arthaquant.cli audit --signal momentum_20 \
  --as-of-end 2022-01-02T00:00:00+00:00

# P2: compile DSL (or a natural-language sentence matched by a template)
.venv/bin/python -m arthaquant.cli compile $'universe: AAPL, MSFT\nsignal: ret(close, 20)\nlong: ret(close, 20) > 0\nsize: equal\nrebalance: weekly'
.venv/bin/python -m arthaquant.cli compile "buy when 20-day return is above its 1-year z-score of 1, flat in crisis regime"

# P2: Overfit Jail; defaults: --family cli --as-of 2022-01-02T00:00:00+00:00
#     --n-probes 8 --n-boot 500
.venv/bin/python -m arthaquant.cli jail $'universe: AAPL, MSFT\nsignal: ret(close, 1)\nlong: ret(close, 1) < 0\nshort: ret(close, 1) > 0\nsize: equal\nrebalance: daily'

# P3: war-game scenarios or reverse stress (default book AAPL, MSFT, RELIANCE.NS, SPY, BTC-USD;
#     weights accepts hrp, equal, or TICKER:weight,...; default as-of 2022-01-02, horizon 20, n-paths 2000)
.venv/bin/python -m arthaquant.cli wargame --weights hrp --aum 1e7
.venv/bin/python -m arthaquant.cli wargame --killer --loss 0.15
.venv/bin/python -m arthaquant.cli wargame --weights "AAPL:0.5,MSFT:0.5" --horizon 10 --n-paths 1000 --seed 42 --as-of 2020-02-14T23:59:00+00:00

# P4: information-clock spillover (default tickers ^NSEI,^GSPC,BTC-USD, window 120)
.venv/bin/python -m arthaquant.cli contagion --window 120
.venv/bin/python -m arthaquant.cli contagion --tickers "^NSEI,^GSPC,BTC-USD" --window 60

# P5: IC debate (default mode debate, ticker BTC-USD, as-of 2020-03-11T21:00:00+00:00, horizon 20)
.venv/bin/python -m arthaquant.cli ic --ticker BTC-USD --as-of 2020-03-11T21:00:00+00:00
.venv/bin/python -m arthaquant.cli ic backfill --start 2020-01-03 --end 2020-02-07 --tickers BTC-USD
.venv/bin/python -m arthaquant.cli ic calibration

# P6: governed paper book
.venv/bin/python -m arthaquant.cli paper status
.venv/bin/python -m arthaquant.cli paper propose --kind promotion --components @components.json
.venv/bin/python -m arthaquant.cli paper approve <receipt_hash> --confirm <receipt_hash> --approver pm
.venv/bin/python -m arthaquant.cli paper rebalance --receipt-hash <receipt_hash> --as-of 2020-03-10T21:00:00+00:00
.venv/bin/python -m arthaquant.cli paper tick --as-of 2020-03-11T21:00:00+00:00

# demos (auto-ingest fixtures if data/pit.duckdb is missing)
.venv/bin/python scripts/demo_w1.py
.venv/bin/python scripts/demo_w2.py
.venv/bin/python scripts/demo_w3.py
.venv/bin/python scripts/demo_w4.py
# equivalent via CLI: .venv/bin/python -m arthaquant.cli demo w1|w2|w3|w4
```

`paper propose --components` accepts inline JSON, a path, or `@path`; the JSON must
validate as `ReceiptComponents` (git SHA, snapshot hash, AST hash, cert hash, trial ID,
gate values, Agenteval SHA/pass flag, war-game survival, optional target weights and
kill rules). `paper rebalance` without an `APPROVED` receipt, or with dirty/mismatched
git state, fails with `PolicyViolation`. `ic backfill` runs every Friday between
`--start` and `--end`; without dates it covers the available fixture bars. The
`--weekly` flag exists in `ic --help` but the backfill mode is already weekly; it has no
extra effect. `ic calibration` is empty until predictions have been backfilled and
resolved.

## FastAPI and Cockpit

```bash
.venv/bin/python -m uvicorn arthaquant.api.app:create_app --factory --port 8000
```

Open `http://localhost:8000/cockpit` in a browser (served as `/cockpit/`, a static
directory mount from `cockpit/`). API docs are at `http://localhost:8000/docs`; health
and readiness are at `http://localhost:8000/health`. The server needs `data/pit.duckdb`
for v4 routes and `data/arthaquant.duckdb` for v1 routes (v1 returns 503 if the
warehouse is missing).

### v4 REST endpoints

| Method | Path | Notes |
|---|---|---|
| GET | `/api/v4/pit/snapshot` | `as_of` query -> as-of, snapshot hash, row counts, quality mix |
| GET | `/api/v4/pit/revisions` | `series`, `obs_date`, optional `as_of` -> every macro vintage |
| POST | `/api/v4/leakage/audit` | `{builtin \| dsl_text, as_of_end, n_probes, seed}` -> certificate + cert hash |
| POST | `/api/v4/dsl/compile` | `{text}` -> DSL, AST, SQL, AST hash; 422 with position on parse error |
| POST | `/api/v4/jail/evaluate` | `{text, family?, as_of?, n_probes?, n_boot?}` -> TrialReport |
| GET | `/api/v4/jail/trials` | optional `family` -> trials, family count, global count |
| POST | `/api/v4/wargame/run` | weights, scenarios, AUM, horizon, n_paths, seed, as_of -> scenarios, heatmap, hedge, killer |
| GET/POST | `/api/v4/wargame/killer` | loss, as_of, optional weights JSON -> calm and crisis killer vectors |
| POST | `/api/v4/wargame/hedge` | weights, alpha, budget, as_of -> CVaR before/after and hedge weights |
| GET | `/api/v4/contagion/spillover` | window (10-500), as_of, tickers -> matrix, total/TO/FROM/NET, rolling |
| POST | `/api/v4/ic/debate` | `{ticker, as_of?, horizon_days?, persist?}` -> claims, graph, pooled probability, weights, calibration |
| GET | `/api/v4/ic/calibration` | optional `as_of` -> leaderboard and per-agent calibration |
| POST | `/api/v4/ic/backfill` | start, end, tickers, horizon_days -> number of debates |
| POST | `/api/v4/governance/propose` (alias `/paper/propose`) | kind + components -> receipt hash, `PROPOSED` |
| POST | `/api/v4/governance/approve` (alias `/paper/approve`) | receipt_hash, approver, confirm -> `APPROVED`; 409 on mismatch |
| GET | `/api/v4/governance/receipts` | all receipts |
| GET | `/api/v4/governance/receipt/{receipt_hash}` | one receipt; 404 unknown |
| POST | `/api/v4/paper/rebalance` | receipt_hash, optional as_of/weights -> orders + book; 409 on PolicyViolation |
| POST | `/api/v4/paper/tick` | as_of -> fills, NAV, kill events + book |
| GET | `/api/v4/paper/book` (alias `/paper/status`) | book status, NAV, positions, orders, kill events, receipts, NAV series |
| WS | `/ws/cockpit` | `scrub`, `run_audit`, `run_jail`, `run_killer`, `run_wargame`, `run_contagion`, `run_ic`, `run_paper` |

### v3 REST endpoints

| Method | Path | Notes |
|---|---|---|
| GET | `/health` | readiness, version, last pipeline run, asset count, eval summary, Kronos, chain status |
| GET | `/api/v1/universe` | `asset_class?` -> tickers with exchange/currency |
| GET | `/api/v1/quant/backtest` | `ticker=PORTFOLIO`, optional `asset_class` |
| GET | `/api/v1/quant/cpcv` | CPCV/PBO/DSR and adjusted p-values |
| GET | `/api/v1/portfolio/weights` | `method=hrp|risk_parity|turnover_penalized`, `asset_class?` |
| GET | `/api/v1/models/forecasts` | legacy forecasts + validation, optional `asset_class` |
| GET | `/api/v1/models/quantile` | `ticker?`, `model?` -> `QuantileForecast` list |
| GET | `/api/v1/models/benchmark` | model benchmark table |
| GET | `/api/v1/market/correlation` | `freq=W-FRI` -> latest pair correlations |
| POST | `/api/v1/research/agent` | equity-only filing research; crypto ticker returns 422 |
| GET | `/api/v1/governance/drift` | `alerts_only=true` drift rows |
| GET | `/api/v1/governance/provenance/{decision_id}` | decision provenance + `chain_ok`; 404 unknown |
| GET | `/api/v1/experiments` | `kind?`, `limit<=500` -> experiment runs |
| GET | `/api/v1/experiments/{run_id}` | one run; 404 unknown |
| POST | `/api/v1/rag/query` | hybrid retrieval, grounded answer, citations, audit append |
| GET | `/api/v1/evals/summary` | AgentEval aggregate scores and drift vs baseline |
| GET | `/api/v1/governance/audit` | hash-chain validity and recent audit events |

GET endpoints read DuckDB/SQLite only and return 503 when the warehouse is missing.
Research-agent filing questions are equity-only (422 for crypto tickers).

## Docker

```bash
docker compose up --build
```

- API and Cockpit: http://localhost:8000 (`/health`, `/docs`, `/cockpit/`)
- Legacy Streamlit UI: `docker compose --profile legacy up`, then http://localhost:8501
- `./data` is mounted into the container at `/app/data`; `./cockpit` is mounted
  read-only at `/app/cockpit`; `model-cache` is a named volume at `/models`.
- The image does not copy `tests/fixtures/pit/`, so create `data/pit.duckdb` on the host
  with `ingest --fixtures` before starting the container if you want v4 routes. The
  mounted `data/` directory supplies both `arthaquant.duckdb` and `pit.duckdb`.

One-time Kronos weights (the only network-touching Kronos path):

```bash
docker compose run --rm -e HF_HUB_OFFLINE=0 api python scripts/fetch_kronos.py
```

Refresh from the container:

```bash
docker compose run --rm api python -m arthaquant.refresh --once --job daily
```

## Refresh jobs (no daemon, v3)

`refresh.py` takes an atomic lockfile (`O_CREAT | O_EXCL`), exits `2` if another refresh
is running, `1` on failure and `0` on success.

```bash
# daily: fetch ALL_TICKERS, run pipeline (no Kronos), run scripts/eval_gate.py
.venv/bin/python -m arthaquant.refresh --once --job daily

# weekly: force-refresh prices, run pipeline with Kronos when its offline cache is present
.venv/bin/python -m arthaquant.refresh --once --job weekly

# optional custom data directory
.venv/bin/python -m arthaquant.refresh --once --job daily --data-dir /path/to/data
```

Cron (UTC; daily 01:30 UTC after NASDAQ close and the 00:00 UTC crypto bar, weekly Sunday
03:00 UTC):

```cron
30 1 * * * cd /path/to/arthaquant && .venv/bin/python -m arthaquant.refresh --once --job daily >> data/refresh.log 2>&1
0 3 * * 0 cd /path/to/arthaquant && .venv/bin/python -m arthaquant.refresh --once --job weekly >> data/refresh.log 2>&1
```

Windows Task Scheduler equivalents:

```powershell
schtasks /Create /SC DAILY /ST 01:30 /TN "ArthaQuant Daily" /TR "C:\path\to\arthaquant\.venv\Scripts\python.exe -m arthaquant.refresh --once --job daily"
schtasks /Create /SC WEEKLY /D SUN /ST 03:00 /TN "ArthaQuant Weekly" /TR "C:\path\to\arthaquant\.venv\Scripts\python.exe -m arthaquant.refresh --once --job weekly"
```

## Live deployment (v3)

- **API (Render):** deploy `render.yaml` as a Blueprint (free Docker web service, health
  check `/health`).
- **UI (Streamlit Community Cloud):** point at `ui/streamlit_app.py` with
  `ui/requirements.txt` and `.streamlit/config.toml`; set the `API_URL` secret to the
  Render URL.
- **Portfolio hub:** `nishant-tyagi-six.vercel.app` polls `GET /health` cross-origin.
  CORS is open for GET/POST/OPTIONS, and `/health` reports `version`, `last_pipeline_run`,
  `asset_count` and `eval_summary` alongside readiness flags and table counts.

## Warehouse and marts

`data/arthaquant.duckdb` contains the legacy tables (`quant_metrics`, `backtest_daily`,
`regimes_vol`, `model_metrics`, `model_forecasts`, `filing_signals`,
`agent_eval_configs`, `agent_eval_cases`, `agent_eval_meta`, `audit_events`) and the
v3 fact tables (`fact_portfolio_weights`, `fact_cpcv_summary`,
`fact_quantile_forecasts`, `fact_model_benchmark`, `fact_cross_asset_corr`,
`fact_drift`, `fact_experiments`).

`data/bi_marts/` and [SCHEMA.md](data/bi_marts/SCHEMA.md) define 17 mart CSVs: the seven
legacy tables (frozen headers/order), seven v3 additions and three v4 mart schemas
(`fact_jail_trials`, `fact_wargame`, `fact_ic_calibration`). Crypto rows appear in
`dim_ticker` (`asset_class=crypto`, `exchange=CRYPTO`, `currency=USD`,
`sector=Digital Assets`), `dim_date`, `fact_regimes_vol`, `fact_model_forecasts` and
`fact_backtest_daily`; `fact_rag_evals` remains equity-only. The current v3 pipeline
does not pass data for the three v4 mart frames to `build_marts`, so those CSVs are
written empty when the exporter runs unless populated programmatically; the committed
`data/bi_marts/` contains the 14 v3 CSVs.

The pipeline writes the DuckDB file atomically (`*.tmp` then `os.replace`, with retries
for Windows file locks). `bi/build_pbip.py` builds a typed semantic model with
relationships and adds a page-level `dim_ticker[asset_class] = "equity"` filter to the
four existing report pages.

## Tests and evals

Run the full checks from the repository root:

```bash
.venv/bin/python -m ruff check .
.venv/bin/python -m mypy arthaquant
.venv/bin/python -m pytest -q tests/v4
.venv/bin/python -m pytest -q tests --ignore=tests/v4
```

Verified on this machine at commit `b789359` (2026-12-31):

- `ruff check .` -> All checks passed!
- `mypy arthaquant` -> Success: no issues found in 98 source files
- `pytest -q tests/v4` -> 112 passed
- `pytest -q tests --ignore=tests/v4` -> 145 passed, 1 skipped (Kronos model cache not
  present)
- Total: 257 passed, 1 skipped.

The v4 tests use `tests/fixtures/pit/*.parquet` (a real 2020-2021 slice plus a 2008
index slice) and an autouse fixture in `tests/v4/conftest.py` that blocks
`socket.socket.connect`, so they run offline. Tests load fixtures into a temporary
`pit.duckdb`, `v4.sqlite` and `audit_ledger.sqlite`; they do not modify the committed
`data/` files.

### AgentEval gate

```bash
.venv/bin/python scripts/eval_gate.py
.venv/bin/python scripts/eval_gate.py --skip-agenteval-cli
.venv/bin/python scripts/eval_gate.py --min-faithfulness 0.85 --min-grounding 0.90 --min-citation-precision 0.85
```

Real result on this machine at commit `b789359`:

```text
ArthaQuant AgentEval gate
  faithfulness: 1.0000 >= 0.8500 PASS
  numerical_grounding_accuracy: 1.0000 >= 0.9000 PASS
  citation_precision: 1.0000 >= 0.8500 PASS
agenteval CLI check: PASS
gate: PASS
```

The gate runs the in-process `arthaquant/evals/suite.py` `AgentEval` suite (12 real
filing cases × 2 configs, `hybrid-strict-v1` and `hybrid-loose-v2`) and sets
`ARTHA_RAG_BACKEND=cited` if it is unset. The default hybrid retriever reports
different aggregates in `data/evals/agent_eval_report.md` (for example citation
precision 0.5833 for `hybrid-strict-v1`); the gate's cited backend reports 1.0000.

`evals/agenteval/cases.yaml` contains 12 YAML cases of two kinds:

- 6 filing RAG smoke cases (`tags: [smoke, grounding, citation]`), run by the
  `arthaquant_rag` adapter; all 6 pass in the CLI check (`--tag smoke`), matching the 6
  case results in `evals/agenteval/baseline.json`.
- 6 v4 IC verifier/narrator contract cases (`tags: [ic, ic_verifier, verifier]` or
  `narrator`) for `uncited`, SQL hash tamper, number-not-in-result, future doc span,
  valid SQL evidence and narrator-number dropping. The `arthaquant_rag` adapter does
  not expose a `verify_claim` tool, so running all 12 YAML cases through the generic
  adapter fails those 6; the verifier and narrator contracts themselves are exercised
  by `tests/v4/test_ic.py` and `tests/v4/test_calibration.py`.

## v3 architecture notes

- `arthaquant/data/market.py` fetches cached equity and crypto prices (`TICKERS` +
  `CRYPTO_TICKERS`), dropping partial bars.
- `arthaquant/pipeline.py` runs quant, regimes/vol, PatchTST, the model ensemble,
  equity-only filings/RAG/evals, CPCV/portfolio weights, cross-asset correlation, drift
  monitoring and decision provenance, then writes the warehouse and marts.
- `arthaquant/governance/ledger.py` is an append-only SHA-256 hash-chained SQLite
  ledger. Pipeline runs append; they never delete the chain.
- `arthaquant/refresh.py` is a single-shot scheduler entry point (`--once --job
  daily|weekly`).
- `arthaquant/api/app.py` is a typed FastAPI service over DuckDB/SQLite plus the v4
  router and `/cockpit` static mount.
- `arthaquant/bi_export/exporter.py` writes the Power BI star-schema CSVs and
  `SCHEMA.md`.
- `ui/streamlit_app.py` is a thin Streamlit client (httpx only, never imports
  `arthaquant`).

Kronos is an optional offline benchmark; its model cache is not present in this
workspace, so the one Kronos-related test is reported as skipped.
