# ShastraLab v4 — Architecture & Implementation Spec

**Codename:** *"Every pixel has a receipt."*
**Basis:** I read the actual v3 code (`ba04fa6`) before writing this. Every v4 module reuses v3 primitives where they exist: `quant/cpcv.py::cpcv_splits/_pbo`, `quant/stats.py::deflated_sharpe_ratio/_bootstrap_indices`, `quant/regimes.py::filtered_probs`, `rag/agent.py::_validate_readonly_sql`, `rag/grounding.py::verify_claims`, `governance/ledger.py::AuditLedger`, `governance/monitoring.py::population_stability_index`, `data/feature_store.py::_frame_hash`.

> [!IMPORTANT]
> **The one idea everything hangs on:** in v4, every number is a pure function of `(as_of, snapshot_hash, artifact_hash)`. Time travel is not a feature bolted on top. It is the foundation that the IC calibration, the Overfit Jail, the war-game and the governance receipts all depend on. If you build Wave 1 badly, nothing after it can be trusted. So Wave 1 is where the rigor goes.

> [!NOTE]
> **Implementation status (as built at commit `b789359`).** This file is the original
> design spec; the current README is the operational guide. Differences between this
> design and the built code:
>
> - CLI ingestion supports `ingest --fixtures` only (the committed real 2020-2021 slice
>   plus the 2008 index slice). Online ingest helpers with injectable `fetch` exist for
>   market/EDGAR/FRED, but no CLI command calls them. `pit_universe` and `pit_artifacts`
>   exist in the schema and are not populated by fixture ingest.
> - `pit/leakage.py` reports five probe families (`truncation`, `future_scale`,
>   `future_shuffle`, `future_nan`, `execution_timing`) and a separate
>   `canary_detected` flag. `naive_adjclose_momentum` is a scale-sensitive price-level
>   momentum on `close_tr` (it catches the split-vintage scale change); it does not read
>   `adj_close_reference.parquet`. `revision_flips` counts macro observations whose
>   latest vintage differs from the first; it does not recompute position sign flips.
> - DSL: `spillover()` is implemented with a causal rolling DY panel;
>   `regime_prob` uses a causal rolling regime proxy table (`crisis`, `calm`, `normal`),
>   not a snapshot-refit HMM. `assert_causal_sql`'s allowlist also includes `SQRT` and
>   `IN`. The optional `SHASTRALAB_LLM_URL` NL path is tried only when no deterministic
>   template keyword matches.
> - War-game: six scenarios are calibrated at runtime with labelled fallback proxies
>   when a window is absent. The CLI runs scenarios or the killer shock; the CVaR hedge
>   is exposed through `/api/v4/wargame/hedge`, the Cockpit payload and `demo_w3.py`.
> - IC: the agent names are `Bull`, `ForensicShortSeller`, `RegimeTail`, `Skeptic`.
>   The optional narrator is a separate callable sandboxed by `verify_claims`; it is not
>   part of the CLI/API decision path and no LLM is configured by default. Calibration
>   is empty until `ic backfill` resolves predictions. `evals/agenteval/cases.yaml`
>   contains the 6 filing RAG smoke cases, and `evals/agenteval/v4_ic_cases.yaml`
>   contains the 6 IC verifier/narrator contract cases; the generic RAG adapter
>   exercises the 6 smoke cases, while the IC contracts are covered by
>   `tests/v4/test_ic.py` and `tests/v4/test_calibration.py`.
> - Paper: `approve_exact` requires `confirm == receipt_hash` and re-verifies a clean
>   git tree, HEAD == receipt `git_sha`, certificate row/body hash/verdict, trial row
>   and gate values, and snapshot hash recomputation; `agenteval_passed` must be true.
>   `agenteval_report_sha256` is stored but not re-hashed against a file on disk.
>   Kill-switches implemented are drawdown, CUSUM alpha decay and staleness; PSI and
>   spillover de-gross rules from the design are not implemented.
> - API names follow `shastralab/api/v4*.py` and `README.md`; the Cockpit time scrubber
>   covers 2020-01-01 to 2021-12-31 and its WebSocket message types are `scrub`,
>   `run_audit`, `run_jail`, `run_killer`, `run_wargame`, `run_contagion`, `run_ic`,
>   `run_paper`. The three v4 BI mart schemas are defined in the exporter but the v3
>   pipeline does not populate them yet.
> - Verified counts at `b789359`: `pytest tests/v4` -> 112 passed; `pytest tests
>   --ignore=tests/v4` -> 145 passed, 1 skipped (Kronos cache absent); `ruff` and `mypy`
>   clean; `scripts/eval_gate.py` -> PASS.

---

## 0. Ruthless edits to your proposed pillars

| Your idea | Verdict | The change that makes it rare |
|---|---|---|
| PIT time-travel + leakage prover | **Keep, harden** | Future bytes are **physically absent** from the snapshot process (copied into memory, then `DETACH`), not just filtered out with `WHERE`. The auditor compares the *fast vectorized* path against the *frozen snapshot* path and includes a **positive-control canary**: a certificate only counts if the auditor also catches a leak planted on purpose. Model artifacts carry `trained_through`, which generalizes v3's `KRONOS_CUTOFF`. |
| Multi-agent IC + Brier | **Keep, invert the LLM's role** | Agents are **deterministic evidence models**, and the LLM is only an optional narrator. That is the only way to get **real** Brier scores now: run the IC weekly across about 3+ years of frozen snapshots (backfill through time travel). An LLM-driven IC would need years of live data before its calibration meant anything, and it can't be replayed reproducibly. |
| Shock war-game | **Keep, add the killer feature** | A **closed-form reverse stress test**: the *most plausible* shock vector (smallest Mahalanobis distance) that produces loss L. That literally answers "What kills this book?". Crisis scenarios are **calibrated from real crisis windows** at runtime, never typed in by hand. Add an AUM slider so the square-root impact law shows the point where capacity kills the book. |
| NL→DSL + Overfit Jail | **Keep, make look-ahead unrepresentable** | The DSL compiles to **DuckDB SQL with causal-only window frames** (`PRECEDING`/`CURRENT ROW`, plus `ASOF JOIN` on `known_at`). A negative lag can't be parsed. A **global trial registry** feeds DSR's `n_trials` honestly, and White's Reality Check runs across the whole hypothesis family. |
| Contagion + paper governance | **Keep, fix the timezone trap** | Lead-lag is computed on an **information clock** (exchange close `known_at`), not on calendar dates. Most public repos align NSE and US by date, which leaks US(t) into NSE(t). Diebold–Yilmaz generalized FEVD spillover. Promotions use **approve-exact receipts**: approval binds to exact bytes. |
| Cockpit UI | **Vanilla ES modules + ECharts + FastAPI WebSocket, no build step** | React/Next.js adds Node, a bundler and roughly 300 transitive packages for a single-user local cockpit, and DeepSeek makes more mistakes in JSX state management than in small DOM modules. HTMX alone can't do 60 fps scrubbing. ECharts covers graph, heatmap, line and calendar charts in one vendored file. |

**Cut on purpose:** more indicators, more tickers for their own sake, a news chatbot, auth, extending PatchTST/Kronos, Streamlit polish (Streamlit is frozen as `v3 legacy`), Power BI changes beyond exporting 3 new marts.

---

## 1. The "100x Differentiation" Thesis — six pillars

### P1. Bi-Temporal Time Machine + Leakage Prover
Every fact is stored as `(event_time, known_at, value, pit_quality)`. `freeze(T)` builds an in-memory DuckDB containing only the latest vintage of each fact with `known_at ≤ T`, then detaches the raw store. Signals, the RAG index, regimes, agents and the war-game all run against that connection. The Leakage Auditor runs 5 probe families (truncation equivalence, future poisoning, revision honesty, execution timing, canary). It writes a hash-chained **Zero-Leakage Certificate** into the existing `AuditLedger`.
**Why a PM remembers it:** it is the first public repo that *proves* a backtest didn't read the future, and it shows the *exact byte* when one did. It also exposes the yfinance `Adj Close` trap: adjusted prices bake in splits and dividends that happen *later*.

### P2. Causal-by-Grammar Strategy Compiler + Overfit Jail
Plain English goes through deterministic templates (optional LLM) to a typed DSL, then a Pydantic AST, then **DuckDB SQL** made only of backward-looking windows and `ASOF JOIN`s. Then 8 gates run: leakage cert, sample, CPCV, PBO, DSR(global n_trials), White's RC, 3× cost stress, parameter fragility. The output is either **PROMOTED** or **JAILED**, with an autopsy that names the primary cause of death.
**Why:** look-ahead isn't caught here, it's *unrepresentable*. And the system remembers every hypothesis you ever tried, so you can't p-hack it.

### P3. "What Kills This Book?" War-Game
Regime-switching multivariate-t Monte Carlo, using the HMM transition matrix and Ledoit-Wolf per-regime covariances, all PIT. Shock overlays are calibrated from real windows (GFC 2008 index data, COVID 2020 including BTC's 12-Mar-2020 drop, a +100 bp shock through PIT rate betas, correlation snapping to 0.9, a BTC weekend gap, a US→India open-gap spillover). It adds square-root-law liquidation, survival probability with Wilson CI, Euler CVaR attribution, the **closed-form reverse stress test**, and a **Rockafellar–Uryasev CVaR-optimal hedge** solved as an LP.
**Why:** one button returns the single most plausible scenario that breaches your loss limit, its odds, and the cheapest hedge.

### P4. Information-Clock Contagion Radar
Asynchronous close alignment across NSE (10:00 UTC), US (20:00/21:00 UTC, DST-aware) and 24/7 crypto (sampled at both closes). Rolling Diebold–Yilmaz total, directional and net spillover from a generalized FEVD (implemented directly, because statsmodels' `fevd` is Cholesky-ordered). Spillover regime feeds the war-game and the kill-switch.
**Why:** India + US + crypto lead-lag done *correctly across timezones* is very rare in open source.

### P5. Calibrated Adversarial Investment Committee
Four deterministic agents: Bull (momentum/growth), Forensic Short-Seller (accruals, receivables vs revenue, red-flag spans in filings), Regime/Tail Officer (HMM crisis prob, GARCH percentile, spillover, VIX/India VIX), and Quant Skeptic (climatology base rate plus attacks on weak-t evidence). Every claim cites either a **SQL evidence hash** that gets re-executed on the same snapshot, or a **doc span** (`chunk_id`, char offsets, sha256) whose chunk was `known_at ≤ T`. Uncited or non-reproducing claims are rejected. Aggregation is a log opinion pool with **Hedge (multiplicative weights)** weights, learned only from outcomes resolved before T. Brier, Murphy decomposition, ECE and Brier Skill Score are measured against the Skeptic.
**Why:** a multi-agent LLM debate where hallucination can't change the decision, and where every agent's track record is real.

### P6. Governed Paper Book + Cockpit
A paper portfolio that fills at the next session open from PIT bars. Kill-switches: drawdown, CUSUM alpha decay, PSI drift, staleness, spillover de-gross. **Approve-exact receipts** bind git SHA + clean tree + snapshot hash + leakage cert + jail report + agenteval pass + DSR/PBO + target weights hash. The cockpit is one dark terminal page: time-travel scrubber with "∅ not yet known" hatching and revision ghosts, live IC argument graph with clickable citations, war-game heatmap, jail autopsy cards, receipt chain.

---

## 2. System Architecture

```mermaid
flowchart LR
  subgraph SRC["Free sources (network only in ingest)"]
    YF["yfinance raw OHLCV + actions"]
    BN["Binance public klines"]
    ED["SEC EDGAR submissions + companyfacts"]
    FR["FRED / ALFRED vintages"]
    FX["tests/fixtures (real 2020-2021 slice)"]
  end
  subgraph PIT["P1 · pit/ (data/pit.duckdb, append-only)"]
    ING["ingest_*.py"] --> RAW[("pit_bars · pit_actions · pit_fund · pit_macro · pit_docs · pit_universe · ingest_log")]
    RAW --> FRZ["freeze(T): copy known_at ≤ T → in-mem DuckDB → DETACH raw"]
    FRZ --> SNAP(["Snapshot(as_of, con, hash)"])
  end
  SRC --> ING
  SNAP --> Q["v3 quant/models (regimes, GARCH, backtest) run inside snapshot"]
  SNAP --> DSL["P2 · dsl/ → causal SQL"]
  DSL --> JAIL["P2 · jail/ 8 gates"]
  SNAP --> LEAK["P1 · pit/leakage.py"]
  LEAK --> JAIL
  SNAP --> CON["P4 · contagion/"]
  SNAP --> WAR["P3 · wargame/"]
  CON --> WAR
  SNAP --> IC["P5 · ic/ agents → verifier → debate → pool"]
  Q --> IC
  IC --> CAL[("ic_predictions / calibration")]
  CAL --> IC
  JAIL --> GOV["P6 · paper/receipts.py approve-exact"]
  WAR --> GOV
  IC --> GOV
  GOV --> LED[("v3 AuditLedger SHA-256 chain")]
  GOV --> BOOK["paper/book.py + killswitch.py"]
  BOOK --> LED
  subgraph UI["P6 · cockpit/ (static, no build)"]
    WS["FastAPI /api/v4 + /ws/cockpit"]
  end
  SNAP & JAIL & WAR & IC & CON & BOOK & LED --> WS
```

**Data flow for one cockpit scrub (`as_of = 2020-03-11T21:00Z`):**
```
browser ──ws {"type":"scrub","as_of":...}──▶ api/v4.py (debounce 150 ms)
  └─ pit.snapshot.cached_freeze(date) ─▶ Snapshot{hash:3f9a…}
       ├─ pit.store.revision_diff(...)          → time-travel panel (known vs later-revised)
       ├─ contagion.spillover.rolling_dy(snap)  → contagion panel
       ├─ ic.debate.run(snap, ticker)           → IC graph (claims, verified flags, pooled p)
       ├─ wargame.reverse.killer_shock(snap, w) → war-game panel
       └─ header {as_of, snapshot_hash, cert_status}
◀── ws {"type":"panel","panel":"...","as_of":...,"snapshot_hash":...,"data":{...}} × N
```
Every panel message carries `snapshot_hash`. The UI throws away any message whose hash doesn't match the header. That removes race conditions while scrubbing.

---

## 3. Repository Layout & Module Contracts

### 3.1 Global rules for DeepSeek (paste into `AGENTS.md` under a new `## v4 rules` heading)
1. **New deps allowed: `websockets` only** (for uvicorn WS). ECharts 5.5.1 is vendored as one file with its sha256 recorded in `cockpit/vendor/SHA256SUMS`. Nothing else.
2. Files ≤ 250 lines. Functions ≤ 50 lines. Classes are allowed **only** as Pydantic models, `@dataclass(frozen=True)` records, or `Protocol`s. No managers, factories, registries-of-registries, or base classes.
3. Every public function is fully typed. `mypy shastralab` and `ruff check .` must stay clean. Use `pd.DataFrame` column contracts in docstrings (`columns: ts, ticker, value`).
4. **No network in tests.** `tests/v4/conftest.py` installs an autouse fixture that makes `socket.socket.connect` raise. Ingest functions take an injectable `fetch: Callable[[str], bytes]`.
5. Only `pit/snapshot.py` touches `data/pit.duckdb` for reads. Every analytic function takes `snap: Snapshot` as its first argument. That is how we enforce PIT.
6. Never print or invent a metric. Demo scripts print computed values only.
7. Time: always `datetime` in UTC with tzinfo. A naive datetime is a `ValueError`.
8. Hashing: `canonical_json(obj) = json.dumps(obj, sort_keys=True, separators=(",",":"), default=str)`. Floats are rounded to 10 significant digits before hashing. Frames are hashed with v3 `_frame_hash`.
9. Tests run on `tests/fixtures/pit/*.parquet` (real data slice). v4 test suite budget: **≤ 60 s** total on a laptop.

### 3.2 File tree (new = ✚, edited = ✎)

| Path | LOC budget | Responsibility |
|---|---|---|
| ✎ `shastralab/config.py` | +25 | `PIT_PATH`, `V4_DB_PATH`, `SESSION_CLOSE`, `INDEX_SERIES`, `FRED_SERIES`, jail thresholds |
| ✚ `shastralab/hashing.py` | 40 | `canonical_json`, `sha256_json`, `round_sig` |
| ✚ `shastralab/cli.py` | 120 | argparse: `ingest`, `freeze`, `audit`, `compile`, `jail`, `wargame`, `ic`, `paper`, `demo w1..w4` |
| **P1** ✚ `shastralab/pit/schema.sql` | 90 | DDL (below) |
| ✚ `shastralab/pit/calendar.py` | 80 | `known_at_for_bar`, `next_session_open`, DST-aware via `zoneinfo` |
| ✚ `shastralab/pit/store.py` | 160 | `init_store`, `append_rows` (append-only, ingest_log), `revision_diff` |
| ✚ `shastralab/pit/ingest_market.py` | 150 | yfinance raw close + actions, Binance klines → `pit_bars`, `pit_actions` |
| ✚ `shastralab/pit/ingest_edgar.py` | 150 | submissions (acceptanceDateTime) + companyfacts (`filed`) → `pit_fund`, `pit_docs` |
| ✚ `shastralab/pit/ingest_macro.py` | 110 | FRED API vintages (free key, optional) or fredgraph CSV + lag table → `pit_macro` |
| ✚ `shastralab/pit/snapshot.py` | 180 | `freeze`, `cached_freeze`, `bars_tr`, `snapshot_hash`, `retriever` |
| ✚ `shastralab/pit/leakage.py` | 220 | probes, canary, `audit`, `Certificate` |
| ✚ `shastralab/pit/artifacts.py` | 60 | `ModelArtifact(trained_through)`, `assert_usable(artifact, snap)` |
| **P2** ✚ `shastralab/dsl/GRAMMAR.md` | — | EBNF + op table (source of truth for parser & NL templates) |
| ✚ `shastralab/dsl/ast.py` | 120 | Pydantic discriminated-union nodes |
| ✚ `shastralab/dsl/parser.py` | 220 | recursive-descent text→AST, `ParseError(pos, msg)`, `unparse` |
| ✚ `shastralab/dsl/ops.py` | 140 | `OPS: dict[str, OpSpec]` (arity, types, SQL template) |
| ✚ `shastralab/dsl/compile_sql.py` | 200 | AST→CTE-chain SQL, positions, `run_strategy(snap, ast)` |
| ✚ `shastralab/dsl/nl.py` | 150 | 12 regex templates + optional LLM JSON (`SHASTRALAB_LLM_URL`) |
| ✚ `shastralab/jail/registry.py` | 120 | `trials` table, `n_trials(family)`, store OOS returns parquet |
| ✚ `shastralab/jail/reality_check.py` | 90 | White RC + Hansen SPA (stationary bootstrap) |
| ✚ `shastralab/jail/gates.py` | 200 | `G0..G7` pure functions → `GateResult` |
| ✚ `shastralab/jail/autopsy.py` | 100 | primary cause ranking, markdown/JSON autopsy |
| **P3** ✚ `shastralab/wargame/linalg.py` | 80 | `nearest_psd` (Higham), `blend_corr`, `safe_cholesky` |
| ✚ `shastralab/wargame/scenarios.py` | 180 | `Scenario` record + `calibrate_*` from real windows |
| ✚ `shastralab/wargame/montecarlo.py` | 200 | regime-switching mvt paths, NAV, survival |
| ✚ `shastralab/wargame/liquidity.py` | 80 | square-root impact, liquidation schedule |
| ✚ `shastralab/wargame/reverse.py` | 70 | closed-form killer shock |
| ✚ `shastralab/wargame/hedge.py` | 120 | CVaR LP (scipy HiGHS), BS put proxy |
| **P4** ✚ `shastralab/contagion/align.py` | 120 | information-clock returns |
| ✚ `shastralab/contagion/spillover.py` | 140 | GFEVD, DY indices, rolling |
| **P5** ✚ `shastralab/ic/claims.py` | 80 | `Evidence`, `Claim`, `DebateResult` schemas |
| ✚ `shastralab/ic/evidence.py` | 120 | `sql_evidence(snap, sql)`, `span_evidence(snap, chunk_id, start, end)` |
| ✚ `shastralab/ic/agents.py` | 240 | 4 agents as functions `(snap, ticker, ctx) -> AgentView` |
| ✚ `shastralab/ic/verifier.py` | 120 | `verify(claim, snap) -> Verdict` |
| ✚ `shastralab/ic/debate.py` | 180 | rounds, attacks, log-pool, debate hash |
| ✚ `shastralab/ic/calibration.py` | 150 | Brier, Murphy, ECE, BSS, Hedge weights |
| ✚ `shastralab/ic/backfill.py` | 100 | weekly historical IC runs + resolution |
| ✚ `shastralab/ic/narrator.py` | 70 | optional LLM; output passes `verify_claims` or sentence dropped |
| **P6** ✚ `shastralab/paper/receipts.py` | 150 | `propose`, `approve_exact`, `verify_receipt` |
| ✚ `shastralab/paper/book.py` | 200 | `tick(as_of)`, pending orders, fills, NAV |
| ✚ `shastralab/paper/killswitch.py` | 110 | CUSUM, drawdown, PSI, staleness, spillover |
| ✚ `shastralab/api/v4.py` | 240 | `APIRouter(prefix="/api/v4")` + `/ws/cockpit` |
| ✎ `shastralab/api/app.py` | +4 | `app.include_router(v4.router)`; mount `cockpit/` at `/cockpit` |
| ✎ `shastralab/bi_export/exporter.py` | +40 | marts: `fact_jail_trials`, `fact_ic_calibration`, `fact_wargame` |
| ✚ `cockpit/index.html`, `style.css`, `app.js` | 80/150/150 | layout, WS client, hash-guarded state |
| ✚ `cockpit/panels/{timetravel,jail,wargame,contagion,ic_graph,receipts}.js` | ≤150 each | one ECharts panel per file, `export function render(el, data)` |
| ✚ `cockpit/vendor/echarts.min.js` + `SHA256SUMS` | — | pinned 5.5.1 |
| ✚ `scripts/build_fixtures.py` | 120 | one-time real-data fixture builder (network) |
| ✚ `scripts/demo_w{1..4}.py` | ≤80 each | 60-s wow demos (thin wrappers over `cli.py`) |
| ✚ `tests/v4/conftest.py` + `test_*.py` | — | per wave |
| ✚ `tests/fixtures/pit/*.parquet` | ≤3 MB | real slice 2020-01-01 → 2021-12-31 |
| ✎ `docker-compose.yml` | ~ | ui service → cockpit served by api; streamlit kept as `legacy` profile |

### 3.3 DuckDB PIT store — `data/pit.duckdb` (`pit/schema.sql`)

```sql
CREATE TABLE IF NOT EXISTS ingest_log (
  ingest_id VARCHAR PRIMARY KEY, source VARCHAR NOT NULL, started_at TIMESTAMPTZ NOT NULL,
  finished_at TIMESTAMPTZ, n_rows BIGINT, payload_sha256 VARCHAR NOT NULL);

-- Raw, UNADJUSTED bars. Never store yfinance Adj Close.
CREATE TABLE IF NOT EXISTS pit_bars (
  ticker VARCHAR NOT NULL, session_date DATE NOT NULL,
  event_time TIMESTAMPTZ NOT NULL,          -- bar close instant
  known_at TIMESTAMPTZ NOT NULL,            -- >= event_time (close + publish lag)
  open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE NOT NULL, volume DOUBLE,
  open_known_at TIMESTAMPTZ NOT NULL,       -- session open instant (for fills)
  source VARCHAR NOT NULL, pit_quality VARCHAR NOT NULL CHECK (pit_quality IN ('exact','vintage','lagged_proxy')),
  ingest_id VARCHAR NOT NULL, PRIMARY KEY (ticker, event_time, known_at));

CREATE TABLE IF NOT EXISTS pit_actions (      -- splits/dividends
  ticker VARCHAR NOT NULL, ex_date DATE NOT NULL, kind VARCHAR NOT NULL CHECK (kind IN ('split','dividend')),
  value DOUBLE NOT NULL, known_at TIMESTAMPTZ NOT NULL, source VARCHAR NOT NULL,
  pit_quality VARCHAR NOT NULL, ingest_id VARCHAR NOT NULL, PRIMARY KEY (ticker, ex_date, kind, known_at));

CREATE TABLE IF NOT EXISTS pit_fund (         -- XBRL facts, every (re)report is a row
  ticker VARCHAR NOT NULL, cik VARCHAR NOT NULL, concept VARCHAR NOT NULL, unit VARCHAR NOT NULL,
  period_start DATE, period_end DATE NOT NULL, fp VARCHAR, form VARCHAR NOT NULL, accession VARCHAR NOT NULL,
  value DOUBLE NOT NULL, event_time TIMESTAMPTZ NOT NULL,   -- period_end 23:59 ET
  known_at TIMESTAMPTZ NOT NULL,                             -- EDGAR acceptanceDateTime
  pit_quality VARCHAR NOT NULL, ingest_id VARCHAR NOT NULL,
  PRIMARY KEY (cik, concept, unit, period_end, accession));

CREATE TABLE IF NOT EXISTS pit_macro (
  series VARCHAR NOT NULL, obs_date DATE NOT NULL, value DOUBLE,
  event_time TIMESTAMPTZ NOT NULL, known_at TIMESTAMPTZ NOT NULL,  -- ALFRED realtime_start
  source VARCHAR NOT NULL, pit_quality VARCHAR NOT NULL, ingest_id VARCHAR NOT NULL,
  PRIMARY KEY (series, obs_date, known_at));

CREATE TABLE IF NOT EXISTS pit_docs (         -- RAG chunks with exact offsets
  chunk_id VARCHAR PRIMARY KEY, ticker VARCHAR NOT NULL, accession VARCHAR, section VARCHAR,
  url VARCHAR NOT NULL, text VARCHAR NOT NULL, text_sha256 VARCHAR NOT NULL,
  event_time TIMESTAMPTZ NOT NULL, known_at TIMESTAMPTZ NOT NULL,
  pit_quality VARCHAR NOT NULL, ingest_id VARCHAR NOT NULL);

CREATE TABLE IF NOT EXISTS pit_universe (
  ticker VARCHAR NOT NULL, added_known_at TIMESTAMPTZ NOT NULL, removed_known_at TIMESTAMPTZ,
  reason VARCHAR NOT NULL, PRIMARY KEY (ticker, added_known_at));

CREATE TABLE IF NOT EXISTS pit_artifacts (    -- trained models (HMM params, GARCH, PatchTST ckpt)
  artifact_id VARCHAR PRIMARY KEY, kind VARCHAR NOT NULL, trained_through TIMESTAMPTZ NOT NULL,
  params_sha256 VARCHAR NOT NULL, path VARCHAR NOT NULL, known_at TIMESTAMPTZ NOT NULL);
```

**`known_at` rules (`pit/calendar.py`), all UTC:**

| Source | `event_time` | `known_at` | quality |
|---|---|---|---|
| NSE bar | 15:30 Asia/Kolkata on session date | event_time + 15 min | exact |
| US bar | 16:00 America/New_York | event_time + 15 min | exact |
| Crypto daily (Binance) | kline `closeTime` (00:00 UTC next day) | closeTime + 1 min | exact |
| Index level (^NSEI, ^GSPC, ^VIX, ^INDIAVIX) | exchange close | +15 min | exact |
| EDGAR filing / XBRL fact | period end | `acceptanceDateTime` | exact |
| FRED with API key | obs_date | `realtime_start` 08:30 ET (or series release time) | vintage |
| FRED without key | obs_date | obs_date + `PUBLICATION_LAG[series]` (conservative, e.g. CPI 45 d) | lagged_proxy |
| yfinance actions | ex_date | ex_date 00:00 exchange tz (announcement date unknown, so conservative toward *later*) | lagged_proxy |
| Indian filings (curated v3 excerpts) | period end | filing date from source URL + 1 day | lagged_proxy |

The certificate reports the `pit_quality` mix. We never pretend a proxy is exact.

### 3.4 SQLite — `data/v4.sqlite` (governance-adjacent, small, transactional)

```sql
CREATE TABLE trials (trial_id TEXT PRIMARY KEY, family TEXT NOT NULL, dsl_text TEXT NOT NULL,
  ast_sha256 TEXT NOT NULL, snapshot_hash TEXT NOT NULL, cert_hash TEXT, created_at TEXT NOT NULL,
  metrics_json TEXT NOT NULL, verdict TEXT NOT NULL CHECK (verdict IN ('PROMOTED','JAILED')),
  autopsy_json TEXT NOT NULL, oos_returns_path TEXT NOT NULL, UNIQUE (ast_sha256, snapshot_hash));
CREATE TABLE leakage_certs (cert_hash TEXT PRIMARY KEY, subject_sha256 TEXT NOT NULL,
  snapshot_hash TEXT NOT NULL, verdict TEXT NOT NULL, body_json TEXT NOT NULL, ledger_seq INTEGER NOT NULL);
CREATE TABLE ic_debates (debate_id TEXT PRIMARY KEY, as_of TEXT NOT NULL, ticker TEXT NOT NULL,
  snapshot_hash TEXT NOT NULL, pooled_prob REAL NOT NULL, weights_json TEXT NOT NULL, graph_json TEXT NOT NULL);
CREATE TABLE ic_claims (claim_id TEXT PRIMARY KEY, debate_id TEXT NOT NULL, agent TEXT NOT NULL,
  round INTEGER NOT NULL, stance TEXT NOT NULL, target_claim_id TEXT, text TEXT NOT NULL,
  evidence_json TEXT NOT NULL, verified INTEGER NOT NULL, reject_reason TEXT);
CREATE TABLE ic_predictions (pred_id TEXT PRIMARY KEY, debate_id TEXT NOT NULL, as_of TEXT NOT NULL,
  ticker TEXT NOT NULL, agent TEXT NOT NULL, horizon_days INTEGER NOT NULL, prob_up REAL NOT NULL,
  resolves_known_at TEXT NOT NULL, outcome INTEGER, log_loss REAL, brier REAL);
CREATE TABLE receipts (receipt_hash TEXT PRIMARY KEY, kind TEXT NOT NULL, body_json TEXT NOT NULL,
  status TEXT NOT NULL CHECK (status IN ('PROPOSED','APPROVED','REVOKED')), proposed_at TEXT NOT NULL,
  approved_by TEXT, approved_at TEXT, ledger_seq INTEGER);
CREATE TABLE paper_orders (order_id TEXT PRIMARY KEY, receipt_hash TEXT NOT NULL, ticker TEXT NOT NULL,
  decided_known_at TEXT NOT NULL, target_weight REAL NOT NULL, status TEXT NOT NULL,
  fill_event_time TEXT, fill_price REAL, cost_bps REAL, UNIQUE (receipt_hash, ticker, decided_known_at));
CREATE TABLE paper_nav (as_of TEXT PRIMARY KEY, nav REAL NOT NULL, gross REAL NOT NULL, status TEXT NOT NULL);
CREATE TABLE killswitch_events (event_id TEXT PRIMARY KEY, as_of TEXT NOT NULL, rule TEXT NOT NULL,
  value REAL NOT NULL, threshold REAL NOT NULL, action TEXT NOT NULL);
```
All governance-relevant writes (cert, trial verdict, receipt proposal/approval, kill events) **also** append to the v3 `AuditLedger` and store its `seq`. A row without a ledger seq is invalid.

### 3.5 Key contracts (exact signatures)

```python
# pit/snapshot.py
@dataclass(frozen=True)
class Snapshot:
    as_of: datetime            # tz-aware UTC
    con: duckdb.DuckDBPyConnection   # in-memory; raw store DETACHED
    hash: str                  # sha256 over per-table _frame_hash in fixed table order
    quality_mix: dict[str, float]

@contextmanager
def freeze(as_of: datetime, pit_path: Path = PIT_PATH) -> Iterator[Snapshot]: ...
def cached_freeze(as_of_date: date) -> Snapshot: ...        # functools.lru_cache(32), session-close as_of
def bars_tr(snap: Snapshot, tickers: Sequence[str] | None = None) -> pd.DataFrame:
    """Total-return close computed from raw close + actions with ex_date <= as_of.
    columns: ticker, session_date, known_at, open_known_at, open, close, close_tr, volume"""
def macro(snap: Snapshot, series: str) -> pd.DataFrame:      # columns: obs_date, known_at, value
def docs(snap: Snapshot, ticker: str | None = None) -> list[FilingChunk]
def retriever(snap: Snapshot) -> HybridRetriever             # BM25 rebuilt on docs(snap); cached by snap.hash

# Materialization (inside freeze). The ts literal comes from a validated datetime, never user text:
#   ATTACH '{pit_path}' AS raw (READ_ONLY);
#   CREATE TABLE bars AS SELECT * FROM raw.pit_bars WHERE known_at <= TIMESTAMPTZ '{ts}'
#       QUALIFY row_number() OVER (PARTITION BY ticker, event_time ORDER BY known_at DESC) = 1;
#   (same pattern for actions, fund, macro, docs, universe, artifacts)
#   DETACH raw;   -- after this the process connection has no path to future bytes

# pit/store.py
def init_store(path: Path = PIT_PATH) -> None
def append_rows(table: str, df: pd.DataFrame, source: str, path: Path = PIT_PATH) -> str  # ingest_id; INSERT OR IGNORE
def revision_diff(series: str, obs_date: date, path: Path = PIT_PATH) -> pd.DataFrame     # every vintage

# pit/leakage.py
SignalFn = Callable[[pd.DataFrame], pd.Series]   # input bars_tr frame → signal indexed by (session_date, ticker)
class ProbeResult(BaseModel): family: str; t: datetime; max_abs_diff: float; passed: bool; first_bad_key: str | None
class Certificate(BaseModel):
    subject_sha256: str; snapshot_hash: str; as_of_end: datetime; n_probes: int; seed: int
    families: dict[str, bool]; canary_detected: bool; quality_mix: dict[str, float]
    revision_flips: int; verdict: Literal["ZERO_LEAKAGE_DETECTED", "LEAKAGE_DETECTED", "INVALID_AUDITOR"]
    first_violation: ProbeResult | None
def audit(signal: SignalFn, subject_sha256: str, as_of_end: datetime,
          n_probes: int = 24, seed: int = 42, tol: float = 1e-12) -> Certificate
def persist_certificate(cert: Certificate) -> str        # → cert_hash; writes leakage_certs + ledger

# dsl
def parse(text: str) -> Strategy            # raises ParseError(pos, msg)
def unparse(s: Strategy) -> str
def compile_sql(s: Strategy) -> str         # deterministic, CTE chain
def run_strategy(snap: Snapshot, s: Strategy) -> pd.DataFrame  # columns: session_date, ticker, signal, position
def nl_to_dsl(sentence: str) -> str         # raises NLUnmatched(suggestions: list[str])

# jail
class GateResult(BaseModel): gate: str; passed: bool; value: float; threshold: float; detail: str
def evaluate(snap: Snapshot, dsl_text: str, family: str) -> TrialReport   # runs G0..G7, persists trial
def whites_reality_check(excess: np.ndarray, n_boot: int = 2000, p: float = 0.1, seed: int = 42) -> float

# wargame
@dataclass(frozen=True)
class Scenario: name: str; vol_mult: float = 1.0; corr_target: float | None = None; corr_blend: float = 0.0
    jumps: tuple[tuple[str, int, float], ...] = (); force_regime: int | None = None
    adv_mult: float = 1.0; spread_mult: float = 1.0; provenance: str = ""   # window + data hash used to calibrate
def simulate(snap: Snapshot, weights: pd.Series, scenario: Scenario, horizon: int = 20,
             n_paths: int = 5000, aum: float = 1e7, seed: int = 42) -> WarGameResult
def killer_shock(mu: np.ndarray, cov: np.ndarray, w: np.ndarray, loss: float) -> KillerShock
def cvar_hedge(book_pnl: np.ndarray, hedge_pnl: np.ndarray, cost: np.ndarray,
               budget: float, bounds: tuple[float, float], alpha: float = 0.95) -> np.ndarray

# contagion
def info_clock_returns(snap: Snapshot, tickers: Sequence[str]) -> pd.DataFrame  # index: close_utc, cols: tickers
def gfevd(var_coefs: np.ndarray, sigma: np.ndarray, horizon: int = 10) -> np.ndarray
def rolling_dy(snap: Snapshot, tickers: Sequence[str], window: int = 120, lags: int = 2) -> pd.DataFrame

# ic
def run_debate(snap: Snapshot, ticker: str, horizon_days: int = 20) -> DebateResult
def verify(claim: Claim, snap: Snapshot) -> Verdict
def hedge_weights(snap_as_of: datetime, agents: Sequence[str], eta: float | None = None) -> dict[str, float]

# paper
def propose(kind: str, components: ReceiptComponents) -> str        # receipt_hash
def approve_exact(receipt_hash: str, approver: str, confirm: str) -> None   # confirm must == receipt_hash
def tick(as_of: datetime) -> TickReport
```

### 3.6 v4 API (`/api/v4`, all GET params include `as_of`)

| Method | Path | Returns |
|---|---|---|
| GET | `/pit/snapshot` | `{as_of, snapshot_hash, row_counts, quality_mix}` |
| GET | `/pit/revisions?series&obs_date` | vintages ("what we knew vs. what's true now") |
| POST | `/leakage/audit` `{dsl_text \| builtin, as_of_end, n_probes}` | Certificate + cert_hash |
| POST | `/dsl/compile` `{text}` | `{dsl, ast, sql, ast_sha256}` or `{error, pos, suggestions}` |
| POST | `/jail/evaluate` `{text, family}` | TrialReport (gates, verdict, autopsy) |
| GET | `/jail/trials?family` | trial list + global count |
| POST | `/wargame/run` `{weights, scenarios[], aum, horizon, n_paths, seed}` | survival, CVaR, heatmap, hedge |
| GET | `/wargame/killer?loss` | killer shock vector + plausibility |
| GET | `/contagion/spillover?window` | total/TO/FROM/NET + matrix |
| POST | `/ic/debate` `{ticker}` | graph, claims (verified flags), pooled p, weights |
| GET | `/ic/calibration` | per-agent Brier, Murphy terms, ECE, BSS, reliability bins |
| POST | `/governance/propose` · `/governance/approve` | receipt / ledger seq |
| POST | `/paper/tick` · GET `/paper/book` | fills, NAV, kill status |
| WS | `/ws/cockpit` | `scrub`, `run_audit`, `run_jail`, `run_killer` → `panel` messages |

---

## 4. The Math (exactly what gets implemented)

**Leakage probes.** Let `f` be a signal function, `D` the full panel, `D_{≤t}` the snapshot at `t`.
- *Truncation equivalence:* `f(D)[t] == f(D_{≤t})[t]` for `t` in a seeded sample of decision dates.
- *Future poisoning:* `f(P_t(D))[≤t] == f(D)[≤t]`, where `P_t` replaces every row with `known_at > t` using (a) a ×1e3 scale, (b) shuffled rows, (c) NaN. Three families.
- *Revision honesty:* recompute decisions with the latest vintage instead of the first vintage. Count `revision_flips` (sign changes in position). This is reported, not failed. It is the "illusory alpha from revised data".
- *Execution timing:* every fill satisfies `fill.open_known_at > decision.known_at`.
- *Canary:* apply the auditor to `f_leak = f ∘ shift(-1)`. If it **does not** flag a violation, the verdict is `INVALID_AUDITOR`.

Be honest about what this is: a **falsification test with K probes plus a structural guarantee** (snapshot code physically can't read the future). It is not a formal proof. The certificate says exactly that.

**Reverse stress test** (linear book P&L `w'r`, `r ~ (μ, Σ)`). Minimize Mahalanobis distance subject to `w'r = -L`:

$$
r^{*} = \mu - \frac{L + w^{\top}\mu}{w^{\top}\Sigma w}\,\Sigma w,\qquad
d^{*} = \frac{L + w^{\top}\mu}{\sqrt{w^{\top}\Sigma w}}
$$

Plausibility is a one-sided daily tail probability `1 − Φ(d*)` (Student-t with the fitted ν in the report), converted to "1-in-N trading days". Computed under the calm and the crisis `Σ`. The sorted `r*` vector is the killer scenario.

**Regime-switching MC.** States `s ∈ {calm, normal, crisis}` from the v3 HMM. The transition matrix `A` and per-state `μ_s` and Ledoit-Wolf `Σ_s` are refit inside the snapshot.

$$
r_t = \mu_{s_t} + \sqrt{\tfrac{\nu-2}{\nu}}\;\frac{L_{s_t} z_t}{\sqrt{\chi^2_\nu/\nu}},\quad z_t\sim N(0,I),\ L_sL_s^\top=\tilde\Sigma_s
$$

The scenario overlay sets `\tilde\Sigma = D(vol\_mult)\,[(1-λ)C + λ J_{ρ}]\,D(vol\_mult)`, where `J_ρ` has ρ off-diagonal. A convex combination of PSD correlation matrices is PSD; we still run `safe_cholesky` with a Higham fallback. RNG is `SeedSequence(seed).spawn(n_scenarios)[i]`, so results don't depend on scenario order.

**Liquidation (square-root law):** per asset `cost_i = spread_i/2 · spread\_mult + η σ_i \sqrt{q_i / (ADV_i·adv\_mult)}` with η = 1.0 and participation ≤ 10% ADV per day, so large books liquidate over several days while the shock path keeps running. **Survival** = P(NAV never breaches the kill drawdown over the horizon), with a Wilson 95% CI and the MC standard error reported.

**CVaR hedge (Rockafellar–Uryasev LP).** Variables `h ∈ R^m`, `α`, `u_j ≥ 0`:

$$
\min_{h,\alpha,u}\ \alpha + \frac{1}{(1-\beta)N}\sum_j u_j\quad \text{s.t.}\ u_j \ge -(b_j + H_j h) - \alpha,\ c^\top |h| \le B,\ h_{lo}\le h\le h_{hi}
$$

Instruments: short NIFTY (^NSEI proxy), short SPY, long TLT, long GLD, and a 1-month index put priced by Black–Scholes with VIX/India VIX as IV. The put is labeled `proxy_priced`. Solved with `scipy.optimize.linprog(method="highs")`, with `|h|` split into positive and negative parts.

**Diebold–Yilmaz (generalized FEVD).** `A_h` are the MA coefficients of the VAR(p), Σ is the residual covariance:

$$
\theta_{ij}(H) = \frac{\sigma_{jj}^{-1}\sum_{h=0}^{H-1}(e_i^\top A_h \Sigma e_j)^2}{\sum_{h=0}^{H-1} e_i^\top A_h\Sigma A_h^\top e_i},\quad
\tilde\theta_{ij}=\frac{\theta_{ij}}{\sum_j\theta_{ij}},\quad S = 100\cdot\frac{\sum_{i\ne j}\tilde\theta_{ij}}{N}
$$

**Calibration.** Brier `BS = mean((p−o)²)`. Murphy decomposition over K bins: `BS = REL − RES + UNC`. `ECE = Σ_k (n_k/N)|ō_k − p̄_k|`. `BSS_a = 1 − BS_a / BS_skeptic` (the Skeptic is climatology). **Hedge weights** use only predictions with `resolves_known_at ≤ as_of`:

$$
w_a \propto \exp\Big(-\eta \sum_{\tau \in \mathcal{R}(T)} \ell_{a,\tau}\Big),\quad \eta=\sqrt{8\ln K / |\mathcal{R}(T)|},\quad
\operatorname{logit} p^{\text{IC}} = \sum_a w_a \operatorname{logit} p'_a
$$

where `p'_a = 0.5 + (p_a − 0.5)(1 − δ_a)` and `δ_a ∈ [0, 0.9]` is the share of agent a's verified claims that a *verified* rebuttal attacked. Probabilities are clipped to `[0.02, 0.98]` before logit.

**White's Reality Check.** `d_{k,t} = r_{k,t} − r_{bench,t}` over every trial k in the family. `V = max_k √n·d̄_k`. Stationary bootstrap (reuse v3 `_bootstrap_indices`) of the centered `d`, with `p = P(V* ≥ V)`. Optionally the Hansen SPA studentized version.

**Overfit Jail gates (constants in `config.py`):**

| Gate | Test | Threshold |
|---|---|---|
| G0 | Leakage certificate verdict | `ZERO_LEAKAGE_DETECTED` (hard) |
| G1 | Sample adequacy | ≥ 500 OOS bars and ≥ 30 position changes |
| G2 | CPCV (v3 `cpcv_splits`, purge = embargo = horizon) | median OOS Sharpe > 0 and ≥ 60% paths positive |
| G3 | PBO (v3 `_pbo`) | ≤ 0.30 |
| G4 | DSR with `n_trials = registry.n_trials(family)` (incl. this one) | ≥ 0.95 |
| G5 | White RC p-value vs buy-and-hold, whole family | ≤ 0.05 |
| G6 | Cost stress at 3× v3 `CostModel` | annualized Sharpe > 0 |
| G7 | Parameter fragility: every numeric literal ±25% (≤ 32 variants) | ≥ 70% of variants keep Sharpe ≥ 0.5 × base |

Autopsy cause priority: `LOOKAHEAD > INSUFFICIENT_DATA > OVERFIT(PBO/DSR) > DATA_SNOOPING(RC) > COST_FRAGILE > PARAM_FRAGILE`. **Expect most hypotheses to be jailed** on 9 assets × a few years. That isn't a bug. It's the product.

---

## 5. Hard Edge Cases & Failure Modes (and the deterministic fix)

| # | Trap | Where it bites | v4 fix | Test |
|---|---|---|---|---|
| 1 | **yfinance `Adj Close`** is back-adjusted using *future* splits/dividends | every v3-style backtest | store raw close only; `bars_tr` adjusts with `ex_date ≤ as_of` | `test_adj_close_trap` |
| 2 | Calendar-date alignment of NSE & US (US close on day d happens *after* NSE close on day d) | contagion, cross-asset features | information clock: join on `known_at`, use `ASOF JOIN` | `test_us_return_used_next_nse_session` |
| 3 | Crypto daily candle closes 00:00 UTC, so "date" is ambiguous | crypto features | event_time = kline closeTime | `test_session_close_known_at` |
| 4 | DST shifts US close 20:00↔21:00 UTC | known_at | `zoneinfo` only, no fixed offsets | parametrized DST test |
| 5 | EDGAR filing accepted after hours (e.g. 16:05 ET) | fundamentals, RAG | known_at = acceptance time, so first usable is the next session | `test_after_hours_next_session` |
| 6 | XBRL fact reappears in later 10-Q/10-K (comparatives) and restatements (10-K/A) | fundamentals | each accession is a row; PIT picks the latest `known_at ≤ T`; "first-known" view available | `test_restatement_vintage` |
| 7 | Macro revisions (payrolls, GDP, CPI) | macro features | ALFRED vintages; no key, so a conservative lag marked `lagged_proxy` | `test_revision_asof_first_vintage` |
| 8 | **Model params fit on full sample** (HMM, GARCH, scalers, PatchTST) | regimes, IC, war-game | refit inside snapshot (monthly cadence, expanding); `pit_artifacts.trained_through ≤ T` enforced by `assert_usable` | `test_artifact_after_T_rejected` |
| 9 | Global z-score / full-sample normalization | any feature | DSL `zscore(x, n)` is rolling only; auditor catches hand-written global z | `test_auditor_catches_global_zscore` |
| 10 | `rolling(center=True)`, `shift(-k)`, `bfill` | hand-written signals | not expressible in DSL; auditor catches in Python signals | `test_auditor_catches_centered` |
| 11 | Same-bar execution (signal at close t, filled at close t) | backtest, paper | fills at `open_known_at` of the next session; probe asserts strict ordering | `test_fill_next_open` |
| 12 | **Survivorship**: universe chosen in 2025 | all results | `pit_universe` records the *selection* known_at; certificate flags `universe_selected_after_as_of=true` honestly. We don't fake historical NIFTY constituents | `test_universe_flag` |
| 13 | Instruments not listed yet (SOL before 2020) in cross-sectional rank | DSL `rank` | rank uses snapshot universe ∩ bars present at t | `test_rank_excludes_unlisted` |
| 14 | Overlapping labels in CV | jail G2 | v3 purge/embargo = label horizon | reuse v3 tests |
| 15 | Multiple testing across a research history | DSR, RC | global `trials` registry, never deletable; `n_trials` includes jailed ones | `test_dsr_falls_with_trials` |
| 16 | **LLM hallucination** in IC | IC | agents are deterministic; the LLM only narrates; narration passes v3 `verify_claims` against cited evidence, else the sentence is dropped; LLM never emits probabilities | `test_uncited_claim_rejected`, `test_narrator_number_dropped` |
| 17 | Citation from the future (doc span with known_at > T) | IC | verifier resolves chunk in `snap.con`, which physically lacks it | `test_future_doc_span_rejected` |
| 18 | Non-reproducible SQL evidence (unordered results, float noise) | verifier | SQL must contain `ORDER BY`; result rounded to 10 sig digits, then `sha256_json`; re-executed at verify time | `test_sql_hash_tamper_rejected` |
| 19 | Calibration leakage (weights using unresolved outcomes) | Hedge weights | filter `resolves_known_at ≤ as_of` | `test_weights_ignore_unresolved` |
| 20 | Non-PSD / singular covariance | war-game | Ledoit-Wolf, convex corr blend, Higham `nearest_psd`, `eigmin ≥ 1e-10` jitter | `test_psd_repair` |
| 21 | Simple returns below −100% in fat-tail sims | war-game | simulate log returns, then `expm1` | `test_nav_positive` |
| 22 | MC noise mistaken for signal | war-game UI | always show Wilson CI and MC s.e.; seeds spawn per scenario | `test_ci_shrinks` |
| 23 | Crisis scenario for assets without crisis history (BTC in 2008) | scenarios | calibrate on index proxies; map via crisis-regime beta; scenario `provenance` says `proxy_beta` | `test_scenario_provenance` |
| 24 | Zero/NaN ADV (crypto weekends, index series) | liquidity | ADV floor = 5th percentile of the asset's own history; index proxies flagged non-tradable | `test_liquidation_adv_floor` |
| 25 | Stale data in live paper loop | paper | refuse to trade if latest bar `known_at` older than 2 sessions → `killswitch_events(STALE)` | `test_stale_refuse` |
| 26 | Double tick / restart | paper | `UNIQUE(receipt_hash, ticker, decided_known_at)`; ticks idempotent | `test_tick_idempotent` |
| 27 | Approving something different from what was reviewed | governance | approve-exact: `confirm == receipt_hash`; components re-verified at approval (git HEAD == receipt SHA, clean tree, cert row exists, snapshot hash recomputes) | `test_approve_exact_*` |
| 28 | Time-travel UI race (late WS message from previous scrub) | cockpit | every message carries `snapshot_hash`; client drops mismatches | JS-free test: server echoes hash |

---

## 6. Wave-by-Wave Roadmap for DeepSeek in OpenCode

**Gate for every wave (copy verbatim into each prompt):**
```bash
ruff check . && mypy shastralab && pytest -q tests && pytest -q tests/v4 --durations=10
# v3's 145 tests must still pass; v4 suite <= 60 s; no new deps except websockets
```

**How to drive OpenCode:** one wave per session. Paste the wave block below. Ask DeepSeek to **list the files it will touch first**, then implement file by file in the listed order, running the gate after each pillar. Reject any PR that adds a class not allowed by rule 3.1.2.

---

### Wave 0 (half a day, prerequisite): real fixtures
- ✚ `scripts/build_fixtures.py`: downloads **real** data for 2020-01-01 → 2021-12-31: `RELIANCE.NS, HDFCBANK.NS, AAPL, MSFT, BTC-USD, ETH-USD, ^NSEI, ^GSPC, ^VIX, ^INDIAVIX, SPY, TLT, GLD` (raw OHLCV + actions), Binance BTCUSDT/ETHUSDT daily klines, EDGAR submissions + companyfacts subset for AAPL/MSFT (Revenues, NetIncomeLoss, NetCashProvidedByUsedInOperatingActivities, AccountsReceivableNetCurrent, Assets), FRED `DGS10, VIXCLS, PAYEMS, CPIAUCSL` (vintages if `FRED_API_KEY` set), the yfinance `Adj Close` column **saved separately** as `adj_close_reference.parquet` (only to prove trap #1), and 8–12 filing chunks with acceptance times. Writes `tests/fixtures/pit/*.parquet` + `MANIFEST.json` (sha256 per file, download timestamp, source URLs).
- The window includes the COVID crash, BTC's 2020-03-12 drop, AAPL's 2020-08-31 4:1 split, and payroll revisions. Every trap shows up on real data.
- You (the human) run this once and commit the parquet files. CI never touches the network.

---

### Wave 1: Time Machine + Leakage Prover + Cockpit shell

**Create:** `hashing.py`, `pit/{schema.sql,calendar.py,store.py,ingest_market.py,ingest_edgar.py,ingest_macro.py,snapshot.py,artifacts.py,leakage.py}`, `cli.py` (`ingest`, `freeze`, `audit`, `demo w1`), `api/v4.py` (pit + leakage + WS scrub), `cockpit/{index.html,style.css,app.js,panels/timetravel.js,vendor/*}`, `scripts/demo_w1.py`, `tests/v4/{conftest.py,test_pit.py,test_leakage.py,test_api_v4_w1.py}`.
**Edit:** `config.py`, `api/app.py` (+router, +static mount), `pyproject.toml` (+websockets), `AGENTS.md` (v4 rules).
**Built-in signals to audit** (in `leakage.py`, for the demo): `momentum_20` (causal), `naive_adjclose_momentum` (uses `adj_close_reference`), `centered_sma`, `global_zscore`.

**Acceptance criteria**
1. `python -m shastralab.cli ingest --fixtures` builds `data/pit.duckdb` from fixtures in < 10 s.
2. `freeze(T)`: every table has `max(known_at) ≤ T`; `duckdb_databases()` doesn't list `raw`; same T → same hash; inserting a row with `known_at > T` leaves the hash unchanged.
3. `audit(momentum_20)` → `ZERO_LEAKAGE_DETECTED`, `canary_detected=True`. Each of `naive_adjclose_momentum`, `centered_sma`, `global_zscore` → `LEAKAGE_DETECTED` with a `first_violation.first_bad_key`.
4. The certificate is persisted, appears in the ledger, and the ledger chain verifies; tampering with `body_json` makes verification fail.
5. Cockpit at `/cockpit`: dragging the scrubber updates the header hash; the future region is hatched "∅ NOT YET KNOWN"; the payroll revision ghost shows on the macro strip.

**Tests (`tests/v4/test_pit.py`, `test_leakage.py`, `test_api_v4_w1.py`)**
```text
test_snapshot_physically_excludes_future
test_snapshot_hash_deterministic_and_future_invariant
test_revision_asof_first_vintage              # PAYEMS (or CPI) value at T1 != at T2, both from fixture
test_adj_close_trap                           # bars_tr(pre-split T) != adj_close_reference at same date; equals raw-based TR
test_session_close_known_at[NSE|US_winter|US_summer|crypto]
test_after_hours_next_session                 # EDGAR acceptance 16:05 ET → usable next session
test_artifact_after_T_rejected
test_auditor_passes_causal_momentum
test_auditor_catches_centered_sma
test_auditor_catches_global_zscore
test_auditor_catches_adjclose
test_canary_invalidates_blind_auditor         # auditor with probes disabled → INVALID_AUDITOR
test_certificate_ledger_tamper_detected
test_ws_scrub_roundtrip                       # TestClient.websocket_connect → snapshot msg carries hash
```

**60-second demo (`python scripts/demo_w1.py`)**
```text
1. freeze 2020-03-11 21:00Z → print snapshot hash, row counts, quality mix
2. freeze 2021-12-31 → different hash; re-freeze 2020-03-11 → identical hash
3. PAYEMS for Feb-2020: print every vintage (known_at, value) → "what we knew vs. truth"
4. audit naive_adjclose_momentum → red LEAKAGE DETECTED, print first_bad_key and diff
5. audit momentum_20 → green ZERO_LEAKAGE_DETECTED, cert hash, ledger seq
6. "open http://localhost:8000/cockpit and drag the scrubber"
```

---

### Wave 2: Strategy Compiler + Overfit Jail

**Create:** `dsl/{GRAMMAR.md,ast.py,parser.py,ops.py,compile_sql.py,nl.py}`, `jail/{registry.py,reality_check.py,gates.py,autopsy.py}`, `cockpit/panels/jail.js`, `scripts/demo_w2.py`, `tests/v4/{test_dsl.py,test_jail.py}`.
**Edit:** `api/v4.py` (+dsl, +jail), `cli.py` (+`compile`, `jail`), `bi_export/exporter.py` (+`fact_jail_trials`).

**DSL (`GRAMMAR.md` is the source of truth):**
```ebnf
strategy   := "universe" ":" ident_list NL "signal" ":" expr NL
              "long" ":" cond NL ["short" ":" cond NL] "size" ":" sizing NL "rebalance" ":" ("daily"|"weekly")
expr       := term (("+"|"-") term)* ; term := factor (("*"|"/") factor)*
factor     := NUMBER | field | call | "(" expr ")" | "-" factor
field      := "close" | "open" | "volume"
call       := OP "(" args ")"          # OP ∈ ops.OPS keys only
cond       := expr CMP expr (("and"|"or") cond)* ; CMP := > < >= <=
sizing     := "equal" | "vol_target" "(" NUMBER ")" | "rank_weight"
window     := INT in [1, 756]          # type-checked; no negative or zero lags
```
**Ops (each maps to a causal SQL template):** `ret(x,n)`, `lag(x,n≥1)`, `sma(x,n)`, `ema(x,n)` (recursive via a fixed-length weighted window, causal), `vol(x,n)`, `zscore(x,n)`, `max(x,n)`, `min(x,n)`, `rank(x)` (cross-sectional over snapshot universe at t), `corr(x,y,n)`, `regime_prob("crisis")` (joins the snapshot-refit regime table), `macro("DGS10")` and `fund("NetIncomeLoss")` (**`ASOF JOIN ... ON decision_known_at >= known_at`**), `spillover()` (from Wave 3, stubbed to raise until then).
**Compiler rule:** one CTE per AST node (`n0..nk`). Window frames are emitted only as `ROWS BETWEEN {n-1} PRECEDING AND CURRENT ROW`. Final positions are `LAG(raw_pos, 1)` so they apply to the next session. A static check asserts the SQL has no `FOLLOWING`, no `LEAD(`, and no function outside the allowlist.
**NL templates (12):** momentum, mean reversion, breakout, vol-scaled trend, VIX spike de-risk, India VIX regime filter, rate-shock filter, earnings-growth tilt, accruals short, crisis-regime flat, cross-sectional rank momentum, pairs-spread z. An unmatched sentence returns the top 3 templates by token overlap. The optional LLM path (`SHASTRALAB_LLM_URL`, any OpenAI-compatible local server) must return DSL text that passes `parse`. It gets 2 retries, and its output is never executed directly.

**Acceptance criteria**
1. `cli compile "buy when 20-day return is above its 1-year z-score of 1, flat in crisis regime"` prints DSL, AST hash and SQL.
2. For **every op in `OPS`**, the compiled signal passes the Wave 1 auditor (parametrized test). That's the "unrepresentable look-ahead" claim, enforced.
3. `cli jail "<text>"` prints all 8 gates with real values, a verdict, and an autopsy; the trial is persisted and the same input is idempotent.
4. Registering N trials in a family strictly lowers DSR for an identical return stream.

**Tests**
```text
test_parse_unparse_roundtrip[12 templates]
test_reject_negative_lag_with_position
test_reject_unknown_op_and_oversized_window
test_compiled_sql_static_causality[all ops]
test_every_op_passes_leakage_auditor[all ops]
test_sql_matches_pandas_reference[sma, zscore, ret, vol]
test_asof_macro_uses_known_at_not_event_time
test_nl_templates_and_unmatched_suggestions
test_reality_check_noise_family_not_significant   # sign-shuffled real returns
test_reality_check_detects_true_drift              # real bench + constant 5 bp/day
test_dsr_falls_with_trials
test_jail_cost_stress_kills_daily_reversal
test_trial_idempotent_by_ast_and_snapshot
```

**60-second demo:** type three hypotheses (momentum, daily reversal, VIX de-risk). Watch the SQL appear, then the gate table fill in. Two get **JAILED** with autopsy causes (e.g. `COST_FRAGILE`, `OVERFIT: PBO=…`). The global trial counter ticks up, and the DSR of the first strategy *drops* after the other two were tried. Every value printed is computed.

---

### Wave 3: War-Game + Contagion Radar

**Create:** `wargame/{linalg.py,scenarios.py,montecarlo.py,liquidity.py,reverse.py,hedge.py}`, `contagion/{align.py,spillover.py}`, `cockpit/panels/{wargame.js,contagion.js}`, `scripts/demo_w3.py`, `tests/v4/{test_wargame.py,test_contagion.py}`.
**Edit:** `api/v4.py`, `cli.py`, `dsl/ops.py` (enable `spillover()`), `bi_export/exporter.py` (+`fact_wargame`).

**Scenario library (calibrated at runtime from snapshot data, `provenance` records window + data hash):**
| Scenario | Calibration |
|---|---|
| `gfc_2008_liquidity` | ^GSPC/^NSEI realized vol ratio and mean pairwise corr, Sep–Nov 2008 vs prior year; `adv_mult=0.3`, `spread_mult=3` (from that window's high-low range expansion) |
| `covid_2020` | 2020-02-19 → 2020-03-23 vol ratio, corr, BTC/ETH real 2020-03-12 close-to-close as jump |
| `rate_plus_100bp` | per-asset PIT beta to ΔDGS10 (rolling 252 d) × 100 bp, applied day 1 |
| `corr_snap_0_9` | `corr_target=0.9, corr_blend=1.0`, vol from crisis regime |
| `btc_weekend_gap_30` | −30% crypto jump on a Saturday step; equities marked Monday; liquidation forced if margin breached over the weekend |
| `india_us_spillover` | US −k σ day; NSE next-open gap = DY directional TO(US→NSE)-scaled beta from `info_clock_returns` |

(2008 scenarios need ^GSPC/^NSEI history before 2020. `ingest` pulls index-only history back to 2007 in the full build. The fixture covers COVID, and the 2008 calibration test uses a small committed index slice.)

**Acceptance criteria**
1. `cli wargame --weights hrp --aum 1e7` prints the scenario × {survival [CI], CVaR95, CVaR99, P(liquidation), median time-to-ruin}.
2. `cli wargame --killer --loss 0.15` prints the killer vector (top contributors), d*, and 1-in-N under calm vs crisis Σ.
3. The AUM sweep (1e6 → 1e9) shows survival is monotone non-increasing.
4. `cvar_hedge` returns hedge weights that lower CVaR95 within budget; the report shows before/after.
5. `rolling_dy` returns total/TO/FROM/NET; rows of the normalized GFEVD sum to 1.

**Tests**
```text
test_blend_corr_psd_for_all_lambda
test_nearest_psd_repairs_indefinite
test_mc_reproducible_and_scenario_order_independent
test_nav_positive_log_returns
test_survival_ci_shrinks_with_paths
test_killer_shock_hits_loss_exactly_and_is_min_distance   # random feasible alternatives all have larger d
test_liquidation_cost_monotone_concave_in_aum
test_liquidation_adv_floor
test_cvar_hedge_reduces_cvar_within_budget
test_covid_scenario_uses_real_btc_jump                     # equals fixture 2020-03-12 return
test_scenario_provenance_recorded
test_gfevd_rows_sum_to_one
test_dy_low_for_independent_high_for_duplicated
test_us_return_used_next_nse_session
```

**60-second demo:** pick the current HRP book at `as_of = 2020-02-14` (before the crash) and press "What kills this book?". It prints the killer vector, its odds under calm Σ (looks absurd) vs crisis Σ (looks plausible). Then scrub to 2020-03-23 and show the realized move vs the predicted killer vector, side by side. Sweep AUM to show the capacity cliff. Print the suggested hedge.

---

### Wave 4: Calibrated IC + Governed Paper Book + full Cockpit

**Create:** `ic/{claims.py,evidence.py,agents.py,verifier.py,debate.py,calibration.py,backfill.py,narrator.py}`, `paper/{receipts.py,book.py,killswitch.py}`, `cockpit/panels/{ic_graph.js,receipts.js}`, `scripts/demo_w4.py`, `tests/v4/{test_ic.py,test_calibration.py,test_paper.py}`, `evals/agenteval/cases.yaml` (+6 IC verifier cases).
**Edit:** `api/v4.py`, `cli.py`, `bi_export/exporter.py` (+`fact_ic_calibration`), `docker-compose.yml`, `README.md`.

**Agent contract.** `AgentView = {agent, prob_up: float, claims: list[Claim]}`. Every probability comes from an explicit PIT computation:
- **Bull:** rolling logistic regression (expanding, monthly refit inside snapshot, `pit_artifacts`) on 12-1 momentum, 63-d trend, YoY revenue growth (US, `pit_fund`). For NSE without PIT fundamentals, it emits an explicit "no PIT fundamentals" claim.
- **Forensic Short-Seller:** accruals `(NI − CFO)/Assets`, receivables growth − revenue growth, drawdown from 252-d high, red-flag lexicon hits in `docs(snap)` (`material weakness, restatement, going concern, related party, pledge, auditor resignation, qualified opinion`). Mapped to p through the same rolling logistic scheme.
- **Regime/Tail Officer:** p = PIT empirical frequency of positive 20-d returns conditional on (crisis-prob tercile × GARCH-vol tercile), with Laplace smoothing.
- **Quant Skeptic:** p = PIT unconditional base rate (climatology). In the rebuttal round it attacks every claim whose feature has a PIT Newey-West |t| < 2 (v3 `newey_west_tstat`), citing that SQL.

**Debate protocol (deterministic):** R1 openings (≤ 5 claims each) → verifier → R2 rebuttals by rule (Skeptic: weak-t; Short-Seller attacks a Bull growth claim when a red flag is in the same period; Regime Officer attacks directional claims when crisis prob > 0.6, citing PIT regime-conditional hit rate) → verifier → R3 chair: log pool with Hedge weights, fractional-Kelly suggestion capped at 0.25, dissent list. `debate_id = sha256(snapshot_hash, ticker, horizon, code_version)`.

**Receipt components:** `git_sha` (clean tree required), `snapshot_hash`, `dsl ast_sha256`, `cert_hash`, `trial_id` + gate values (DSR, PBO, RC p), `agenteval_report_sha256` + `passed`, `wargame survival@limit`, `target_weights_sha256`, `kill_rules`. `approve_exact(h, approver, confirm)` requires `confirm == h` and re-verifies every component. A paper rebalance without an APPROVED receipt raises `PolicyViolation` (v3 type).

**Acceptance criteria**
1. `cli ic --ticker BTC-USD --as-of 2020-03-11` prints the claim tree with ✔/✘ per claim and its evidence (SQL hash or doc span), weights, and pooled p.
2. `cli ic backfill --weekly` over the fixture window runs on a laptop in under 5 min. `cli ic calibration` prints per-agent Brier, REL/RES/UNC, ECE, BSS vs Skeptic, and N, all from resolved predictions.
3. Injecting a hand-crafted uncited claim, or a claim citing a future doc, gets it rejected with a reason.
4. Full governance loop: jail PROMOTED → propose → approve-exact → `paper tick` across 10 fixture sessions → NAV, fills at next open, ledger chain verifies; an injected decay trips CUSUM → HALTED.
5. Cockpit: all 6 panels live, every click on a claim opens its SQL (with re-executed result) or highlighted doc span.

**Tests**
```text
test_uncited_claim_rejected
test_sql_hash_tamper_rejected
test_number_not_in_sql_result_rejected       # via v3 verify_claims
test_future_doc_span_rejected
test_debate_deterministic_hash
test_log_pool_identical_agents_and_weight_norm
test_murphy_decomposition_identity           # discrete forecasts on bin centers
test_brier_skill_score_vs_climatology
test_weights_ignore_unresolved
test_narrator_number_dropped                 # fake narrator returns an unsupported number
test_receipt_approve_exact_wrong_hash
test_receipt_dirty_tree_refused
test_rebalance_without_receipt_policy_violation
test_tick_idempotent_and_fill_next_open
test_cusum_triggers_and_halts
test_stale_refuse
```

**60-second demo:** run the IC on BTC-USD at 2020-03-11. The graph animates: Bull cites momentum SQL, the Regime Officer attacks with a crisis-prob query hash, the Short-Seller has no filings (crypto) and says so. Inject a fake "BTC ETF approved tomorrow" claim and it's instantly ✘ `UNCITED`. Show the calibration leaderboard from the backfill. Promote the surviving Wave-2 strategy: the receipt hash appears, approve-exact, `paper tick` ×10, then the ledger verify prints `chain OK`.

---

## 7. Signature 90-Second Demo Storyboard

All numbers on screen are computed live. The script contains no numbers; it shows `<computed>`.

| Time | Screen | Voice-over (one line) |
|---|---|---|
| **0–5 s** | Cockpit, dark terminal. Header: `AS OF 2026-12-30 · SNAPSHOT a41c… · CERT ✔`. Hand grabs the time scrubber. | "This is a quant OS that can forget the future." |
| **5–15 s** | Drag back to **2020-03-11 21:00 UTC**. Price charts **cut off** into amber-hatched `∅ NOT YET KNOWN`, the snapshot hash flips live, payroll print shows a dotted "revised later" ghost. Click **Audit** on `naive_adjclose_momentum`. A red certificate slams in: `LEAKAGE DETECTED · first bad byte: AAPL 2020-08-31 split adjustment read on <computed date>`. | "That 'great' backtest read a stock split from five months in the future. Here's the exact byte." |
| 15–30 s | Type: *"Go long when 20-day momentum z-score > 1, flat in crisis regime."* DSL + causal SQL appear. Gate table fills one by one, then **JAILED** stamp. Autopsy card: `PRIMARY CAUSE: OVERFIT · PBO <computed> · DSR <computed> after <computed> trials`. | "Plain English in, causal SQL out. And it remembers every idea you've ever tested." |
| 30–50 s | IC panel on BTC-USD at the same date. Four nodes argue; edges animate support/attack. Click a claim and its SQL plus re-executed result hash pops up. Inject *"ETF approved tomorrow"* and it turns red: `REJECTED · UNCITED`. Calibration bar chart: Brier and skill vs Skeptic over `<computed>` backfilled debates. | "AI agents debate, but they can't make anything up, and every one of them has a real track record." |
| 50–70 s | Scrub to 2020-02-14. Press **What kills this book?** The killer vector bars appear with odds `1-in-<computed>` (calm) vs `1-in-<computed>` (crisis). Drag AUM from 10M to 1B: survival heatmap bleeds red. Hedge card: `CVaR95 <computed> → <computed>`. Scrub forward to 2020-03-23: the realized moves overlay the killer vector. | "One click shows the most plausible way this book dies, and the cheapest hedge." |
| 70–85 s | Contagion radar pulses US→NSE→crypto arrows (DY NET). Promote the surviving strategy: receipt hash, type the hash to approve-exact, ledger shows a new block, paper book ticks, kill-switch armed. | "Every promotion is a tamper-evident receipt: code, data, proof." |
| 85–90 s | End card: **ShastraLab v4 — every pixel has a receipt.** `github.com/nishanttyagi28/shastralab` | — |

**Recording tips:** pre-warm `cached_freeze` for the 3 demo dates (scrubbing has to feel instant). Run the backfill beforehand. Record at 1440p with the browser zoomed to 110%. Put the 0–15 s sequence first in the README GIF.

---

## 8. What I'd tell you as the PM reviewing this
- **The moat is Wave 1.** If `freeze` + the canary-backed auditor are airtight, everything else is credible. If not, nothing is. Spend your supervision time there and review every `known_at` rule yourself.
- **Expect brutal honesty in the outputs.** Most strategies will be jailed, the IC's Brier skill over climatology may be small, and survivorship is flagged rather than solved. That honesty is the differentiation. Put it in the README.
- **Don't let DeepSeek "improve" the IC with an LLM in the decision path.** The narrator is optional and sandboxed by `verify_claims`. That boundary is the whole point.
