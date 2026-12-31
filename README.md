# ShastraLab

[![CI](https://github.com/nishanttyagi28/shastralab/actions/workflows/ci.yml/badge.svg)](https://github.com/nishanttyagi28/shastralab/actions/workflows/ci.yml)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)
![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)

ShastraLab is a quant equity, macro and earnings research system with two layers. The
v3 research pipeline covers market data, regimes, volatility, forecasts, citation-grounded
filing RAG, portfolio research, a DuckDB warehouse and Power BI marts. The v4 governance
layer adds a point-in-time store, an 8-gate Overfit Jail, a war-game simulator, a
contagion radar, an adversarial investment committee with verified receipts, a governed
paper book and a browser Cockpit.

Everything needed for the offline demos and tests is in the repository: cached prices
and a committed real 2020-2021 PIT fixture slice. No LLM server is required.

## v5

- Regime-switching factor-neutral optimizer: long/short weights neutral to market beta,
  sector and momentum, under gross, position and turnover caps.
- Event-driven backtester and walk-forward purged CV sharing the same execution and cost
  kernel as the paper book.
- Scheduled paper trading with a broker adapter, slippage-aware fills, immutable run
  receipts and drawdown/CUSUM/staleness kill-switches.
- Hugging Face Spaces CPU Docker deployment that bootstraps committed fixtures on startup,
  serves the Cockpit at `/`, and exposes `/api/v5/health` with no secrets.

See [docs/SHASTRALAB_V5_SPEC.md](docs/SHASTRALAB_V5_SPEC.md) for the full design.

## Screenshots

![v4 Time Machine](docs/screenshots/cockpit_v4_timemachine.png)

*Time Machine with leakage audit flagging `MSFT@2020-02-11`, hatched `NOT YET KNOWN`
future and revised-later markers.*

![v4 Overfit Jail](docs/screenshots/cockpit_v4_overfit_jail.png)

*Overfit Jail G0-G7 gates and autopsy.*

![v4 IC debate](docs/screenshots/cockpit_v4_ic_debate.png)

*IC debate graph with Brier leaderboard and ForensicShortSeller SQL drill-down.*

Demo videos (v3 and v4 walkthroughs):
[GitHub release v4.0.0](https://github.com/nishanttyagi28/shastralab/releases/tag/v4.0.0).

## Features

| v4 pillar | What it does |
|---|---|
| P1 PIT store and leakage prover | Bi-temporal append-only DuckDB store; `freeze(as_of)` builds an in-memory snapshot with only `known_at <= as_of`; five-probe leakage auditor with a canary and persisted certificates. |
| P2 Causal DSL and Overfit Jail | Typed strategy DSL and 12 NL templates compile to causal DuckDB SQL; eight gates G0-G7 (leakage, sample size, CPCV, PBO, DSR, White Reality Check, 3x costs, parameter fragility) return `PROMOTED` or `JAILED` with an autopsy. |
| P3 War-game simulator | Three-state HMM regime-switching Monte Carlo with six runtime-calibrated scenarios, liquidity costs, survival/CVaR stats, reverse-stress killer shock and CVaR hedge LP. |
| P4 Contagion radar | Information-clock returns and VAR(2) generalized FEVD for Diebold-Yilmaz total, TO/FROM and NET spillover plus rolling series. |
| P5 Adversarial IC | Bull, ForensicShortSeller, RegimeTail and Skeptic claims; SQL evidence and filing spans are re-verified; Hedge weights, log pooling, Brier/Murphy calibration and backfill. |
| P6 Governed paper book and Cockpit | Promotion receipts, `approve_exact` hash confirmation, rebalance and next-open fills, drawdown/CUSUM/stale kill-switches; six-tab browser Cockpit at `/cockpit/`. |

The v3 pipeline provides cached NSE/US/crypto market data, HMM regimes, GARCH
volatility, walk-forward backtests, PyTorch PatchTST forecasts, a filing-text
transformer, citation-grounded hybrid RAG, an AgentEval harness, a SHA-256 hash-chained
audit ledger, CPCV/PBO/DSR portfolio research, a FastAPI service, a DuckDB warehouse and
Power BI star-schema marts. The legacy Streamlit client is optional.

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[eval,dev]"

# Build the v4 PIT store from the committed real fixture slice.
.venv/bin/python -m shastralab.cli ingest --fixtures

# Start FastAPI (v3 REST + v4 REST + WebSocket + Cockpit static files).
.venv/bin/python -m uvicorn shastralab.api.app:create_app --factory --port 8000
```

Open http://localhost:8000/cockpit (API docs at `/docs`, health at `/health`). On
Windows use `.venv\Scripts\python.exe`.

Optional v3 paths:

```bash
.venv/bin/python -m shastralab.pipeline          # v3 warehouse + Power BI marts
.venv/bin/python -m streamlit run ui/streamlit_app.py
```

Docker:

```bash
docker compose up --build
```

The image copies `cockpit/` and `tests/fixtures/pit/`; ingest is not run automatically
at startup. Build `data/pit.duckdb` on the host, or run
`docker compose run --rm api python -m shastralab.cli ingest --fixtures`.

## Offline defaults and outputs

`ingest --fixtures` writes `data/pit.duckdb` from `tests/fixtures/pit/*.parquet`. The
CLI online ingest helpers accept an injectable `fetch` but are not wired to CLI flags.
Without an LLM configuration, NL→DSL uses deterministic regex templates and the IC uses
its deterministic agents; the optional narrator must pass the same numeric verification.
The v3 pipeline writes `data/shastralab.duckdb`, `data/bi_marts/*.csv`,
`data/experiments.sqlite` and `data/audit_ledger.sqlite`. Expect most ideas to be
`JAILED` on the small fixture slice, IC calibration to stay empty until `ic backfill`,
and the three v4 BI mart CSVs to be written empty unless populated programmatically.

## Tests

```bash
.venv/bin/python -m ruff check .
.venv/bin/python -m mypy shastralab
.venv/bin/python -m pytest -q tests/v4
.venv/bin/python -m pytest -q tests --ignore=tests/v4
```

Verified on this machine: `ruff check .` clean, `mypy shastralab` clean, 112 v4 tests
passed, 145 v3 tests passed and 1 skipped (optional Kronos model cache absent). Total:
257 passed, 1 skipped.

AgentEval gate and default CLI check:

```bash
.venv/bin/python scripts/eval_gate.py
.venv/bin/python -m agenteval run --agent shastralab_rag \
  --registry evals/agenteval/agents.yaml \
  --runs-dir /tmp/agenteval \
  --no-llm-judge --no-history --quiet
```

## Documentation

- [CLI, API and reference](docs/CLI_AND_API.md): CLI commands, REST endpoints, v4
  pillar details, architecture diagram, Docker, refresh jobs, deployment, warehouse and
  marts, eval notes.
- [v4 architecture and implementation spec](docs/SHASTRALAB_V4_SPEC.md)
- [v5 architecture and implementation spec](docs/SHASTRALAB_V5_SPEC.md)
- [Causal strategy DSL grammar](shastralab/dsl/GRAMMAR.md)
- [AgentEval gate notes](evals/agenteval/README.md)
- [Power BI star-schema reference](data/bi_marts/SCHEMA.md)

## License

MIT. See [LICENSE](LICENSE).
