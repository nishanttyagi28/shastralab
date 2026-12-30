# ArthaQuant

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![PyPI](https://img.shields.io/badge/PyPI-nishanttyagi--agenteval-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![RAG](https://img.shields.io/badge/RAG-Cited-0EA5E9)

Quant equity, macro, crypto and earnings research OS: walk-forward market statistics, HMM
regimes, GARCH volatility, PyTorch PatchTST forecasts, a filing-text transformer, citation-
grounded hybrid RAG with numerical verification, an AgentEval harness, a hash-chained audit
ledger, CPCV/PBO/DSR portfolio research, a FastAPI service, a DuckDB warehouse and Power BI
star-schema marts.

Everything runs offline on cached price data and the curated filing corpus. No LLM or
external model server is required. Kronos is an optional offline benchmark.

## Demo Video (v3)

78-second 1080p walkthrough of live FastAPI `/docs` + `/health`, all four Streamlit tabs (Forecasts, Portfolio & CPCV, Research agent with citations and tool trace, Governance), and the live `eval_gate.py` (`1.00`) + `pytest` (`145 passed`) run: [Watch / download `docs/demo/arthaquant_v3_demo.mp4`](docs/demo/arthaquant_v3_demo.mp4).

## Architecture

- `arthaquant/data/market.py` fetches cached equity and crypto prices (`TICKERS` +
  `CRYPTO_TICKERS`), dropping partial bars.
- `arthaquant/pipeline.py` runs quant, regimes/vol, PatchTST, the Wave 1 ensemble, equity-only
  filings/RAG/evals, CPCV/portfolio weights, cross-asset correlation, drift monitoring and
  decision provenance, then writes the warehouse and marts.
- `arthaquant/governance/ledger.py` is an append-only SHA-256 hash-chained SQLite ledger.
  Pipeline runs append; they never delete the chain.
- `arthaquant/refresh.py` is a single-shot scheduler entry point (`--once --job daily|weekly`).
- `arthaquant/api/app.py` is a typed read-mostly FastAPI service over DuckDB/SQLite.
- `arthaquant/bi_export/exporter.py` writes the Power BI star schema CSVs and `SCHEMA.md`.
- `ui/streamlit_app.py` is a thin Streamlit client (httpx only, never imports `arthaquant`).

## Quickstart

```bash
# full pipeline: quant -> models -> RAG/evals -> ledger -> warehouse -> marts
.venv/bin/python -m arthaquant.pipeline

# API
.venv/bin/python -m uvicorn arthaquant.api.app:create_app --factory --port 8000

# Streamlit UI (API_URL defaults to http://localhost:8000)
.venv/bin/python -m streamlit run ui/streamlit_app.py
```

Windows: use `.venv\Scripts\python.exe`.

A pipeline run prints its own summary and writes verified numbers to
`data/arthaquant.duckdb`, `data/bi_marts/*.csv`, `data/experiments.sqlite` and
`data/audit_ledger.sqlite`. This README intentionally does not hardcode live metrics; inspect
the summary or API from your run.

## ArthaQuant v4 — every pixel has a receipt

v4 adds a bi-temporal PIT store, a causal strategy DSL with an 8-gate Overfit Jail, a
regime-switching war-game, information-clock contagion spillover, a claim-verified IC
debate, and governed paper-book receipts. Every v4 number is a pure function of
`(as_of, snapshot_hash, artifact_hash)`; the audit ledger keeps the hash chain.

```bash
# build the PIT store from the committed real 2020-2021 fixture slice
.venv/bin/python -m arthaquant.cli ingest --fixtures

# time machine + leakage prover
.venv/bin/python -m arthaquant.cli freeze --as-of 2020-03-11T21:00:00+00:00
.venv/bin/python -m arthaquant.cli audit --signal naive_adjclose_momentum \
  --as-of-end 2022-01-02T00:00:00+00:00
.venv/bin/python -m arthaquant.cli audit --signal momentum_20 \
  --as-of-end 2022-01-02T00:00:00+00:00

# causal DSL + Overfit Jail
.venv/bin/python -m arthaquant.cli compile "universe: AAPL, MSFT\nsignal: ret(close, 20)\nlong: ret(close, 20) > 0\nsize: equal\nrebalance: weekly"
.venv/bin/python -m arthaquant.cli jail "universe: AAPL, MSFT\nsignal: ret(close, 1)\nlong: ret(close, 1) < 0\nshort: ret(close, 1) > 0\nsize: equal\nrebalance: daily"

# war-game + spillover
.venv/bin/python -m arthaquant.cli wargame --weights hrp --aum 1e7
.venv/bin/python -m arthaquant.cli wargame --killer --loss 0.15
.venv/bin/python -m arthaquant.cli contagion --window 120

# IC debate, calibration and backfill
.venv/bin/python -m arthaquant.cli ic --ticker BTC-USD --as-of 2020-03-11T21:00:00+00:00
.venv/bin/python -m arthaquant.cli ic calibration
.venv/bin/python -m arthaquant.cli ic backfill --weekly --start 2020-01-03 --end 2020-02-07 --tickers BTC-USD

# paper book
.venv/bin/python -m arthaquant.cli paper status
.venv/bin/python -m arthaquant.cli paper tick --as-of 2020-03-11T21:00:00+00:00

# demo scripts
.venv/bin/python scripts/demo_w1.py
.venv/bin/python scripts/demo_w2.py
.venv/bin/python scripts/demo_w3.py
.venv/bin/python scripts/demo_w4.py

# API + Cockpit (all six panels on one page)
.venv/bin/python -m uvicorn arthaquant.api.app:create_app --factory --port 8000
# open http://localhost:8000/cockpit
```

The v4 REST surface lives under `/api/v4` (PIT snapshot/revisions, leakage audit, DSL
compile, jail evaluate/trials, war-game run/killer/hedge, contagion spillover, IC
debate/calibration/backfill, governance propose/approve, paper rebalance/tick/book) and
`/ws/cockpit` pushes hash-stamped panel messages. The Power BI exporter keeps the 14
existing marts unchanged and adds `fact_jail_trials`, `fact_wargame` and
`fact_ic_calibration`. Expect most hypotheses to be JAILED and IC skill over climatology
to be small; both are computed and reported honestly.

## Refresh jobs (no daemon)

`refresh.py` takes an atomic lockfile (`O_CREAT | O_EXCL`), exits `2` if another refresh is
running, `1` on failure and `0` on success.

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

## Docker (one command)

```bash
docker compose up --build
```

- API: http://localhost:8000 (`/health`, `/docs`)
- Cockpit: http://localhost:8000/cockpit (served by the API; `./cockpit` is mounted read-only)
- Legacy Streamlit UI: `docker compose --profile legacy up`, then http://localhost:8501
- `./data` is mounted into the container and `model-cache` is a named volume.

One-time Kronos weights (only network-touching Kronos path):

```bash
docker compose run --rm -e HF_HUB_OFFLINE=0 api python scripts/fetch_kronos.py
```

Refresh from the container:

```bash
docker compose run --rm api python -m arthaquant.refresh --once --job daily
```

## Live deployment

- **API (Render):** deploy `render.yaml` as a Blueprint (free Docker web service, health check `/health`).
- **UI (Streamlit Community Cloud):** point at `ui/streamlit_app.py` with `ui/requirements.txt` and
  `.streamlit/config.toml`; set the `API_URL` secret to the Render URL.
- **Portfolio hub:** `nishant-tyagi-six.vercel.app` polls `GET /health` cross-origin. CORS is open
  for GET/POST/OPTIONS, and `/health` reports `version`, `last_pipeline_run`, `asset_count` and
  `eval_summary` alongside readiness flags and table counts.

## Warehouse and marts

`data/arthaquant.duckdb` contains the legacy tables (`quant_metrics`, `backtest_daily`,
`regimes_vol`, `model_metrics`, `model_forecasts`, `filing_signals`, `agent_eval_configs`,
`agent_eval_cases`, `agent_eval_meta`, `audit_events`) and the new fact tables
(`fact_portfolio_weights`, `fact_cpcv_summary`, `fact_quantile_forecasts`,
`fact_model_benchmark`, `fact_cross_asset_corr`, `fact_drift`, `fact_experiments`).

`data/bi_marts/*.csv` keeps the legacy seven CSV headers/order frozen and adds the seven new
marts with the same names as the new DuckDB tables. Crypto rows appear in `dim_ticker`
(`asset_class=crypto`, `exchange=CRYPTO`, `currency=USD`, `sector=Digital Assets`),
`dim_date`, `fact_regimes_vol`, `fact_model_forecasts` and `fact_backtest_daily`.
`fact_rag_evals` remains equity-only.

The pipeline writes the DuckDB file atomically (`*.tmp` then `os.replace`, with retries for
Windows file locks). `bi/build_pbip.py` builds a typed semantic model with relationships and
adds a page-level `dim_ticker[asset_class] = "equity"` filter to the four existing report
pages.

## API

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

GET endpoints read DuckDB/SQLite only and return 503 when the warehouse is missing. Research
agent filing questions are equity-only (`422` for crypto tickers).

## Quality gates

```bash
.venv/bin/python -m ruff check arthaquant/pipeline.py arthaquant/refresh.py \
  arthaquant/api/app.py arthaquant/bi_export/exporter.py bi/build_pbip.py \
  ui/streamlit_app.py tests/test_api_v2.py
.venv/bin/python -m mypy arthaquant/pipeline.py arthaquant/refresh.py \
  arthaquant/api/app.py arthaquant/bi_export/exporter.py
.venv/bin/python -m pytest -q tests/test_api_v2.py tests/test_api_bi.py
```

Tests use deterministic synthetic fixtures, run offline, and monkeypatch network/model
downloads.
