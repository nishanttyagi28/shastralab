# ArthaQuant

Quant equity, macro and earnings research OS: walk-forward market statistics, HMM regimes,
GARCH volatility, PyTorch PatchTST forecasts, a filing-text transformer, citation-grounded
hybrid RAG with numerical verification, an AgentEval harness, a hash-chained audit ledger,
a FastAPI service, a DuckDB warehouse and Power BI star-schema marts.

Everything runs offline on the cached NSE/US price parquet and the curated filing corpus.
No LLM or external model server is required.

## Architecture

```mermaid
flowchart LR
    P[(data/raw/prices.parquet)] --> Q[Quant suite\nHMM regimes, GARCH(1,1),\nheavy stats, walk-forward backtest]
    P --> M[PatchTST\n5-day return + RV\nRidge / naive baselines]
    F[Curated NSE / SEC filings] --> T[Filing transformer\nsentiment + risk tone]
    F --> R[Hybrid RAG\nBM25 + TF-IDF + RRF + cross rerank]
    R --> E[AgentEval\nfaithfulness, citation precision,\nnumerical grounding, drift]
    Q --> A[(KarmaSakshi audit ledger\ndata/audit_ledger.sqlite)]
    M --> A
    T --> A
    E --> A
    Q --> W[(DuckDB warehouse\ndata/arthaquant.duckdb)]
    M --> W
    E --> W
    A --> W
    W --> B[Power BI star schema\ndata/bi_marts/*.csv]
    W --> API[FastAPI\n/api/v1/*]
    R --> API
    A --> API
```

Every signal is causal: regimes, GARCH forecasts and model folds only use data up to each
decision date. Backtest returns are realised on the next bar net of 10 bps cost and 5 bps
slippage. The pipeline is seeded (`SEED = 42`) and reproducible.

## Verified pipeline run

Run on the cached real prices: 6 tickers (`AAPL`, `HDFCBANK.NS`, `INFY.NS`, `MSFT`,
`RELIANCE.NS`, `TCS.NS`), 4,448 daily bars, 2024-01-01 to 2026-12-28.

| Area | Metric | Value |
|---|---|---|
| Portfolio backtest (equal-weight 20d momentum) | total return / CAGR | -8.71% / -2.92% |
| | Sharpe / Deflated Sharpe (`n_trials=6`) | -0.2944 / 0.0351 |
| | Sortino / annualised volatility | -0.4364 / 8.77% |
| | max drawdown / Calmar | -17.48% / -0.1670 |
| | win rate / trades | 47.82% / 385 |
| | CVaR 95% historical / Cornish-Fisher | -1.20% / -1.57% |
| Regimes + volatility | regime rows | 2,930 |
| | Bull / Sideways / Stress rows | 913 / 1,416 / 601 |
| | latest average GARCH annualised sigma | 0.2613 |
| PatchTST 5-day forward return | RMSE patchtst / ridge / naive | 0.03917 / 0.06805 / 0.05395 |
| | patchtst mean rank IC | -0.0373 |
| Filing encoder | weak-label accuracy sentiment / risk | 1.0000 / 1.0000 |
| AgentEval baseline (`hybrid-strict-v1`) | faithfulness / citation precision | 1.0000 / 0.5833 |
| | numerical grounding / answer relevance | 1.0000 / 0.3872 |
| Audit ledger | events / chain valid | 4 / `True` |

The negative momentum Sharpe on this sample is reported as-is; the backtest is a real
walk-forward evaluation, not a tuned showcase.

## Warehouse and Power BI marts

`python -m arthaquant.pipeline` writes:

- `data/arthaquant.duckdb` — tables: `quant_metrics`, `backtest_daily`, `regimes_vol`,
  `model_metrics`, `model_forecasts`, `filing_signals`, `agent_eval_configs`,
  `agent_eval_cases`, `agent_eval_meta`, `audit_events`.
- `data/bi_marts/*.csv` + `data/bi_marts/SCHEMA.md` (keys, relationships, DAX measures).

Mart row counts from the verified run:

| mart | rows |
|---|---|
| `dim_ticker.csv` | 7 |
| `dim_date.csv` | 776 |
| `fact_backtest_daily.csv` | 5,217 |
| `fact_regimes_vol.csv` | 2,930 |
| `fact_model_forecasts.csv` | 18 |
| `fact_rag_evals.csv` | 24 |
| `fact_audit_ledger.csv` | 4 |

Dates are ISO `yyyy-mm-dd`, UTF-8, and every fact row joins to `dim_ticker` (by `ticker`)
and `dim_date` (by `date`).

Each pipeline run starts a fresh hash chain at `data/audit_ledger.sqlite` (append-only and
hash-chained during the run, with API RAG queries appending to the same chain afterwards),
so reruns produce the same 4 pipeline events. Latest forecasts are dated as of each ticker's
last observed price date (`2026-12-28` US, `2026-12-24` NSE) using a causal feature-only
window. `.gitignore` does not ignore `*.sqlite`; the file is intentionally left under
`data/` (not deleted, not added to `.gitignore`).

## Power BI dashboard

Open `bi/ArthaQuant.pbip` in Power BI Desktop. The report reads the CSV marts in `data/bi_marts`.
If the files move, change the `DataFolder` parameter in Power Query.

The report uses a white canvas, dark text and a light theme (`arthaquant-light.json`).
Pages:

1. **Portfolio & Backtest** — equity curve, drawdown, and return, Sharpe, max drawdown, CVaR (95%) and trades by ticker.
2. **Regimes & Volatility** — HMM regime days by ticker, GARCH volatility against realized volatility, and the regime mix.
3. **Return Forecasts** — 5-day RMSE and MAE for PatchTST, naive and ridge, plus the latest PatchTST forecast.
4. **Filing QA & Audit** — faithfulness, numeric accuracy and citation scores by retrieval config and eval case, plus the hash-chained audit log.

![Portfolio and Backtest](docs/screenshots/01_portfolio_backtest.png)

![Regimes and Volatility](docs/screenshots/02_regimes_volatility.png)

![Return Forecasts](docs/screenshots/03_return_forecasts.png)

![Filing QA and Audit](docs/screenshots/04_filing_qa_audit.png)

## API

```powershell
.venv\Scripts\python.exe -m uvicorn arthaquant.api.app:app --port 8000
```

| method | path | returns |
|---|---|---|
| GET | `/health` | warehouse/ledger readiness and table row counts |
| GET | `/api/v1/quant/backtest?ticker=PORTFOLIO` | walk-forward metrics, Sharpe, Deflated Sharpe, CVaR, regimes |
| GET | `/api/v1/models/forecasts` | latest 5-day PatchTST/Ridge/naive forecasts + validation metrics |
| POST | `/api/v1/rag/query` | hybrid retrieval, grounded answer, citations, numerical verification, audit write |
| GET | `/api/v1/evals/summary` | AgentEval aggregate scores and drift vs baseline |
| GET | `/api/v1/governance/audit?limit=20` | hash-chain verification status and recent audit events |

Example RAG request:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/v1/rag/query `
  -ContentType "application/json" `
  -Body '{"query":"What did TCS report for revenue and operating margin in Q1 FY2026?","ticker":"TCS.NS","top_k":3}'
```

## Quickstart

```powershell
# 1. full offline pipeline: quant -> models -> RAG/evals -> ledger -> warehouse -> marts
.venv\Scripts\python.exe -m arthaquant.pipeline

# 2. API
.venv\Scripts\python.exe -m uvicorn arthaquant.api.app:app --port 8000

# 3. quality gates
.venv\Scripts\python.exe -m ruff check .
.venv\Scripts\python.exe -m mypy arthaquant
.venv\Scripts\python.exe -m pytest -q
```

The pipeline takes roughly 50 seconds on CPU with the cached data. Tests use deterministic
synthetic fixtures and finish in about 25 seconds.

## Layout

| path | role |
|---|---|
| `arthaquant/data/` | cached real prices loader and curated filing excerpts |
| `arthaquant/quant/` | HMM regimes, GARCH(1,1), heavy statistics, walk-forward backtester |
| `arthaquant/models/` | PyTorch PatchTST and filing sentiment/risk transformer |
| `arthaquant/rag/` | BM25 + TF-IDF hybrid retriever and numerical grounding verifier |
| `arthaquant/evals/` | AgentEval harness with baseline drift |
| `arthaquant/governance/` | KarmaSakshi SHA-256 hash-chained SQLite audit ledger |
| `arthaquant/pipeline.py` | end-to-end orchestration, DuckDB warehouse and summary |
| `arthaquant/api/app.py` | typed FastAPI backend over warehouse, RAG and ledger |
| `arthaquant/bi_export/exporter.py` | star-schema mart builder, CSV exporter and `SCHEMA.md` |
| `tests/` | data, quant, model, RAG/eval/governance, API and BI tests |
| `bi/` | Power BI project (`ArthaQuant.pbip`), light theme and `build_pbip.py` |
| `docs/screenshots/` | Power BI page screenshots |
