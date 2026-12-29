# ArthaQuant agent rules

Zero AI slop. Write the simplest, tightest, idiomatic Python that solves the problem. If 2 lines suffice, write 2 lines. No pointless wrapper classes, no empty base classes/abstract factories, no docstrings that merely restate the function name, no defensive try/except swallowing real bugs, no fake placeholder metrics.

ArthaQuant is a Quant Equity, Macro & Earnings Research OS: real NSE/US market data, HMM regimes, GARCH volatility, walk-forward backtest with heavy stats, PyTorch PatchTST + filing text transformer, hybrid citation-grounded RAG, AgentEval harness, KarmaSakshi-style hash-chained audit ledger, FastAPI + DuckDB backend, and Power BI star-schema marts.

## Environment
- Repo: C:\Users\nishant\Projects\arthaquant. Windows 11, PowerShell 5.1: chain commands with `;`, never `&&` or `||`.
- Python: always use `.venv\Scripts\python.exe` (Python 3.13). Installed: numpy, pandas 3, scipy, statsmodels, scikit-learn, arch, hmmlearn, torch (CPU), rank-bm25, duckdb, fastapi, uvicorn, httpx, pydantic, yfinance, pyarrow, pytest, pytest-cov, ruff, mypy.
- Checks before you finish:
  `.venv\Scripts\python.exe -m ruff check .`
  `.venv\Scripts\python.exe -m mypy arthaquant`
  `.venv\Scripts\python.exe -m pytest -q`

## Hard rules
- NEVER run, start, or call Ollama or any local model server.
- Do NOT run git commit, git push, git reset, or git checkout. The supervisor commits.
- Never delete files outside your owned paths. Never write secrets.
- Real data only. Never fabricate metrics, prices, or filing figures. Every reported number must come from an actual run.
- Tests must run offline and fast (use cached data / deterministic fixtures). Keep the whole test suite under ~2 minutes on CPU.
- Typed code (mypy), ruff line-length 100.

## Repo map and file ownership
| Agent | Owns (only these) |
|---|---|
| supervisor (Phase 0) | `pyproject.toml`, `arthaquant/config.py`, `arthaquant/schemas.py`, `tests/conftest.py`, `AGENTS.md`, stub creation |
| WS-A multi-asset | `arthaquant/data/market.py`, `arthaquant/quant/{volatility,stats,regimes,backtest,cross_asset}.py`, `tests/test_multi_asset.py` |
| WS-B kronos-experiments | `arthaquant/models/kronos.py`, `arthaquant/governance/experiments.py`, `scripts/fetch_kronos.py`, `tests/test_kronos.py`, `tests/test_experiments.py` |
| WS-C serving | `arthaquant/pipeline.py`, `arthaquant/refresh.py`, `arthaquant/api/app.py`, `arthaquant/bi_export/exporter.py`, `bi/build_pbip.py`, `ui/streamlit_app.py`, `Dockerfile`, `docker-compose.yml`, `.dockerignore`, `README.md`, `tests/test_api_v2.py` |
| read-only for all | Wave 1 modules (`quant/cpcv.py`, `quant/portfolio.py`, `models/ensemble.py`, `rag/agent.py`, `governance/{provenance,monitoring}.py`, `signals/`, `data/{macro,feature_store,pdf_extractor}.py`), `governance/ledger.py`, all existing tests |

Each agent edits ONLY its owned paths. Read any file; never modify another agent's files. If a shared contract (schemas.py, config.py) seems wrong, report it instead of changing it.

## Shared contracts
- Prices: `data/raw/prices.parquet` in long format with columns `date, ticker, open, high, low, close, adj_close, volume`.
- Filings corpus: `arthaquant/data/filings.py` exposes the curated real filing excerpts.
- Power BI marts: `data/bi_marts/` CSVs: dim_ticker, dim_date, fact_backtest_daily, fact_regimes_vol, fact_model_forecasts, fact_rag_evals, fact_audit_ledger.
