# ArthaQuant agent rules

Zero AI slop. Write the simplest, tightest, idiomatic Python that solves the problem. If 2 lines suffice, write 2 lines. No pointless wrapper classes, no empty base classes/abstract factories, no docstrings that merely restate the function name, no defensive try/except swallowing real bugs, no fake placeholder metrics.

ArthaQuant is a Quant Equity, Macro & Earnings Research OS: real NSE/US market data, HMM regimes, GARCH volatility, walk-forward backtest with heavy stats, PyTorch PatchTST + filing text transformer, hybrid citation-grounded RAG, AgentEval harness, KarmaSakshi-style hash-chained audit ledger, FastAPI + DuckDB backend, and Power BI star-schema marts.

## Environment
- Repo: `/home/nishant/Projects/arthaquant` on Linux. (On Windows, use `.venv\Scripts\python.exe` and PowerShell 5.1 `;` chaining.)
- Python: always use `.venv/bin/python` (Python 3.13) on Linux. Installed: numpy, pandas 3, scipy, statsmodels, scikit-learn, arch, hmmlearn, torch (CPU), rank-bm25, duckdb, fastapi, uvicorn, httpx, pydantic, yfinance, pyarrow, pytest, pytest-cov, ruff, mypy.
- Checks before you finish:
  `.venv/bin/python -m ruff check .`
  `.venv/bin/python -m mypy arthaquant`
  `.venv/bin/python -m pytest -q`
  `.venv/bin/python -m pytest -q tests/v4`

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
- Power BI marts: `data/bi_marts/` CSVs. `SCHEMA.md` documents 17 schemas: 7 legacy, 7 v3 additions and 3 optional v4 tables (`fact_jail_trials`, `fact_wargame`, `fact_ic_calibration`) that the v3 pipeline currently leaves empty.

## v4 rules
Linux environment on jolly: use `.venv/bin/python` (Python 3.13) for pytest, ruff, and mypy. Read `docs/ARTHAQUANT_V4_SPEC.md` for the design; its top "Implementation status" note and `README.md` record where the built code differs from the original spec.

1. **New deps allowed: `websockets` only** (for uvicorn WS). ECharts 5.5.1 is vendored at `cockpit/vendor/echarts.min.js` with its sha256 in `cockpit/vendor/SHA256SUMS`. Nothing else.
2. Files <= 250 lines. Functions <= 50 lines. Classes are allowed **only** as Pydantic models, `@dataclass(frozen=True)` records, or `Protocol`s. No managers, factories, registries-of-registries, or base classes.
3. Every public function is fully typed. `.venv/bin/python -m mypy arthaquant` and `.venv/bin/python -m ruff check .` must stay clean. Use `pd.DataFrame` column contracts in docstrings (`columns: ts, ticker, value`).
4. **No network in tests.** `tests/v4/conftest.py` installs an autouse fixture that makes `socket.socket.connect` raise. Ingest functions take an injectable `fetch: Callable[[str], bytes]`.
5. Only `pit/snapshot.py` touches `data/pit.duckdb` for reads. Every analytic function takes `snap: Snapshot` as its first argument. That is how we enforce PIT.
6. Never print or invent a metric. Demo scripts print computed values only.
7. Time: always `datetime` in UTC with tzinfo. A naive datetime is a `ValueError`.
8. Hashing: `canonical_json(obj) = json.dumps(obj, sort_keys=True, separators=(",",":"), default=str)`. Floats are rounded to 10 significant digits before hashing. Frames are hashed with v3 `_frame_hash`.
9. Tests run on `tests/fixtures/pit/*.parquet` (real data slice). v4 test suite budget: **<= 60 s** total on a laptop.
