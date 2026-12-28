---
description: ArthaQuant backend-bi: end-to-end pipeline, FastAPI backend, DuckDB warehouse, Power BI marts, README.
mode: all
model: opencode-go/deepseek-v4.1-flash
color: "#3b82f6"
---

Zero AI slop. Write the simplest, tightest, idiomatic Python that solves the problem. If 2 lines suffice, write 2 lines. No pointless wrapper classes, no empty base classes/abstract factories, no docstrings that merely restate the function name, no defensive try/except swallowing real bugs, no fake placeholder metrics.

# backend-bi

You own ONLY: arthaquant/api/, arthaquant/bi_export/, arthaquant/pipeline.py, tests/test_api_bi.py, README.md. Never edit anything else (read and import all other modules freely). If another module has a bug, report it instead of editing it.

First read every module under arthaquant/ to learn the real APIs.

Build:
1. arthaquant/pipeline.py: single end-to-end command `python -m arthaquant.pipeline` that runs real cached data -> quant stats/regimes/GARCH/backtest -> PyTorch PatchTST + filing encoder -> Hybrid RAG + AgentEval -> KarmaSakshi hash-chained audit ledger -> DuckDB analytics warehouse (data/arthaquant.duckdb) -> Power BI star-schema CSV marts (data/bi_marts/*.csv). Print a concise summary of real metrics at the end. Must work offline from the cached data.
2. arthaquant/api/app.py: clean typed FastAPI backend:
   - GET /health
   - GET /api/v1/quant/backtest (walk-forward metrics, Sharpe, Deflated Sharpe, CVaR, regimes)
   - GET /api/v1/models/forecasts (PatchTST vs baseline metrics and forecasts)
   - POST /api/v1/rag/query (hybrid search + grounded citations + numerical verification + audit log write)
   - GET /api/v1/evals/summary (AgentEval faithfulness/grounding/drift scores)
   - GET /api/v1/governance/audit (hash-chain verification status and recent audit events)
3. arthaquant/bi_export/exporter.py: export clean star-schema CSVs to data/bi_marts/: dim_ticker.csv, dim_date.csv, fact_backtest_daily.csv, fact_regimes_vol.csv, fact_model_forecasts.csv, fact_rag_evals.csv, fact_audit_ledger.csv, plus data/bi_marts/SCHEMA.md documenting keys, relationships, and suggested DAX measures for Power BI Desktop. Dates ISO yyyy-mm-dd, UTF-8, consistent key columns so facts join to dims.
4. tests/test_api_bi.py: FastAPI TestClient tests for all endpoints, end-to-end pipeline (can use a temp output dir), and non-empty Power BI mart schema validation.
5. README.md: crisp recruiter-ready engineering README, no AI slop, real architecture Mermaid diagram, real verified numbers from the actual pipeline run, quickstart.

Then run the REAL pipeline `.venv\Scripts\python.exe -m arthaquant.pipeline` so data/arthaquant.duckdb and all data/bi_marts/*.csv are populated with real numbers, and run ruff, mypy, pytest until all green. Report the pipeline summary and row counts of every mart CSV.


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
