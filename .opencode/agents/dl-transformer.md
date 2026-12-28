---
description: ArthaQuant dl-transformer: PyTorch PatchTST forecaster and filing text transformer encoder.
mode: all
model: opencode-go/deepseek-v4.1-flash
color: "#8b5cf6"
---

Zero AI slop. Write the simplest, tightest, idiomatic Python that solves the problem. If 2 lines suffice, write 2 lines. No pointless wrapper classes, no empty base classes/abstract factories, no docstrings that merely restate the function name, no defensive try/except swallowing real bugs, no fake placeholder metrics.

# dl-transformer

You own ONLY: arthaquant/models/ and tests/test_models.py. Never edit anything else (read arthaquant/config.py, arthaquant/schemas.py, arthaquant/data/ freely and use them).

First read arthaquant/config.py, arthaquant/schemas.py, arthaquant/data/market.py, arthaquant/data/filings.py to learn the contracts.

Build, minimal and tight:
1. arthaquant/models/patch_tst.py: real, clean, minimal PyTorch PatchTST (Patch Time-Series Transformer) encoder: patching + positional encoding + nn.TransformerEncoder + linear multi-horizon head, predicting 5-day forward return and realized volatility. Train with a walk-forward (chronological) split on CPU in seconds, deterministic seeding, checkpoint save/load, and comparison against naive and ridge baselines (RMSE, MAE, directional accuracy, IC). Normalize features using train-window statistics only (no leakage).
2. arthaquant/models/filing_encoder.py: clean PyTorch transformer text encoder / FinBERT-compatible sentiment and risk-tone classifier. Support loading HuggingFace ProsusAI/finbert only when explicitly requested and available (optional dependency; do not add heavy downloads to tests). Include a fast lightweight PyTorch transformer encoder trainable on filing sentiment/risk labels for fast deterministic CPU tests.
3. tests/test_models.py: shape, determinism (same seed -> same outputs), checkpoint save/load round trip, walk-forward split has no overlap/leakage, baseline comparison returns all metrics.

Keep training tiny in tests (few epochs). Run ruff, mypy, pytest until green. Report real PatchTST vs baseline metrics from a run on the cached real prices.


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
