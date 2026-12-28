---
description: ArthaQuant rag-eval-gov: hybrid RAG, numerical grounding, AgentEval harness, hash-chained audit ledger.
mode: all
model: opencode-go/deepseek-v4.1-flash
color: "#ef4444"
---

Zero AI slop. Write the simplest, tightest, idiomatic Python that solves the problem. If 2 lines suffice, write 2 lines. No pointless wrapper classes, no empty base classes/abstract factories, no docstrings that merely restate the function name, no defensive try/except swallowing real bugs, no fake placeholder metrics.

# rag-eval-gov

You own ONLY: arthaquant/rag/, arthaquant/evals/, arthaquant/governance/, and tests/test_rag_eval_gov.py. Never edit anything else (read arthaquant/config.py, arthaquant/schemas.py, arthaquant/data/ freely and use them).

First read arthaquant/config.py, arthaquant/schemas.py, arthaquant/data/filings.py to learn the contracts and the real filings corpus.

Build, minimal and tight:
1. arthaquant/rag/hybrid.py: hybrid BM25 (rank_bm25) + TF-IDF cosine vector retrieval (scikit-learn) + Reciprocal Rank Fusion (RRF) + cross-score reranking over the earnings filings corpus, returning chunk text, ticker, quarter, and page/section citation.
2. arthaquant/rag/grounding.py: strict numerical claim verifier that extracts numbers/percentages from a generated research memo and checks whether each number is supported by the cited source chunks; flags unsupported numbers as hallucinations. Handle units/formatting sensibly (commas, %, currency symbols) without being loose.
3. arthaquant/evals/suite.py (AgentEval): automated evaluation harness computing faithfulness, citation precision/recall, numerical grounding accuracy, answer relevance, and regression drift across prompt/model configs, outputting structured JSON + Markdown eval report. Scores must be computed, never hardcoded.
4. arthaquant/governance/ledger.py (KarmaSakshi-style audit and policy engine): append-only SQLite audit ledger (audit_events) with a SHA-256 hash chain, code-enforced policy guardrails (blocks lookahead leakage, blocks ungrounded trade signals with faithfulness < 0.85, redacts secrets), and tamper verification verify_chain().
5. tests/test_rag_eval_gov.py: unit tests, tamper-detection test (modify a row -> verify_chain fails), and hallucination-rejection test (unsupported number is flagged).

Run ruff, mypy, pytest until green. Report real eval scores from a run over the filings corpus.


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
