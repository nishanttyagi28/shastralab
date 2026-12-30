# AgentEval gate

```bash
.venv/bin/python scripts/eval_gate.py
```

Runs the in-process `shastralab/evals/suite.py` `AgentEval` suite (12 filing cases
derived from `shastralab/data/filings.py`, two extractive configs `hybrid-strict-v1` and
`hybrid-loose-v2`) and, unless `--skip-agenteval-cli` is passed, the
`nishanttyagi-agenteval` regression comparison against `baseline.json`. The script sets
`SHASTRA_RAG_BACKEND=cited` if it is unset. Default thresholds: faithfulness ≥ 0.85,
numerical grounding ≥ 0.90, citation precision ≥ 0.85. Use
`--min-faithfulness`, `--min-grounding` and `--min-citation-precision` to override them.

Current gate output on this machine:

```text
ShastraLab AgentEval gate
  faithfulness: 1.0000 >= 0.8500 PASS
  numerical_grounding_accuracy: 1.0000 >= 0.9000 PASS
  citation_precision: 1.0000 >= 0.8500 PASS
agenteval CLI check: PASS
gate: PASS
```

## YAML cases: RAG smoke vs v4 IC verifier contracts

- `cases.yaml` holds the 6 filing RAG smoke cases (`tags: [smoke, grounding, citation]`)
  for real curated NSE/US filings. It is the `shastralab_rag` adapter's `golden_suite`,
  matches the 6 results in `baseline.json`, and the default CLI run (no `--tag`) passes
  all 6.
- `v4_ic_cases.yaml` holds the 6 v4 IC verifier/narrator contract cases (`tags: [ic,
  ic_verifier, verifier]` or `narrator`): expected verdicts `UNCITED`,
  `SQL_HASH_TAMPER`, `NUMBER_NOT_IN_RESULT`, `FUTURE_DOC_SPAN`, `verified` and
  `dropped` for `shastralab/ic/verifier.py` and `shastralab/ic/narrator.py`. The generic
  `shastralab_rag` adapter only exposes `retrieve`, not a `verify_claim` tool, so this
  file is not wired into the adapter's golden suite. The contracts themselves are
  covered by `tests/v4/test_ic.py` and `tests/v4/test_calibration.py`.

Reproduce the CLI check (offline, writes only to the chosen runs directory):

```bash
.venv/bin/python -m agenteval run --agent shastralab_rag \
  --registry evals/agenteval/agents.yaml \
  --runs-dir /tmp/agenteval_smoke \
  --no-llm-judge --no-history --quiet
.venv/bin/python -m agenteval compare --agent shastralab_rag \
  --registry evals/agenteval/agents.yaml --runs-dir /tmp/agenteval_smoke
```

Golden cases must stay deterministic and grounded in real filings. After an intentional
behavior change, refresh the baseline:

```bash
.venv/bin/python -m agenteval run --agent shastralab_rag \
  --registry evals/agenteval/agents.yaml --no-llm-judge --no-history
cp evals/agenteval/runs/<newest-run>.json evals/agenteval/baseline.json
rm -rf evals/agenteval/runs
```
