# AgentEval gate

```bash
.venv/bin/python scripts/eval_gate.py
```

Runs the in-process `arthaquant/evals/suite.py` `AgentEval` suite (12 filing cases
derived from `arthaquant/data/filings.py`, two extractive configs `hybrid-strict-v1` and
`hybrid-loose-v2`) and, unless `--skip-agenteval-cli` is passed, the
`nishanttyagi-agenteval` regression comparison against `baseline.json`. The script sets
`ARTHA_RAG_BACKEND=cited` if it is unset. Default thresholds: faithfulness ≥ 0.85,
numerical grounding ≥ 0.90, citation precision ≥ 0.85. Use
`--min-faithfulness`, `--min-grounding` and `--min-citation-precision` to override them.

Current gate output on this machine at commit `b789359`:

```text
ArthaQuant AgentEval gate
  faithfulness: 1.0000 >= 0.8500 PASS
  numerical_grounding_accuracy: 1.0000 >= 0.9000 PASS
  citation_precision: 1.0000 >= 0.8500 PASS
agenteval CLI check: PASS
gate: PASS
```

## YAML cases: RAG smoke vs v4 IC verifier contracts

`cases.yaml` has 12 entries in two groups:

- **6 filing RAG smoke cases** (`tags: [smoke, grounding, citation]`): grounded answers
  for real curated NSE/US filings. These are the six cases run by the `arthaquant_rag`
  adapter in the eval gate's CLI check (`--tag smoke`) and the six case results stored
  in `baseline.json`.
- **6 v4 IC verifier/narrator contract cases** (`tags: [ic, ic_verifier, verifier]` or
  `narrator`): expected verdicts `UNCITED`, `SQL_HASH_TAMPER`, `NUMBER_NOT_IN_RESULT`,
  `FUTURE_DOC_SPAN`, `verified` and `dropped` for `arthaquant/ic/verifier.py` and
  `arthaquant/ic/narrator.py`. The generic `arthaquant_rag` adapter only exposes
  `retrieve`, not a `verify_claim` tool, so a full run of all 12 YAML cases through that
  adapter fails these six. The verifier and narrator contracts themselves are covered
  by `tests/v4/test_ic.py` and `tests/v4/test_calibration.py`; do not treat the
  `--tag smoke` gate as exercising them.

Reproduce the CLI smoke check (offline, writes only to the chosen runs directory):

```bash
.venv/bin/python -m agenteval run --agent arthaquant_rag \
  --registry evals/agenteval/agents.yaml \
  --runs-dir /tmp/agenteval_smoke \
  --no-llm-judge --no-history --quiet --tag smoke
.venv/bin/python -m agenteval compare --agent arthaquant_rag \
  --registry evals/agenteval/agents.yaml --runs-dir /tmp/agenteval_smoke
```

Golden cases must stay deterministic and grounded in real filings. After an intentional
behavior change, refresh the smoke baseline:

```bash
.venv/bin/python -m agenteval run --agent arthaquant_rag \
  --registry evals/agenteval/agents.yaml --no-llm-judge --no-history --tag smoke
cp evals/agenteval/runs/<newest-run>.json evals/agenteval/baseline.json
rm -rf evals/agenteval/runs
```
