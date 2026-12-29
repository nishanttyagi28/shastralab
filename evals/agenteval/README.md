# AgentEval gate

```bash
pip install -e ".[eval]"
python scripts/eval_gate.py
```

Runs the deterministic ArthaQuant suite plus the `nishanttyagi-agenteval` regression
comparison against `baseline.json`. Use `--skip-agenteval-cli` for in-process only.
Golden cases in `cases.yaml` must stay deterministic and grounded in real filings.

After an intentional behavior change, refresh the baseline:

```bash
python -m agenteval run --agent arthaquant_rag --registry evals/agenteval/agents.yaml --no-llm-judge --no-history
cp evals/agenteval/runs/<newest-run>.json evals/agenteval/baseline.json
rm -rf evals/agenteval/runs
```
