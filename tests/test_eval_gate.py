from __future__ import annotations

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
EVALS = ROOT / "evals" / "agenteval"


def test_eval_gate_passes_with_defaults() -> None:
    from scripts.eval_gate import main

    assert main([]) == 0


def test_eval_gate_fails_when_threshold_unmet() -> None:
    from scripts.eval_gate import main

    assert main(["--min-citation-precision", "1.1"]) == 1


def test_eval_artifacts_parse() -> None:
    agents = yaml.safe_load((EVALS / "agents.yaml").read_text())
    cases = yaml.safe_load((EVALS / "cases.yaml").read_text())
    baseline = json.loads((EVALS / "baseline.json").read_text())
    workflow = yaml.safe_load((ROOT / "docs" / "eval-gate.yml.example").read_text())
    assert agents["agents"]["shastralab_rag"]["enabled"] is True
    assert 6 <= len(cases) <= 12
    assert baseline["adapter"] == "shastralab_rag"
    assert "eval-gate" in workflow["jobs"]
