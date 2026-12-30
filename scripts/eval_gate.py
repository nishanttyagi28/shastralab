from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REGISTRY = ROOT / "evals/agenteval/agents.yaml"
AGENT = "shastralab_rag"


def _run_agent_eval() -> dict[str, float]:
    os.environ.setdefault("SHASTRA_RAG_BACKEND", "cited")
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from shastralab.evals.suite import DEFAULT_CONFIGS, AgentEval

    report = AgentEval().run()
    aggregate = report["configs"][DEFAULT_CONFIGS[0].name]["aggregate"]
    return {str(k): float(v) for k, v in aggregate.items()}


def _run_agenteval_cli() -> bool:
    if importlib.util.find_spec("agenteval") is None or not REGISTRY.is_file():
        print("agenteval CLI check: SKIP (agenteval or registry unavailable)")
        return True
    base = [sys.executable, "-m", "agenteval"]
    with tempfile.TemporaryDirectory(prefix="shastralab-agenteval-") as tmp:
        run = subprocess.run(
            [
                *base,
                "run",
                "--agent",
                AGENT,
                "--registry",
                str(REGISTRY),
                "--runs-dir",
                tmp,
                "--no-llm-judge",
                "--no-history",
                "--quiet",
                "--tag",
                "smoke",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if run.returncode != 0:
            print(f"agenteval run: FAIL\n{run.stderr.strip()}")
            return False
        compare = subprocess.run(
            [
                *base,
                "compare",
                "--agent",
                AGENT,
                "--registry",
                str(REGISTRY),
                "--runs-dir",
                tmp,
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    if compare.returncode != 0:
        print("agenteval CLI check: FAIL")
        print(compare.stdout.strip())
        print(compare.stderr.strip())
        return False
    print("agenteval CLI check: PASS")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ShastraLab AgentEval regression gate")
    parser.add_argument("--min-faithfulness", type=float, default=0.85)
    parser.add_argument("--min-grounding", type=float, default=0.90)
    parser.add_argument("--min-citation-precision", type=float, default=0.85)
    parser.add_argument("--skip-agenteval-cli", action="store_true")
    args = parser.parse_args(argv)
    metrics = _run_agent_eval()
    checks = [
        ("faithfulness", metrics.get("faithfulness", 0.0), args.min_faithfulness),
        (
            "numerical_grounding_accuracy",
            metrics.get("numerical_grounding_accuracy", 0.0),
            args.min_grounding,
        ),
        ("citation_precision", metrics.get("citation_precision", 0.0), args.min_citation_precision),
    ]
    print("ShastraLab AgentEval gate")
    passed = True
    for name, actual, threshold in checks:
        ok = actual >= threshold
        passed = passed and ok
        print(f"  {name}: {actual:.4f} >= {threshold:.4f} {'PASS' if ok else 'FAIL'}")
    if not args.skip_agenteval_cli:
        passed = _run_agenteval_cli() and passed
    print("gate: PASS" if passed else "gate: FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
