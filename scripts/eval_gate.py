from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _run_eval() -> dict[str, float]:
    root = Path(__file__).resolve().parent.parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from arthaquant.evals.suite import DEFAULT_CONFIGS, AgentEval

    report = AgentEval().run()
    baseline = DEFAULT_CONFIGS[0].name
    aggregate = report["configs"][baseline]["aggregate"]
    return {str(k): float(v) for k, v in aggregate.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ArthaQuant AgentEval regression gate")
    parser.add_argument("--min-faithfulness", type=float, default=0.85)
    parser.add_argument("--min-grounding", type=float, default=0.90)
    parser.add_argument("--min-citation-precision", type=float, default=0.80)
    args = parser.parse_args(argv)
    metrics = _run_eval()
    checks = [
        ("faithfulness", metrics.get("faithfulness", 0.0), args.min_faithfulness),
        (
            "numerical_grounding_accuracy",
            metrics.get("numerical_grounding_accuracy", 0.0),
            args.min_grounding,
        ),
        ("citation_precision", metrics.get("citation_precision", 0.0), args.min_citation_precision),
    ]
    print("ArthaQuant AgentEval gate")
    failed = False
    for name, actual, threshold in checks:
        passed = actual >= threshold
        failed = failed or not passed
        print(f"  {name}: {actual:.4f} >= {threshold:.4f} {'PASS' if passed else 'FAIL'}")
    print("gate: PASS" if not failed else "gate: FAIL")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
