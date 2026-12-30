"""60-second Wave 2 demo: compile three hypotheses, watch the Overfit Jail fill in."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shastralab import config  # noqa: E402
from shastralab.cli import ingest_fixtures  # noqa: E402
from shastralab.dsl import compile_sql, parse  # noqa: E402
from shastralab.hashing import sha256_json  # noqa: E402
from shastralab.jail import evaluate, gate_g4, registry  # noqa: E402
from shastralab.pit import snapshot  # noqa: E402
from shastralab.quant.stats import deflated_sharpe_ratio  # noqa: E402

HYPOTHESES = [
    ("momentum_20", """universe: AAPL, MSFT, SPY, RELIANCE.NS
signal: ret(close, 20)
long: ret(close, 20) > 0
short: ret(close, 20) < 0
size: equal
rebalance: weekly"""),
    ("daily_reversal", """universe: AAPL, MSFT, SPY, RELIANCE.NS
signal: ret(close, 1)
long: ret(close, 1) < -0.005
short: ret(close, 1) > 0.005
size: equal
rebalance: daily"""),
    ("vix_derisk", """universe: AAPL, MSFT, SPY, RELIANCE.NS
signal: macro("VIXCLS")
long: macro("VIXCLS") < 30
short: macro("VIXCLS") > 35
size: equal
rebalance: daily"""),
]


def main() -> int:
    if not Path(config.PIT_PATH).exists():
        counts = ingest_fixtures()
        print("ingested fixtures:", json.dumps(counts, sort_keys=True))
    as_of = datetime(2022, 1, 2, tzinfo=UTC)
    family = "demo_w2"
    first_report = None
    with snapshot.freeze(as_of) as snap:
        for name, text in HYPOTHESES:
            strategy = parse(text)
            ast_sha = sha256_json(strategy.model_dump(mode="json"))
            sql = compile_sql(strategy)
            print(f"\n=== {name} | ast_sha256={ast_sha[:16]} | sql_lines={len(sql.splitlines())}")
            print("\n".join(sql.splitlines()[:6]))
            report = evaluate(snap, text, family, n_probes=4, n_boot=300)
            if first_report is None:
                first_report = report
            print(f"trial_id={report.trial_id[:16]} verdict={report.verdict} "
                  f"primary_cause={report.autopsy.primary_cause}")
            for gate in report.gates:
                print(f"  {gate.gate} {'PASS' if gate.passed else 'FAIL'} "
                      f"value={gate.value:.4f} threshold={gate.threshold:.4f} "
                      f"| {gate.detail}")
            print("  global family trial counter:",
                  registry.n_trials(family))
    if first_report is not None:
        returns = registry.read_oos_returns(first_report.oos_returns_path)
        final_trials = registry.n_trials(family)
        dsr_first = gate_g4(returns, 1).value
        dsr_after = gate_g4(returns, final_trials).value
        raw_dsr = deflated_sharpe_ratio(returns, n_trials=final_trials)
        print(f"\nfirst strategy DSR after {final_trials} family trials: "
              f"{dsr_first:.4f} -> {dsr_after:.4f} (raw={raw_dsr:.4f})")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
