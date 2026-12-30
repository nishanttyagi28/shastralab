"""v4 CLI subcommands for DSL compile, Overfit Jail, war-game and contagion."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from arthaquant import config
from arthaquant.contagion import align, spillover
from arthaquant.dsl import ParseError, compile_sql, nl_to_dsl, parse, unparse
from arthaquant.hashing import sha256_json
from arthaquant.jail import evaluate
from arthaquant.pit import snapshot
from arthaquant.pit.calendar import require_utc
from arthaquant.quant.portfolio import hrp_weights
from arthaquant.wargame import montecarlo, reverse, scenarios

DEFAULT_AS_OF = "2022-01-02T00:00:00+00:00"
BOOK = ("AAPL", "MSFT", "RELIANCE.NS", "SPY", "BTC-USD")


def parse_dt(value: str) -> datetime:
    return require_utc(datetime.fromisoformat(value.strip().replace("Z", "+00:00")))


def cmd_compile(args: argparse.Namespace) -> int:
    text = str(args.text)
    try:
        strategy = parse(text) if "signal:" in text else parse(nl_to_dsl(text))
        sql = compile_sql(strategy)
    except (ParseError, ValueError) as exc:
        print(f"error={exc}")
        return 1
    print("dsl:\n" + unparse(strategy))
    print(f"ast_sha256={sha256_json(strategy.model_dump(mode='json'))}")
    print("sql:\n" + sql)
    return 0


def cmd_jail(args: argparse.Namespace) -> int:
    when = parse_dt(args.as_of)
    with snapshot.freeze(when) as snap:
        report = evaluate(
            snap, args.text, args.family, n_probes=args.n_probes, n_boot=args.n_boot
        )
    for gate in report.gates:
        state = "PASS" if gate.passed else "FAIL"
        print(f"{gate.gate} {state} value={gate.value:.4f} "
              f"threshold={gate.threshold:.4f} | {gate.detail}")
    print(f"verdict={report.verdict}")
    print(f"primary_cause={report.autopsy.primary_cause}")
    print(f"trial_id={report.trial_id}")
    return 0


def _weights_for(snap: snapshot.Snapshot, spec: str) -> pd.Series:
    if spec == "equal":
        bars = snapshot.bars_tr(snap, list(BOOK))
        names = list(dict.fromkeys(str(t) for t in bars["ticker"])) or list(BOOK)
        return pd.Series(1.0 / len(names), index=names, dtype=float)
    if spec == "hrp":
        returns = align.returns_panel(snapshot.bars_tr(snap, list(BOOK))).dropna(how="any")
        return hrp_weights(returns)
    weights = {}
    for part in spec.split(","):
        key, _, value = part.partition(":")
        if not key or not value:
            raise SystemExit(f"bad weights spec: {spec}")
        weights[key.strip()] = float(value)
    return pd.Series(weights, dtype=float)


def _run_killer_cli(snap: snapshot.Snapshot, weights: pd.Series, loss: float) -> int:
    tickers = [str(t) for t in weights.index]
    w = weights.to_numpy(dtype=float)
    model = montecarlo.regime_model(snap, tickers)
    for label, state in (("calm", 0), ("crisis", 2)):
        shock = reverse.killer_shock(model.mus[state], model.covs[state], w, loss)
        prob, one_in_n = reverse.student_tails(shock.distance, model.nu)
        top = reverse.top_contributors(shock.shock, w, tickers, k=5)
        print(f"killer[{label}] d={shock.distance:.4f} p={prob:.6g} "
              f"1-in-{one_in_n:.2f} top={top}")
    return 0


def _run_scenarios_cli(
    snap: snapshot.Snapshot, weights: pd.Series, args: argparse.Namespace
) -> int:
    library = scenarios.library(snap, list(weights.index))
    for scenario in library:
        res = montecarlo.simulate(
            snap, weights, scenario, horizon=args.horizon, n_paths=args.n_paths,
            aum=args.aum, seed=args.seed,
        )
        print(
            f"{res.scenario:22s} surv={res.survival:.4f} "
            f"CI=[{res.survival_ci[0]:.4f},{res.survival_ci[1]:.4f}] "
            f"cvar95={res.cvar95:.4f} cvar99={res.cvar99:.4f} "
            f"p_liq={res.p_liquidation:.4f} median_ruin={res.median_time_to_ruin}"
        )
    return 0


def cmd_wargame(args: argparse.Namespace) -> int:
    when = parse_dt(args.as_of)
    with snapshot.freeze(when) as snap:
        weights = _weights_for(snap, args.weights)
        print("weights=" + json.dumps(
            {str(k): round(float(v), 6) for k, v in weights.items()}, sort_keys=True))
        if args.killer:
            return _run_killer_cli(snap, weights, args.loss)
        return _run_scenarios_cli(snap, weights, args)


def cmd_contagion(args: argparse.Namespace) -> int:
    names = tuple(t.strip() for t in args.tickers.split(",") if t.strip())
    when = parse_dt(args.as_of)
    with snapshot.freeze(when) as snap:
        frame = align.info_clock_returns(snap, names)
        sample = frame.dropna(how="any").tail(args.window)
        if len(sample) > len(names) + 3:
            total, to, frm, net = spillover.dy_indices(sample, names, lags=2, horizon=10)
            matrix = spillover.dy_from_returns(sample, lags=2, horizon=10)
            print(f"total={total:.4f}")
            print("to=" + json.dumps({k: round(v, 4) for k, v in to.items()}, sort_keys=True))
            print("from=" + json.dumps({k: round(v, 4) for k, v in frm.items()}, sort_keys=True))
            print("net=" + json.dumps({k: round(v, 4) for k, v in net.items()}, sort_keys=True))
            print("matrix=" + json.dumps(matrix.round(4).tolist()))
        else:
            print("insufficient observations for spillover")
        rolling = spillover.rolling_dy(snap, names, window=args.window, lags=2)
        print(f"rolling_rows={len(rolling)}")
    return 0


def _run_script(name: str) -> int:
    import runpy

    path = Path(config.ROOT) / "scripts" / name
    try:
        runpy.run_path(str(path), run_name="__main__")
    except SystemExit as exc:
        return int(exc.code or 0)
    return 0


def demo_w2() -> int:
    return _run_script("demo_w2.py")


def demo_w3() -> int:
    return _run_script("demo_w3.py")


def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p_compile = sub.add_parser("compile")
    p_compile.add_argument("text")
    p_compile.set_defaults(func=cmd_compile)
    p_jail = sub.add_parser("jail")
    p_jail.add_argument("text")
    p_jail.add_argument("--family", default="cli")
    p_jail.add_argument("--as-of", default=DEFAULT_AS_OF)
    p_jail.add_argument("--n-probes", type=int, default=8)
    p_jail.add_argument("--n-boot", type=int, default=500)
    p_jail.set_defaults(func=cmd_jail)
    p_war = sub.add_parser("wargame")
    p_war.add_argument("--weights", default="hrp")
    p_war.add_argument("--aum", type=float, default=1e7)
    p_war.add_argument("--horizon", type=int, default=20)
    p_war.add_argument("--n-paths", type=int, default=2000)
    p_war.add_argument("--seed", type=int, default=42)
    p_war.add_argument("--as-of", default=DEFAULT_AS_OF)
    p_war.add_argument("--killer", action="store_true")
    p_war.add_argument("--loss", type=float, default=0.15)
    p_war.set_defaults(func=cmd_wargame)
    p_con = sub.add_parser("contagion")
    p_con.add_argument("--tickers", default="^NSEI,^GSPC,BTC-USD")
    p_con.add_argument("--window", type=int, default=120)
    p_con.add_argument("--as-of", default=DEFAULT_AS_OF)
    p_con.set_defaults(func=cmd_contagion)
