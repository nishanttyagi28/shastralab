from __future__ import annotations

import sqlite3
import subprocess
import sys
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from shastralab.governance.ledger import AuditLedger
from shastralab.governance.monitoring import (
    check_eval_drift,
    check_prediction_drift,
    ks_drift_test,
    population_stability_index,
    run_monitoring_report,
)
from shastralab.governance.provenance import (
    DecisionProvenance,
    get_provenance_chain,
    record_decision,
)
from shastralab.rag.agent import (
    ResearchAgent,
    ResearchReport,
    tool_fetch_forecast,
    tool_query_duckdb,
    tool_run_backtest,
    tool_search_filings,
)
from shastralab.signals import ProductionSignalConfig, generate_production_signals

ROOT = Path(__file__).resolve().parent.parent


def _sample_prices(tickers: tuple[str, ...] = ("TCS.NS", "AAPL"), n: int = 80) -> pd.DataFrame:
    dates = pd.bdate_range("2025-01-01", periods=n)
    rng = np.random.default_rng(7)
    frames = []
    for ticker in tickers:
        close = 100.0 * np.cumprod(1.0 + rng.normal(0.001, 0.01, n))
        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "ticker": ticker,
                    "open": close,
                    "high": close * 1.01,
                    "low": close * 0.99,
                    "close": close,
                    "adj_close": close,
                    "volume": 1_000_000.0,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _write_warehouse(path: Path, last_date: date) -> None:
    conn = duckdb.connect(str(path))
    conn.execute(
        "CREATE TABLE regimes_vol (date DATE, ticker VARCHAR, regime_name VARCHAR, "
        "probability DOUBLE, sigma_annual DOUBLE)"
    )
    conn.execute(
        "INSERT INTO regimes_vol VALUES (?, 'TCS.NS', 'Bull', 0.82, 0.19), "
        "(?, 'TCS.NS', 'Stress', 0.61, 0.31)",
        [last_date, last_date],
    )
    conn.execute(
        "CREATE TABLE model_forecasts (date DATE, ticker VARCHAR, horizon_days INTEGER, "
        "model VARCHAR, pred_return DOUBLE, pred_rv DOUBLE)"
    )
    conn.execute(
        "INSERT INTO model_forecasts VALUES (?, 'TCS.NS', 5, 'patchtst', 0.012, 0.02), "
        "(?, 'TCS.NS', 5, 'ridge', -0.004, 0.03)",
        [last_date, last_date],
    )
    conn.close()


def test_query_duckdb_read_only_guard(tmp_path: Path) -> None:
    db_path = tmp_path / "wh.duckdb"
    conn = duckdb.connect(str(db_path))
    conn.execute("CREATE TABLE t (x INTEGER, y VARCHAR)")
    conn.execute("INSERT INTO t VALUES (1, 'a'), (2, 'b')")
    conn.close()
    rows = tool_query_duckdb("SELECT x, y FROM t ORDER BY x", db_path)
    assert rows == [{"x": 1, "y": "a"}, {"x": 2, "y": "b"}]
    bad_queries = [
        "DROP TABLE t",
        "DELETE FROM t",
        "INSERT INTO t VALUES (3, 'c')",
        "UPDATE t SET x = 9",
        "CREATE TABLE z (a INTEGER)",
        "SELECT 1; DROP TABLE t",
        "PRAGMA table_info('t')",
        "",
    ]
    for sql in bad_queries:
        with pytest.raises(ValueError):
            tool_query_duckdb(sql, db_path)


def test_research_agent_end_to_end_with_audit(tmp_path: Path) -> None:
    prices_path = tmp_path / "prices.parquet"
    prices = _sample_prices(("TCS.NS",))
    prices.to_parquet(prices_path, index=False)
    db_path = tmp_path / "wh.duckdb"
    last_date = pd.Timestamp(prices["date"].max()).date()
    _write_warehouse(db_path, last_date)
    ledger = AuditLedger(tmp_path / "audit.db")
    agent = ResearchAgent(db_path=db_path, prices_path=prices_path, ledger=ledger)
    question = "What did TCS report for revenue and operating margin in Q1 FY2026?"
    report = agent.research("TCS.NS", question)
    assert isinstance(report, ResearchReport)
    assert report.ticker == "TCS.NS"
    assert report.question == question
    names = {step.tool_name for step in report.steps}
    assert {
        "query_duckdb",
        "run_backtest",
        "fetch_forecast",
        "search_filings",
        "verify_grounding",
        "audit_ledger",
    } <= names
    statuses = {step.tool_name: step.status for step in report.steps}
    assert all(statuses[n] == "ok" for n in ("query_duckdb", "run_backtest", "fetch_forecast"))
    assert report.grounded is True
    assert report.citations and report.citations[0].chunk_id == "TCS.NS-Q1FY26"
    assert len(report.rag_context_hash) == 64
    assert "63,437" in report.synthesis
    events = ledger.events()
    assert events[-1].action == "rag_research"
    assert report.audit_hash == events[-1].hash
    assert ledger.verify_chain()


def test_research_agent_degrades_without_warehouse(tmp_path: Path) -> None:
    prices_path = tmp_path / "prices.parquet"
    prices = _sample_prices(("TCS.NS",))
    prices.to_parquet(prices_path, index=False)
    assert tool_fetch_forecast("TCS.NS", tmp_path / "missing.duckdb")["available"] is False
    backtest = tool_run_backtest("TCS.NS", prices_path)
    assert backtest["ticker"] == "TCS.NS"
    assert "sharpe" in backtest
    hits = tool_search_filings("TCS revenue operating margin", "TCS.NS", k=2)
    assert hits and hits[0].ticker == "TCS.NS"
    ledger = AuditLedger(tmp_path / "audit.db")
    agent = ResearchAgent(
        db_path=tmp_path / "missing.duckdb", prices_path=prices_path, ledger=ledger
    )
    report = agent.research("TCS.NS", "TCS revenue and operating margin Q1 FY2026")
    statuses = {step.tool_name: step.status for step in report.steps}
    assert statuses["query_duckdb"] == "ok"
    assert statuses["run_backtest"] == "ok"
    assert statuses["fetch_forecast"] == "unavailable"
    assert statuses["search_filings"] == "ok"
    assert report.grounded is True
    assert ledger.verify_chain()

    bare = ResearchAgent(
        db_path=tmp_path / "nope.duckdb",
        prices_path=tmp_path / "no_prices.parquet",
        ledger=AuditLedger(tmp_path / "audit2.db"),
    )
    fallback = bare.research("TCS.NS", "TCS revenue Q1 FY2026")
    fallback_statuses = {step.tool_name: step.status for step in fallback.steps}
    assert fallback_statuses["query_duckdb"] == "unavailable"
    assert fallback_statuses["run_backtest"] == "unavailable"
    assert fallback.audit_hash


def test_decision_provenance_record_and_chain(tmp_path: Path) -> None:
    ledger = AuditLedger(tmp_path / "audit.db")
    first = record_decision(
        ledger,
        "sig-1",
        date(2025, 1, 2),
        "TCS.NS",
        "BUY",
        0.5,
        "v2",
        "feat-1",
        rag_context_hash="ctx123",
        rationale="positive forecast",
    )
    second = record_decision(
        ledger,
        signal_id="sig-2",
        as_of="2025-01-03",
        ticker="AAPL",
        action="HOLD",
        position=0.0,
        model_version="v2",
        feature_version="feat-1",
        rationale="stale data",
    )
    assert isinstance(first, DecisionProvenance)
    assert first.ledger_seq == 1
    assert second.ledger_seq == 2
    assert first.ledger_hash != second.ledger_hash
    assert first.as_of == date(2025, 1, 2)
    assert ledger.verify_chain()
    chain = get_provenance_chain(ledger)
    assert [item.signal_id for item in chain] == ["sig-1", "sig-2"]
    assert chain[0].rag_context_hash == "ctx123"
    tcs = get_provenance_chain(ledger, ticker="TCS.NS")
    assert len(tcs) == 1 and tcs[0].signal_id == "sig-1"
    assert get_provenance_chain(ledger, limit=1)[0].signal_id == "sig-2"
    with pytest.raises(ValueError):
        record_decision(ledger, "bad", date(2025, 1, 4), "TCS.NS", "WAIT", 0.0, "v2", "f")


def test_provenance_chain_detects_tampering(tmp_path: Path) -> None:
    db_path = tmp_path / "audit.db"
    ledger = AuditLedger(db_path)
    record_decision(ledger, "sig-1", date(2025, 1, 2), "TCS.NS", "BUY", 0.5, "v2", "f")
    assert get_provenance_chain(ledger)
    conn = sqlite3.connect(db_path)
    conn.execute("UPDATE audit_events SET payload = ? WHERE seq = 1", ('{"tampered": true}',))
    conn.commit()
    conn.close()
    with pytest.raises(ValueError):
        get_provenance_chain(ledger)


def test_psi_and_ks_data_drift_identical_vs_shifted() -> None:
    rng = np.random.default_rng(42)
    base = rng.normal(0.0, 1.0, 500)
    assert population_stability_index(base, base.copy()) == pytest.approx(0.0, abs=1e-9)
    ks_same = ks_drift_test(base, base.copy())
    assert ks_same["stat"] == pytest.approx(0.0)
    assert ks_same["drifted"] is False
    shifted = base + 1.5
    assert population_stability_index(base, shifted) > 0.25
    ks_shifted = ks_drift_test(base, shifted)
    assert ks_shifted["stat"] > 0.5
    assert ks_shifted["p_value"] < 0.05
    assert ks_shifted["drifted"] is True


def test_prediction_and_eval_drift_alerts() -> None:
    base = np.linspace(-1.0, 1.0, 120)
    no_drift = check_prediction_drift(base, base.copy())
    assert no_drift.drifted is False
    shifted = check_prediction_drift(base, base + 0.5)
    assert shifted.drifted is True
    assert shifted.statistic > 2.0
    error_drift = check_prediction_drift(
        base, base.copy(), baseline_errors=np.zeros(120), current_errors=np.ones(120)
    )
    assert error_drift.drifted is True
    alerts = check_eval_drift(
        {"faithfulness": 0.80, "citation_precision": 1.0},
        {"faithfulness": 1.0, "citation_precision": 1.0},
        max_drop=0.05,
    )
    assert len(alerts) == 1
    assert alerts[0].metric == "faithfulness"
    assert alerts[0].drifted is True
    assert check_eval_drift({"faithfulness": 0.97}, {"faithfulness": 1.0}, max_drop=0.05) == []


def test_monitoring_report_status_and_alerts() -> None:
    rng = np.random.default_rng(0)
    expected = rng.normal(0.0, 1.0, 300)
    same_report = run_monitoring_report(
        {"f1": expected, "f2": expected},
        {"f1": expected.copy(), "f2": expected.copy()},
        expected,
        expected.copy(),
    )
    assert same_report.status == "ok"
    assert same_report.alerts == []
    drifted_report = run_monitoring_report(
        {"f1": expected, "f2": expected},
        {"f1": expected + 2.0, "f2": expected.copy()},
        expected,
        expected + 2.0,
    )
    assert drifted_report.status == "alert"
    kinds = {alert.kind for alert in drifted_report.alerts}
    assert {"data", "prediction"} <= kinds
    eval_report = run_monitoring_report(
        {"f1": expected},
        {"f1": expected.copy()},
        expected,
        expected.copy(),
        current_eval={"faithfulness": 0.70},
        baseline_eval={"faithfulness": 0.95},
    )
    assert eval_report.status == "alert"
    assert eval_report.alerts[0].kind == "eval"


def test_production_signals_stress_dampening_cap_and_provenance(tmp_path: Path) -> None:
    dates = pd.bdate_range("2025-01-01", periods=3)
    prices = pd.DataFrame(
        {
            "date": dates,
            "ticker": ["AAA"] * 3,
            "open": [100.0, 101.0, 102.0],
            "high": [101.0, 102.0, 103.0],
            "low": [99.0, 100.0, 101.0],
            "close": [100.0, 101.0, 102.0],
            "adj_close": [100.0, 101.0, 102.0],
            "volume": [1_000_000.0] * 3,
        }
    )
    as_of = dates[-1].date()
    forecasts = pd.DataFrame(
        {
            "date": [dates[-1]],
            "ticker": ["AAA"],
            "horizon_days": [5],
            "model": ["patchtst"],
            "pred_return": [0.04],
        }
    )
    bull = pd.DataFrame({"date": [dates[-1]], "ticker": ["AAA"], "regime_name": ["Bull"]})
    stress = bull.assign(regime_name="Stress")
    ledger = AuditLedger(tmp_path / "audit.db")
    config = ProductionSignalConfig(
        max_abs_position=0.8, model_version="v2", feature_version="feat-v2"
    )
    signals = generate_production_signals(
        prices,
        forecasts,
        regimes_df=bull,
        ledger=ledger,
        rag_context_hash="rag-hash",
        config=config,
        as_of=as_of,
    )
    assert len(signals) == 1
    signal = signals[0]
    assert signal.action == "BUY"
    assert signal.position == pytest.approx(0.8)
    assert signal.rag_context_hash == "rag-hash"
    assert signal.ledger_seq == 1
    assert signal.ledger_hash
    stress_signals = generate_production_signals(
        prices, forecasts, regimes_df=stress, config=config, as_of=as_of
    )
    assert stress_signals[0].action == "BUY"
    assert stress_signals[0].position == pytest.approx(0.4)
    capped = generate_production_signals(
        prices,
        forecasts.assign(pred_return=5.0),
        regimes_df=bull,
        config=ProductionSignalConfig(max_abs_position=0.25),
        as_of=as_of,
    )
    assert capped[0].position == pytest.approx(0.25)
    stale = generate_production_signals(
        prices,
        forecasts,
        regimes_df=bull,
        ledger=ledger,
        config=config,
        as_of=date(2025, 1, 15),
    )
    assert stale[0].action == "HOLD"
    assert stale[0].position == 0.0
    assert "stale" in stale[0].rationale
    chain = get_provenance_chain(ledger, ticker="AAA")
    assert len(chain) == 2
    assert ledger.verify_chain()


def test_eval_gate_cli_pass_and_fail() -> None:
    script = ROOT / "scripts" / "eval_gate.py"
    pass_proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--min-faithfulness",
            "0.0",
            "--min-grounding",
            "0.0",
            "--min-citation-precision",
            "0.0",
        ],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
    )
    assert pass_proc.returncode == 0, pass_proc.stderr
    assert "PASS" in pass_proc.stdout
    fail_proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--min-faithfulness",
            "1.01",
            "--min-grounding",
            "0.0",
            "--min-citation-precision",
            "0.0",
        ],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
    )
    assert fail_proc.returncode == 1, fail_proc.stderr
    assert "FAIL" in fail_proc.stdout
