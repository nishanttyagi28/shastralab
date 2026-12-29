from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from arthaquant.api.app import create_app
from arthaquant.bi_export.exporter import FACT_COLUMNS, MART_FILES
from arthaquant.config import BI_DIR, PRICES_PATH, TICKERS
from arthaquant.data.market import synthetic_prices
from arthaquant.governance.ledger import AuditLedger
from arthaquant.pipeline import PipelineResult, run_pipeline

ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@pytest.fixture(scope="module")
def pipeline_result(tmp_path_factory: pytest.TempPathFactory) -> PipelineResult:
    data_dir = tmp_path_factory.mktemp("arthaquant_pipeline")
    prices = synthetic_prices(seed=42, n_days=260)
    return run_pipeline(
        data_dir=data_dir,
        prices=prices,
        model_epochs=1,
        model_folds=2,
    )


@pytest.fixture(scope="module")
def client(pipeline_result: PipelineResult) -> TestClient:
    app = create_app(pipeline_result.warehouse_path.parent)
    return TestClient(app)


def test_pipeline_outputs_and_summary(pipeline_result: PipelineResult) -> None:
    result = pipeline_result
    assert result.warehouse_path.exists()
    assert result.ledger_path.exists()
    assert result.summary["audit"]["chain_valid"] is True
    assert result.summary["audit"]["events"] >= 4
    portfolio = result.summary["portfolio"]
    assert portfolio["sharpe"] == pytest.approx(portfolio["sharpe"])
    assert 0.0 <= portfolio["deflated_sharpe"] <= 1.0
    assert portfolio["cvar_95"] <= 0.0
    assert result.summary["regimes"]["rows"] > 0
    assert result.summary["forecasts"]["patchtst_fwd_return_rmse"] > 0.0
    assert set(result.summary["evals"]["baseline_aggregate"]) >= {
        "faithfulness",
        "citation_precision",
        "numerical_grounding_accuracy",
    }
    assert set(result.mart_rows) == set(MART_FILES)
    for name, rows in result.mart_rows.items():
        assert rows > 0, name
        path = result.bi_dir / f"{name}.csv"
        assert path.exists()
        assert path.stat().st_size > 0
    assert (result.bi_dir / "SCHEMA.md").exists()


def test_mart_schema_and_keys(pipeline_result: PipelineResult) -> None:
    bi_dir = pipeline_result.bi_dir
    dim_ticker = pd.read_csv(bi_dir / "dim_ticker.csv")
    dim_date = pd.read_csv(bi_dir / "dim_date.csv")
    assert list(dim_ticker.columns) == [
        "ticker",
        "company_name",
        "sector",
        "currency",
        "exchange",
        "asset_class",
    ]
    assert set(TICKERS) <= set(dim_ticker["ticker"])
    assert "PORTFOLIO" in set(dim_ticker["ticker"])
    assert dim_ticker["ticker"].is_unique
    assert list(dim_date.columns)[:2] == ["date", "year"]
    assert dim_date["date"].is_unique
    assert all(ISO_DATE.match(str(d)) for d in dim_date["date"])

    valid_tickers = set(dim_ticker["ticker"])
    valid_dates = set(dim_date["date"])
    for name, expected_columns in FACT_COLUMNS.items():
        df = pd.read_csv(bi_dir / f"{name}.csv")
        assert len(df) > 0, name
        assert list(df.columns) == list(expected_columns), name
        assert all(ISO_DATE.match(str(d)) for d in df["date"]), name
        assert set(df["date"]) <= valid_dates, name
        if "ticker" in df.columns:
            assert set(df["ticker"]) <= valid_tickers, name

    forecasts = pd.read_csv(bi_dir / "fact_model_forecasts.csv")
    assert set(forecasts["model"]) >= {"patchtst", "ridge", "naive"}
    assert set(forecasts["horizon_days"]) == {5}
    assert (bi_dir / "SCHEMA.md").read_text(encoding="utf-8").strip()


def test_forecast_date_equals_last_price_date(pipeline_result: PipelineResult) -> None:
    prices = synthetic_prices(seed=42, n_days=260)
    last_by_ticker = prices.groupby("ticker")["date"].max().astype(str).to_dict()
    forecasts = pd.read_csv(pipeline_result.bi_dir / "fact_model_forecasts.csv")
    for ticker, last_date in last_by_ticker.items():
        rows = forecasts[forecasts["ticker"] == ticker]
        assert len(rows) == 3, ticker
        assert set(rows["date"]) == {last_date}, ticker
    assert pipeline_result.summary["forecasts"]["as_of"] == max(last_by_ticker.values())


def test_pipeline_rerun_appends_audit_ledger(tmp_path: Path) -> None:
    prices = synthetic_prices(seed=42, n_days=260)
    prices = prices[prices["ticker"].isin(TICKERS[:2])].reset_index(drop=True)
    first = run_pipeline(data_dir=tmp_path, prices=prices, model_epochs=1, model_folds=2)
    second = run_pipeline(data_dir=tmp_path, prices=prices, model_epochs=1, model_folds=2)
    assert first.summary["audit"]["events"] >= 4
    assert second.summary["audit"]["events"] > first.summary["audit"]["events"]
    assert second.summary["audit"]["chain_valid"] is True
    events = AuditLedger(second.ledger_path).events()
    assert [e.seq for e in events] == list(range(1, len(events) + 1))
    assert AuditLedger(second.ledger_path).verify_chain() is True


def test_committed_real_marts_present() -> None:
    assert BI_DIR.exists()
    for name in MART_FILES:
        path = BI_DIR / f"{name}.csv"
        assert path.exists(), f"run python -m arthaquant.pipeline to build {path}"
        df = pd.read_csv(path)
        assert len(df) > 0, name
    assert (BI_DIR / "SCHEMA.md").exists()
    prices = pd.read_parquet(PRICES_PATH)
    last_price_date = prices.groupby("ticker")["date"].max().astype(str).to_dict()
    fc = pd.read_csv(BI_DIR / "fact_model_forecasts.csv")
    for ticker, rows in fc.groupby("ticker"):
        assert set(rows["date"]) == {last_price_date[ticker]}, ticker


def test_health(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["warehouse_ready"] is True
    assert body["counts"]["backtest_daily"] > 0
    assert body["counts"]["regimes_vol"] > 0
    assert body["counts"]["model_forecasts"] > 0
    assert body["counts"]["agent_eval_cases"] > 0
    assert body["counts"]["audit_events"] >= 4


def test_quant_backtest_endpoint(client: TestClient) -> None:
    resp = client.get("/api/v1/quant/backtest")
    assert resp.status_code == 200
    body = resp.json()
    assert body["ticker"] == "PORTFOLIO"
    assert body["as_of"]
    metrics = body["metrics"]
    for key in ("sharpe", "deflated_sharpe", "cvar_95", "max_drawdown", "cagr"):
        assert key in metrics
        assert metrics[key] is not None
    assert 0.0 <= metrics["deflated_sharpe"] <= 1.0
    assert metrics["cvar_95"] <= 0.0
    assert "PORTFOLIO" in body["by_ticker"]
    assert set(TICKERS) <= set(body["by_ticker"])
    regimes = body["regimes"]
    assert regimes["labeled_rows"] > 0
    assert regimes["counts"]
    assert set(regimes["latest_by_ticker"]) == set(TICKERS)

    per_ticker = client.get("/api/v1/quant/backtest", params={"ticker": "AAPL"})
    assert per_ticker.status_code == 200
    assert per_ticker.json()["ticker"] == "AAPL"
    missing = client.get("/api/v1/quant/backtest", params={"ticker": "NOPE"})
    assert missing.status_code == 404


def test_models_forecasts_endpoint(client: TestClient) -> None:
    resp = client.get("/api/v1/models/forecasts")
    assert resp.status_code == 200
    body = resp.json()
    forecasts = body["forecasts"]
    assert len(forecasts) == len(TICKERS) * 3
    assert {row["model"] for row in forecasts} == {"patchtst", "ridge", "naive"}
    assert all(row["horizon_days"] == 5 for row in forecasts)
    validation = body["validation"]
    assert set(TICKERS) <= set(validation)
    for ticker in TICKERS:
        assert set(validation[ticker]) >= {"patchtst", "naive"}
        pt = validation[ticker]["patchtst"]["fwd_return"]
        assert pt["rmse"] is not None and pt["rmse"] > 0.0
        assert "ic" in pt and "dir_acc" in pt


def test_rag_query_and_audit_append(client: TestClient) -> None:
    before = client.get("/api/v1/governance/audit").json()["n_events"]
    resp = client.post(
        "/api/v1/rag/query",
        json={
            "query": "What did TCS report for revenue and operating margin in Q1 FY2026?",
            "ticker": "TCS.NS",
            "top_k": 3,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"]
    assert body["citations"]
    assert all(c["url"].startswith("https://") for c in body["citations"])
    assert "TCS.NS-Q1FY26" in {c["chunk_id"] for c in body["citations"]}
    assert isinstance(body["grounded"], bool)
    assert 0.0 <= body["grounding_accuracy"] <= 1.0
    assert isinstance(body["unsupported_numbers"], list)
    assert body["audit_seq"] > 0

    audit = client.get("/api/v1/governance/audit").json()
    assert audit["chain_valid"] is True
    assert audit["n_events"] == before + 1
    assert audit["recent"][0]["action"] == "rag.query"
    assert audit["recent"][0]["seq"] == body["audit_seq"]


def test_evals_summary_endpoint(client: TestClient) -> None:
    resp = client.get("/api/v1/evals/summary")
    assert resp.status_code == 200
    body = resp.json()
    assert body["baseline"] == "hybrid-strict-v1"
    assert body["corpus"]["chunks"] > 0
    assert body["corpus"]["cases"] > 0
    configs = body["configs"]
    assert "hybrid-strict-v1" in configs
    baseline = configs["hybrid-strict-v1"]
    assert 0.0 <= baseline["aggregate"]["faithfulness"] <= 1.0
    assert 0.0 <= baseline["aggregate"]["numerical_grounding_accuracy"] <= 1.0
    assert set(baseline["drift_vs_baseline"]) >= {
        "faithfulness",
        "citation_precision",
        "numerical_grounding_accuracy",
    }
    assert baseline["drift_vs_baseline"]["faithfulness"] == 0.0


def test_governance_audit_endpoint(client: TestClient) -> None:
    resp = client.get("/api/v1/governance/audit", params={"limit": 5})
    assert resp.status_code == 200
    body = resp.json()
    assert body["chain_valid"] is True
    assert body["n_events"] >= 4
    assert 1 <= len(body["recent"]) <= 5
    event = body["recent"][0]
    assert len(event["hash"]) == 64
    assert len(event["prev_hash"]) == 64
    assert event["actor"] in {"pipeline", "api"}


def test_missing_warehouse_returns_503(tmp_path: Path) -> None:
    client = TestClient(create_app(tmp_path))
    resp = client.get("/api/v1/quant/backtest")
    assert resp.status_code == 503
    health = client.get("/health").json()
    assert health["warehouse_ready"] is False
