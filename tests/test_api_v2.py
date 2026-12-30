from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import shastralab.pipeline as pipeline
import shastralab.refresh as refresh
from shastralab.api.app import create_app
from shastralab.config import KRONOS_CUTOFF
from shastralab.data.market import synthetic_prices
from shastralab.governance.ledger import AuditLedger
from shastralab.pipeline import PipelineResult, run_pipeline

ROOT = Path(__file__).resolve().parents[1]
LEGACY_HEADERS = {
    "dim_ticker": ["ticker", "company_name", "sector", "currency", "exchange", "asset_class"],
    "dim_date": [
        "date", "year", "quarter", "month", "month_name", "day", "day_of_week",
        "iso_week", "is_weekend",
    ],
    "fact_backtest_daily": ["date", "ticker", "position", "net_return", "equity"],
    "fact_regimes_vol": [
        "date", "ticker", "regime", "regime_name", "probability", "sigma_annual",
        "realized_vol_21d",
    ],
    "fact_model_forecasts": [
        "date", "ticker", "horizon_days", "model", "pred_return", "pred_rv",
        "val_return_rmse", "val_return_mae", "val_return_dir_acc", "val_return_ic",
        "val_rv_rmse", "val_rv_mae", "val_rv_dir_acc", "val_rv_ic",
    ],
    "fact_rag_evals": [
        "date", "config", "case_id", "ticker", "grounded", "faithfulness",
        "citation_precision", "citation_recall", "numerical_grounding_accuracy",
        "answer_relevance",
    ],
    "fact_audit_ledger": [
        "date", "seq", "timestamp", "actor", "action", "payload", "prev_hash", "hash",
    ],
}
NEW_HEADERS = {
    "fact_portfolio_weights": ["date", "method", "ticker", "weight"],
    "fact_cpcv_summary": [
        "strategy", "n_paths", "sharpe_mean", "sharpe_std", "dsr", "pbo",
        "p_value_raw", "p_value_holm", "p_value_bh",
    ],
    "fact_quantile_forecasts": [
        "date", "ticker", "horizon_days", "model", "pred_return", "q10", "q50", "q90",
        "n_samples",
    ],
    "fact_model_benchmark": [
        "model", "n", "rmse", "mae", "dir_acc", "ic", "coverage_80", "pinball",
        "dm_pvalue", "window_start", "window_end",
    ],
    "fact_cross_asset_corr": ["date", "ticker_a", "ticker_b", "freq", "window", "corr"],
    "fact_drift": ["date", "feature", "metric", "value", "threshold", "alert"],
    "fact_experiments": [
        "run_id", "created_at", "kind", "feature_version", "git_sha", "data_sha256",
        "ledger_hash", "metric_name", "metric_value",
    ],
}


def _gbm(
    ticker: str, dates: pd.DatetimeIndex, vol: float, volume: float, seed: int
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, vol, len(dates))))
    return pd.DataFrame(
        {
            "date": dates.date,
            "ticker": ticker,
            "open": close * 0.999,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "adj_close": close,
            "volume": volume,
        }
    )


def _mixed_prices() -> pd.DataFrame:
    end = pd.Timestamp("2026-12-24")
    biz = pd.bdate_range(end=end, periods=700)
    cal = pd.date_range(end=end, periods=980)
    return pd.concat(
        [
            _gbm("AAPL", biz, 0.015, 5e7, 1),
            _gbm("TCS.NS", biz, 0.012, 2e6, 2),
            _gbm("BTC-USD", cal, 0.03, 3e10, 3),
        ],
        ignore_index=True,
    )


@pytest.fixture(scope="module")
def pipeline_result(tmp_path_factory: pytest.TempPathFactory) -> PipelineResult:
    data_dir = tmp_path_factory.mktemp("shastralab_v2")
    return run_pipeline(
        data_dir=data_dir,
        prices=_mixed_prices(),
        model_epochs=1,
        model_folds=2,
    )


@pytest.fixture(scope="module")
def client(pipeline_result: PipelineResult) -> TestClient:
    return TestClient(create_app(pipeline_result.warehouse_path.parent))


def test_1_pipeline_and_frozen_legacy_headers(pipeline_result: PipelineResult) -> None:
    assert pipeline_result.warehouse_path.exists()
    bi_dir = pipeline_result.bi_dir
    for name, expected in LEGACY_HEADERS.items():
        df = pd.read_csv(bi_dir / f"{name}.csv")
        assert list(df.columns) == expected, name
    for name, expected in NEW_HEADERS.items():
        path = bi_dir / f"{name}.csv"
        assert path.exists(), name
        df = pd.read_csv(path)
        assert list(df.columns) == expected, name
    dim_ticker = pd.read_csv(bi_dir / "dim_ticker.csv")
    crypto = dim_ticker[dim_ticker["ticker"] == "BTC-USD"].iloc[0]
    assert crypto["asset_class"] == "crypto"
    assert crypto["exchange"] == "CRYPTO"
    assert crypto["currency"] == "USD"
    assert crypto["sector"] == "Digital Assets"
    assert pipeline_result.summary["audit"]["chain_valid"] is True


def test_2_ledger_is_append_only(tmp_path: Path) -> None:
    prices = synthetic_prices(seed=42, n_days=260, tickers=["AAPL", "TCS.NS"])
    first = run_pipeline(
        data_dir=tmp_path, prices=prices, model_epochs=1, model_folds=2
    )
    first_events = AuditLedger(first.ledger_path).events()
    second = run_pipeline(
        data_dir=tmp_path, prices=prices, model_epochs=1, model_folds=2
    )
    second_events = AuditLedger(second.ledger_path).events()
    assert len(second_events) > len(first_events)
    assert {e.hash for e in first_events} <= {e.hash for e in second_events}
    assert AuditLedger(second.ledger_path).verify_chain() is True


def test_3_filings_equity_only_and_research_crypto_422(
    pipeline_result: PipelineResult, client: TestClient
) -> None:
    rag = pd.read_csv(pipeline_result.bi_dir / "fact_rag_evals.csv")
    assert not any(str(t).endswith("-USD") for t in rag["ticker"].dropna())
    resp = client.post(
        "/api/v1/research/agent",
        json={"question": "What did the filing say?", "ticker": "BTC-USD"},
    )
    assert resp.status_code == 422
    assert "equity-only" in resp.json()["detail"]


def test_4_models_forecasts_asset_class_filter(client: TestClient) -> None:
    crypto = client.get("/api/v1/models/forecasts", params={"asset_class": "crypto"})
    assert crypto.status_code == 200
    rows = crypto.json()["forecasts"]
    assert rows
    assert {row["ticker"] for row in rows} == {"BTC-USD"}
    legacy = client.get("/api/v1/models/forecasts")
    assert legacy.status_code == 200
    body = legacy.json()
    assert set(body) == {"forecasts", "validation"}
    assert set(body["forecasts"][0]) == {
        "date", "ticker", "horizon_days", "model", "pred_return", "pred_rv",
    }
    equity = client.get("/api/v1/quant/backtest", params={"asset_class": "equity"})
    assert equity.status_code == 200
    assert "BTC-USD" not in equity.json()["by_ticker"]
    assert "AAPL" in equity.json()["by_ticker"]
    universe = client.get("/api/v1/universe", params={"asset_class": "crypto"})
    assert universe.status_code == 200
    assert [row["ticker"] for row in universe.json()] == ["BTC-USD"]


def test_5_kronos_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pipeline, "kronos_available", lambda: False)
    prices = synthetic_prices(seed=42, n_days=260, tickers=["AAPL", "TCS.NS"])
    result = run_pipeline(
        data_dir=tmp_path, prices=prices, model_epochs=1, model_folds=2, kronos=True
    )
    quant = pd.read_csv(result.bi_dir / "fact_quantile_forecasts.csv")
    assert "kronos" not in set(quant["model"].astype(str))
    assert result.summary["kronos_status"] == "unavailable"


def test_6_kronos_available_and_benchmark(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prices = _mixed_prices()
    prices = prices[prices["ticker"] == "AAPL"].reset_index(drop=True)

    def fake_walk_forward(
        frame: pd.DataFrame, ticker: str, **_: object
    ) -> pd.DataFrame:
        g = frame[frame["ticker"] == ticker].sort_values("date").reset_index(drop=True)
        dates = pd.to_datetime(g["date"])
        start = int((dates >= pd.Timestamp(KRONOS_CUTOFF)).idxmax())
        rows = []
        for i in range(start, len(g) - 5, 5):
            realized = float(np.log(g["adj_close"].iloc[i + 5] / g["adj_close"].iloc[i]))
            pred = 0.1 * realized
            rows.append(
                {
                    "date": pd.Timestamp(g["date"].iloc[i]).date(),
                    "ticker": ticker,
                    "model": "kronos",
                    "horizon_days": 5,
                    "pred_return": pred,
                    "q10": pred - 0.02,
                    "q50": pred,
                    "q90": pred + 0.02,
                    "n_samples": 8,
                    "realized_return": realized,
                }
            )
        return pd.DataFrame(rows)

    def fake_benchmark(forecasts: pd.DataFrame, reference: str = "kronos") -> pd.DataFrame:
        rows = []
        for model, group in forecasts.groupby("model", sort=True):
            y = group["realized_return"].to_numpy(dtype=float)
            p = group["pred_return"].to_numpy(dtype=float)
            rows.append(
                {
                    "model": str(model),
                    "n": int(len(group)),
                    "rmse": float(np.sqrt(np.mean((p - y) ** 2))),
                    "mae": float(np.mean(np.abs(p - y))),
                    "dir_acc": float(np.mean(np.sign(p) == np.sign(y))),
                    "ic": 0.0,
                    "coverage_80": None,
                    "pinball": None,
                    "dm_pvalue": 1.0 if model == reference else 0.5,
                }
            )
        return pd.DataFrame(rows)

    monkeypatch.setattr(pipeline, "kronos_available", lambda: True)
    monkeypatch.setattr(pipeline, "kronos_walk_forward", fake_walk_forward)
    monkeypatch.setattr(pipeline, "benchmark_table", fake_benchmark)
    result = run_pipeline(
        data_dir=tmp_path, prices=prices, model_epochs=1, model_folds=2, kronos=True
    )
    quant = pd.read_csv(result.bi_dir / "fact_quantile_forecasts.csv")
    kronos = quant[quant["model"] == "kronos"]
    assert len(kronos) > 0
    assert pd.to_datetime(kronos["date"]).min().date() >= KRONOS_CUTOFF
    benchmark = pd.read_csv(result.bi_dir / "fact_model_benchmark.csv")
    assert "kronos" in set(benchmark["model"])
    assert benchmark["model"].is_unique
    assert len(benchmark) == len(set(benchmark["model"]))
    assert result.summary["kronos_status"] == "ok"


def test_7_experiments_endpoint_and_ledger_links(client: TestClient) -> None:
    resp = client.get("/api/v1/experiments", params={"limit": 500})
    assert resp.status_code == 200
    runs = resp.json()
    assert len(runs) >= 1
    ledger_path = client.app.state.store.ledger_path
    hashes = {event.hash for event in AuditLedger(ledger_path).events()}
    assert all(run["ledger_hash"] in hashes for run in runs)
    missing = client.get("/api/v1/experiments/does-not-exist")
    assert missing.status_code == 404


def test_8_refresh_lock_and_single_pipeline_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, object]] = []

    def fake_pipeline(**kwargs: object) -> None:
        calls.append(kwargs)

    monkeypatch.setattr(refresh, "fetch_prices", lambda *a, **k: pd.DataFrame())
    monkeypatch.setattr(refresh, "run_pipeline", fake_pipeline)
    monkeypatch.setattr(refresh, "_run_eval_gate", lambda: 0)
    lock = tmp_path / ".refresh.lock"
    lock.write_text("held", encoding="utf-8")
    assert refresh.main(["--once", "--job", "daily", "--data-dir", str(tmp_path)]) == 2
    assert calls == []
    lock.unlink()
    assert refresh.main(["--once", "--job", "daily", "--data-dir", str(tmp_path)]) == 0
    assert len(calls) == 1
    assert not lock.exists()


def test_9_streamlit_ast_and_unreachable_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = (ROOT / "ui" / "streamlit_app.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])
    assert "shastralab" not in imports
    assert imports <= {"streamlit", "httpx", "pandas", "altair", "os"}
    assert len(source.splitlines()) < 150
    monkeypatch.setenv("API_URL", "http://127.0.0.1:9")
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "ui" / "streamlit_app.py"), default_timeout=20).run()
    assert not app.exception


def test_10_auxiliary_v2_endpoints(client: TestClient) -> None:
    assert client.get("/health").json()["kronos_available"] is False
    weights = client.get("/api/v1/portfolio/weights", params={"method": "hrp"})
    assert weights.status_code == 200
    assert {row["method"] for row in weights.json()} == {"hrp"}
    assert client.get("/api/v1/portfolio/weights", params={"method": "nope"}).status_code == 404
    assert client.get("/api/v1/quant/cpcv").status_code == 200
    quantile = client.get("/api/v1/models/quantile")
    assert quantile.status_code == 200
    assert quantile.json()
    assert client.get("/api/v1/models/benchmark").status_code == 200
    corr = client.get("/api/v1/market/correlation")
    assert corr.status_code == 200
    assert corr.json()
    drift = client.get("/api/v1/governance/drift")
    assert drift.status_code == 200
    provenance = client.get("/api/v1/governance/provenance/nope")
    assert provenance.status_code == 404
    missing = TestClient(create_app(Path("/tmp/shastralab-no-warehouse")))
    assert missing.get("/api/v1/universe").status_code == 503
    assert missing.get("/api/v1/experiments").status_code == 503
    health = missing.get("/health").json()
    assert health["warehouse_ready"] is False
    assert health["warehouse_updated_at"] is None
