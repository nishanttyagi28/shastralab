from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from shastralab.config import SEED
from shastralab.data import macro
from shastralab.data.feature_store import (
    FEATURE_COLUMNS,
    build_features,
    load_feature_set,
    save_feature_set,
)
from shastralab.data.filings import load_filings
from shastralab.data.market import synthetic_prices
from shastralab.data.pdf_extractor import (
    extract_filing_metrics,
    extract_from_pdf,
    extract_text_from_pdf,
)
from shastralab.models.ensemble import (
    MultiHorizonReport,
    QuantileForecast,
    RegimeConditionalEnsemble,
    conformal_intervals,
    fit_lgbm_quantiles,
    multi_horizon_forecast,
    predict_lgbm_quantiles,
)


def _fake_macro(prices: pd.DataFrame) -> pd.DataFrame:
    rows = []
    dates = sorted(prices["date"].unique())
    for series, base in [("us10y", 4.2), ("dxy", 103.0), ("crude", 78.0), ("india_vix", 14.0)]:
        for i, day in enumerate(dates):
            rows.append(
                {
                    "date": day,
                    "series": series,
                    "value": base + 0.01 * i,
                    "source": "test",
                }
            )
    return pd.DataFrame(rows)


def _fake_filings(prices: pd.DataFrame) -> pd.DataFrame:
    dates = sorted(prices["date"].unique())
    early = dates[len(dates) // 4]
    mid = dates[len(dates) // 2]
    rows = []
    for ticker in sorted(prices["ticker"].unique()):
        rows.extend(
            [
                {
                    "ticker": ticker,
                    "date": early,
                    "revenue_yoy_pct": 10.0,
                    "operating_margin_pct": 20.0,
                    "net_margin_pct": 12.0,
                },
                {
                    "ticker": ticker,
                    "date": mid,
                    "revenue_yoy_pct": 15.0,
                    "operating_margin_pct": 22.0,
                    "net_margin_pct": 13.0,
                },
            ]
        )
    return pd.DataFrame(rows)


def _make_pdf(path: Path, text: str) -> Path:
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_ref = writer._add_object(font)
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
    )
    stream = DecodedStreamObject()
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream.set_data(
        f"BT /F1 10 Tf 40 740 Td ({escaped}) Tj ET".encode("latin-1", errors="replace")
    )
    page[NameObject("/Contents")] = writer._add_object(stream)
    with open(path, "wb") as handle:
        writer.write(handle)
    return path


def test_macro_universe_and_constants():
    assert {"ICICIBANK.NS", "SBIN.NS", "BHARTIARTL.NS", "LT.NS"} <= set(
        macro.EXPANDED_NSE_TICKERS
    )
    assert macro.INDEX_TICKERS["india_vix"] == "^INDIAVIX"
    assert {"us10y", "dxy", "crude"} <= set(macro.MACRO_TICKERS)


def test_macro_offline_fallback_and_cache_precedence(monkeypatch, tmp_path: Path):
    def boom(*args, **kwargs):
        raise RuntimeError("offline")

    monkeypatch.setattr(macro.yf, "download", boom)
    cache_path = tmp_path / "macro.parquet"
    derived = macro.load_macro_and_indices(cache_path=cache_path)
    assert list(derived.columns) == macro.MACRO_COLUMNS
    assert not derived.empty
    assert set(derived["source"]) == {"derived_from_local_prices"}
    assert {"equity_proxy", "realized_vol_proxy"} <= set(derived["series"])
    assert np.isfinite(derived["value"]).all()
    assert not cache_path.exists()

    cached = pd.DataFrame(
        {
            "date": pd.bdate_range("2024-01-01", periods=4).date,
            "series": ["nifty50"] * 4,
            "value": [100.0, 101.0, 102.0, 103.0],
            "source": ["live"] * 4,
        }
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached.to_parquet(cache_path, index=False)
    refreshed = macro.load_macro_and_indices(cache_path=cache_path, refresh=True)
    assert len(refreshed) == 4
    assert refreshed["series"].unique().tolist() == ["nifty50"]

    calls: list[str] = []
    monkeypatch.setattr(macro.yf, "download", lambda *a, **k: calls.append("called"))
    cached_read = macro.load_macro_and_indices(cache_path=cache_path)
    assert len(cached_read) == 4
    assert calls == []


def test_macro_live_fetch_writes_cache(monkeypatch, tmp_path: Path):
    calls: list[str] = []

    def fake_download(symbol, start=None, end=None, **kwargs):
        calls.append(symbol)
        dates = pd.bdate_range("2024-01-01", periods=3)
        return pd.DataFrame({"Close": [10.0, 11.0, 12.0]}, index=dates)

    monkeypatch.setattr(macro.yf, "download", fake_download)
    path = tmp_path / "live_macro.parquet"
    live = macro.load_macro_and_indices(
        cache_path=path, start="2024-01-01", end="2024-01-05", refresh=True
    )
    assert set(live["source"]) == {"live"}
    assert len(calls) == len(macro.ALL_SERIES)
    assert path.exists()

    calls.clear()
    loaded = macro.load_macro_and_indices(cache_path=path)
    assert calls == []
    assert len(loaded) == len(live)


def test_vol_skew_and_vix_proxy_are_honest():
    prices = synthetic_prices(seed=SEED, n_days=100)
    no_macro = macro.compute_vol_skew_and_basis_proxies(prices)
    assert not no_macro["vix_proxy_available"].any()
    assert no_macro["vix_realized_spread"].isna().all()
    assert np.allclose(
        no_macro["vol_skew_21d"],
        no_macro["downside_vol_21d"] - no_macro["upside_vol_21d"],
        equal_nan=True,
    )
    assert no_macro["carry_is_derived"].all()

    with_vix = macro.compute_vol_skew_and_basis_proxies(prices, _fake_macro(prices))
    assert with_vix["vix_proxy_available"].all()
    valid = with_vix.dropna(subset=["india_vix", "realized_vol_21d", "vix_realized_spread"])
    assert not valid.empty
    expected = valid["india_vix"] - valid["realized_vol_21d"] * 100.0
    assert np.allclose(valid["vix_realized_spread"], expected)


def test_build_features_and_fundamental_no_lookahead():
    prices = synthetic_prices(seed=SEED, n_days=140)
    macro_df = _fake_macro(prices)
    filings = _fake_filings(prices)
    features = build_features(prices, macro_df=macro_df, filings_df=filings)
    assert list(features.columns) == ["date", "ticker", "close", "adj_close", *FEATURE_COLUMNS]
    assert len(features) == len(prices)
    ticker = "TCS.NS"
    group = features[features["ticker"] == ticker].sort_values("date").reset_index(drop=True)
    assert group["rsi_14"].dropna().between(0.0, 100.0).all()
    assert (group["vol_5d"].dropna() >= 0).all()
    assert (group["vol_21d"].dropna() >= 0).all()
    assert group["us10y_chg"].notna().all()
    assert group["india_vix_level"].notna().all()

    ticker_filings = filings[filings["ticker"] == ticker].sort_values("date")
    first_date = ticker_filings["date"].iloc[0]
    second_date = ticker_filings["date"].iloc[1]
    before = group[group["date"] < first_date]
    assert (before["filing_count"] == 0).all()
    assert before["filing_revenue_yoy_pct"].isna().all()
    at_first = group[group["date"] >= first_date].iloc[0]
    assert at_first["filing_count"] == 1
    assert at_first["filing_revenue_yoy_pct"] == pytest.approx(10.0)
    at_second = group[group["date"] >= second_date].iloc[0]
    assert at_second["filing_count"] == 2
    assert at_second["filing_revenue_yoy_pct"] == pytest.approx(15.0)

    plain = build_features(prices)
    assert list(plain.columns) == list(features.columns)
    assert (plain["filing_count"] == 0).all()


def test_feature_store_save_load_hash_and_tamper(tmp_path: Path):
    prices = synthetic_prices(seed=SEED, n_days=90)
    features = build_features(prices)
    v1 = save_feature_set(features, tmp_path, name="feat")
    v1_again = save_feature_set(features, tmp_path, name="feat")
    assert v1.version_hash == v1_again.version_hash
    assert len(v1.version_hash) == 64
    assert v1.rows == len(features)
    assert v1.cols == features.shape[1]
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["versions"]) == 1
    assert manifest["versions"][0]["version_hash"] == v1.version_hash

    modified = features.copy()
    idx = modified.index[modified["ret_1d"].notna()][5]
    modified.loc[idx, "ret_1d"] = float(modified.loc[idx, "ret_1d"]) + 0.25
    v2 = save_feature_set(modified, tmp_path, name="feat")
    assert v2.version_hash != v1.version_hash

    latest, latest_version = load_feature_set(tmp_path)
    assert latest_version.version_hash == v2.version_hash
    pd.testing.assert_frame_equal(latest, modified)
    old, old_version = load_feature_set(tmp_path, version_hash=v1.version_hash)
    assert old_version.version_hash == v1.version_hash
    pd.testing.assert_frame_equal(old, features)
    prefix, _ = load_feature_set(tmp_path, version_hash=v2.version_hash[:12])
    assert len(prefix) == len(modified)

    tampered = modified.copy()
    rsi_idx = tampered.index[tampered["rsi_14"].notna()][5]
    tampered.loc[rsi_idx, "rsi_14"] = 123.0
    tampered.to_parquet(v2.path, index=False)
    with pytest.raises(ValueError, match="hash mismatch"):
        load_feature_set(tmp_path)
    with pytest.raises(ValueError, match="hash mismatch"):
        load_feature_set(tmp_path, version_hash=v2.version_hash)


def test_pdf_extractor_on_curated_filings():
    filings = load_filings()
    expected_keys = {
        "revenue",
        "revenue_yoy_pct",
        "operating_margin_pct",
        "net_margin_pct",
        "guidance_text",
    }
    for filing in filings:
        metrics = extract_filing_metrics(
            filing.text, ticker=filing.ticker, period=filing.period
        )
        assert metrics.ticker == filing.ticker
        assert metrics.revenue is not None and metrics.revenue > 0
        assert metrics.revenue_unit is not None
        assert set(metrics.confidence_scores) == expected_keys
        assert all(0.0 <= v <= 1.0 for v in metrics.confidence_scores.values())
        assert 0.0 <= metrics.overall_confidence <= 1.0
        assert metrics.confidence_scores["revenue"] > 0.0

    tcs = next(f for f in filings if f.id == "TCS.NS-Q1FY26")
    mt = extract_filing_metrics(tcs.text)
    assert mt.revenue == pytest.approx(63437.0)
    assert mt.revenue_unit == "INR crore"
    assert mt.revenue_yoy_pct == pytest.approx(1.3)
    assert mt.operating_margin_pct == pytest.approx(24.5)
    assert mt.net_margin_pct == pytest.approx(20.1)

    aapl = next(f for f in filings if f.id == "AAPL-Q3FY25")
    ma = extract_filing_metrics(aapl.text)
    assert ma.revenue == pytest.approx(94.0)
    assert ma.revenue_unit == "USD billion"
    assert ma.revenue_yoy_pct == pytest.approx(10.0)
    assert ma.net_margin_pct == pytest.approx(24.93, abs=0.05)

    synthetic = extract_filing_metrics(
        "Revenue at $1,250 million, up 12.5% year over year. Operating Margin at 18.5%. "
        "Net Margin at 9.2%. Management expects margin expansion and reaffirms guidance."
    )
    assert synthetic.revenue == pytest.approx(1250.0)
    assert synthetic.revenue_unit == "USD million"
    assert synthetic.revenue_yoy_pct == pytest.approx(12.5)
    assert synthetic.operating_margin_pct == pytest.approx(18.5)
    assert synthetic.net_margin_pct == pytest.approx(9.2)
    assert synthetic.guidance_text is not None
    assert "guidance" in synthetic.guidance_text.lower()
    assert synthetic.confidence_scores["guidance_text"] > 0.5


def test_extract_from_dynamic_pdf_roundtrip(tmp_path: Path):
    text = (
        "Revenue at $1,250 million, up 12.5% year over year. "
        "Operating Margin at 18.5%. Net Margin at 9.2%. "
        "Management expects margin expansion and reaffirms full-year guidance."
    )
    pdf_path = _make_pdf(tmp_path / "filing.pdf", text)
    extracted = extract_text_from_pdf(pdf_path)
    assert "Revenue at $1,250 million" in extracted
    metrics = extract_from_pdf(pdf_path, ticker="TEST", period="Q1 FY26")
    assert metrics.ticker == "TEST"
    assert metrics.period == "Q1 FY26"
    assert metrics.revenue == pytest.approx(1250.0)
    assert metrics.revenue_unit == "USD million"
    assert metrics.revenue_yoy_pct == pytest.approx(12.5)
    assert metrics.operating_margin_pct == pytest.approx(18.5)
    assert metrics.net_margin_pct == pytest.approx(9.2)
    assert metrics.guidance_text is not None


def test_lgbm_quantile_ordering():
    rng = np.random.default_rng(11)
    X = rng.normal(size=(500, 3))
    y = 0.4 * X[:, 0] - 0.2 * X[:, 1] + rng.normal(scale=0.15, size=500)
    models = fit_lgbm_quantiles(X[:300], y[:300], seed=SEED)
    assert set(models) == {0.1, 0.5, 0.9}
    quantiles = predict_lgbm_quantiles(models, X[300:])
    assert quantiles.shape == (200, 3)
    assert np.all(quantiles[:, 0] <= quantiles[:, 1])
    assert np.all(quantiles[:, 1] <= quantiles[:, 2])


def test_conformal_intervals_coverage_on_synthetic_data():
    rng = np.random.default_rng(5)
    cal_err = rng.normal(scale=1.0, size=800)
    test_err = rng.normal(scale=1.0, size=1200)
    y_pred_cal = np.zeros(800)
    y_cal = y_pred_cal + cal_err
    y_pred_test = rng.normal(size=1200)
    y_test = y_pred_test + test_err
    lower, upper, q_hat = conformal_intervals(y_cal, y_pred_cal, y_pred_test, alpha=0.2)
    coverage = float(np.mean((y_test >= lower) & (y_test <= upper)))
    assert q_hat > 0.0
    assert coverage >= 0.7
    assert np.all(lower <= y_pred_test)
    assert np.all(y_pred_test <= upper)
    with pytest.raises(ValueError):
        conformal_intervals(y_cal[:2], y_pred_cal[:3], y_pred_test[:2])


def test_regime_conditional_ensemble_weights_and_fallback():
    rng = np.random.default_rng(3)
    n = 300
    X = rng.normal(size=(n, 4))
    y = 0.5 * X[:, 0] + 0.2 * X[:, 1] + rng.normal(scale=0.1, size=n)
    regimes = np.array(["Bull"] * 130 + ["Sideways"] * 160 + ["Stress"] * 10)
    base = {"patchtst": y + rng.normal(scale=0.15, size=n)}
    ensemble = RegimeConditionalEnsemble(min_regime_samples=30, seed=SEED).fit(
        X, y, regimes=regimes, base_predictions=base
    )
    assert ensemble.model_names_ == ["lgbm", "ridge", "patchtst"]
    table = ensemble.regime_weight_table()
    assert list(table["regime"]) == ["Bull", "Sideways", "Stress"]
    stress_row = table[table["regime"] == "Stress"].iloc[0]
    assert bool(stress_row["fallback"]) is True
    assert bool(table[table["regime"] == "Bull"].iloc[0]["fallback"]) is False
    model_cols = ["lgbm", "ridge", "patchtst"]
    weights = table[model_cols].to_numpy(dtype=float)
    assert (weights >= 0.0).all()
    assert np.allclose(weights.sum(axis=1), 1.0)
    assert np.allclose(stress_row[model_cols].to_numpy(dtype=float), ensemble.global_weights_)

    preds = ensemble.predict(
        X[:20], regimes=regimes[:20], base_predictions={"patchtst": base["patchtst"][:20]}
    )
    assert preds.shape == (20,)
    assert np.isfinite(preds).all()
    components = ensemble.predict_components(
        X[:20], regimes=regimes[:20], base_predictions={"patchtst": base["patchtst"][:20]}
    )
    assert set(components) == {"lgbm", "ridge", "patchtst", "ensemble"}

    plain = RegimeConditionalEnsemble(min_regime_samples=30, seed=SEED).fit(X, y)
    assert set(plain.model_names_) == {"lgbm", "ridge"}
    assert np.isfinite(plain.predict(X[:5])).all()


def test_multi_horizon_forecast_outputs():
    rng = np.random.default_rng(17)
    n = 380
    dates = pd.bdate_range("2023-01-02", periods=n)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x3 = rng.normal(size=n)
    ret = 0.008 * x1 + 0.004 * x2 + rng.normal(scale=0.01, size=n)
    price = 100.0 * np.cumprod(1.0 + ret)
    labels = np.array(["Bull", "Sideways", "Stress"])[np.arange(n) % 3]
    patch = 0.006 * x1 + rng.normal(scale=0.005, size=n)
    df = pd.DataFrame(
        {
            "date": dates,
            "ticker": "TEST.NS",
            "adj_close": price,
            "feat_a": x1,
            "feat_b": x2,
            "feat_c": x3,
            "patchtst_pred": patch,
        }
    )
    report = multi_horizon_forecast(df, horizons=(1, 5, 21), regimes=labels, seed=SEED)
    assert isinstance(report, MultiHorizonReport)
    assert len(report.forecasts) == 3
    assert all(isinstance(f, QuantileForecast) for f in report.forecasts)
    assert {f.horizon_days for f in report.forecasts} == {1, 5, 21}
    for forecast in report.forecasts:
        assert forecast.ticker == "TEST.NS"
        assert forecast.q10 <= forecast.q50 <= forecast.q90
        assert forecast.conformal_lower <= forecast.q50 <= forecast.conformal_upper
        assert forecast.model
    for horizon in (1, 5, 21):
        assert set(report.metrics[horizon]) == {"lgbm", "ridge", "patchtst", "ensemble"}
        for values in report.metrics[horizon].values():
            assert set(values) == {"rmse", "mae", "coverage"}
            assert all(np.isfinite(v) for v in values.values())
            assert values["rmse"] >= 0.0
            assert values["mae"] >= 0.0
            assert 0.0 <= values["coverage"] <= 1.0
    weights = report.regime_weights
    assert not weights.empty
    expected_cols = {
        "horizon",
        "ticker",
        "regime",
        "n_samples",
        "fallback",
        "lgbm",
        "ridge",
        "patchtst",
    }
    assert expected_cols <= set(weights.columns)
    model_cols = ["lgbm", "ridge", "patchtst"]
    assert (weights[model_cols].to_numpy(dtype=float) >= 0.0).all()
    assert np.allclose(weights[model_cols].to_numpy(dtype=float).sum(axis=1), 1.0)
