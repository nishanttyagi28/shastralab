"""End-to-end ArthaQuant pipeline: cached market data -> quant -> models -> RAG/evals
-> audit ledger -> DuckDB warehouse -> Power BI star-schema marts."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import duckdb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from arthaquant.bi_export.exporter import (
    MART_FILES,
    NEW_MART_FILES,
    build_marts,
    export_marts,
)
from arthaquant.config import (
    DATA_DIR,
    KRONOS_CUTOFF,
    SEED,
    TICKERS,
    asset_class,
    periods_per_year,
)
from arthaquant.data.filings import load_filings
from arthaquant.data.market import load_prices
from arthaquant.evals.suite import AgentEval
from arthaquant.governance.experiments import frame_sha256, list_runs, log_run
from arthaquant.governance.ledger import AuditLedger
from arthaquant.governance.monitoring import (
    PSI_ALERT_THRESHOLD,
    run_monitoring_report,
)
from arthaquant.models.ensemble import multi_horizon_forecast
from arthaquant.models.filing_encoder import (
    RISK_LABELS,
    SENTIMENT_LABELS,
    predict_proba,
    train_filing_classifier,
    weak_labels,
)
from arthaquant.models.kronos import (
    benchmark_table,
    kronos_available,
    kronos_walk_forward,
)
from arthaquant.models.patch_tst import (
    FEATURES,
    PatchTST,
    Scaler,
    _panel,
    fit_patchtst,
    make_windows,
    predict,
    train_model,
    walk_forward_eval,
)
from arthaquant.quant import (
    cornish_fisher_cvar,
    deflated_sharpe_ratio,
    detect_regimes_panel,
    garch_volatility_panel,
    historical_cvar,
    max_drawdown,
    momentum_signal,
    newey_west_tstat,
    realized_volatility,
    run_backtest,
    sharpe_ratio,
    sortino_ratio,
    stationary_bootstrap_sharpe_ci,
)
from arthaquant.quant.cpcv import compare_strategies
from arthaquant.quant.cross_asset import align_returns, rolling_correlation
from arthaquant.quant.portfolio import (
    hrp_weights,
    risk_parity_weights,
    turnover_penalized_weights,
)
from arthaquant.schemas import BacktestMetrics
from arthaquant.signals.production import ProductionSignalConfig, generate_production_signals

WAREHOUSE_NAME = "arthaquant.duckdb"
BI_DIR_NAME = "bi_marts"
LEDGER_NAME = "audit_ledger.sqlite"
EXPERIMENTS_NAME = "experiments.sqlite"
EVALS_DIR_NAME = "evals"
PERIODS_PER_YEAR = 252
SEQ_LEN = 32
HORIZON = 5
EVAL_METRICS = (
    "faithfulness",
    "citation_precision",
    "citation_recall",
    "numerical_grounding_accuracy",
    "answer_relevance",
)
CPCV_COLUMNS = (
    "strategy",
    "n_paths",
    "sharpe_mean",
    "sharpe_std",
    "dsr",
    "pbo",
    "p_value_raw",
    "p_value_holm",
    "p_value_bh",
)
QUANTILE_COLUMNS = (
    "date",
    "ticker",
    "horizon_days",
    "model",
    "pred_return",
    "q10",
    "q50",
    "q90",
    "n_samples",
)
BENCHMARK_COLUMNS = (
    "model",
    "n",
    "rmse",
    "mae",
    "dir_acc",
    "ic",
    "coverage_80",
    "pinball",
    "dm_pvalue",
    "window_start",
    "window_end",
)
CORR_COLUMNS = ("date", "ticker_a", "ticker_b", "freq", "window", "corr")
DRIFT_COLUMNS = ("date", "feature", "metric", "value", "threshold", "alert")
EXPERIMENT_COLUMNS = (
    "run_id",
    "created_at",
    "kind",
    "feature_version",
    "git_sha",
    "data_sha256",
    "ledger_hash",
    "metric_name",
    "metric_value",
)


@dataclass(frozen=True)
class PipelineResult:
    summary: dict[str, Any]
    mart_rows: dict[str, int]
    warehouse_path: Path
    bi_dir: Path
    ledger_path: Path


def _mom_signal(series: pd.Series) -> float:
    return momentum_signal(series, lookback=20)


def _metrics_record(
    ticker: str,
    metrics: BacktestMetrics,
    net: pd.Series,
    n_trades: int,
    ppy: int = PERIODS_PER_YEAR,
) -> dict[str, Any]:
    lo, hi = stationary_bootstrap_sharpe_ci(net, n_boot=500, seed=SEED)
    return {
        "ticker": ticker,
        "total_return": metrics.total_return,
        "cagr": metrics.cagr,
        "sharpe": metrics.sharpe,
        "sortino": metrics.sortino,
        "max_drawdown": metrics.max_drawdown,
        "calmar": metrics.calmar,
        "volatility": metrics.volatility,
        "win_rate": metrics.win_rate,
        "n_trades": metrics.n_trades,
        "deflated_sharpe": deflated_sharpe_ratio(
            net, n_trials=len(TICKERS), periods_per_year=ppy
        ),
        "cvar_95": historical_cvar(net, 0.05),
        "cf_cvar_95": cornish_fisher_cvar(net, 0.05),
        "sharpe_ci_low": lo,
        "sharpe_ci_high": hi,
        "newey_west_tstat": newey_west_tstat(net),
    }


def _portfolio_metrics(net: pd.Series, pos: pd.Series) -> BacktestMetrics:
    equity = (1.0 + net).cumprod()
    n = len(net)
    total = float(equity.iloc[-1] - 1.0) if n else 0.0
    cagr = float((1.0 + total) ** (PERIODS_PER_YEAR / n) - 1.0) if n and total > -1.0 else 0.0
    mdd = max_drawdown(net)
    active = net[pos != 0.0]
    turnover = pos.diff().abs().fillna(pos.abs())
    return BacktestMetrics(
        total_return=total,
        cagr=cagr,
        sharpe=sharpe_ratio(net, PERIODS_PER_YEAR),
        sortino=sortino_ratio(net, periods_per_year=PERIODS_PER_YEAR),
        max_drawdown=mdd,
        calmar=float(cagr / abs(mdd)) if mdd < 0.0 else 0.0,
        volatility=float(net.std(ddof=1) * np.sqrt(PERIODS_PER_YEAR)) if n > 1 else 0.0,
        win_rate=float((active > 0.0).mean()) if len(active) else 0.0,
        n_trades=int((turnover.to_numpy() > 1e-12).sum()),
    )


def _run_quant(prices: pd.DataFrame) -> tuple[list[dict[str, Any]], pd.DataFrame, pd.DataFrame]:
    daily_frames: list[pd.DataFrame] = []
    metric_rows: list[dict[str, Any]] = []
    net_cols: dict[str, pd.Series] = {}
    pos_cols: dict[str, pd.Series] = {}
    for ticker in sorted(str(t) for t in prices["ticker"].unique()):
        g = prices[prices["ticker"] == ticker].sort_values("date")
        idx = pd.to_datetime(g["date"])
        close = pd.Series(g["adj_close"].to_numpy(dtype=float), index=idx, name=ticker)
        ppy = periods_per_year(ticker)
        bt = run_backtest(close, _mom_signal, warmup=20, periods_per_year=ppy)
        net = bt.net_returns
        pos = bt.positions.reindex(net.index).fillna(0.0).astype(float)
        net_cols[ticker] = net
        pos_cols[ticker] = pos
        metric_rows.append(_metrics_record(ticker, bt.metrics, net, bt.metrics.n_trades, ppy))
        daily_frames.append(
            pd.DataFrame(
                {
                    "date": net.index.normalize(),
                    "ticker": ticker,
                    "position": pos.to_numpy(dtype=float),
                    "net_return": net.to_numpy(dtype=float),
                    "equity": bt.equity.to_numpy(dtype=float),
                }
            )
        )

    net_panel = pd.concat(net_cols, axis=1)
    pos_panel = pd.concat(pos_cols, axis=1)
    p_net = net_panel.mean(axis=1, skipna=True)
    p_pos = pos_panel.mean(axis=1, skipna=True)
    p_equity = (1.0 + p_net).cumprod()
    p_metrics = _portfolio_metrics(p_net, p_pos)
    metric_rows.insert(0, _metrics_record("PORTFOLIO", p_metrics, p_net, p_metrics.n_trades))
    daily_frames.insert(
        0,
        pd.DataFrame(
            {
                "date": p_net.index.normalize(),
                "ticker": "PORTFOLIO",
                "position": p_pos.to_numpy(dtype=float),
                "net_return": p_net.to_numpy(dtype=float),
                "equity": p_equity.to_numpy(dtype=float),
            }
        ),
    )
    daily = pd.concat(daily_frames, ignore_index=True)
    return metric_rows, daily, pd.DataFrame(metric_rows)


def _realized_vol_panel(prices: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for ticker, g in prices.groupby("ticker", sort=True):
        g = g.sort_values("date")
        close = pd.Series(g["adj_close"].to_numpy(dtype=float), index=pd.to_datetime(g["date"]))
        rv = realized_volatility(
            close.pct_change().iloc[1:], window=21, periods_per_year=periods_per_year(str(ticker))
        ).dropna()
        frames.append(
            pd.DataFrame(
                {
                    "date": rv.index.normalize(),
                    "ticker": str(ticker),
                    "realized_vol_21d": rv.to_numpy(dtype=float),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _run_regimes_vol(prices: pd.DataFrame) -> pd.DataFrame:
    regimes = detect_regimes_panel(prices)
    regimes["date"] = pd.to_datetime(regimes["date"]).dt.normalize()
    vol = garch_volatility_panel(prices)
    vol["date"] = pd.to_datetime(vol["date"]).dt.normalize()
    rv = _realized_vol_panel(prices)
    merged = regimes.merge(
        vol[["date", "ticker", "sigma_annual"]], on=["date", "ticker"], how="inner"
    )
    merged = merged.merge(rv, on=["date", "ticker"], how="left")
    merged["regime"] = merged["regime"].astype(int)
    merged["probability"] = merged["probability"].astype(float)
    merged["sigma_annual"] = merged["sigma_annual"].astype(float)
    merged["realized_vol_21d"] = merged["realized_vol_21d"].astype(float)
    return merged.sort_values(["date", "ticker"]).reset_index(drop=True)


def _latest_feature_window(
    prices: pd.DataFrame, ticker: str, *, seq_len: int = SEQ_LEN, horizon: int = HORIZON
) -> tuple[np.ndarray, pd.Timestamp, np.ndarray]:
    panel = _panel(prices, ticker, horizon)
    features = panel[FEATURES]
    filled = features.notna().all(axis=1).to_numpy()
    last = len(panel) - 1
    start = last - seq_len + 1
    if not filled[last] or start < 0 or not filled[start : last + 1].all():
        raise ValueError(f"{ticker}: incomplete feature window at latest bar")
    x = features.to_numpy(np.float32)[start : last + 1]
    as_of = pd.Timestamp(panel["date"].iloc[last]).normalize()
    naive_cols = [
        f"naive_{name}_{k}d" for k in range(1, horizon + 1) for name in ("ret", "rv")
    ]
    naive = panel[naive_cols].to_numpy(np.float32)[last]
    return x, as_of, naive


def _model_prices(prices: pd.DataFrame) -> pd.DataFrame:
    prices = prices.copy()
    for ticker in sorted(str(t) for t in prices["ticker"].unique()):
        mask = prices["ticker"] == ticker
        if prices.loc[mask, "volume"].nunique() <= 1:
            prices.loc[mask, "volume"] = (
                prices.loc[mask, "volume"] * prices.loc[mask, "close"]
            )
    return prices


def _run_models(
    prices: pd.DataFrame, epochs: int, n_folds: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    metric_rows: list[dict[str, Any]] = []
    forecast_rows: list[dict[str, Any]] = []
    prices = _model_prices(prices)
    for ticker in sorted(str(t) for t in prices["ticker"].unique()):
        report = walk_forward_eval(
            prices, ticker, epochs=epochs, n_folds=n_folds, seed=SEED
        )
        for model_name, targets in report.metrics.items():
            for target, vals in targets.items():
                metric_rows.append(
                    {
                        "ticker": ticker,
                        "model": model_name,
                        "target": target,
                        "rmse": vals["rmse"],
                        "mae": vals["mae"],
                        "dir_acc": vals["dir_acc"],
                        "ic": vals["ic"],
                        "n_val": report.n_val,
                        "n_folds": report.n_folds,
                    }
                )
        model, feat_scaler, target_scaler = fit_patchtst(
            prices, ticker, epochs=epochs, seed=SEED
        )
        w = make_windows(prices, ticker)
        x_all = feat_scaler.transform(w.x)
        y_all = target_scaler.transform(w.y)
        latest_x, as_of, naive_pred = _latest_feature_window(prices, ticker)
        x_last = feat_scaler.transform(latest_x)[None, :, :]
        pt_pred = target_scaler.inverse(predict(model, x_last))[0]
        ridge = Ridge(alpha=1.0).fit(x_all.reshape(len(x_all), -1), y_all)
        ridge_pred = target_scaler.inverse(ridge.predict(x_last.reshape(1, -1)))[0]
        for model_name, arr in (
            ("patchtst", pt_pred),
            ("ridge", ridge_pred),
            ("naive", naive_pred),
        ):
            forecast_rows.append(
                {
                    "date": as_of,
                    "ticker": ticker,
                    "horizon_days": int(w.horizon),
                    "model": model_name,
                    "pred_return": float(arr[-2]),
                    "pred_rv": float(arr[-1]),
                }
            )
    return metric_rows, forecast_rows


def _run_filings(equity_tickers: set[str]) -> tuple[pd.DataFrame, dict[str, float]]:
    filings = load_filings()
    filings = [
        f
        for f in filings
        if asset_class(f.ticker) == "equity" and f.ticker in equity_tickers
    ]
    texts = [f.text for f in filings]
    sent_labels, risk_labels = weak_labels(filings)
    sent_model, sent_tok, sent_losses = train_filing_classifier(
        texts, sent_labels, n_classes=len(SENTIMENT_LABELS), epochs=20, seed=SEED
    )
    risk_model, risk_tok, risk_losses = train_filing_classifier(
        texts, risk_labels, n_classes=len(RISK_LABELS), epochs=20, seed=SEED
    )
    sent_probs = predict_proba(sent_model, sent_tok, texts)
    risk_probs = predict_proba(risk_model, risk_tok, texts)
    sent_pred = sent_probs.argmax(axis=1)
    risk_pred = risk_probs.argmax(axis=1)
    rows = []
    for i, f in enumerate(filings):
        rows.append(
            {
                "filing_id": f.id,
                "ticker": f.ticker,
                "period": f.period,
                "source": f.source,
                "sentiment_label": SENTIMENT_LABELS[int(sent_pred[i])],
                "sentiment_confidence": float(sent_probs[i, int(sent_pred[i])]),
                "risk_label": RISK_LABELS[int(risk_pred[i])],
                "risk_confidence": float(risk_probs[i, int(risk_pred[i])]),
            }
        )
    summary = {
        "sentiment_accuracy": float(np.mean(sent_pred == sent_labels)),
        "risk_accuracy": float(np.mean(risk_pred == risk_labels)),
        "sentiment_loss_first": float(sent_losses[0]),
        "sentiment_loss_last": float(sent_losses[-1]),
        "risk_loss_first": float(risk_losses[0]),
        "risk_loss_last": float(risk_losses[-1]),
    }
    return pd.DataFrame(rows), summary


def _run_evals(
    evals_dir: Path, equity_tickers: set[str]
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    evaluator = AgentEval()
    evaluator.cases = [
        c
        for c in evaluator.cases
        if asset_class(c.ticker) == "equity" and c.ticker in equity_tickers
    ]
    ticker_by_case = {c.case_id: c.ticker for c in evaluator.cases}
    report = evaluator.run()
    evaluator.write_report(report, evals_dir)
    meta = {
        "generated_at": str(report["generated_at"]),
        "baseline": str(report["baseline"]),
        "chunks": int(report["corpus"]["chunks"]),
        "cases": int(report["corpus"]["cases"]),
    }
    run_date = pd.Timestamp(meta["generated_at"]).tz_convert(None).normalize()
    config_rows: list[dict[str, Any]] = []
    case_rows: list[dict[str, Any]] = []
    for config_name, data in report["configs"].items():
        agg = data["aggregate"]
        drift = data["drift_vs_baseline"]
        config_rows.append(
            {
                "config": config_name,
                "model": data["model"],
                "prompt": data["prompt"],
                "top_k": int(data["top_k"]),
                "max_sentences": int(data["max_sentences"]),
                **{m: float(agg[m]) for m in EVAL_METRICS},
                **{f"drift_{m}": float(drift.get(m, 0.0)) for m in EVAL_METRICS},
            }
        )
        for case in data["cases"]:
            case_id = str(case["case_id"])
            ticker = ticker_by_case.get(case_id, "")
            if ticker and asset_class(ticker) != "equity":
                continue
            case_rows.append(
                {
                    "date": run_date,
                    "config": config_name,
                    "case_id": case_id,
                    "ticker": ticker,
                    "grounded": bool(case["grounded"]),
                    "faithfulness": float(case["faithfulness"]),
                    "citation_precision": float(case["citation_precision"]),
                    "citation_recall": float(case["citation_recall"]),
                    "numerical_grounding_accuracy": float(
                        case["numerical_grounding_accuracy"]
                    ),
                    "answer_relevance": float(case["answer_relevance"]),
                    "unsupported_numbers": json.dumps(case.get("unsupported_numbers", [])),
                }
            )
    configs_df = pd.DataFrame(config_rows)
    cases_df = pd.DataFrame(case_rows)
    meta_df = pd.DataFrame([meta])
    return report, meta, configs_df, cases_df, meta_df


def _enrich_forecasts(
    forecast_rows: list[dict[str, Any]], metric_rows: list[dict[str, Any]]
) -> pd.DataFrame:
    lookup = {
        (str(r["ticker"]), str(r["model"]), str(r["target"])): r for r in metric_rows
    }
    enriched = []
    for row in forecast_rows:
        ret = lookup.get((str(row["ticker"]), str(row["model"]), "fwd_return"), {})
        rv = lookup.get((str(row["ticker"]), str(row["model"]), "fwd_rv"), {})
        enriched.append(
            {
                **row,
                "val_return_rmse": ret.get("rmse"),
                "val_return_mae": ret.get("mae"),
                "val_return_dir_acc": ret.get("dir_acc"),
                "val_return_ic": ret.get("ic"),
                "val_rv_rmse": rv.get("rmse"),
                "val_rv_mae": rv.get("mae"),
                "val_rv_dir_acc": rv.get("dir_acc"),
                "val_rv_ic": rv.get("ic"),
            }
        )
    return pd.DataFrame(enriched)


def _audit_rows(ledger: AuditLedger) -> pd.DataFrame:
    rows = []
    for ev in ledger.events():
        rows.append(
            {
                "date": ev.timestamp.date(),
                "seq": ev.seq,
                "timestamp": ev.timestamp.isoformat(),
                "actor": ev.actor,
                "action": ev.action,
                "payload": json.dumps(ev.payload, sort_keys=True, separators=(",", ":")),
                "prev_hash": ev.prev_hash,
                "hash": ev.hash,
            }
        )
    return pd.DataFrame(rows)


def _write_warehouse(path: Path, tables: dict[str, pd.DataFrame]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    for stale in (tmp, Path(f"{tmp}.wal")):
        stale.unlink(missing_ok=True)
    conn = duckdb.connect(str(tmp))
    try:
        for name, df in tables.items():
            frame = df.copy()
            date_cols = []
            for col in ("date", "as_of", "window_start", "window_end"):
                if col in frame.columns:
                    frame[col] = pd.to_datetime(frame[col])
                    date_cols.append(col)
            conn.register("_df", frame)
            replace = ", ".join(f"CAST({c} AS DATE) AS {c}" for c in date_cols)
            sql = f"CREATE OR REPLACE TABLE {name} AS SELECT *"
            if replace:
                sql += f" REPLACE ({replace})"
            sql += " FROM _df"
            conn.execute(sql)
            conn.unregister("_df")
    finally:
        conn.close()
    for attempt in range(3):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 2:
                raise
            time.sleep(0.5)


def _run_ensemble(
    features: pd.DataFrame, regimes_vol: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    merged = features.copy()
    merged["date"] = pd.to_datetime(merged["date"]).dt.normalize()
    regime_labels = regimes_vol[["date", "ticker", "regime_name"]].copy()
    regime_labels["date"] = pd.to_datetime(regime_labels["date"]).dt.normalize()
    merged = merged.merge(regime_labels, on=["date", "ticker"], how="left")
    report = multi_horizon_forecast(merged, horizons=(HORIZON,), seed=SEED)
    rows: list[dict[str, Any]] = []
    for forecast in report.forecasts:
        ticker = str(forecast.ticker)
        g = merged[merged["ticker"] == ticker].sort_values("date")
        target = g["adj_close"].shift(-HORIZON) / g["adj_close"] - 1.0
        usable = g.loc[target.notna(), "date"]
        as_of = usable.iloc[-1] if len(usable) else g["date"].iloc[-1]
        rows.append(
            {
                "date": as_of,
                "ticker": ticker,
                "horizon_days": int(forecast.horizon_days),
                "model": forecast.model,
                "pred_return": float(forecast.q50),
                "q10": float(forecast.q10),
                "q50": float(forecast.q50),
                "q90": float(forecast.q90),
                "n_samples": None,
            }
        )
    return pd.DataFrame(rows, columns=list(QUANTILE_COLUMNS)), report.metrics.get(HORIZON, {})


def _run_cpcv(
    aligned: pd.DataFrame,
) -> tuple[dict[str, Any], pd.DataFrame]:
    strategies: dict[str, pd.Series] = {}
    if not aligned.empty:
        strategies["equal_weight"] = aligned.mean(axis=1)
        mom_score = aligned.rolling(12, min_periods=4).sum().shift(1)
        mom_w = mom_score.clip(lower=0.0)
        mom_w = mom_w.div(mom_w.sum(axis=1).replace(0.0, np.nan), axis=0)
        strategies["momentum"] = (
            (mom_w * aligned).sum(axis=1, min_count=1).fillna(0.0)
        )
        inv = (1.0 / aligned.rolling(26, min_periods=8).std()).shift(1)
        rp_w = inv.div(inv.sum(axis=1).replace(0.0, np.nan), axis=0)
        strategies["risk_parity"] = (
            (rp_w * aligned).sum(axis=1, min_count=1).fillna(0.0)
        )
    comparison = compare_strategies(
        strategies,
        n_groups=6,
        k_test_groups=2,
        purge=1,
        embargo=1,
        periods_per_year=52,
    )
    n_paths = int(len(comparison.cpcv.oos_sharpe))
    rows: list[dict[str, Any]] = []
    for rec in comparison.records:
        rows.append(
            {
                "strategy": str(rec["strategy"]),
                "n_paths": n_paths,
                "sharpe_mean": float(cast(float, rec["oos_sharpe_mean"])),
                "sharpe_std": float(cast(float, rec["oos_sharpe_std"])),
                "dsr": float(cast(float, rec["deflated_sharpe"])),
                "pbo": float(cast(float, rec["pbo"])),
                "p_value_raw": float(cast(float, rec["p_value"])),
                "p_value_holm": float(cast(float, rec["p_value_holm"])),
                "p_value_bh": float(cast(float, rec["p_value_bh"])),
            }
        )
    table = pd.DataFrame(rows, columns=list(CPCV_COLUMNS))
    meta = {
        "pbo": float(comparison.pbo),
        "n_paths": n_paths,
        "best_sharpe": float(max((r["sharpe_mean"] for r in rows), default=0.0)),
    }
    return meta, table


def _portfolio_weights(aligned: pd.DataFrame) -> pd.DataFrame:
    date = aligned.index.max().date() if not aligned.empty else pd.Timestamp.today().date()
    allocators = {
        "hrp": hrp_weights,
        "risk_parity": risk_parity_weights,
        "turnover_penalized": turnover_penalized_weights,
    }
    rows: list[dict[str, Any]] = []
    for method, fn in allocators.items():
        weights = fn(aligned)
        for ticker, weight in weights.items():
            rows.append(
                {
                    "date": date,
                    "method": method,
                    "ticker": str(ticker),
                    "weight": float(weight),
                }
            )
    return pd.DataFrame(
        rows, columns=["date", "method", "ticker", "weight"]
    )


def _rolling_corr(aligned: pd.DataFrame) -> pd.DataFrame:
    corr = rolling_correlation(aligned, window=26)
    if corr.empty:
        return pd.DataFrame(columns=list(CORR_COLUMNS))
    corr = corr.copy()
    corr["date"] = pd.to_datetime(corr["date"]).dt.normalize()
    corr["freq"] = "W-FRI"
    corr["window"] = 26
    return corr[list(CORR_COLUMNS)]


def _drift_table(
    features: pd.DataFrame, last_date: Any
) -> pd.DataFrame:
    from arthaquant.data.feature_store import FEATURE_COLUMNS

    ordered = features.sort_values(["date", "ticker"]).reset_index(drop=True)
    split = max(1, int(len(ordered) * 0.7))
    expected = ordered.iloc[:split]
    current = ordered.iloc[split:]
    cols = [
        c
        for c in FEATURE_COLUMNS
        if c in ordered.columns
        and np.isfinite(expected[c].to_numpy(dtype=float)).any()
        and np.isfinite(current[c].to_numpy(dtype=float)).any()
    ]
    if not cols:
        return pd.DataFrame(columns=list(DRIFT_COLUMNS))
    pred_col = "ret_1d" if "ret_1d" in cols else cols[0]
    report = run_monitoring_report(
        expected[cols],
        current[cols],
        expected[pred_col].dropna().to_numpy(dtype=float),
        current[pred_col].dropna().to_numpy(dtype=float),
    )
    rows: list[dict[str, Any]] = []
    for feature, metrics in report.feature_metrics.items():
        alert = next(
            (a for a in report.alerts if a.kind == "data" and a.metric == feature),
            None,
        )
        rows.append(
            {
                "date": last_date,
                "feature": feature,
                "metric": "psi",
                "value": float(metrics["psi"]),
                "threshold": float(alert.threshold) if alert else PSI_ALERT_THRESHOLD,
                "alert": bool(alert.drifted) if alert else False,
            }
        )
        rows.append(
            {
                "date": last_date,
                "feature": feature,
                "metric": "ks_stat",
                "value": float(metrics["ks_stat"]),
                "threshold": 0.05,
                "alert": bool(alert is not None and alert.drifted),
            }
        )
    for alert in report.alerts:
        if alert.kind == "prediction":
            rows.append(
                {
                    "date": last_date,
                    "feature": "prediction",
                    "metric": alert.metric,
                    "value": float(alert.statistic),
                    "threshold": float(alert.threshold),
                    "alert": bool(alert.drifted),
                }
            )
    return pd.DataFrame(rows, columns=list(DRIFT_COLUMNS))


def _kronos_forecasts(
    frame: pd.DataFrame, ticker_list: list[str], enabled: bool
) -> tuple[pd.DataFrame, str]:
    if not enabled:
        return pd.DataFrame(columns=list(QUANTILE_COLUMNS)), "disabled"
    if not kronos_available():
        return pd.DataFrame(columns=list(QUANTILE_COLUMNS)), "unavailable"
    frames: list[pd.DataFrame] = []
    for ticker in ticker_list:
        wf = kronos_walk_forward(frame, ticker, horizon=HORIZON)
        if wf is None or wf.empty:
            continue
        wf = wf.copy()
        wf["date"] = pd.to_datetime(wf["date"]).dt.normalize()
        wf = wf[wf["date"] >= pd.Timestamp(KRONOS_CUTOFF)]
        if not wf.empty:
            frames.append(wf)
    if not frames:
        return pd.DataFrame(columns=list(QUANTILE_COLUMNS)), "ok"
    out = pd.concat(frames, ignore_index=True)
    for col in ("ticker", "model", "horizon_days", "pred_return", "q10", "q50", "q90"):
        if col not in out.columns:
            out[col] = np.nan
    if "model" not in out.columns or out["model"].isna().all():
        out["model"] = "kronos"
    if "n_samples" not in out.columns:
        out["n_samples"] = np.nan
    if "horizon_days" not in out.columns or out["horizon_days"].isna().all():
        out["horizon_days"] = HORIZON
    return out, "ok"


def _post_cutoff_other_forecasts(
    frame: pd.DataFrame, features: pd.DataFrame, epochs: int
) -> pd.DataFrame:
    cutoff = pd.Timestamp(KRONOS_CUTOFF)
    rows: list[dict[str, Any]] = []
    frame = _model_prices(frame)
    for ticker in sorted(str(t) for t in frame["ticker"].unique()):
        panel = _panel(frame, ticker, HORIZON)
        panel = panel.copy()
        panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
        mask = (
            (panel["date"] >= cutoff)
            & panel["fwd_ret_5d"].notna()
            & panel["naive_ret_5d"].notna()
        )
        for _, row in panel.loc[mask].iterrows():
            rows.append(
                {
                    "model": "naive",
                    "ticker": ticker,
                    "date": row["date"],
                    "pred_return": float(row["naive_ret_5d"]),
                    "realized_return": float(row["fwd_ret_5d"]),
                }
            )
        g = features[features["ticker"] == ticker].sort_values("date").reset_index(drop=True)
        if len(g) < 30:
            continue
        g = g.copy()
        g["date"] = pd.to_datetime(g["date"]).dt.normalize()
        g["fwd_ret_5d"] = g["adj_close"].shift(-HORIZON) / g["adj_close"] - 1.0
        feat_cols = [
            c
            for c in g.columns
            if c not in {"date", "ticker", "close", "adj_close", "regime_name", "fwd_ret_5d"}
            and pd.api.types.is_numeric_dtype(g[c])
        ]
        train_mask = (g["date"] < cutoff) & g["fwd_ret_5d"].notna()
        test_mask = (g["date"] >= cutoff) & g["fwd_ret_5d"].notna()
        if int(train_mask.sum()) < 20 or int(test_mask.sum()) == 0:
            continue
        train = g.loc[train_mask]
        med = train[feat_cols].replace([np.inf, -np.inf], np.nan).median()
        feat_cols = [c for c in feat_cols if bool(np.isfinite(med[c]))]
        med = med[feat_cols]
        x_train = train[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(med)
        x_test = g.loc[test_mask, feat_cols].replace([np.inf, -np.inf], np.nan).fillna(med)
        ridge = Ridge(alpha=1.0).fit(x_train.to_numpy(dtype=float), train["fwd_ret_5d"])
        preds = ridge.predict(x_test.to_numpy(dtype=float))
        test = g.loc[test_mask]
        for date, pred, realized in zip(
            test["date"], preds, test["fwd_ret_5d"], strict=False
        ):
            rows.append(
                {
                    "model": "ridge",
                    "ticker": ticker,
                    "date": date,
                    "pred_return": float(pred),
                    "realized_return": float(realized),
                }
            )
        w = make_windows(frame, ticker)
        origin_dates = pd.to_datetime(pd.Series(w.dates))
        label_dates = pd.to_datetime(pd.Series(w.label_end))
        train_idx = np.flatnonzero((label_dates < cutoff).to_numpy())
        test_idx = np.flatnonzero((origin_dates >= cutoff).to_numpy())
        if len(train_idx) >= 60 and len(test_idx):
            feat_scaler = Scaler.fit(w.x[train_idx])
            target_scaler = Scaler.fit(w.y[train_idx])
            x_train = feat_scaler.transform(w.x[train_idx])
            y_train = target_scaler.transform(w.y[train_idx])
            model = PatchTST(
                n_features=w.x.shape[-1], seq_len=SEQ_LEN, horizon=HORIZON
            )
            train_model(model, x_train, y_train, epochs=epochs, seed=SEED)
            preds = target_scaler.inverse(
                predict(model, feat_scaler.transform(w.x[test_idx]))
            )[:, -2]
            realized = w.y[test_idx][:, -2]
            for date, pred, actual in zip(
                origin_dates.iloc[test_idx], preds, realized, strict=False
            ):
                rows.append(
                    {
                        "model": "patchtst",
                        "ticker": ticker,
                        "date": date,
                        "pred_return": float(pred),
                        "realized_return": float(actual),
                    }
                )
    columns = ["model", "ticker", "date", "pred_return", "realized_return"]
    return pd.DataFrame(rows, columns=columns)


def _validation_benchmark(
    model_metrics_df: pd.DataFrame, frame: pd.DataFrame
) -> pd.DataFrame:
    ret = model_metrics_df[model_metrics_df["target"] == "fwd_return"]
    window_start = pd.Timestamp(frame["date"].min()).date()
    window_end = pd.Timestamp(frame["date"].max()).date()
    rows = []
    for model, group in ret.groupby("model", sort=True):
        weights = group["n_val"].astype(float)
        total = float(weights.sum())
        if total <= 0:
            continue
        rmse = float(np.sqrt(np.average(group["rmse"] ** 2, weights=weights)))
        rows.append(
            {
                "model": str(model),
                "n": int(weights.sum()),
                "rmse": rmse,
                "mae": float(np.average(group["mae"], weights=weights)),
                "dir_acc": float(np.average(group["dir_acc"], weights=weights)),
                "ic": float(np.average(group["ic"], weights=weights)),
                "coverage_80": np.nan,
                "pinball": np.nan,
                "dm_pvalue": np.nan,
                "window_start": window_start,
                "window_end": window_end,
            }
        )
    return pd.DataFrame(rows, columns=list(BENCHMARK_COLUMNS))


def _kronos_benchmark(
    frame: pd.DataFrame,
    features: pd.DataFrame,
    kronos_df: pd.DataFrame,
    epochs: int,
) -> pd.DataFrame:
    if kronos_df.empty:
        return pd.DataFrame(columns=list(BENCHMARK_COLUMNS))
    kronos_cols = [
        c
        for c in (
            "model",
            "ticker",
            "date",
            "pred_return",
            "q10",
            "q50",
            "q90",
            "realized_return",
        )
        if c in kronos_df.columns
    ]
    other = _post_cutoff_other_forecasts(frame, features, epochs)
    parts = [kronos_df[kronos_cols]]
    if not other.empty:
        parts.append(other)
    bench_input = pd.concat(parts, ignore_index=True)
    bench_input["date"] = pd.to_datetime(bench_input["date"]).dt.normalize()
    bench = benchmark_table(bench_input, reference="kronos")
    if bench.empty:
        bench = benchmark_table(kronos_df[kronos_cols], reference="kronos")
        common_dates = pd.to_datetime(kronos_df["date"]).dt.normalize()
    else:
        keys_by_model = {
            str(m): set(zip(g["ticker"], g["date"], strict=False))
            for m, g in bench_input.groupby("model", sort=True)
        }
        common = set.intersection(*keys_by_model.values()) if keys_by_model else set()
        common_dates = pd.Series([d for _, d in common], dtype="datetime64[ns]")
    window_start = common_dates.min().date() if len(common_dates) else None
    window_end = common_dates.max().date() if len(common_dates) else None
    bench = bench.copy()
    bench["window_start"] = window_start
    bench["window_end"] = window_end
    for col in BENCHMARK_COLUMNS:
        if col not in bench.columns:
            bench[col] = np.nan
    return bench[list(BENCHMARK_COLUMNS)]


def _experiments_table(root: Path) -> tuple[pd.DataFrame, int]:
    runs = list_runs(limit=10000, path=root / EXPERIMENTS_NAME)
    rows: list[dict[str, Any]] = []
    for run in runs:
        for name, value in run.metrics.items():
            rows.append(
                {
                    "run_id": run.run_id,
                    "created_at": run.created_at.isoformat(),
                    "kind": run.kind,
                    "feature_version": run.feature_version,
                    "git_sha": run.git_sha,
                    "data_sha256": run.data_sha256,
                    "ledger_hash": run.ledger_hash,
                    "metric_name": str(name),
                    "metric_value": value,
                }
            )
    return pd.DataFrame(rows, columns=list(EXPERIMENT_COLUMNS)), len(runs)


def run_pipeline(
    data_dir: Path | str | None = None,
    prices: pd.DataFrame | None = None,
    *,
    model_epochs: int = 5,
    model_folds: int = 3,
    kronos: bool = False,
) -> PipelineResult:
    root = Path(data_dir) if data_dir is not None else DATA_DIR
    warehouse_path = root / WAREHOUSE_NAME
    bi_dir = root / BI_DIR_NAME
    ledger_path = root / LEDGER_NAME
    evals_dir = root / EVALS_DIR_NAME
    experiments_path = root / EXPERIMENTS_NAME

    frame = load_prices() if prices is None else prices.copy()
    frame = frame.sort_values(["ticker", "date"]).reset_index(drop=True)
    ticker_list = sorted(str(t) for t in frame["ticker"].unique())
    last_date = pd.Timestamp(frame["date"].max()).date()

    metric_rows, daily, quant_metrics = _run_quant(frame)
    regimes_vol = _run_regimes_vol(frame)
    model_metric_rows, forecast_rows = _run_models(frame, model_epochs, model_folds)
    forecasts_df = _enrich_forecasts(forecast_rows, model_metric_rows)
    model_metrics_df = pd.DataFrame(model_metric_rows)
    equity_tickers = {t for t in ticker_list if asset_class(t) == "equity"}
    filing_signals, filing_summary = _run_filings(equity_tickers)
    eval_report, eval_meta, eval_configs, eval_cases, eval_meta_df = _run_evals(
        evals_dir, equity_tickers
    )

    from arthaquant.data.feature_store import build_features, save_feature_set

    features = build_features(frame)
    feature_version = save_feature_set(features, store_dir=root / "feature_store").version_hash
    data_sha = frame_sha256(frame)

    ensemble_forecasts, ensemble_metrics = _run_ensemble(features, regimes_vol)
    aligned = align_returns(frame, "W-FRI")
    cpcv_meta, cpcv_df = _run_cpcv(aligned)
    weights_df = _portfolio_weights(aligned)
    corr_df = _rolling_corr(aligned)
    drift_df = _drift_table(features, last_date)
    kronos_df, kronos_status = _kronos_forecasts(frame, ticker_list, kronos)
    if kronos_df.empty:
        quantile_df = ensemble_forecasts.copy()
        benchmark_df = _validation_benchmark(model_metrics_df, frame)
    else:
        k = kronos_df.copy()
        k["date"] = pd.to_datetime(k["date"]).dt.normalize()
        k["model"] = k["model"].fillna("kronos")
        k["horizon_days"] = k["horizon_days"].fillna(HORIZON).astype(int)
        quantile_df = pd.concat(
            [ensemble_forecasts, k[list(QUANTILE_COLUMNS)]], ignore_index=True
        )
        benchmark_df = _kronos_benchmark(frame, features, k, model_epochs)
    quantile_df["date"] = pd.to_datetime(quantile_df["date"]).dt.normalize()

    ledger = AuditLedger(ledger_path)
    ledger.append(
        "pipeline",
        "pipeline.quant",
        {
            "as_of": last_date.isoformat(),
            "tickers": ticker_list,
            "rows": int(len(frame)),
            "portfolio_sharpe": float(metric_rows[0]["sharpe"]),
            "portfolio_deflated_sharpe": float(metric_rows[0]["deflated_sharpe"]),
            "portfolio_cvar_95": float(metric_rows[0]["cvar_95"]),
        },
    )

    def _record_run(kind: str, params: dict[str, object], metrics: dict[str, float]) -> None:
        log_run(
            kind,
            params,
            metrics,
            feature_version=feature_version,
            data_sha256=data_sha,
            ledger=ledger,
            path=experiments_path,
        )

    for row in model_metric_rows:
        if row["target"] != "fwd_return":
            continue
        _record_run(
            "model_eval",
            {
                "ticker": row["ticker"],
                "model": row["model"],
                "target": row["target"],
                "horizon_days": HORIZON,
            },
            {
                "rmse": float(row["rmse"]),
                "mae": float(row["mae"]),
                "dir_acc": float(row["dir_acc"]),
                "ic": float(row["ic"]),
                "n_val": float(row["n_val"]),
                "n_folds": float(row["n_folds"]),
            },
        )
    for model_name, stats in ensemble_metrics.items():
        _record_run(
            "model_eval",
            {
                "model": str(model_name),
                "target": "fwd_return",
                "horizon_days": HORIZON,
            },
            {k: float(v) for k, v in stats.items()},
        )
    _record_run(
        "cpcv",
        {"n_paths": cpcv_meta["n_paths"], "periods_per_year": 52},
        {
            "pbo": float(cpcv_meta["pbo"]),
            "n_paths": float(cpcv_meta["n_paths"]),
            "best_sharpe": float(cpcv_meta["best_sharpe"]),
        },
    )
    for method, group in weights_df.groupby("method", sort=True):
        _record_run(
            "portfolio_weights",
            {"method": str(method), "universe": ticker_list},
            {
                "n_assets": float(len(group)),
                "sum_weight": float(group["weight"].sum()),
                "max_weight": float(group["weight"].max()),
            },
        )
    if not benchmark_df.empty:
        for _, row in benchmark_df.iterrows():
            metrics = {
                "n": float(row["n"]),
                "rmse": float(row["rmse"]),
                "mae": float(row["mae"]),
                "dir_acc": float(row["dir_acc"]),
                "ic": float(row["ic"]),
            }
            _record_run(
                "model_eval",
                {"benchmark_model": str(row["model"]), "reference": "kronos"},
                metrics,
            )

    ledger.append(
        "pipeline",
        "pipeline.models",
        {
            "as_of": last_date.isoformat(),
            "tickers": ticker_list,
            "horizon_days": HORIZON,
            "patchtst_fwd_return_rmse": float(
                model_metrics_df.loc[
                    (model_metrics_df["model"] == "patchtst")
                    & (model_metrics_df["target"] == "fwd_return"),
                    "rmse",
                ].mean()
            ),
            "sentiment_weak_label_accuracy": filing_summary["sentiment_accuracy"],
            "risk_weak_label_accuracy": filing_summary["risk_accuracy"],
            "kronos_status": kronos_status,
        },
    )
    ledger.append(
        "pipeline",
        "pipeline.rag_eval",
        {
            "as_of": last_date.isoformat(),
            "cases": eval_meta["cases"],
            "baseline": eval_meta["baseline"],
            "faithfulness": float(
                eval_configs.loc[eval_configs["config"] == eval_meta["baseline"]].iloc[0][
                    "faithfulness"
                ]
            ),
            "numerical_grounding_accuracy": float(
                eval_configs.loc[eval_configs["config"] == eval_meta["baseline"]].iloc[0][
                    "numerical_grounding_accuracy"
                ]
            ),
        },
    )
    decisions = generate_production_signals(
        frame,
        forecasts_df,
        regimes_df=regimes_vol,
        ledger=ledger,
        config=ProductionSignalConfig(model_version="v2.5", feature_version=feature_version),
    )
    ledger.append(
        "pipeline",
        "pipeline.warehouse",
        {
            "as_of": last_date.isoformat(),
            "warehouse": warehouse_path.name,
            "tickers": len(ticker_list),
            "quant_rows": int(len(quant_metrics)),
            "regime_rows": int(len(regimes_vol)),
            "decisions": len(decisions),
        },
    )
    audit_df = _audit_rows(ledger)
    experiments_df, n_runs = _experiments_table(root)

    marts = build_marts(
        tickers=ticker_list,
        backtest_daily=daily,
        regimes_vol=regimes_vol,
        model_forecasts=forecasts_df,
        rag_evals=eval_cases,
        audit_events=audit_df,
        portfolio_weights=weights_df,
        cpcv_summary=cpcv_df,
        quantile_forecasts=quantile_df,
        model_benchmark=benchmark_df,
        cross_asset_corr=corr_df,
        drift=drift_df,
        experiments=experiments_df,
    )
    tables: dict[str, pd.DataFrame] = {
        "dim_ticker": marts["dim_ticker"],
        "dim_date": marts["dim_date"],
        "quant_metrics": quant_metrics,
        "backtest_daily": daily,
        "regimes_vol": regimes_vol,
        "model_metrics": model_metrics_df,
        "model_forecasts": forecasts_df,
        "filing_signals": filing_signals,
        "agent_eval_configs": eval_configs,
        "agent_eval_cases": eval_cases,
        "agent_eval_meta": eval_meta_df,
        "audit_events": audit_df,
        "fact_portfolio_weights": weights_df,
        "fact_cpcv_summary": cpcv_df,
        "fact_quantile_forecasts": quantile_df,
        "fact_model_benchmark": benchmark_df,
        "fact_cross_asset_corr": corr_df,
        "fact_drift": drift_df,
        "fact_experiments": experiments_df,
    }
    _write_warehouse(warehouse_path, tables)
    all_counts = export_marts(marts, bi_dir)
    mart_rows = {name: all_counts[name] for name in MART_FILES}
    new_mart_rows = {name: all_counts[name] for name in NEW_MART_FILES}

    pt_ret = model_metrics_df[
        (model_metrics_df["model"] == "patchtst") & (model_metrics_df["target"] == "fwd_return")
    ]
    naive_ret = model_metrics_df[
        (model_metrics_df["model"] == "naive") & (model_metrics_df["target"] == "fwd_return")
    ]
    ridge_ret = model_metrics_df[
        (model_metrics_df["model"] == "ridge") & (model_metrics_df["target"] == "fwd_return")
    ]
    regime_latest = (
        regimes_vol.sort_values("date").groupby("ticker").tail(1).reset_index(drop=True)
    )
    portfolio_metrics = metric_rows[0]
    baseline_cfg = eval_configs.loc[eval_configs["config"] == eval_meta["baseline"]].iloc[0]
    summary: dict[str, Any] = {
        "tickers": ticker_list,
        "date_range": [
            str(pd.Timestamp(frame["date"].min()).date()),
            str(last_date),
        ],
        "price_rows": int(len(frame)),
        "portfolio": {
            k: portfolio_metrics[k]
            for k in (
                "total_return",
                "cagr",
                "sharpe",
                "sortino",
                "max_drawdown",
                "calmar",
                "volatility",
                "win_rate",
                "n_trades",
                "deflated_sharpe",
                "cvar_95",
                "cf_cvar_95",
                "sharpe_ci_low",
                "sharpe_ci_high",
                "newey_west_tstat",
            )
        },
        "regimes": {
            "rows": int(len(regimes_vol)),
            "counts": {
                str(k): int(v)
                for k, v in regimes_vol["regime_name"].value_counts().sort_index().items()
            },
            "latest_by_ticker": {
                str(r["ticker"]): {
                    "date": str(pd.Timestamp(r["date"]).date()),
                    "regime_name": str(r["regime_name"]),
                    "probability": float(r["probability"]),
                }
                for _, r in regime_latest.iterrows()
            },
        },
        "garch": {
            "rows": int(len(regimes_vol)),
            "latest_avg_sigma_annual": float(
                regimes_vol.sort_values("date").groupby("ticker")["sigma_annual"].last().mean()
            ),
        },
        "forecasts": {
            "horizon_days": 5,
            "as_of": str(pd.Timestamp(forecasts_df["date"].max()).date()),
            "patchtst_fwd_return_rmse": float(pt_ret["rmse"].mean()),
            "ridge_fwd_return_rmse": float(ridge_ret["rmse"].mean()),
            "naive_fwd_return_rmse": float(naive_ret["rmse"].mean()),
            "patchtst_fwd_return_ic": float(pt_ret["ic"].mean()),
            "patchtst_fwd_rv_rmse": float(
                model_metrics_df.loc[
                    (model_metrics_df["model"] == "patchtst")
                    & (model_metrics_df["target"] == "fwd_rv"),
                    "rmse",
                ].mean()
            ),
        },
        "filings": filing_summary,
        "evals": {
            "baseline": eval_meta["baseline"],
            "cases": eval_meta["cases"],
            "baseline_aggregate": {
                m: float(baseline_cfg[m]) for m in EVAL_METRICS
            },
            "configs": {
                str(row["config"]): {m: float(row[m]) for m in EVAL_METRICS}
                for _, row in eval_configs.iterrows()
            },
        },
        "audit": {
            "events": int(len(audit_df)),
            "chain_valid": bool(ledger.verify_chain()),
        },
        "cpcv": cpcv_meta,
        "kronos": {
            "status": kronos_status,
            "rows": int(len(kronos_df)),
            "quantile_rows": int(len(quantile_df)),
        },
        "kronos_status": kronos_status,
        "experiments": {"runs": int(n_runs)},
        "decision_provenance": {"count": int(len(decisions))},
        "warehouse": str(warehouse_path),
        "workspace_tables": sorted(tables),
        "bi_dir": str(bi_dir),
        "mart_rows": mart_rows,
        "new_mart_rows": new_mart_rows,
        "eval_report_generated_at": eval_report["generated_at"],
    }
    return PipelineResult(summary, mart_rows, warehouse_path, bi_dir, ledger_path)


def format_summary(summary: dict[str, Any]) -> str:
    p = summary["portfolio"]
    f = summary["forecasts"]
    e = summary["evals"]["baseline_aggregate"]
    lines = [
        "ArthaQuant pipeline summary",
        f"Tickers ({len(summary['tickers'])}): {', '.join(summary['tickers'])}",
        f"Prices: {summary['price_rows']} rows | {summary['date_range'][0]} -> "
        f"{summary['date_range'][1]}",
        f"Portfolio backtest: return={p['total_return']:.4f} CAGR={p['cagr']:.4f} "
        f"Sharpe={p['sharpe']:.4f} DSR={p['deflated_sharpe']:.4f} "
        f"CVaR95={p['cvar_95']:.4f} maxDD={p['max_drawdown']:.4f} "
        f"trades={int(p['n_trades'])}",
        f"Regimes: {summary['regimes']['rows']} rows | "
        f"{summary['regimes']['counts']} | GARCH latest avg sigma="
        f"{summary['garch']['latest_avg_sigma_annual']:.4f}",
        f"PatchTST 5d fwd_return RMSE: patchtst={f['patchtst_fwd_return_rmse']:.5f} "
        f"ridge={f['ridge_fwd_return_rmse']:.5f} naive={f['naive_fwd_return_rmse']:.5f} "
        f"| IC={f['patchtst_fwd_return_ic']:.4f}",
        f"Filing encoder weak-label accuracy: sentiment="
        f"{summary['filings']['sentiment_accuracy']:.4f} "
        f"risk={summary['filings']['risk_accuracy']:.4f}",
        f"AgentEval ({summary['evals']['baseline']}): faithfulness={e['faithfulness']:.4f} "
        f"citation_precision={e['citation_precision']:.4f} "
        f"grounding={e['numerical_grounding_accuracy']:.4f} "
        f"relevance={e['answer_relevance']:.4f}",
        f"CPCV: pbo={summary['cpcv']['pbo']:.4f} paths={summary['cpcv']['n_paths']} "
        f"kronos={summary['kronos_status']} "
        f"experiments={summary['experiments']['runs']}",
        f"Audit ledger: events={summary['audit']['events']} "
        f"chain_valid={summary['audit']['chain_valid']}",
        f"Warehouse: {summary['warehouse']}",
        "BI marts: "
        + ", ".join(f"{k}={v}" for k, v in summary["mart_rows"].items()),
        "New marts: "
        + ", ".join(f"{k}={v}" for k, v in summary["new_mart_rows"].items()),
    ]
    return "\n".join(lines)


def main() -> PipelineResult:
    result = run_pipeline()
    print(format_summary(result.summary))
    return result


if __name__ == "__main__":
    main()
