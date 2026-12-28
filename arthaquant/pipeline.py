"""End-to-end ArthaQuant pipeline: cached market data -> quant -> models -> RAG/evals
-> audit ledger -> DuckDB warehouse -> Power BI star-schema marts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from arthaquant.bi_export.exporter import build_marts, export_marts
from arthaquant.config import DATA_DIR, SEED, TICKERS
from arthaquant.data.filings import load_filings
from arthaquant.data.market import load_prices
from arthaquant.evals.suite import AgentEval
from arthaquant.governance.ledger import AuditLedger
from arthaquant.models.filing_encoder import (
    RISK_LABELS,
    SENTIMENT_LABELS,
    predict_proba,
    train_filing_classifier,
    weak_labels,
)
from arthaquant.models.patch_tst import (
    FEATURES,
    _panel,
    fit_patchtst,
    make_windows,
    predict,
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
from arthaquant.schemas import BacktestMetrics

WAREHOUSE_NAME = "arthaquant.duckdb"
BI_DIR_NAME = "bi_marts"
LEDGER_NAME = "audit_ledger.sqlite"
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
    ticker: str, metrics: BacktestMetrics, net: pd.Series, n_trades: int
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
        "deflated_sharpe": deflated_sharpe_ratio(net, n_trials=len(TICKERS)),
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
        bt = run_backtest(close, _mom_signal, warmup=20)
        net = bt.net_returns
        pos = bt.positions.reindex(net.index).fillna(0.0).astype(float)
        net_cols[ticker] = net
        pos_cols[ticker] = pos
        metric_rows.append(_metrics_record(ticker, bt.metrics, net, bt.metrics.n_trades))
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
        rv = realized_volatility(close.pct_change().iloc[1:], window=21).dropna()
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


def _run_models(
    prices: pd.DataFrame, epochs: int, n_folds: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    metric_rows: list[dict[str, Any]] = []
    forecast_rows: list[dict[str, Any]] = []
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


def _run_filings() -> tuple[pd.DataFrame, dict[str, float]]:
    filings = load_filings()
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
    evals_dir: Path,
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    evaluator = AgentEval()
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
            case_rows.append(
                {
                    "date": run_date,
                    "config": config_name,
                    "case_id": case_id,
                    "ticker": ticker_by_case.get(case_id, ""),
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
    conn = duckdb.connect(str(path))
    try:
        for name, df in tables.items():
            frame = df.copy()
            date_cols = []
            for col in ("date", "as_of"):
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


def run_pipeline(
    data_dir: Path | str | None = None,
    prices: pd.DataFrame | None = None,
    *,
    model_epochs: int = 5,
    model_folds: int = 3,
) -> PipelineResult:
    root = Path(data_dir) if data_dir is not None else DATA_DIR
    warehouse_path = root / WAREHOUSE_NAME
    bi_dir = root / BI_DIR_NAME
    ledger_path = root / LEDGER_NAME
    evals_dir = root / EVALS_DIR_NAME
    for stale in (ledger_path, Path(f"{ledger_path}-wal"), Path(f"{ledger_path}-shm")):
        stale.unlink(missing_ok=True)

    frame = load_prices() if prices is None else prices.copy()
    frame = frame.sort_values(["ticker", "date"]).reset_index(drop=True)
    ticker_list = sorted(str(t) for t in frame["ticker"].unique())
    last_date = pd.Timestamp(frame["date"].max()).date()

    metric_rows, daily, quant_metrics = _run_quant(frame)
    regimes_vol = _run_regimes_vol(frame)
    model_metric_rows, forecast_rows = _run_models(frame, model_epochs, model_folds)
    forecasts_df = _enrich_forecasts(forecast_rows, model_metric_rows)
    model_metrics_df = pd.DataFrame(model_metric_rows)
    filing_signals, filing_summary = _run_filings()
    eval_report, eval_meta, eval_configs, eval_cases, eval_meta_df = _run_evals(evals_dir)

    ledger = AuditLedger(ledger_path)
    portfolio_metrics = metric_rows[0]
    baseline_cfg = eval_configs.loc[eval_configs["config"] == eval_meta["baseline"]].iloc[0]
    ledger.append(
        "pipeline",
        "pipeline.quant",
        {
            "as_of": last_date.isoformat(),
            "tickers": ticker_list,
            "rows": int(len(frame)),
            "portfolio_sharpe": float(portfolio_metrics["sharpe"]),
            "portfolio_deflated_sharpe": float(portfolio_metrics["deflated_sharpe"]),
            "portfolio_cvar_95": float(portfolio_metrics["cvar_95"]),
        },
    )
    ledger.append(
        "pipeline",
        "pipeline.models",
        {
            "as_of": last_date.isoformat(),
            "tickers": ticker_list,
            "horizon_days": 5,
            "patchtst_fwd_return_rmse": float(
                model_metrics_df.loc[
                    (model_metrics_df["model"] == "patchtst")
                    & (model_metrics_df["target"] == "fwd_return"),
                    "rmse",
                ].mean()
            ),
            "sentiment_weak_label_accuracy": filing_summary["sentiment_accuracy"],
            "risk_weak_label_accuracy": filing_summary["risk_accuracy"],
        },
    )
    ledger.append(
        "pipeline",
        "pipeline.rag_eval",
        {
            "as_of": last_date.isoformat(),
            "cases": eval_meta["cases"],
            "baseline": eval_meta["baseline"],
            "faithfulness": float(baseline_cfg["faithfulness"]),
            "numerical_grounding_accuracy": float(baseline_cfg["numerical_grounding_accuracy"]),
        },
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
        },
    )
    audit_df = _audit_rows(ledger)

    tables: dict[str, pd.DataFrame] = {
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
    }
    _write_warehouse(warehouse_path, tables)

    marts = build_marts(
        tickers=ticker_list,
        backtest_daily=daily,
        regimes_vol=regimes_vol,
        model_forecasts=forecasts_df,
        rag_evals=eval_cases,
        audit_events=audit_df,
    )
    mart_rows = export_marts(marts, bi_dir)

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
        "warehouse": str(warehouse_path),
        "workspace_tables": sorted(tables),
        "bi_dir": str(bi_dir),
        "mart_rows": mart_rows,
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
        f"Audit ledger: events={summary['audit']['events']} "
        f"chain_valid={summary['audit']['chain_valid']}",
        f"Warehouse: {summary['warehouse']}",
        "BI marts: "
        + ", ".join(f"{k}={v}" for k, v in summary["mart_rows"].items()),
    ]
    return "\n".join(lines)


def main() -> PipelineResult:
    result = run_pipeline()
    print(format_summary(result.summary))
    return result


if __name__ == "__main__":
    main()
