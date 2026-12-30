"""Power BI star-schema mart builder and CSV exporter."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd

from shastralab.bi_export.exporter_columns import (
    _SORT_COLUMNS,
    ALL_MART_FILES,
    FACT_COLUMNS,
    MART_FILES,
    NEW_FACT_COLUMNS,
    NEW_MART_FILES,
    V4_FACT_COLUMNS,
    V4_MART_FILES,
)
from shastralab.bi_export.exporter_schema import (
    SCHEMA_MD,
    _iso_date,
    build_dim_date,
    build_dim_ticker,
)

__all__ = [
    "ALL_MART_FILES", "FACT_COLUMNS", "MART_FILES", "NEW_FACT_COLUMNS",
    "NEW_MART_FILES", "SCHEMA_MD", "V4_FACT_COLUMNS", "V4_MART_FILES",
    "build_dim_date", "build_dim_ticker", "build_marts", "export_marts",
    "write_schema",
]

_EMPTY_INPUTS: dict[str, pd.DataFrame] = {
    name: pd.DataFrame(columns=list(cols))
    for name, cols in {**NEW_FACT_COLUMNS, **V4_FACT_COLUMNS}.items()
}


def _normalise_facts(
    raw: dict[str, pd.DataFrame], columns_by_mart: dict[str, tuple[str, ...]]
) -> dict[str, pd.DataFrame]:
    facts: dict[str, pd.DataFrame] = {}
    for name, columns in columns_by_mart.items():
        df = raw[name].copy()
        missing = [c for c in columns if c not in df.columns]
        if missing:
            raise ValueError(f"{name} missing required columns: {missing}")
        df = df[list(columns)]
        if len(df):
            for date_col in ("date", "window_start", "window_end"):
                if date_col in df.columns:
                    df[date_col] = _iso_date(df[date_col])
        sort_cols = [c for c in _SORT_COLUMNS[name] if c in df.columns]
        if sort_cols and len(df):
            df = df.sort_values(sort_cols).reset_index(drop=True)
        else:
            df = df.reset_index(drop=True)
        facts[name] = df
    return facts


def _ticker_dim(tickers: Sequence[str], facts: dict[str, pd.DataFrame]) -> pd.DataFrame:
    all_tickers = list(tickers) + [
        str(t) for name in ("fact_backtest_daily", "fact_regimes_vol", "fact_model_forecasts")
        for t in facts[name]["ticker"].unique()
    ]
    for name in ("fact_rag_evals", "fact_portfolio_weights", "fact_quantile_forecasts"):
        all_tickers += [str(t) for t in facts[name]["ticker"].dropna().unique()]
    for col in ("ticker_a", "ticker_b"):
        all_tickers += [str(t) for t in facts["fact_cross_asset_corr"][col].dropna().unique()]
    dim_ticker = build_dim_ticker(all_tickers)
    known_tickers = set(dim_ticker["ticker"])
    checked = ("fact_backtest_daily", "fact_regimes_vol", "fact_model_forecasts",
               "fact_rag_evals", "fact_portfolio_weights", "fact_quantile_forecasts")
    for name in checked:
        unknown = sorted(set(facts[name]["ticker"].astype(str)) - known_tickers)
        if unknown:
            raise ValueError(f"{name} references tickers missing from dim_ticker: {unknown}")
    return dim_ticker


def _date_dim(
    facts: dict[str, pd.DataFrame], columns_by_mart: dict[str, tuple[str, ...]]
) -> pd.DataFrame:
    all_dates = [
        str(d)
        for name in columns_by_mart
        if "date" in facts[name].columns
        for d in facts[name]["date"].unique()
        if str(d) != "NaT"
    ]
    dim_date = build_dim_date(all_dates)
    known_dates = set(dim_date["date"])
    checked = ("fact_backtest_daily", "fact_regimes_vol", "fact_model_forecasts",
               "fact_portfolio_weights", "fact_quantile_forecasts",
               "fact_cross_asset_corr", "fact_drift")
    for name in checked:
        missing_dates = sorted(set(facts[name]["date"].astype(str)) - known_dates)
        if missing_dates:
            raise ValueError(f"{name} has dates missing from dim_date: {missing_dates[:5]}")
    return dim_date


def build_marts(
    *,
    tickers: Sequence[str],
    backtest_daily: pd.DataFrame,
    regimes_vol: pd.DataFrame,
    model_forecasts: pd.DataFrame,
    rag_evals: pd.DataFrame,
    audit_events: pd.DataFrame,
    portfolio_weights: pd.DataFrame | None = None,
    cpcv_summary: pd.DataFrame | None = None,
    quantile_forecasts: pd.DataFrame | None = None,
    model_benchmark: pd.DataFrame | None = None,
    cross_asset_corr: pd.DataFrame | None = None,
    drift: pd.DataFrame | None = None,
    experiments: pd.DataFrame | None = None,
    jail_trials: pd.DataFrame | None = None,
    wargame: pd.DataFrame | None = None,
    ic_calibration: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    optional = {
        "fact_portfolio_weights": portfolio_weights,
        "fact_cpcv_summary": cpcv_summary,
        "fact_quantile_forecasts": quantile_forecasts,
        "fact_model_benchmark": model_benchmark,
        "fact_cross_asset_corr": cross_asset_corr,
        "fact_drift": drift,
        "fact_experiments": experiments,
        "fact_jail_trials": jail_trials,
        "fact_wargame": wargame,
        "fact_ic_calibration": ic_calibration,
    }
    raw = {
        "fact_backtest_daily": backtest_daily,
        "fact_regimes_vol": regimes_vol,
        "fact_model_forecasts": model_forecasts,
        "fact_rag_evals": rag_evals,
        "fact_audit_ledger": audit_events,
    }
    raw.update({name: _EMPTY_INPUTS[name] if df is None else df
                for name, df in optional.items()})
    columns_by_mart = {**FACT_COLUMNS, **NEW_FACT_COLUMNS, **V4_FACT_COLUMNS}
    facts = _normalise_facts(raw, columns_by_mart)
    return {
        "dim_ticker": _ticker_dim(tickers, facts),
        "dim_date": _date_dim(facts, columns_by_mart),
        **facts,
    }

def export_marts(marts: Mapping[str, pd.DataFrame], out_dir: Path | str) -> dict[str, int]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for name in ALL_MART_FILES:
        df = marts[name]
        df.to_csv(out / f"{name}.csv", index=False, encoding="utf-8")
        counts[name] = int(len(df))
    write_schema(out)
    return counts


def write_schema(out_dir: Path | str) -> Path:
    path = Path(out_dir) / "SCHEMA.md"
    path.write_text(SCHEMA_MD, encoding="utf-8")
    return path


