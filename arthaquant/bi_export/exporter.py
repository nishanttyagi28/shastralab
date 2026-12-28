"""Power BI star-schema mart builder and CSV exporter."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd

MART_FILES: tuple[str, ...] = (
    "dim_ticker",
    "dim_date",
    "fact_backtest_daily",
    "fact_regimes_vol",
    "fact_model_forecasts",
    "fact_rag_evals",
    "fact_audit_ledger",
)

FACT_COLUMNS: dict[str, tuple[str, ...]] = {
    "fact_backtest_daily": ("date", "ticker", "position", "net_return", "equity"),
    "fact_regimes_vol": (
        "date",
        "ticker",
        "regime",
        "regime_name",
        "probability",
        "sigma_annual",
        "realized_vol_21d",
    ),
    "fact_model_forecasts": (
        "date",
        "ticker",
        "horizon_days",
        "model",
        "pred_return",
        "pred_rv",
        "val_return_rmse",
        "val_return_mae",
        "val_return_dir_acc",
        "val_return_ic",
        "val_rv_rmse",
        "val_rv_mae",
        "val_rv_dir_acc",
        "val_rv_ic",
    ),
    "fact_rag_evals": (
        "date",
        "config",
        "case_id",
        "ticker",
        "grounded",
        "faithfulness",
        "citation_precision",
        "citation_recall",
        "numerical_grounding_accuracy",
        "answer_relevance",
    ),
    "fact_audit_ledger": (
        "date",
        "seq",
        "timestamp",
        "actor",
        "action",
        "payload",
        "prev_hash",
        "hash",
    ),
}

_SORT_COLUMNS: dict[str, tuple[str, ...]] = {
    "fact_backtest_daily": ("date", "ticker"),
    "fact_regimes_vol": ("date", "ticker"),
    "fact_model_forecasts": ("date", "ticker", "model"),
    "fact_rag_evals": ("date", "config", "case_id"),
    "fact_audit_ledger": ("seq",),
}

_TICKER_META: dict[str, tuple[str, str, str, str]] = {
    "RELIANCE.NS": ("Reliance Industries Ltd", "Energy", "INR", "NSE"),
    "TCS.NS": ("Tata Consultancy Services Ltd", "Information Technology", "INR", "NSE"),
    "HDFCBANK.NS": ("HDFC Bank Ltd", "Financials", "INR", "NSE"),
    "INFY.NS": ("Infosys Ltd", "Information Technology", "INR", "NSE"),
    "AAPL": ("Apple Inc.", "Information Technology", "USD", "NASDAQ"),
    "MSFT": ("Microsoft Corp.", "Information Technology", "USD", "NASDAQ"),
    "PORTFOLIO": ("Equal-weight momentum portfolio", "Portfolio", "MIXED", "INTERNAL"),
}


def _iso_date(series: pd.Series) -> pd.Series:
    if len(series) == 0:
        return series.astype(str)
    return pd.to_datetime(series).dt.strftime("%Y-%m-%d")


def build_dim_ticker(tickers: Sequence[str]) -> pd.DataFrame:
    names = sorted(set(tickers) | {"PORTFOLIO"})
    rows = []
    for ticker in names:
        company, sector, currency, exchange = _TICKER_META.get(
            ticker, (ticker, "Unknown", "UNKNOWN", "UNKNOWN")
        )
        rows.append(
            {
                "ticker": ticker,
                "company_name": company,
                "sector": sector,
                "currency": currency,
                "exchange": exchange,
                "asset_class": "portfolio" if ticker == "PORTFOLIO" else "equity",
            }
        )
    return pd.DataFrame(rows)


def build_dim_date(dates: Sequence[object]) -> pd.DataFrame:
    uniq = sorted({pd.Timestamp(d).date() for d in dates})
    ts = pd.to_datetime(pd.Series(uniq, dtype="object"))
    iso = pd.Series([d.isoformat() for d in uniq])
    return pd.DataFrame(
        {
            "date": iso,
            "year": ts.dt.year.to_numpy(),
            "quarter": ts.dt.quarter.to_numpy(),
            "month": ts.dt.month.to_numpy(),
            "month_name": ts.dt.month_name().to_numpy(),
            "day": ts.dt.day.to_numpy(),
            "day_of_week": ts.dt.day_name().to_numpy(),
            "iso_week": ts.dt.isocalendar().week.astype(int).to_numpy(),
            "is_weekend": (ts.dt.day_of_week >= 5).to_numpy(),
        }
    )


def build_marts(
    *,
    tickers: Sequence[str],
    backtest_daily: pd.DataFrame,
    regimes_vol: pd.DataFrame,
    model_forecasts: pd.DataFrame,
    rag_evals: pd.DataFrame,
    audit_events: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    raw = {
        "fact_backtest_daily": backtest_daily,
        "fact_regimes_vol": regimes_vol,
        "fact_model_forecasts": model_forecasts,
        "fact_rag_evals": rag_evals,
        "fact_audit_ledger": audit_events,
    }
    facts: dict[str, pd.DataFrame] = {}
    for name, columns in FACT_COLUMNS.items():
        df = raw[name].copy()
        missing = [c for c in columns if c not in df.columns]
        if missing:
            raise ValueError(f"{name} missing required columns: {missing}")
        df = df[list(columns)]
        df["date"] = _iso_date(df["date"])
        facts[name] = df.sort_values(list(_SORT_COLUMNS[name])).reset_index(drop=True)

    all_tickers = list(tickers) + [
        str(t) for name in ("fact_backtest_daily", "fact_regimes_vol", "fact_model_forecasts")
        for t in facts[name]["ticker"].unique()
    ]
    all_tickers += [str(t) for t in facts["fact_rag_evals"]["ticker"].dropna().unique()]
    dim_ticker = build_dim_ticker(all_tickers)

    known_tickers = set(dim_ticker["ticker"])
    for name in (
        "fact_backtest_daily",
        "fact_regimes_vol",
        "fact_model_forecasts",
        "fact_rag_evals",
    ):
        unknown = sorted(set(facts[name]["ticker"].astype(str)) - known_tickers)
        if unknown:
            raise ValueError(f"{name} references tickers missing from dim_ticker: {unknown}")

    all_dates = [
        str(d)
        for name in FACT_COLUMNS
        for d in facts[name]["date"].unique()
        if str(d) != "NaT"
    ]
    dim_date = build_dim_date(all_dates)
    known_dates = set(dim_date["date"])
    for name in ("fact_backtest_daily", "fact_regimes_vol", "fact_model_forecasts"):
        missing_dates = sorted(set(facts[name]["date"].astype(str)) - known_dates)
        if missing_dates:
            raise ValueError(f"{name} has dates missing from dim_date: {missing_dates[:5]}")

    return {
        "dim_ticker": dim_ticker,
        "dim_date": dim_date,
        **facts,
    }


def export_marts(marts: Mapping[str, pd.DataFrame], out_dir: Path | str) -> dict[str, int]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for name in MART_FILES:
        df = marts[name]
        df.to_csv(out / f"{name}.csv", index=False, encoding="utf-8")
        counts[name] = int(len(df))
    write_schema(out)
    return counts


def write_schema(out_dir: Path | str) -> Path:
    path = Path(out_dir) / "SCHEMA.md"
    path.write_text(SCHEMA_MD, encoding="utf-8")
    return path


SCHEMA_MD = """# ArthaQuant Power BI star schema

All CSVs are UTF-8, comma-separated, with a header row. Dates are ISO `yyyy-mm-dd`;
timestamps are ISO-8601 UTC. Import every file with **Data > Get data > Text/CSV** and
confirm `date` is typed as Date.

## Tables and keys

| table | grain | primary key | joins to |
|---|---|---|---|
| `dim_ticker.csv` | one row per instrument | `ticker` | - |
| `dim_date.csv` | one row per calendar date | `date` | - |
| `fact_backtest_daily.csv` | ticker x date | `ticker`, `date` | dim_ticker, dim_date |
| `fact_regimes_vol.csv` | ticker x date | `ticker`, `date` | dim_ticker, dim_date |
| `fact_model_forecasts.csv` | ticker x model x date | `ticker`, `date` | dim_ticker, dim_date |
| `fact_rag_evals.csv` | config x eval case | `config`, `case_id` | dim_ticker, dim_date |
| `fact_audit_ledger.csv` | one row per event | `seq` | dim_date |

Join keys: every fact `ticker` -> `dim_ticker.ticker`; every fact `date` -> `dim_date.date`.

### Column notes

- `dim_ticker`: `ticker`, `company_name`, `sector`, `currency`, `exchange`, `asset_class`.
  Rows with `ticker = "PORTFOLIO"` are the equal-weight cross-ticker portfolio.
- `dim_date`: `date`, `year`, `quarter`, `month`, `month_name`, `day`, `day_of_week`,
  `iso_week`, `is_weekend`.
- `fact_backtest_daily`: `position` (0/1 per ticker, 0..1 weight for the portfolio),
  `net_return` (decimal daily return net of costs), `equity` (compounded index, starts at 1).
- `fact_regimes_vol`: `regime` (0=Stress, 1=Sideways, 2=Bull), `regime_name`,
  `probability` (filtered state posterior), `sigma_annual` (GARCH(1,1) annualised forecast),
  `realized_vol_21d` (annualised 21-day realised volatility).
- `fact_model_forecasts`: `horizon_days`, `model` (`patchtst`, `ridge`, `naive`),
  `pred_return` / `pred_rv` (latest 5-day forecast), and walk-forward validation
  `val_return_*` / `val_rv_*` (RMSE, MAE, directional accuracy, Spearman IC).
- `fact_rag_evals`: `config`, `case_id`, `grounded`, `faithfulness`,
  `citation_precision`, `citation_recall`, `numerical_grounding_accuracy`,
  `answer_relevance`.
- `fact_audit_ledger`: `seq`, `timestamp`, `actor`, `action`, `payload` (JSON text),
  `prev_hash`, `hash` (SHA-256 chain over canonical JSON).

## Relationships (Power BI Model view)

- `fact_backtest_daily[ticker]` -> `dim_ticker[ticker]` (many-to-one, single direction)
- `fact_regimes_vol[ticker]` -> `dim_ticker[ticker]` (many-to-one)
- `fact_model_forecasts[ticker]` -> `dim_ticker[ticker]` (many-to-one)
- `fact_rag_evals[ticker]` -> `dim_ticker[ticker]` (many-to-one)
- `fact_backtest_daily[date]` -> `dim_date[date]` (many-to-one)
- `fact_regimes_vol[date]` -> `dim_date[date]` (many-to-one)
- `fact_model_forecasts[date]` -> `dim_date[date]` (many-to-one)
- `fact_rag_evals[date]` -> `dim_date[date]` (many-to-one)
- `fact_audit_ledger[date]` -> `dim_date[date]` (many-to-one)
- `dim_date[date]` drives the date slicer for every fact table.

## Suggested DAX measures

```dax
Total Return =
VAR FirstEquity = CALCULATE(MIN(fact_backtest_daily[equity]), ALLSELECTED(dim_date[date]))
VAR LastEquity = CALCULATE(MAX(fact_backtest_daily[equity]), LASTNONBLANK(dim_date[date], 1))
RETURN DIVIDE(LastEquity, FirstEquity) - 1

Annualised Return =
VAR N = COUNTROWS(VALUES(dim_date[date]))
RETURN IF(N > 0, (1 + [Total Return]) ^ (252 / N) - 1)

Daily Volatility =
CALCULATE(STDEV.P(fact_backtest_daily[net_return]), dim_ticker[ticker] = "PORTFOLIO")

Annualised Volatility = [Daily Volatility] * SQRT(252)

Win Rate =
DIVIDE(
    CALCULATE(COUNTROWS(fact_backtest_daily), fact_backtest_daily[net_return] > 0),
    CALCULATE(COUNTROWS(fact_backtest_daily), fact_backtest_daily[position] > 0)
)

Avg GARCH Volatility = AVERAGE(fact_regimes_vol[sigma_annual])

Max Regime Probability = MAX(fact_regimes_vol[probability])

Avg Faithfulness = AVERAGE(fact_rag_evals[faithfulness])

Numerical Grounding Accuracy = AVERAGE(fact_rag_evals[numerical_grounding_accuracy])

Grounded Case Rate =
DIVIDE(
    CALCULATE(COUNTROWS(fact_rag_evals), fact_rag_evals[grounded] = TRUE),
    COUNTROWS(fact_rag_evals)
)

PatchTST Return RMSE =
CALCULATE(
    AVERAGE(fact_model_forecasts[val_return_rmse]),
    fact_model_forecasts[model] = "patchtst"
)

Audit Events = COUNTROWS(fact_audit_ledger)
```
"""
