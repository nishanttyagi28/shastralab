"""Star-schema dimensions and the Power BI schema document."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from shastralab.config import asset_class

_TICKER_META: dict[str, tuple[str, str, str, str]] = {
    "RELIANCE.NS": ("Reliance Industries Ltd", "Energy", "INR", "NSE"),
    "TCS.NS": ("Tata Consultancy Services Ltd", "Information Technology", "INR", "NSE"),
    "HDFCBANK.NS": ("HDFC Bank Ltd", "Financials", "INR", "NSE"),
    "INFY.NS": ("Infosys Ltd", "Information Technology", "INR", "NSE"),
    "AAPL": ("Apple Inc.", "Information Technology", "USD", "NASDAQ"),
    "MSFT": ("Microsoft Corp.", "Information Technology", "USD", "NASDAQ"),
    "BTC-USD": ("Bitcoin", "Digital Assets", "USD", "CRYPTO"),
    "ETH-USD": ("Ethereum", "Digital Assets", "USD", "CRYPTO"),
    "SOL-USD": ("Solana", "Digital Assets", "USD", "CRYPTO"),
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
                "asset_class": "crypto" if asset_class(ticker) == "crypto" else "equity",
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


SCHEMA_MD = """# ShastraLab Power BI star schema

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
| `fact_portfolio_weights.csv` | date x method x ticker | `method` | dim_ticker, dim_date |
| `fact_cpcv_summary.csv` | one row per strategy | `strategy` | - |
| `fact_quantile_forecasts.csv` | date x ticker x model | `ticker`, `model` | dim_ticker, dim_date |
| `fact_model_benchmark.csv` | one row per model | `model` | - |
| `fact_cross_asset_corr.csv` | date x pair | `ticker_a`, `ticker_b` | dim_ticker, dim_date |
| `fact_drift.csv` | date x feature x metric | `date`, `feature`, `metric` | dim_date |
| `fact_experiments.csv` | run x metric | `run_id`, `metric_name` | - |
| `fact_jail_trials.csv` | one row per Overfit Jail trial | `trial_id` | - |
| `fact_wargame.csv` | one row per scenario simulation | `scenario`, `as_of` | - |
| `fact_ic_calibration.csv` | one row per agent calibration slice | `as_of`, `agent` | - |

Join keys: every fact `ticker` (and `ticker_a` / `ticker_b`) -> `dim_ticker.ticker`;
every fact `date` -> `dim_date.date`. Crypto rows use `asset_class = "crypto"`,
`exchange = "CRYPTO"`, `currency = "USD"`, `sector = "Digital Assets"`.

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
- `fact_portfolio_weights`: latest long-only weights for `hrp`, `risk_parity` and
  `turnover_penalized` allocators on weekly (`W-FRI`) aligned returns.
- `fact_cpcv_summary`: combinatorial purged cross-validation Sharpe distribution, PBO,
  deflated Sharpe ratio and raw/Holm/BH p-values per strategy.
- `fact_quantile_forecasts`: point and 10/50/90% forecasts per ticker and model, including
  post-cutoff Kronos walk-forward rows when available.
- `fact_model_benchmark`: post-cutoff model comparison (`n`, RMSE, MAE, directional
  accuracy, rank IC, 80% coverage, pinball loss, Diebold-Mariano p-value).
- `fact_cross_asset_corr`: trailing 26-week rolling correlations for every ticker pair.
- `fact_drift`: feature PSI/KS and prediction drift checks with thresholds and alert flags.
- `fact_experiments`: insert-only experiment store runs joined to the audit ledger hash.
- `fact_jail_trials`: Overfit Jail verdicts, primary cause, gate metrics (`base_sharpe`,
  `stress_sharpe`, `n_oos_bars`, `position_changes`).
- `fact_wargame`: War-Game survival/CVaR/liquidation rows per runtime-calibrated scenario
  with its `provenance` window and data hash.
- `fact_ic_calibration`: per-agent Brier, log loss, Murphy terms, ECE and BSS vs Skeptic.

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
