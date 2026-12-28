# ArthaQuant Power BI star schema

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
