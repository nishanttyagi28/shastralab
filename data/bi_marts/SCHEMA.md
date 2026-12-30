# ArthaQuant Power BI star schema

All CSVs are UTF-8, comma-separated, with a header row. Dates are ISO `yyyy-mm-dd`;
timestamps are ISO-8601 UTC. Import every file with **Data > Get data > Text/CSV** and
confirm `date` is typed as Date.

Current status: the v3 pipeline writes 14 populated CSVs (7 legacy tables + 7 v3
additions). The exporter also defines three optional v4 mart schemas
(`fact_jail_trials`, `fact_wargame`, `fact_ic_calibration`); the v3 pipeline does not
pass data for them, so they are exported empty until supplied programmatically. This
document mirrors the exporter schema, which is the source of truth when the pipeline
regenerates it.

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
- `fact_jail_trials`: Overfit Jail verdicts, primary cause and gate summaries
  (`base_sharpe`, `stress_sharpe`, `n_oos_bars`, `position_changes`); columns also
  carry `family`, `dsl_text`, `ast_sha256`, `snapshot_hash`, `cert_hash`, `created_at`.
- `fact_wargame`: War-Game survival/CVaR/liquidation rows per runtime-calibrated scenario
  with its `provenance` window and data hash (`as_of`, `horizon`, `n_paths`, `seed`,
  `aum`, `survival`, `survival_ci_low`, `survival_ci_high`, `mc_se`, `cvar95`, `cvar99`,
  `p_liquidation`, `median_time_to_ruin`, `mean_return`, `nu`).
- `fact_ic_calibration`: per-agent Brier, log loss, Murphy terms (`reliability`,
  `resolution`, `uncertainty`), ECE and BSS vs Skeptic (`as_of`, `agent`, `n`).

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
