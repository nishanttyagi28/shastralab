# ShastraLab Causal Strategy DSL — Grammar (source of truth)

Look-ahead is unrepresentable in this grammar: there is no negative lag, no centred
window, no forward shift, and no arbitrary function call.

```ebnf
strategy   := "universe" ":" ident_list NL
              "signal" ":" expr NL
              "long" ":" cond NL
              ["short" ":" cond NL]
              "size" ":" sizing NL
              "rebalance" ":" ("daily" | "weekly") NL
expr       := term (("+"|"-") term)*
term       := factor (("*"|"/") factor)*
factor     := NUMBER | field | call | STRING | "(" expr ")" | "-" factor
field      := "close" | "open" | "volume"
call       := OP "(" args ")"
cond       := expr CMP expr (("and"|"or") expr CMP expr)*
CMP        := ">" | "<" | ">=" | "<="
sizing     := "equal" | "vol_target" "(" NUMBER ")" | "rank_weight"
window     := INT in [1, 756]
```

`and` binds tighter than `or`. Exception classes: `ParseError(pos, msg)` with byte offset,
`NLUnmatched(suggestions)`.

## Operators (`ops.OPS`)

Every window op emits only `ROWS BETWEEN {n-1} PRECEDING AND CURRENT ROW`.
The final position is `LAG(raw_pos, 1)` so a signal formed at close `t` applies to session
`t+1`. Cross-sectional `rank` partitions by `session_date` only.

| Op | Args | SQL template (causal) |
|---|---|---|
| `ret(x,n)` | expr, window | `x / NULLIF(LAG(x,n),0) - 1` over backward frame |
| `lag(x,n)` | expr, window (`n>=1`) | `LAG(x,n)` over backward frame |
| `sma(x,n)` | expr, window | `AVG(x)` over backward frame |
| `ema(x,n)` | expr, window | fixed-length exponentially weighted window over last `n` rows |
| `vol(x,n)` | expr, window | `STDDEV_SAMP` of 1-period returns over backward frame |
| `zscore(x,n)` | expr, window | `(x - AVG(x)) / NULLIF(STDDEV_SAMP(x),0)` over backward frame |
| `max(x,n)`, `min(x,n)` | expr, window | `MAX`/`MIN` over backward frame |
| `rank(x)` | expr | `RANK() OVER (PARTITION BY session_date ORDER BY x)` |
| `corr(x,y,n)` | expr, expr, window | `CORR(x,y)` over backward frame |
| `regime_prob("crisis")` | string | joins the causal rolling `regimes` proxy table (`crisis`, `calm`, `normal`), built with backward-looking 20-row windows |
| `macro("DGS10")` | string | `ASOF LEFT JOIN macro ON decision_known_at >= macro.known_at` |
| `fund("NetIncomeLoss")` | string | `ASOF LEFT JOIN fund ON ticker = fund.ticker AND decision_known_at >= fund.known_at` |
| `spillover()` | none | `COALESCE(sp.value, 0)` from the information-clock rolling DY panel (`ops.spillover_panel`), aligned causally on `known_at` |

## Compiler & static causality

* One CTE per AST node (`n0..nk`), deterministic ordering.
* `size: equal` keeps unit sign; `vol_target(k)` scales by `k / (sqrt(252)*vol20)`;
  `rank_weight` normalises by cross-sectional sum of absolute raw positions.
* `rebalance: weekly` holds the last week-boundary decision forward with causal
  `LAST_VALUE(... IGNORE NULLS) OVER (... UNBOUNDED PRECEDING AND CURRENT ROW)`.
* `assert_causal_sql` rejects `FOLLOWING`, `LEAD(`, and any function outside the
  allowlist (`LAG`, `AVG`, `STDDEV_SAMP`, `CORR`, `RANK`, `MAX`, `MIN`, `SUM`, `ABS`,
  `COALESCE`, `NULLIF`, `LAST_VALUE`, `DATE_TRUNC`, `CAST`, `ARG_MAX`, `SQRT`, `IN`).

## NL templates (12)

momentum, mean_reversion, breakout, vol_scaled_trend, vix_spike_derisk,
india_vix_regime_filter, rate_shock_filter, earnings_growth_tilt, accruals_short,
crisis_regime_flat, cross_sectional_rank_momentum, pairs_spread_z. Unmatched text returns
the top-3 templates by token overlap; if `SHASTRALAB_LLM_URL` is set, it can be tried
only after no template keyword matched. Every LLM attempt is validated with `parse`
(3 attempts = 2 retries) and the re-unparsed DSL is returned; raw output is never
executed. Without `SHASTRALAB_LLM_URL`, unmatched text raises `NLUnmatched`.
