# ShastraLab v5 — Architecture & Implementation Spec

**Theme:** *"One strategy, one execution path, from research to the paper book."*
**Baseline:** commit `670b1f7` (257 passing tests, 1 skipped; `ruff` and `mypy` clean).
**Audience:** an implementation agent (OpenCode / `deepseek-v4.1-flash`) executing one wave per session.

---

## 0. How to use this document

1. Read §1 and §2 once. Then execute exactly one wave (§3–§6) per session, in order.
2. Implement the files of a wave in the order listed in its checklist.
3. A wave is done only when every acceptance criterion holds and the gate passes.
4. If the code disagrees with this spec, stop and report the discrepancy. Do not guess.

**Gate (run at the end of every wave):**

```bash
ruff check . && mypy shastralab && pytest -q tests/v5 && pytest -q tests
```

### 0.1 Rules for every wave

1. **No new dependencies.** `scipy`, `scikit-learn`, `hmmlearn`, `httpx`, `pydantic` v2 and the standard library cover everything here.
2. **Functions over classes.** Allowed classes: Pydantic models, `@dataclass(frozen=True)` records, and one `typing.Protocol`. No ABCs, factories, managers, registries or service layers.
3. **Additive changes only.** Do not edit existing tests. Do not change existing signatures except by appending keyword arguments with defaults. Do not add fields to `ReceiptComponents` (its body is hashed) or to `Fill`, `TickReport`, `RebalanceReport`, `HealthResponse`.
4. **Typing and style.** `from __future__ import annotations`, full annotations on public functions, line length 100, `ruff` rules E, F, I, UP, B. Use `X | None`, `datetime.UTC`.
5. **Offline tests.** All new tests live in `tests/v5/`, which blocks sockets. Fix every RNG seed. No assertions on wall-clock duration. Budget for `tests/v5`: about 60 s.
6. **Point-in-time.** Read market data only through `snapshot.freeze` and `snapshot.bars_tr`. All datetimes are tz-aware UTC.
7. **Errors.** Bad input raises `ValueError`; governance refusals raise `PolicyViolation` (a `ValueError` subclass, so catch it first). HTTP mapping: `PolicyViolation` → 409, `ValueError` → 422.
8. **Paths.** Resolve `config.PIT_PATH`, `config.V4_DB_PATH`, `config.LEDGER_PATH` at call time, never as default argument values (tests rebind them).
9. **Ledger.** Every new ledger payload includes `"faithfulness": 1.0` and is appended with `timestamp=as_of`.
10. Keep new modules under roughly 300 lines and functions under roughly 50. Split a private helper out before exceeding that.

---

## 1. Facts in the baseline that shape the design

| # | Baseline fact | Consequence for v5 |
|---|---|---|
| F1 | `wargame/montecarlo.py::_fit_regimes` fits its own HMM and orders states by volatility. `quant/regimes.py::state_order` orders by mean return. | `RegimeModel.covs[k]` does not correspond to `filtered_probs[:, k]`. Extract the per-state Ledoit-Wolf estimator and feed it labels from the same fit that produced the probabilities. |
| F2 | `detect_regimes` returns only the argmax probability. `_fit_hmm` can raise `ValueError` from `model.score` (observed on the fixture slice). | Add a full-matrix `regime_probs`. Move `model.score` inside the `try` and add a deterministic fallback. |
| F3 | `backtest_portfolio` and `_ALLOCATORS` clip weights to long-only. | The neutral optimizer is not registered in `_ALLOCATORS`. It is backtested by the Wave 2 engine. |
| F4 | The PIT fixture has nine tradable names over 2020–2021. GICS sectors in `bi_export` leave several singletons. | Default to coarser sleeves with at least two names each. Callers may pass any mapping. |
| F5 | Crypto bars for day D become known at D+1 00:01 UTC, after the D+1 crypto open. | The default universe is exchange-traded only, so a decision after the US close fills at the next session's open in both research and paper. |
| F6 | `backtest_positions` earns `r[t→t+1]` on `pos[t]` and charges the cost in the same row. | Parity compares `next_close` execution with the vectorized engine on positions shifted by one bar, re-attributing costs. |
| F7 | `paper.INITIAL_NAV == 1.0`. | All books run in normalized NAV units. An `aum` scale converts to currency for impact and participation. |
| F8 | `tests/v4/test_paper.py` asserts `fill.cost_bps == TRANSACTION_COST_BPS` and `fill_price == open` for a bare `tick()`. | `tick(broker=None)` keeps the flat legacy cost. The scheduler always passes a broker, `SimulatedBroker` by default. |
| F9 | A receipt with `target_weights` pins those exact weights. Approval needs a `PROMOTED` trial with the same `ast_sha256`. | A `kind="strategy"` receipt binds the strategy hash instead of fixed weights. A small evaluator runs the existing G0–G7 gates for such strategies. |
| F10 | `check_stale` raises `PolicyViolation` after recording `STALE`. | The scheduler converts that into a `HALTED` run receipt. |
| F11 | Non-editable installs omit `pit/schema.sql`, and `config.ROOT` is derived from `__file__`. The image has no PIT store and `/` returns 404. | The Space image uses an editable install, bootstraps fixtures at startup and redirects `/` to `/cockpit/`. |

---

## 2. Architecture

```text
PIT snapshot --bars_tr--> strategy.market_panel --> strategy.build_strategy(spec)
                                                            |
                                              quant.portfolio.decide()
                                                            |  dict[str, float]
                         +----------------------------------+-------------------+
                         v                                                      v
          quant/event_backtest.py (research)                     paper/book.py (paper)
                         |                                                      |
                         +------------------> quant/execution.py <--------------+
                                    trade_notional, simulate_fill, cash_delta
                                                    |
                                     CostModel.rate_bps (quant/backtest.py)
```

```text
W1  regimes.regime_probs + montecarlo.regime_moments -> portfolio.regime_neutral_weights
W2  strategy -> event_backtest -> walkforward
W3  jail/promote -> trials -> "strategy" receipt -> scheduler -> book.tick -> rebalance_strategy
W4  deploy/hf bundle -> shastralab.deploy -> FastAPI (/api/v4, /api/v5, /cockpit/)
```

### 2.1 Single owner per concern

| Concern | Owner | Introduced |
|---|---|---|
| HMM filtered probabilities | `quant/regimes.py::regime_probs` | W1 |
| Per-regime Ledoit-Wolf moments | `wargame/montecarlo.py::regime_moments` | W1 |
| Constrained neutral optimization | `quant/portfolio.py` | W1 |
| Strategy contract (`StrategyFn`, `decide`) | `quant/portfolio.py` | W1 |
| Bars → panels, strategy construction and identity | `shastralab/strategy.py` | W1 |
| Cost arithmetic, performance metrics | `quant/backtest.py` | W2 |
| Events, order sizing, fills, cash | `quant/execution.py` | W2 |
| Event loop | `quant/event_backtest.py` | W2 |
| Broker selection and external adapter | `paper/broker.py` | W3 |
| Daily orchestration and run receipts | `paper/scheduler.py` | W3 |
| v5 HTTP surface | `api/v5.py` | W1–W4 |
| Startup bootstrap | `shastralab/deploy.py` | W4 |

Import direction: `quant` ← `strategy` ← `paper` ← `api`/`cli`. `quant` never imports `strategy`, `paper` or `api`. The only new edge from `quant` is `portfolio` → `wargame` (no cycle exists).

### 2.2 File plan

| Wave | Create | Modify |
|---|---|---|
| 1 | `shastralab/strategy.py`, `shastralab/api/v5.py`, `cockpit/panels/v5.js`, `tests/v5/conftest.py`, `tests/v5/test_w1_optimizer.py` | `shastralab/config.py`, `quant/regimes.py`, `wargame/montecarlo.py`, `quant/portfolio.py`, `quant/__init__.py`, `api/app.py`, `cockpit/index.html`, `cockpit/app.js`, `cockpit/style.css` |
| 2 | `quant/execution.py`, `quant/event_backtest.py`, `quant/walkforward.py`, `tests/v5/test_w2_engine.py` | `quant/backtest.py`, `quant/__init__.py`, `strategy.py`, `paper/book.py`, `api/v5.py`, `cockpit/panels/v5.js`, `cockpit/index.html` |
| 3 | `paper/broker.py`, `paper/scheduler.py`, `jail/promote.py`, `tests/v5/test_w3_scheduler.py` | `paper/__init__.py`, `paper/book.py`, `cli_paper.py`, `api/v5.py`, `tests/v5/conftest.py`, `cockpit/panels/v5.js` |
| 4 | `shastralab/deploy.py`, `deploy/hf/Dockerfile`, `deploy/hf/README.md`, `scripts/build_space.py`, `tests/v5/test_w4_deploy.py` | `api/v5.py`, `README.md`, `docs/CLI_AND_API.md` |

Paths starting `quant/`, `paper/`, `api/`, `jail/`, `wargame/` are under `shastralab/`.

---

## 3. Wave 1 — Regime-switching factor-neutral optimizer

**Goal.** From a PIT snapshot, produce long/short target weights that are neutral to market beta, every sector and momentum, under position, gross and turnover caps, using a covariance blended by filtered HMM probabilities.

**Depends on.** Baseline only.

### 3.1 Checklist

- [ ] 1. `shastralab/config.py`: add `SECTORS`.
- [ ] 2. `shastralab/quant/regimes.py`: harden `_fit_hmm`, add `regime_probs`.
- [ ] 3. `shastralab/wargame/montecarlo.py`: extract `regime_moments`.
- [ ] 4. `shastralab/quant/portfolio.py`: add the optimizer.
- [ ] 5. `shastralab/quant/__init__.py`: export `NeutralConfig`, `NeutralResult`, `regime_neutral_weights`, `regime_probs`, `decide`.
- [ ] 6. `shastralab/strategy.py`: create.
- [ ] 7. `shastralab/api/v5.py`: create; include its router in `api/app.py`.
- [ ] 8. Cockpit panel.
- [ ] 9. `tests/v5/conftest.py`, `tests/v5/test_w1_optimizer.py`.

### 3.2 `config.py`

```python
# v5: default sleeves for the factor-neutral book (each sleeve needs >= 2 names to trade)
SECTORS = {
    "AAPL": "US Equity", "MSFT": "US Equity", "SPY": "US Equity",
    "HDFCBANK.NS": "India Equity", "RELIANCE.NS": "India Equity",
    "GLD": "Macro Hedge", "TLT": "Macro Hedge",
}
```

These are sleeves for the small fixture universe, not GICS. Leave `bi_export` untouched. Returns are in local currency; no FX conversion in v5.

### 3.3 `quant/regimes.py`

In `_fit_hmm`, move `ll = float(model.score(x))` inside the existing `try`. Nothing else changes there.

```python
def regime_probs(returns: np.ndarray, n_states: int = 3, seed: int = SEED) -> np.ndarray:
    """(T, n_states) forward-filtered P(state_t | r_<=t); columns follow REGIME_NAMES."""
```

1. `n_states` not in `REGIME_NAMES` → `ValueError`.
2. `x = (r - r.mean()) / (r.std() or 1.0)`.
3. `model = _fit_hmm(x.reshape(-1, 1), n_states, seed)`; `p = filtered_probs(model, state_order(model), x)`.
4. On `ValueError` or `RuntimeError`, or if `p` has any non-finite value, return `np.full((T, n_states), 1 / n_states)`. With uniform probabilities every label is 0, so the blend below reduces to the full-sample Ledoit-Wolf covariance.

The fit uses only the window passed in, so the last row is causal for a decision at the end of that window. Silence hmmlearn's logger in this module with `logging.getLogger("hmmlearn").setLevel(logging.CRITICAL)`.

### 3.4 `wargame/montecarlo.py`

```python
def regime_moments(
    returns: np.ndarray, labels: np.ndarray, n_states: int = K_STATES, min_obs: int = 4
) -> tuple[np.ndarray, np.ndarray]:
    """Per-state (means (K, N), Ledoit-Wolf covariances (K, N, N))."""
```

Move the body of `_fit_regimes` from `overall = ...` through the end of the `for state` loop verbatim, replacing `K_STATES` with `n_states` and `4` with `min_obs`. `_fit_regimes` calls `mus, covs = regime_moments(log_returns, labels)`. War-game output must be bit-identical.

### 3.5 `quant/portfolio.py`

Append the following. Update the module docstring to mention the long/short optimizer.

```python
MIN_REGIME_OBS = 20
SOLVER_TOL = 1e-6
WEIGHT_DECIMALS = 8


class NeutralConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    n_states: Literal[2, 3] = 3
    lookback: int = Field(default=504, ge=60, le=2520)
    min_obs: int = Field(default=126, ge=60)
    risk_aversion: float = Field(default=1.0, gt=0.0, le=100.0)
    ic: float = Field(default=0.05, ge=0.0, le=1.0)
    max_weight: float = Field(default=0.25, gt=0.0, le=1.0)
    max_gross: float = Field(default=1.0, gt=0.0, le=4.0)
    max_turnover: float | None = Field(default=0.5, ge=0.0, le=8.0)
    relax_turnover: bool = True
    mom_lookback: int = Field(default=60, ge=10)
    mom_skip: int = Field(default=5, ge=1)
    reversal_lookback: int = Field(default=5, ge=1)
    seed: int = SEED
```

Add one `model_validator(mode="after")` requiring `mom_skip < mom_lookback <= min_obs <= lookback` and `reversal_lookback <= min_obs`.

```python
class NeutralResult(BaseModel):
    target_weights: dict[str, float]   # every universe ticker, sorted, 8 decimals
    regime_probs: dict[str, float]     # REGIME_NAMES[n_states] -> probability at t
    exposures: dict[str, float]        # factor name -> B[:, j] @ w
    gross: float                       # sum |w|
    net: float                         # sum w
    turnover: float                    # sum |w - prev|, prev = 0 if absent
    ex_ante_vol: float                 # sqrt(w @ cov @ w), annualized
    turnover_relaxed: bool
    n_obs: int
```

Public functions:

```python
def blend_cov(covs: np.ndarray, probs: np.ndarray) -> np.ndarray: ...

def factor_loadings(
    returns: pd.DataFrame, cov: np.ndarray, sectors: Mapping[str, str],
    mom_lookback: int = 60, mom_skip: int = 5,
) -> pd.DataFrame: ...

def factor_neutral_weights(
    mu: np.ndarray, cov: np.ndarray, loadings: np.ndarray,
    prev: np.ndarray | None = None, *,
    risk_aversion: float = 1.0, max_weight: float = 0.25, max_gross: float = 1.0,
    max_turnover: float | None = None, relax_turnover: bool = False,
) -> np.ndarray: ...

def regime_neutral_weights(
    returns: pd.DataFrame, sectors: Mapping[str, str],
    prev_weights: Mapping[str, float] | None = None,
    config: NeutralConfig | None = None,
    alpha: Mapping[str, float] | None = None,
) -> NeutralResult: ...
```

**`blend_cov`.** Require `covs.shape[1:] == (N, N)`, `len(probs) == K`, all `probs >= 0` and `abs(probs.sum() - 1) < 1e-6`, else `ValueError`. Return `nearest_psd(np.tensordot(probs, covs, axes=1))` using `wargame.linalg.nearest_psd`.

**`_zscore(x)`** (private): `(x - x.mean()) / s` where `s = x.std()` (ddof 0); zeros if `s <= 1e-12`.

**`factor_loadings`.** Index = tickers. Columns in this order:
- `"market"`: beta to the equal-weight universe under the blended covariance, `m = ones(N)/N`, `beta = cov @ m / (m @ cov @ m)`.
- `"sector:<name>"` for each sector in sorted order: 0/1 dummy. A ticker missing from `sectors` → `ValueError`. Keeping all dummies also forces dollar neutrality.
- `"momentum"`: `_zscore(prod(1 + r[-mom_lookback:-mom_skip]) - 1)`.

**`factor_neutral_weights`** solves

```text
minimize    0.5 * risk_aversion * w'Σw − mu'w
subject to  B'w = 0
            |w_i| <= max_weight
            sum|w_i| <= max_gross
            sum|w_i − prev_i| <= max_turnover      (only if prev and max_turnover are given)
```

Use the lifted vector `x = [w, a, d]` of length `3N`, where `a_i >= |w_i|` and `d_i >= |w_i − p_i|` (`p = prev` or zeros). This keeps every constraint linear.

- Drop all-zero columns of `B`. If `np.linalg.matrix_rank(B) >= N` → `ValueError("no degrees of freedom: ...")`.
- `A_ub`, `b_ub` rows: `w − a <= 0`, `−w − a <= 0`, `w − d <= p`, `−w − d <= −p`, `sum(a) <= max_gross`, and when active `sum(d) <= max_turnover`.
- `A_eq = [B', 0, 0]`, `b_eq = 0`. Bounds: `w` in `±max_weight`, `a` and `d` in `(0, None)`.
- Step 1, feasibility and start point: `linprog(c=[-mu, 0, 0], ..., method="highs")`.
- Step 2, only if status 2 and the turnover cap is active and `relax_turnover`: solve `linprog(c=[0, 0, ones])` without the turnover row to get `t_min`; re-solve step 1 with cap `t_min + 1e-6`.
- Any remaining non-zero LP status → `ValueError(f"infeasible constraints: {res.message}")`.
- Step 3: `minimize(method="SLSQP")` from the LP solution with analytic gradients. Scale objective and gradient by `s = max(|mu|.max(), mean(diag(Σ)), 1e-8)`. Constraints `{"type": "ineq", "fun": b_ub − A_ub x, "jac": −A_ub}` and `{"type": "eq", "fun": A_eq x, "jac": A_eq}`. Options `{"ftol": 1e-12, "maxiter": 500}`.
- Accept the SLSQP point only if its max constraint violation is `<= SOLVER_TOL` and its objective is `<=` the LP point's objective `+ 1e-9`; otherwise return the LP point.

Precedence: neutrality, position and gross caps are never relaxed. The turnover cap binds whenever a feasible neutral book exists inside it. Otherwise, with `relax_turnover=True`, the cap becomes the minimum turnover that restores neutrality and the result says so.

**`regime_neutral_weights`.**

1. `cfg = config or NeutralConfig()`. Sort columns. `r = returns[cols].astype(float).iloc[-cfg.lookback:]`.
2. `ValueError` if fewer than 2 columns, `len(r) < cfg.min_obs`, any non-finite value, or any column with zero variance. Do not use `_clean_returns`; it silently fills.
3. `P = regime_probs(X.mean(axis=1), cfg.n_states, cfg.seed)`.
4. `_, covs = regime_moments(X, P.argmax(axis=1), cfg.n_states, min_obs=MIN_REGIME_OBS)`.
5. `cov = blend_cov(covs * PERIODS_PER_YEAR, P[-1])`.
6. `B = factor_loadings(r, cov, sectors, cfg.mom_lookback, cfg.mom_skip)`.
7. Score: `alpha` aligned to `cols` (missing key → `ValueError`) or, by default, short-term reversal `-(prod(1 + X[-cfg.reversal_lookback:]) - 1)`. `mu = cfg.ic * _zscore(score) * sqrt(diag(cov))`.
8. `prev = None` if `prev_weights` is empty/None or all aligned values are 0 (initial build is exempt from the turnover cap); else aligned with 0 for missing. Keys in `prev_weights` outside the universe with `|w| > 1e-12` → `ValueError`.
9. Solve, then `w = np.round(w, WEIGHT_DECIMALS) + 0.0` (removes `-0.0`).
10. Compute all diagnostics from the rounded `w`. `turnover_relaxed = prev is not None and cfg.max_turnover is not None and turnover > cfg.max_turnover + 1e-5`.

**Shared strategy contract** (lives here so the Wave 2 engine in `quant/` can use it without importing `strategy.py`):

```python
Weights = dict[str, float]
# (close history up to and including t, current weights) -> target weights
StrategyFn = Callable[[pd.DataFrame, Mapping[str, float]], Weights]

def decide(strategy: StrategyFn, history: pd.DataFrame,
           current: Mapping[str, float]) -> Weights: ...
```

`decide` is the only way any caller runs a strategy. It passes `history.copy()` and a `dict` of the current weights with `|w| > 1e-12`. An unknown ticker or non-finite weight raises `ValueError`. It returns `{t: float(out.get(t, 0.0)) for t in history.columns}`.

### 3.6 `shastralab/strategy.py`

This module is the single bridge between PIT bars and strategies.

```python
class StrategySpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    name: Literal["regime_neutral"] = "regime_neutral"
    sectors: dict[str, str] = Field(default_factory=lambda: dict(config.SECTORS),
                                    min_length=2, max_length=50)
    optimizer: NeutralConfig = NeutralConfig()

    @property
    def tickers(self) -> list[str]:
        return sorted(self.sectors)


@dataclass(frozen=True)
class MarketPanel:
    open: pd.DataFrame
    close: pd.DataFrame
    dollar_volume: pd.DataFrame


def market_panel(bars: pd.DataFrame, tickers: Sequence[str]) -> MarketPanel: ...
def optimize(close: pd.DataFrame, spec: StrategySpec,
             prev: Mapping[str, float] | None = None) -> NeutralResult: ...
def build_strategy(spec: StrategySpec) -> StrategyFn: ...
```

- `market_panel`: input has the `bars_tr` columns. Keep rows of `tickers`. `open_tr = open * close_tr / close`; `dv = volume * close` (PIT volume is in shares or base units for every ticker, so do not call `data.market.dollar_volume`). Pivot each on `session_date` × `ticker` with `aggfunc="last"`, `DatetimeIndex` (tz-naive) named `session_date`, columns = `sorted(tickers)` via `reindex`. Keep only rows where `close` and `open` are finite and positive for every ticker. Fill missing `dv` with 0. The filter is row-local, so appending future rows never changes past rows. Empty input returns empty frames with those columns.
- `optimize`: `regime_neutral_weights(close.pct_change().iloc[1:], spec.sectors, prev, spec.optimizer)`.
- `build_strategy`: returns `lambda history, current: optimize(history, spec, current).target_weights`.

### 3.7 API — `shastralab/api/v5.py`

`router = APIRouter(prefix="/api/v5", tags=["v5"])`. In `create_app`, add `app.include_router(v5.router)` after the v4 routers. Add a private context manager `_http_errors()` that maps `PolicyViolation` → 409 and `ValueError` → 422.

```python
class OptimizeRequest(BaseModel):
    as_of: datetime = DEFAULT_AS_OF          # from api.v4_common
    spec: StrategySpec = StrategySpec()
    prev_weights: dict[str, float] = Field(default_factory=dict)

class OptimizeResponse(NeutralResult):
    as_of: datetime
    snapshot_hash: str
    sectors: dict[str, str]
```

| Method & path | Request | Response | Errors |
|---|---|---|---|
| `POST /api/v5/portfolio/optimize` | `OptimizeRequest` | `OptimizeResponse` | 422 |

Handler: `with _http_errors(), snapshot.freeze(utc(req.as_of)) as snap:` build the panel from `bars_tr(snap, req.spec.tickers)` and call `optimize`. Read-only: it never touches the paper book. `target_weights` from the response is valid input for `book.rebalance(target_weights=...)` and for `ReceiptComponents.target_weights`.

### 3.8 Cockpit

The scrubber opens at 2020-03-11, before 126 returns exist, and `handlePanel` drops messages for other snapshots. The v5 panel therefore has its own date input and calls REST with `fetch`. `api/v4_ws.py` is not modified.

- `cockpit/index.html`: add `<link rel="modulepreload" href="/cockpit/panels/v5.js">`, a tab `<button class="tab" data-panel="v5" type="button">V5 NEUTRAL BOOK</button>`, and `<section id="panel-v5" class="panel">` containing an `.action-bar` with `<input id="v5-date" type="date" value="2021-12-31">`, number inputs `v5-risk` (1.0), `v5-cap` (0.25), `v5-turnover` (0.5), `<button id="v5-run-btn">OPTIMIZE</button>`, `<span id="v5-status">`, `<div id="v5-chart" class="chart small">` and `<div id="v5-body" class="panel-body">`.
- `cockpit/app.js`: `import { mount as mountV5 } from "./panels/v5.js";` and call `mountV5()` after `wireControls()`.
- `cockpit/panels/v5.js`: `export function mount()` and `export function render(el, data)`. Send `as_of = date + "T23:59:59Z"` and the three optimizer fields. On non-200 show `detail` in `v5-status`. Render a horizontal ECharts bar chart of weights, a regime-probability line, a summary line (gross, net, turnover, ex-ante vol, and "turnover relaxed" when set), a weights table (ticker, sector, weight) and an exposures table in `toExponential(1)`. Build DOM with `textContent` only.
- `cockpit/style.css`: append minimal `.v5-table` rules.

### 3.9 Tests

`tests/v5/conftest.py`:

```python
from tests.v4.conftest import _block_network, pit_store  # noqa: F401
```

Add a session fixture `synth_returns`: `rng = np.random.default_rng(42)`, 300 rows, tickers `T0..T7`, `vol = where(arange(300) < 150, 0.008, 0.02)`, `X = rng.normal(size=(300, 8)) * vol[:, None] + rng.normal(0, 0.01, (300, 1))`, index `bdate_range("2020-01-01", periods=300)`. Sectors alternate `"A"`, `"B"`.

| Test | Setup and assertion |
|---|---|
| `test_regime_probs_simplex` | `regime_probs(synth_returns.mean(axis=1))` has shape `(300, 3)` and rows sum to 1. |
| `test_regime_probs_fallback` | Monkeypatch `regimes._fit_hmm` to raise `RuntimeError`; result is uniformly `1/3`. |
| `test_blend_cov` | `blend_cov(stack([I, 3I]), [0.25, 0.75]) ≈ 2.5I`; weights summing to 0.5 raise. |
| `test_regime_moments_matches_wargame` | `X = synth_returns.to_numpy()`; `_fit_regimes(X).covs` equals `regime_moments(X, _hmm_labels(X.mean(1), 42)[0])[1]`. |
| `test_solver_constraints` | 6 assets, `mu=[.10,-.10,.05,-.05,.02,-.02]`, `cov=.04I`, loadings = ones + two 3-asset dummies: `|B'w| < 1e-6`, `|w| <= .25+1e-6`, `sum|w| <= 1+1e-6`, `w[0] > w[1]`. |
| `test_higher_risk_degrosses` | Same inputs, `cov*25` gives strictly lower gross than `cov`. |
| `test_turnover_cap_binds` | Solver inputs above, `prev=0.5*w`, `max_turnover=0.1` → `sum|w2-prev| <= 0.1+1e-6`. |
| `test_infeasible_turnover` | `synth_returns`, `prev_weights={"T0": 0.2}`, `max_turnover=0.01`: `relax_turnover=False` raises `ValueError`; default sets `turnover_relaxed` and keeps exposures `< 1e-6`. |
| `test_no_degrees_of_freedom` | Every ticker in its own sector raises `ValueError`. |
| `test_result_deterministic_and_consumable` | Two calls are equal; `_components("c", "t", "s", weights=target_weights)` from `tests.v4.test_paper` validates and its `target_weights_sha256 == weights_sha256(target_weights)`. |
| `test_decide_rejects_unknown` | `decide(lambda h, c: {"ZZZ": 1.0}, frame, {})` raises `ValueError`. |
| `test_api_optimize` | `POST` `{}` → 200, 7 weights, all `|exposure| < 1e-6`, 64-char hash. `as_of="2020-03-11T21:00:00Z"` → 422. |
| `test_cockpit_v5_panel` | `/cockpit/` contains `/cockpit/panels/v5.js` and the script contains `export function mount`. |

Use one module-scoped fixture for the default `regime_neutral_weights(synth_returns, ...)` result.

### 3.10 Acceptance criteria

**Done when:** `ruff check . && mypy shastralab && pytest -q tests/v5 && pytest -q tests` passes.

1. Gate passes; `tests/v4/test_wargame.py` and `tests/test_quant*.py` unchanged and green.
2. `POST /api/v5/portfolio/optimize {}` returns weights with every `|exposure| <= 1e-6`, `|w_i| <= 0.25`, `gross <= 1 + 1e-6`.
3. There is exactly one per-regime Ledoit-Wolf loop in the repository (`regime_moments`).
4. The V5 tab in `/cockpit/` renders weights for 2021-12-31 and shows a readable error for 2020-03-11.

---

## 4. Wave 2 — Event-driven backtester and walk-forward purged CV

**Goal.** A small event loop that runs the same strategy function and the same sizing, fill and cash code as `paper/book.py`, plus walk-forward purged K-fold CV.

**Upstream contract (from Wave 1).**

```python
# shastralab/quant/portfolio.py
Weights = dict[str, float]
StrategyFn = Callable[[pd.DataFrame, Mapping[str, float]], Weights]
def decide(strategy: StrategyFn, history: pd.DataFrame, current: Mapping[str, float]) -> Weights
# shastralab/strategy.py
class StrategySpec(BaseModel): name; sectors; optimizer; tickers (property)
class MarketPanel: open, close, dollar_volume   # aligned wide frames, complete rows only
def market_panel(bars, tickers) -> MarketPanel
def optimize(close, spec, prev=None) -> NeutralResult
def build_strategy(spec) -> StrategyFn
# shastralab/api/v5.py
router (prefix /api/v5), _http_errors()
```

### 4.1 Checklist

- [ ] 1. `quant/backtest.py`: add `CostModel.rate_bps`, `impact_bps`, `compute_metrics`.
- [ ] 2. `quant/execution.py`: create.
- [ ] 3. `quant/event_backtest.py`: create.
- [ ] 4. `quant/walkforward.py`: create.
- [ ] 5. `quant/__init__.py`: export `run_event_backtest`, `ExecutionConfig`, `walk_forward_splits`, `walk_forward_evaluate`.
- [ ] 6. `strategy.py`: cadence, identity, second strategy, backtest and leakage adapters.
- [ ] 7. `paper/book.py`: use the shared kernel; add `current_weights`, `rebalance_strategy`.
- [ ] 8. `api/v5.py` and Cockpit.
- [ ] 9. `tests/v5/test_w2_engine.py`.

### 4.2 `quant/backtest.py`

```python
def impact_bps(coef_bps: float, notional: float, adv: float | None) -> float:
    """coef * sqrt(clip(notional / adv, 0, 1)); 0 when adv is missing or <= 0."""

# on CostModel
def rate_bps(self, notional: float = 0.0, adv: float | None = None) -> float:
    return (self.cost_bps + self.slippage_bps + self.bid_ask_bps
            + impact_bps(self.volume_impact_bps, abs(notional), adv))

def compute_metrics(net: pd.Series, active: pd.Series, n_trades: int,
                    periods_per_year: int = PERIODS_PER_YEAR) -> BacktestMetrics: ...
```

`impact_bps` returns 0.0 if `coef_bps <= 0` or `adv` is `None`, non-finite or `<= 0`. Move the metrics block of `backtest_positions` into `compute_metrics` unchanged and call it with `active = net[pos != 0.0]`. Leave the vectorized cost path as is; a test pins `rate_bps` to it.

### 4.3 `quant/execution.py` — shared kernel

```python
INITIAL_NAV = 1.0
EPS = 1e-12
V5_COSTS = CostModel(volume_impact_bps=100.0)                       # 10 + 5 + impact
LEGACY_COSTS = CostModel(cost_bps=TRANSACTION_COST_BPS, slippage_bps=0.0)


@dataclass(frozen=True)
class ExecutionConfig:
    cost_model: CostModel = V5_COSTS
    aum: float = 1e7                          # currency per 1.0 NAV
    max_participation: float | None = 0.10    # max |fill notional| / ADV per order


@dataclass(frozen=True)
class MarketEvent:
    ts: pd.Timestamp
    i: int
    open: dict[str, float]
    close: dict[str, float]

@dataclass(frozen=True)
class SignalEvent:
    ts: pd.Timestamp
    weights: dict[str, float]

@dataclass(frozen=True)
class OrderEvent:
    order_id: str
    decided_at: pd.Timestamp
    ts: pd.Timestamp            # execution time, > decided_at
    ticker: str
    quantity: float             # signed, NAV units / price
    price: float                # reference price
    adv: float | None = None    # trailing mean currency volume, known at decided_at

@dataclass(frozen=True)
class FillEvent:
    order_id: str
    decided_at: pd.Timestamp
    ts: pd.Timestamp
    ticker: str
    quantity: float             # signed filled quantity
    requested: float            # signed ordered quantity
    price: float
    cost_bps: float

    @property
    def partial(self) -> bool:
        return abs(self.quantity) < abs(self.requested) - EPS


Event = MarketEvent | SignalEvent | OrderEvent | FillEvent
FillFn = Callable[[OrderEvent], FillEvent]


def complete_targets(target: Mapping[str, float], held: Iterable[str]) -> dict[str, float]:
    """Sorted union of target and held tickers; held-but-absent -> 0.0."""

def trade_notional(target_weight: float, nav: float, qty: float, price: float) -> float:
    return target_weight * nav - qty * price

def turnover_scale(notionals: Iterable[float], nav: float, cap: float | None) -> float:
    """min(1, cap / (sum|n| / nav)); 1.0 if cap is None or nothing trades; cap < 0 -> ValueError."""

def trailing_adv(dollar_volume: pd.DataFrame) -> pd.DataFrame:
    """rolling(VOLUME_ADV_WINDOW, min_periods=1).mean()."""

def simulate_fill(order: OrderEvent, cfg: ExecutionConfig) -> FillEvent: ...

def cash_delta(fill: FillEvent) -> float:
    notional = fill.quantity * fill.price
    return -(notional + abs(notional) * fill.cost_bps / 1e4)
```

`simulate_fill`:
1. `currency = abs(order.quantity) * order.price * cfg.aum`.
2. If `cfg.max_participation` is set and `adv` is finite and `> 0`: `filled = min(currency, cfg.max_participation * adv)` and scale quantity by `filled / currency` (skip scaling when `currency == 0`).
3. `cost_bps = cfg.cost_model.rate_bps(filled, adv)`.
4. The unfilled remainder is cancelled (immediate-or-cancel). The next rebalance re-targets from actual holdings.
5. `price` stays the reference price. Commission, slippage, spread and impact are all inside `cost_bps` and paid in cash, the same convention as `book.py` and `backtest.py`.

Validate in `ExecutionConfig.__post_init__`: `aum > 0`, `max_participation` is `None` or in `(0, 1]`.

### 4.4 `quant/event_backtest.py`

```python
Execution = Literal["next_open", "next_close"]


@dataclass(frozen=True)
class EventBacktestResult:
    nav: pd.Series            # NAV at each close, starts from 1.0
    net_returns: pd.Series    # nav[t] / nav[t-1] - 1 (nav[-1] := 1.0), name "net_return"
    costs: pd.Series          # cash costs paid during bar t, NAV units
    weights: pd.DataFrame     # realized weights at each close
    targets: pd.DataFrame     # latest decided target at each close (0 before first decision)
    fills: list[FillEvent]
    metrics: BacktestMetrics


def run_event_backtest(
    close: pd.DataFrame, strategy: StrategyFn, *,
    open_: pd.DataFrame | None = None,
    dollar_volume: pd.DataFrame | None = None,
    execution: Execution = "next_open",
    config: ExecutionConfig | None = None,
    warmup: int = 0, rebalance_every: int = 1,
    fill: FillFn | None = None,
) -> EventBacktestResult: ...
```

Validation (`ValueError`): fewer than 2 rows; any non-finite or non-positive price; `execution == "next_open"` without `open_`; `open_`/`dollar_volume` not identically indexed; `warmup < 0`; `rebalance_every < 1`. `cfg = config or ExecutionConfig()`; `fill = fill or partial(simulate_fill, cfg=cfg)`.

**Loop.** Keep state in local variables (`cash = 1.0`, `qty`, `pending`, `queue: deque[Event]`) and dispatch every event through one private closure `_drain()` using `match`.

```text
for i, ts in enumerate(close.index):
    queue.append(MarketEvent(ts, i, open_row, close_row));  _drain()      # execution phase
    mark nav[i] and weights[i] at close
    if i >= warmup and (i - warmup) % rebalance_every == 0:
        queue.append(SignalEvent(ts, decide(strategy, close.iloc[: i + 1], weights[i])))
        _drain()                                                         # decision phase
    targets[i] = latest decided target

_drain(): while queue: match queue.popleft():
    case MarketEvent() if pending is not None:          # pending was decided on an earlier bar
        px = open if next_open else close
        nav0 = cash + sum(qty[t] * px[t])
        n = {t: trade_notional(w, nav0, qty[t], px[t])
             for t, w in complete_targets(pending.weights, held).items()}
        k = turnover_scale(n.values(), nav0, cfg.cost_model.max_turnover)
        for t in sorted(n) where abs(k * n[t]) > EPS:
            queue.append(OrderEvent(f"{i}:{t}", pending.ts, ts, t,
                                    k * n[t] / px[t], px[t], adv[pending.ts][t]))
        pending = None
    case SignalEvent() as s:  pending = s
    case OrderEvent() as o:   queue.append(fill(o))
    case FillEvent() as f:
        cash += cash_delta(f);  qty[f.ticker] += f.quantity
        costs[i] += abs(f.quantity) * f.price * f.cost_bps / 1e4;  fills.append(f)
```

The chain for one decision is `MarketEvent(t) → SignalEvent(t) → OrderEvent → FillEvent(t+1)`. Orders are sized at the execution price from pre-cost NAV, exactly as `book.py` does, so the `OrderEvent` is materialized when the execution bar arrives. `adv = trailing_adv(dollar_volume)` is read at the decision bar; without volume data it is `None`. A signal on the last bar never fills. `nav <= 0` raises `ValueError("portfolio ruined")`.

`metrics = compute_metrics(net_returns, net_returns[gross > EPS], n_trades=number of bars with fills)`.

### 4.5 `quant/walkforward.py`

```python
def walk_forward_splits(
    n_samples: int, n_splits: int = 5, purge: int = 5, embargo: int = 5,
    max_train_size: int | None = None,
) -> Iterator[tuple[np.ndarray, np.ndarray]]: ...

@dataclass(frozen=True)
class WalkForwardResult:
    is_sharpe: pd.DataFrame      # folds x strategies
    oos_sharpe: pd.DataFrame
    selected: list[str]          # best in-sample strategy per fold
    oos_returns: pd.Series       # stitched test returns of the selected strategies
    pbo: float

def walk_forward_evaluate(
    returns: pd.DataFrame | Mapping[str, pd.Series] | pd.Series,
    n_splits: int = 5, purge: int = 5, embargo: int = 5,
    max_train_size: int | None = None, periods_per_year: int = PERIODS_PER_YEAR,
) -> WalkForwardResult: ...
```

- `blocks = np.array_split(np.arange(n_samples), n_splits + 1)`. For `k in 1..n_splits`: `test = blocks[k]`, `stop = test[0] - purge - embargo`, `start = 0` or `max(0, stop - max_train_size)`, `train = arange(start, stop)`.
- Training data always precedes the test fold. `purge` drops samples whose labels overlap the test fold. Because no training data follows a test fold, `embargo` is an additional buffer in front of it; the total gap is `purge + embargo`.
- Validate eagerly (not lazily inside the generator): `n_splits >= 1`, `purge >= 0`, `embargo >= 0`, `max_train_size` None or `>= 1`, and the first fold has at least 2 training samples. Implement as a validating function returning a generator.
- Evaluation reuses `_as_returns_frame` and `_pbo` from `quant.cpcv` and `stats.sharpe_ratio`. Selection is `idxmax` of in-sample Sharpe (first column wins ties). `cpcv.py` is not modified.

### 4.6 `strategy.py` additions

```python
class StrategySpec(BaseModel):
    name: Literal["regime_neutral", "xs_momentum"] = "regime_neutral"
    ...
    rebalance_every: int = Field(default=5, ge=1, le=252)

    @property
    def warmup(self) -> int:   # index of first decision bar
        return self.optimizer.min_obs if self.name == "regime_neutral" else 20


def strategy_sha256(spec: StrategySpec) -> str: ...
def is_rebalance_bar(spec: StrategySpec, n_rows: int) -> bool: ...
def xs_momentum(history: pd.DataFrame, current: Mapping[str, float]) -> Weights: ...
def backtest_spec(bars: pd.DataFrame, spec: StrategySpec, *,
                  execution: Execution = "next_open",
                  config: ExecutionConfig | None = None) -> EventBacktestResult: ...
def leakage_signal(strategy: StrategyFn, tickers: Sequence[str], *,
                   warmup: int = 0, rebalance_every: int = 1) -> leakage.SignalFn: ...
```

- `strategy_sha256 = sha256_json(spec.model_dump(mode="json"))`.
- `is_rebalance_bar`: `i = n_rows - 1`; true when `i >= spec.warmup and (i - spec.warmup) % spec.rebalance_every == 0`. This is the engine's rule, so paper and research rebalance on the same bars.
- `xs_momentum`: `{}` if `len(history) <= 20`; else `m = last / history.iloc[-21] - 1`, `s = m - m.mean()`, `s / s.abs().sum()` (or `{}` if that sum `<= 1e-12`). `build_strategy` dispatches on `spec.name`.
- `backtest_spec` runs the engine on `market_panel` with the spec's `warmup` and `rebalance_every`.
- `leakage_signal` returns a function `bars -> Series` indexed by `(session_date: date, ticker: str)` with one value per input row of `tickers`. It runs `run_event_backtest` on the panel (default config) and maps `targets` onto those rows by forward fill, `0.0` before the first decision. With fewer than 2 panel rows all values are `0.0`. Build the mapping with vectorized indexing (`get_indexer`), not per-row lookups. `future_nan` rows drop out of the panel and cannot affect earlier rows.

### 4.7 `paper/book.py`

- `_insert_orders`: iterate `complete_targets(weights, held).items()`. Same order ids and rows as before.
- `_execute_fill`: keep `_fill_bar`. Replace the arithmetic with `trade_notional`, an `OrderEvent`, `simulate_fill(order, ExecutionConfig(LEGACY_COSTS, max_participation=None))` and `cash_delta`. Zero-quantity fills are still recorded. Stored fields and ledger payloads are unchanged.
- Add:

```python
def current_weights(bars: pd.DataFrame, *, v4_path: Path | None = None) -> dict[str, float]:
    """qty * latest raw close / last NAV, from _load_state and _latest_close."""

def rebalance_strategy(
    as_of: datetime, spec: StrategySpec, receipt_hash: str, *,
    v4_path: Path | None = None, ledger_path: Path | None = None,
) -> RebalanceReport: ...
```

`rebalance_strategy` freezes `as_of`, builds `market_panel(bars, spec.tickers)`, calls `decide(build_strategy(spec), panel.close, current_weights(bars, v4_path=v4_path))` and passes the result to `rebalance(as_of, weights, receipt_hash, ...)`. All receipt checks therefore still apply. Add both names to `__all__`.

### 4.8 API and Cockpit

```python
class BacktestRequest(BaseModel):
    as_of: datetime = DEFAULT_AS_OF
    spec: StrategySpec = StrategySpec(rebalance_every=21)
    execution: Execution = "next_open"

class BacktestResponse(BaseModel):
    as_of: datetime
    snapshot_hash: str
    strategy_sha256: str
    metrics: BacktestMetrics
    equity: list[tuple[str, float]]      # (YYYY-MM-DD, nav) from the first decision bar on
    n_fills: int
    n_partial: int
    total_cost: float

class WalkForwardRequest(BaseModel):
    as_of: datetime = DEFAULT_AS_OF
    spec: StrategySpec = StrategySpec(rebalance_every=21)
    risk_aversions: list[Annotated[float, Field(gt=0, le=100)]] = Field(
        default=[0.5, 1.0, 2.0], min_length=2, max_length=4)
    n_splits: int = Field(default=4, ge=2, le=10)
    purge: int = Field(default=5, ge=0, le=60)
    embargo: int = Field(default=5, ge=0, le=60)

class WalkForwardResponse(BaseModel):
    as_of: datetime
    snapshot_hash: str
    selected: list[str]
    is_sharpe: list[dict[str, float]]
    oos_sharpe: list[dict[str, float]]
    oos_sharpe_stitched: float
    pbo: float
```

| Method & path | Request | Response | Errors |
|---|---|---|---|
| `POST /api/v5/backtest/event` | `BacktestRequest` | `BacktestResponse` | 422 |
| `POST /api/v5/cv/walk-forward` | `WalkForwardRequest` | `WalkForwardResponse` | 422 |

- Both use returns from index `spec.warmup` onward and compute metrics on that slice. For `regime_neutral` require `spec.rebalance_every >= 10` in these two endpoints (422 otherwise) to bound request cost.
- Walk-forward requires `spec.name == "regime_neutral"`; candidates are named `f"ra={x:g}"`, built with `NeutralConfig.model_validate({**dump, "risk_aversion": x})`.
- Cockpit: add `<button id="v5-bt-btn">BACKTEST</button>` and `<div id="v5-equity" class="chart small">`. It posts the same optimizer fields with `rebalance_every: 21` and draws the equity line plus Sharpe, max drawdown, fills and partial fills.

### 4.9 Tests — `tests/v5/test_w2_engine.py`

Fixtures: `idx = bdate_range("2021-01-01", periods=120)`; `rng = default_rng(0)`; `px = DataFrame(100 * exp(cumsum(rng.normal(0, .01, (120, 3)), 0)), idx, list("ABC"))`. `FREE = ExecutionConfig(CostModel(0.0, 0.0), max_participation=None)`. `mom = lambda h, c: {"A": momentum_signal(h["A"])}`.

Reconciliation against the vectorized engine (single asset `A`, `execution="next_close"`):

```python
pos = walk_forward_positions(px["A"], momentum_signal)
ref = backtest_positions(px["A"], pos.shift(1).fillna(0.0), cost_model=cm).net_returns
res = run_event_backtest(px[["A"]], mom, execution="next_close",
                         config=ExecutionConfig(cm, max_participation=None))
nav, c = res.nav.to_numpy(), res.costs.to_numpy()
# gross return over (t, t+1] minus the cost paid at t, as a fraction of pre-cost NAV
rec = (nav[1:] + c[1:]) / nav[:-1] - 1 - c[:-1] / (nav[:-1] + c[:-1])
```

| Test | Setup and assertion |
|---|---|
| `test_rate_bps_matches_vectorized` | `CostModel(volume_impact_bps=50).rate_bps(0.25, 1.0) == 15 + 25`; equals `_volume_impact_bps` + 15. |
| `test_parity_zero_cost` | `cm = CostModel(0, 0)`: `max|rec - ref| < 1e-10`. |
| `test_parity_with_costs` | `cm = CostModel()`: `max|rec - ref| < 1e-4` (residual is drift from post-cost NAV). |
| `test_parity_multi_asset` | Constant `1/3` weights, `warmup=3`, `FREE`, `next_close` vs `backtest_portfolio(px, "equal", rebalance_freq=1, lookback=4, cost_model=CostModel(0, 0))`: `max|diff| < 1e-10` on `res.net_returns[1:]`. |
| `test_fill_ledger_reconciles` | Replay `res.fills` independently into cash and qty; final NAV equals `res.nav.iloc[-1]` within 1e-12. |
| `test_next_open_execution` | `open_ = px * 0.99`, constant weights: first fill has `ts == idx[1]`, `price == open_.iloc[1]`, and every fill has `ts > decided_at`. |
| `test_partial_fill` | `dollar_volume = 1e6` everywhere, `aum=1e7`, cap 0.10, target `{"A": 1.0}`: first fill notional × aum ≈ `1e5` and `partial`. |
| `test_turnover_cap` | `CostModel(0, 0, max_turnover=0.25)`, target `{"A": 1.0}`: `weights["A"].iloc[1:4] ≈ [.25, .50, .75]` with flat prices. |
| `test_strategy_sees_prefix_only` | Recording strategy: each history ends at the decision date and lengths increase by `rebalance_every`. |
| `test_walk_forward_splits` | `list(walk_forward_splits(120, 5, 5, 5))`: 5 folds; `train.max() == test.min() - 11`; tests are disjoint and increasing; `max_train_size=10` caps train length; `walk_forward_splits(20, 5, 5, 5)` raises immediately. |
| `test_walk_forward_selects` | Columns `good` (mean .01) and `bad` (mean -.01) with seeded noise: every `selected == "good"`, `pbo == 0`. |
| `test_engine_passes_leakage_audit` | `leakage.audit(leakage_signal(xs_momentum, ["AAPL","GLD","MSFT","SPY","TLT"]), "x", datetime(2022,1,2,tzinfo=UTC), n_probes=2)` → `ZERO_LEAKAGE_DETECTED`, `canary_detected`. |
| `test_leaky_wrapper_caught` | Wrap that signal to return `s.groupby(level=1).shift(-1)` → `LEAKAGE_DETECTED`. |
| `test_optimizer_causal_across_split` | `optimize` on panels from `bars_tr` frozen at 2020-08-20 23:59 UTC and from the 2022-01-02 panel truncated to the same date (straddles the AAPL split): weights agree within 1e-6. |
| `test_shared_path_paper_equals_engine` | See below. |
| `test_api_backtest_and_cv` | Backtest with `spec={"name": "xs_momentum"}` → 200 and non-empty `equity`; CV with `rebalance_every=126`, `risk_aversions=[1, 2]`, `n_splits=2` → 200 with 2 selections; `rebalance_every=1` → 422. |

`test_shared_path_paper_equals_engine`: tickers `["AAPL", "MSFT", "SPY"]`, `T0 = 2021-06-01 22:00 UTC`, `T1 = 2021-06-02 22:00 UTC`. These have no corporate action in between. Get an approved receipt with `_approved(tmp_path, monkeypatch, weights={})` from `tests.v4.test_paper`. Call `rebalance_strategy(T0, StrategySpec(name="xs_momentum", sectors={t: "US" for t in tickers}), h, ...)` then `tick(T1, ...)`. Run the engine on the panel frozen at `T1`, restricted to its last two rows, with `ExecutionConfig(LEGACY_COSTS, max_participation=None)` and a strategy returning `decide(xs_momentum, panel_T0.close, {})`. Assert equal fill quantities and prices per ticker (`rel=1e-9`) and `tick.nav ≈ res.nav.iloc[-1]` (`rel=1e-9`).

### 4.10 Acceptance criteria

**Done when:** `ruff check . && mypy shastralab && pytest -q tests/v5 && pytest -q tests` passes.

1. Gate passes; `tests/v4/test_paper.py` unchanged and green.
2. Zero-cost parity `< 1e-10`; cost-adjusted reconciliation `< 1e-4`.
3. The engine-backed signal earns `ZERO_LEAKAGE_DETECTED` from the unmodified `pit/leakage.py`.
4. Sizing and cost arithmetic in `book.py` goes through `quant/execution.py`.
5. `quant/cpcv.py` is unchanged.

---

## 5. Wave 3 — Scheduled paper trading, broker adapter, slippage fills

**Goal.** A deterministic, idempotent daily job that refreshes PIT data, ticks the book through a broker, enforces the kill-switch, rebalances an approved strategy and writes an immutable run receipt.

**Upstream contract (Waves 1–2).**

```python
# shastralab/strategy.py
class StrategySpec: name, sectors, optimizer, rebalance_every, tickers, warmup
market_panel(bars, tickers); build_strategy(spec); strategy_sha256(spec)
is_rebalance_bar(spec, n_rows); backtest_spec(bars, spec, *, execution, config)
leakage_signal(strategy, tickers, *, warmup, rebalance_every)
# shastralab/quant/execution.py
V5_COSTS, LEGACY_COSTS, EPS, ExecutionConfig(cost_model, aum, max_participation)
OrderEvent, FillEvent(.partial), trade_notional, turnover_scale, trailing_adv
simulate_fill(order, cfg), cash_delta(fill)
# shastralab/paper/book.py
current_weights(bars, *, v4_path); rebalance_strategy(as_of, spec, receipt_hash, *, ...)
```

### 5.1 Checklist

- [ ] 1. `paper/__init__.py`: add the `paper_runs` table and triggers.
- [ ] 2. `paper/broker.py`: create.
- [ ] 3. `paper/book.py`: broker-aware `tick`, strategy-receipt guard.
- [ ] 4. `jail/promote.py`: create.
- [ ] 5. `paper/scheduler.py`: create.
- [ ] 6. `cli_paper.py`: `paper run`, `paper runs`, `paper evaluate`.
- [ ] 7. `api/v5.py` and Cockpit.
- [ ] 8. `tests/v5/conftest.py`, `tests/v5/test_w3_scheduler.py`.

### 5.2 Storage — append to `_V4_DDL`

```sql
CREATE TABLE IF NOT EXISTS paper_runs (
  run_id TEXT PRIMARY KEY, as_of TEXT NOT NULL, receipt_hash TEXT NOT NULL,
  run_hash TEXT NOT NULL, body_json TEXT NOT NULL, ledger_seq INTEGER NOT NULL,
  UNIQUE (as_of, receipt_hash));
CREATE TRIGGER IF NOT EXISTS paper_runs_no_update BEFORE UPDATE ON paper_runs
  BEGIN SELECT RAISE(ABORT, 'paper_runs is immutable'); END;
CREATE TRIGGER IF NOT EXISTS paper_runs_no_delete BEFORE DELETE ON paper_runs
  BEGIN SELECT RAISE(ABORT, 'paper_runs is immutable'); END;
```

### 5.3 `paper/broker.py`

```python
class BrokerAdapter(Protocol):
    name: str
    def execute(self, order: OrderEvent) -> FillEvent: ...


@dataclass(frozen=True)
class SimulatedBroker:
    config: ExecutionConfig = ExecutionConfig()
    name: str = "simulated"

    def execute(self, order: OrderEvent) -> FillEvent:
        return simulate_fill(order, self.config)


ALPACA_PAPER_URL = "https://paper-api.alpaca.markets"

@dataclass(frozen=True)
class AlpacaPaperBroker:
    client: httpx.Client                 # carries base_url and auth headers
    aum: float = 1e7
    max_polls: int = 5
    sleep: Callable[[float], None] = time.sleep
    name: str = "alpaca_paper"

    def execute(self, order: OrderEvent) -> FillEvent: ...


def broker_from_env(env: Mapping[str, str] | None = None) -> BrokerAdapter: ...
```

Declare the protocol attribute as a read-only property (`@property def name(self) -> str: ...`) so frozen dataclasses satisfy `mypy`. The same `broker.execute` is a valid `fill=` for `run_event_backtest`.

**`broker_from_env`** (`env` defaults to `os.environ`):

| `SHASTRALAB_BROKER` | Result |
|---|---|
| unset or `simulated` | `SimulatedBroker()` |
| `alpaca_paper` | `AlpacaPaperBroker(httpx.Client(base_url=ALPACA_PAPER_URL, timeout=10, headers={"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}))` from `APCA_API_KEY_ID`, `APCA_API_SECRET_KEY`; either missing → `ValueError` naming the variable, never its value |
| anything else | `ValueError` |

Optional `SHASTRALAB_AUM` overrides `aum` for both. The base URL is a constant: there is no setting that reaches a live-money endpoint. Zerodha or any other venue is a future class with the same two members; v5 ships one external adapter.

**`AlpacaPaperBroker.execute`** (paper-ready stub):
1. Ticker must match `^[A-Z]{1,5}$`, else `ValueError` (US listings only).
2. `shares = int(abs(order.quantity) * aum)`. If 0, return a zero fill at `order.price`.
3. `cid = order.order_id[:48]`. Look up `GET /v2/orders:by_client_order_id?client_order_id=cid`. On 404 submit `POST /v2/orders` with `{"symbol", "qty": str(shares), "side": "buy"|"sell", "type": "market", "time_in_force": "day", "client_order_id": cid}`.
4. While status is not in `{"filled", "canceled", "expired", "rejected", "done_for_day"}` and polls remain: `sleep(1.0)`, `GET /v2/orders/{id}`. If still open: `DELETE /v2/orders/{id}`, then one final `GET`. Still open → `RuntimeError`.
5. Return `FillEvent` with `quantity = sign * float(filled_qty) / aum`, `price = float(filled_avg_price or order.price)`, `cost_bps = 0.0` (slippage is in the broker's price).
6. Non-2xx responses other than the 404 above raise `httpx.HTTPStatusError` via `raise_for_status()`.

Known limit: `book.tick` executes after the close of the fill session, so an external fill happens later than the simulated next open. The adapter exists to fix the interface; `SimulatedBroker` is the supported path.

### 5.4 `paper/book.py`

```python
STRATEGY_KIND = "strategy"

def tick(as_of: datetime, *, v4_path: Path | None = None, ledger_path: Path | None = None,
         broker: BrokerAdapter | None = None) -> TickReport: ...
```

- Thread `broker` through `_run_tick`, `_apply_fills`, `_execute_fill`. `broker=None` is the unchanged legacy path (F8).
- With a broker, in `_apply_fills`: resolve fill bars for all pending orders first; compute each `trade_notional`; `k = turnover_scale(..., broker.config.cost_model.max_turnover)` when `isinstance(broker, SimulatedBroker)` else `1.0`.
- `adv` per order: last value of `trailing_adv` over that ticker's bars with `known_at <= decided`, `volume * close`; `None` if there are none.
- If `|quantity * price| <= EPS` do not call the broker; record a zero fill with `cost_bps=0.0`.
- Order status is `'PARTIAL'` if `fill.partial` else `'FILLED'`. Add `"broker": broker.name` and `"requested": fill.requested` to the `paper.fill` payload only on the broker path.
- Validate the returned fill: same `order_id` and `ticker`, same sign, `|quantity| <= |requested| + EPS`, `price > 0`; otherwise `PolicyViolation`.

**Strategy receipts.** A receipt with `kind == "strategy"`, empty `target_weights` and `ast_sha256 == strategy_sha256(spec)` authorizes any weights that strategy produces.

- Move the body of `rebalance` into `_rebalance(..., strategy_sha: str | None = None)`. Public `rebalance` calls it with `None`.
- In `_rebalance`, after the APPROVED check: if `kind == STRATEGY_KIND` and (`strategy_sha != comp.ast_sha256` or `comp.target_weights`) → `PolicyViolation`. This closes `/api/v4/paper/rebalance` for strategy receipts.
- `rebalance_strategy` passes `strategy_sha=strategy_sha256(spec)`. Receipts of other kinds behave as in Wave 2.
- For strategy receipts, inside the same transaction and before inserting, `UPDATE paper_orders SET status='CANCELLED' WHERE status='PENDING' AND decided_known_at < ?`.

### 5.5 `jail/promote.py`

```python
def evaluate_strategy(
    snap: Snapshot, spec: StrategySpec, family: str = "v5", *,
    n_probes: int = 2, n_boot: int = 500,
    v4_path: Path | None = None, ledger_path: Path | None = None,
) -> TrialReport: ...
```

Gives non-DSL strategies the same eight gates and the same `trials` table, so `approve_exact` works unchanged.

1. `sha = strategy_sha256(spec)`. If `registry.find_trial(sha, snap.hash, path=v4_path)` exists return `_load_report(row)`.
2. `bars = bars_tr(snap, spec.tickers)`; `res = backtest_spec(bars, spec)`; `base = res.net_returns.iloc[spec.warmup:]`. Fewer than 12 → `ValueError`.
3. Certificate: `leakage.audit(leakage_signal(build_strategy(spec), spec.tickers, warmup=spec.warmup, rebalance_every=max(spec.rebalance_every, 63)), sha, snap.as_of, n_probes=n_probes, tol=1e-6)`, then `persist_certificate`. The coarser cadence bounds audit cost; the tolerance absorbs floating-point noise from back-adjustment.
4. Variants (`regime_neutral` only): `risk_aversion` × 0.75 and × 1.25, clipped to 100, same slice. Empty frame for `xs_momentum`.
5. Stress: rerun with every bps field of `V5_COSTS` × `config.JAIL_COST_STRESS_MULT`.
6. Gates: `g0(cert)`, `g1(base, len(res.fills))`, `g2(base)`, `g3(base, variants)`, `g4(base, n_trials(family)+1)`, `g5(excess, n_boot)`, `g6(stress)`, `g7(variants, sharpe_ratio(base))`. `excess` is the column-aligned matrix of `base` and prior family OOS returns, filled with 0; a neutral book is measured against cash.
7. `metrics = {"base_sharpe", "stress_sharpe", "n_oos_bars", "position_changes", "wf_oos_sharpe"}`, the last being the Sharpe of `walk_forward_evaluate(base, n_splits=3).oos_returns` when `len(base) >= 60`, else 0.0.
8. Persist exactly like `jail.evaluate`, reusing `_row`, `_load_report`, `build_autopsy`, with `dsl_text = canonical_json(spec.model_dump(mode="json"))`.

Thresholds are not relaxed. G1 needs 500 out-of-sample bars, so on the two-year fixture the honest verdict is `JAILED`. Running the scheduler for real needs a longer PIT history.

### 5.6 `paper/scheduler.py`

```python
RUN_TIME = time(22, 0)        # UTC, after the US close + 15 min in both DST regimes
RefreshFn = Callable[[datetime], dict[str, int]]


class RunReceipt(BaseModel):
    model_config = ConfigDict(frozen=True)
    run_id: str
    as_of: datetime
    session_date: str | None
    receipt_hash: str
    strategy_sha256: str
    snapshot_hash: str
    broker: str
    status: Literal["REBALANCED", "HELD", "SKIPPED", "HALTED"]
    nav: float
    gross: float
    n_fills: int
    n_orders: int
    target_weights: dict[str, float]
    kill_events: list[str]

    @property
    def run_hash(self) -> str:
        return sha256_json(self.model_dump(mode="json"))


def slot_for(day: date) -> datetime: ...       # day at RUN_TIME UTC; weekend -> ValueError
def latest_slot(now: datetime) -> datetime: ...  # most recent weekday slot <= now
def next_slot(now: datetime) -> datetime: ...    # earliest weekday slot > now
def refresh_offline(as_of: datetime) -> dict[str, int]: ...
def refresh_online(as_of: datetime, tickers: Sequence[str], fetch: Fetch) -> dict[str, int]: ...

def run_once(
    as_of: datetime, receipt_hash: str, spec: StrategySpec, *,
    broker: BrokerAdapter | None = None, refresh: RefreshFn | None = None,
    check_git: bool = True,
    v4_path: Path | None = None, ledger_path: Path | None = None,
) -> RunReceipt: ...

def list_runs(limit: int = 50, *, v4_path: Path | None = None) -> list[RunReceipt]: ...

def run_worker(
    job: Callable[[datetime], RunReceipt], *, max_runs: int | None = None,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    sleep: Callable[[float], None] = time.sleep,
) -> int: ...
```

**`run_once`**, in this exact order:

1. `as_of` must equal `slot_for(as_of.date())`, else `ValueError`. `broker = broker or SimulatedBroker()`.
2. Authorize: `verify_receipt(receipt_hash, v4_path=..., ledger_path=..., check_git=check_git)` must be true; the row kind must be `STRATEGY_KIND`, `comp.target_weights` empty and `comp.ast_sha256 == strategy_sha256(spec)`; `as_of >= _verify_cert_row(comp, v4_path)` (no trading inside the certified window). Any failure → `PolicyViolation`, nothing written.
3. `run_id = sha256_json({"as_of": as_of.isoformat(), "receipt_hash": receipt_hash})`. If stored, return it without side effects. If a stored run for any receipt has a later `as_of` → `PolicyViolation("out-of-order run")`.
4. `(refresh or refresh_offline)(as_of)`.
5. If `comp.kill_rules`: `killswitch.set_rules(comp.kill_rules, v4_path=v4_path)`.
6. `tick(as_of, broker=broker, ...)`. On `PolicyViolation`, if `book_status() == "HALTED"` build a `HALTED` receipt from `book_state()` with `session_date=None`; otherwise re-raise.
7. Freeze `as_of` for `snapshot_hash` and the panel.
8. Decide status:
   - tick `HALTED` → `HALTED`, no orders.
   - `tick.session_date != as_of.date().isoformat()` or the panel's last row is not `as_of.date()` (a holiday in some market) → `SKIPPED`.
   - `not is_rebalance_bar(spec, len(panel.close))` → `HELD`.
   - else `rebalance_strategy(...)` → `REBALANCED`; read `target_weights` back from `paper_orders` for the returned `order_ids`.
9. `kill_events` = sorted distinct rules from `killswitch.events()` when `HALTED`, else `[]`.
10. `seq = append_ledger("paper", "paper.run", {"run_id", "run_hash", "as_of", "status", "receipt_hash", "faithfulness": 1.0}, timestamp=as_of)`; insert the row with `body_json = canonical_json(...)`.

Ticking before deciding is deliberate: yesterday's orders fill at today's open, today's NAV and kill-switch state are known, and today's orders fill at tomorrow's open. This is the same order of operations as one iteration of the event engine. The receipt holds no wall-clock time or ledger sequence, so identical inputs give an identical `run_hash`. A crash between steps 6 and 10 is safe to retry because `tick` and `rebalance` are idempotent.

`canonical_json` rounds floats to 10 significant digits. Return `RunReceipt.model_validate_json(body_json)` from both the fresh and the cached path so they compare equal, and compute `run_hash` from that parsed object before writing the ledger entry.

The universe is expected to be exchange-traded (F5); `run_once` raises `ValueError` in step 1 if any ticker has `market_of(t) == "CRYPTO"`.

**Refresh.**
- `refresh_offline`: if `config.PIT_PATH` is missing, `ingest_fixtures()` (imported lazily from `shastralab.cli`); else `{}`.
- `refresh_online`: `start = as_of.date() - 7 days`, `end = as_of.date() + 1 day`; `ingest_market_online(list(tickers), start, end, fetch)`. Existing rows win (`INSERT OR IGNORE`). Back-filling history older than a certificate's `as_of_end` changes its snapshot hash and invalidates the receipt, so load history before certifying.

**`run_worker`**: loop `slot = next_slot(clock())`; `sleep((slot - clock()).total_seconds())`; `job(slot)`; stop after `max_runs` or when the receipt is `HALTED`; return the number of runs. Exceptions propagate.

`list_runs` returns newest first.

### 5.7 CLI — `cli_paper.py`

| Command | Behavior |
|---|---|
| `paper run --receipt-hash H [--as-of ISO] [--spec FILE] [--online] [--loop] [--max-runs N]` | One run at `--as-of` or `latest_slot(now)`; `--loop` runs `run_worker` instead. |
| `paper runs [--limit N]` | Print stored receipts as JSON lines. |
| `paper evaluate --as-of ISO [--spec FILE] [--family v5]` | Print the `TrialReport` JSON from `evaluate_strategy`. |

`--spec` is a JSON file for `StrategySpec` (default `StrategySpec()`). Broker comes from `broker_from_env()`. `--online` uses `httpx.get(url, timeout=20, headers={"User-Agent": "shastralab"}).raise_for_status().content`. Print `{"run_hash": ..., **receipt}` as one sorted JSON line. Exit codes: 0 success, 1 `ValueError`/`PolicyViolation` (existing handler), 3 when the run is `HALTED`. Put the new handlers in `cmd_paper_v5` in the same module.

Cron: `5 22 * * 1-5 cd /srv/shastralab && .venv/bin/python -m shastralab.cli paper run --receipt-hash $HASH --online` (host clock in UTC).

### 5.8 API and Cockpit

```python
class RunRequest(BaseModel):
    as_of: datetime
    receipt_hash: str
    spec: StrategySpec = StrategySpec()

class RunResponse(BaseModel):
    run_hash: str
    receipt: RunReceipt
```

| Method & path | Request | Response | Errors |
|---|---|---|---|
| `POST /api/v5/paper/run` | `RunRequest` | `RunResponse` | 409, 422 |
| `GET /api/v5/paper/runs?limit=50` | `limit` in 1..500 | `list[RunResponse]` | 422 |

The HTTP path always uses `SimulatedBroker()` and `refresh_offline`; external brokers and network refresh are CLI-only. `evaluate_strategy` is CLI-only because of its cost.

Cockpit: below the v5 panel body add `<div id="v5-runs">`, filled on mount from `GET /api/v5/paper/runs?limit=10` with as-of, status, NAV, fills and short run hash, or "no scheduled runs".

### 5.9 Tests

Add to `tests/v5/conftest.py` a fixture `approve_strategy(tmp_path, monkeypatch)` returning `approve(spec, kill_rules=None) -> (v4_path, ledger_path, receipt_hash)`. It mirrors `tests/v4/test_paper.py::_proposed` with these differences: `ast_sha = strategy_sha256(spec)`, certificate and snapshot at `2021-05-28 22:00 UTC`, `target_weights={}`, `kind="strategy"`, then `approve_exact`. Reuse `_components` and `_env` from that module and override fields with `ReceiptComponents.model_validate({**comp.model_dump(), ...})`.

Constants: `D1, D2, D3 = slot_for(date(2021, 6, 1..3))`; `FAST = StrategySpec(name="xs_momentum", rebalance_every=1)`.

| Test | Setup and assertion |
|---|---|
| `test_simulated_costs` | Order worth 1% of ADV: `cost_bps ≈ 10 + 5 + 10`; worth 20% of ADV: filled 10% and `partial`. |
| `test_broker_env` | `{}` → `SimulatedBroker`; `alpaca_paper` without keys raises naming `APCA_API_KEY_ID`; unknown raises. |
| `test_alpaca_mocked` | `httpx.MockTransport`: lookup 404, POST returns `accepted`, GET returns `filled`. Assert request body, `client_order_id`, scaled quantity and price. A second case finds an existing filled order and sends no POST. `"TCS.NS"` raises. |
| `test_run_cycle` | `D1` → `REBALANCED`, `n_fills == 0`; `D2` → `n_fills > 0` and every stored `cost_bps > 15`. |
| `test_default_strategy_runs` | `StrategySpec(rebalance_every=1)` at `D1` → `REBALANCED` with 7 weights and `|sum| < 1e-6`. |
| `test_idempotent_and_deterministic` | Repeating `D1` returns an equal receipt and adds no ledger events. The same run in a second tmp dir has the same `run_hash`. |
| `test_runs_immutable` | `UPDATE` and `DELETE` on `paper_runs` raise `sqlite3.IntegrityError`. |
| `test_authorization` | Different spec, unknown hash, `as_of` before certification, and plain `book.rebalance` on a strategy receipt all raise `PolicyViolation`. |
| `test_kill_switch[drawdown|cusum|stale]` | Parametrize: `{"max_drawdown": 0.0}` → `DRAWDOWN`; `{"cusum_target_mean": 1.0, "cusum_threshold": 0.1}` → `CUSUM`; run at `slot_for(date(2022, 6, 1))` → `STALE`. Each gives `HALTED`, `n_orders == 0`, rule in `kill_events`. |
| `test_out_of_order` | `D2` then `D1` raises `PolicyViolation`. |
| `test_holiday_skipped` | `slot_for(date(2021, 7, 5))` (US holiday) → `SKIPPED`, `n_orders == 0`. |
| `test_refresh_called` | Injected `refresh` receives `D1` once across two identical calls. `refresh_online` with a fake Yahoo chart payload for `AAPL` on a tmp PIT store reports `pit_bars == 1`. |
| `test_slots_and_worker` | Friday 23:00 → `next_slot` Monday 22:00; Saturday → `latest_slot` Friday. Worker with fake clock/sleep and `max_runs=2` calls the job on consecutive slots; stops early on `HALTED`. |
| `test_evaluate_strategy` | `FAST` at 2021-12-31 23:59 UTC, `n_probes=2`, `n_boot=50`: 8 gates, `verdict == "JAILED"`, G0 passed, second call returns the same `trial_id`. |
| `test_cli_and_api` | `cli.main(["paper", "runs"])` == 0; `POST /api/v5/paper/run` with unknown hash → 409; `GET /api/v5/paper/runs` → 200. |

For `test_refresh_called`, monkeypatch `config.PIT_PATH` to a tmp file. The minimal Yahoo payload is `{"chart": {"result": [{"timestamp": [t], "indicators": {"quote": [{"open": [1], "high": [1], "low": [1], "close": [1], "volume": [1]}]}}]}}`.

### 5.10 Acceptance criteria

**Done when:** `ruff check . && mypy shastralab && pytest -q tests/v5 && pytest -q tests` passes.

1. Gate passes; legacy `tick()` still charges exactly `TRANSACTION_COST_BPS`.
2. No code path lets the scheduler trade without an approved, verified strategy receipt, and the scheduler never approves anything itself.
3. All three kill-switch rules halt the loop and are visible in the run receipt.
4. `grep -rE "api\.alpaca\.markets" shastralab` matches only `paper-api.alpaca.markets`; no credential literals outside tests.
5. `paper run` twice for the same slot prints identical output.

---

## 6. Wave 4 — Hugging Face Spaces Docker deployment

**Goal.** A public Space that boots from committed fixtures on CPU Basic (2 vCPU, 16 GB RAM, 50 GB ephemeral disk), serves the Cockpit at `/`, and needs no secrets.

**Upstream contract.** `POST /api/v5/portfolio/optimize`, `POST /api/v5/backtest/event`, `POST /api/v5/paper/run`, `GET /api/v5/paper/runs`, router and `_http_errors` in `api/v5.py`, Cockpit panel `cockpit/panels/v5.js`.

> **Account prerequisite.** As of December 2026 Hugging Face requires a paid plan (PRO, Team or Enterprise) to create a Docker Space. The CPU Basic hardware itself has no hourly charge. Disk is wiped on restart and idle Spaces sleep, so all state is rebuilt at startup. See https://huggingface.co/docs/hub/spaces-overview.

### 6.1 Strategy

Ship a **separate Space bundle**. Hugging Face reads `Dockerfile` and `README.md` from the root of the Space repository. The templates live in `deploy/hf/` and `scripts/build_space.py` assembles an upload directory containing only what the image needs. The root `Dockerfile`, `docker-compose.yml` and `render.yaml` stay untouched, and the GitHub README gets no frontmatter.

### 6.2 Checklist

- [ ] 1. `api/v5.py`: `GET /api/v5/health`.
- [ ] 2. `shastralab/deploy.py`: create.
- [ ] 3. `deploy/hf/Dockerfile`, `deploy/hf/README.md`.
- [ ] 4. `scripts/build_space.py`.
- [ ] 5. `tests/v5/test_w4_deploy.py`.
- [ ] 6. `README.md` and `docs/CLI_AND_API.md`: document v5.

### 6.3 Health endpoint

```python
class ReadyResponse(BaseModel):
    status: Literal["ok", "degraded"]
    pit_ready: bool
    cockpit_ready: bool
    ledger_ok: bool
    n_bars: int
```

| Method & path | Response |
|---|---|
| `GET /api/v5/health` | 200 `ReadyResponse` when all checks pass, else 503 with the same body and `status="degraded"` |

`n_bars` = `row_counts(cached_freeze(date(2021, 12, 31)))["bars"]` when `config.PIT_PATH` exists, else 0; `pit_ready = n_bars > 0`. `cockpit_ready` = `(config.ROOT / "cockpit" / "index.html").is_file()`. `ledger_ok` = ledger file exists and `verify_chain()`. Return a `JSONResponse` for the 503 case. The v3 `/health` is unchanged.

### 6.4 `shastralab/deploy.py`

```python
BLOCKED_PREFIXES = ("/api/v4/paper/", "/api/v4/governance/", "/api/v5/paper/")

def bootstrap() -> dict[str, int]: ...
def create_demo_app() -> FastAPI: ...
def smoke_check(base_url: str, client: httpx.Client | None = None) -> list[str]: ...
def main(argv: list[str] | None = None) -> int: ...
```

- `bootstrap()`: ingest fixtures into `config.PIT_PATH` if absent, by writing to a sibling temp file and `os.replace`-ing it so a killed start never leaves a half-built store. Create the ledger with `AuditLedger(config.LEDGER_PATH)` and the schema with `connect_v4().close()`. Return ingested counts (`{}` if already present). No network, no forged receipts or trials: the demo paper book starts empty.
- `create_demo_app()`: `bootstrap()`; `app = create_app()`; add `GET /` → `RedirectResponse("/cockpit/", 307)` (relative, `include_in_schema=False`); add HTTP middleware returning 403 `{"detail": "disabled on the public demo"}` for `POST` under `BLOCKED_PREFIXES`. `GET` routes and `/ws/cockpit` stay open.
- `smoke_check` returns a list of failure strings (empty means healthy): `GET /health` 200 with `status == "ok"`; `GET /api/v5/health` 200; `GET /` ends at `/cockpit/` with 200 and contains `panel-v5`; `GET /cockpit/app.js` and `/cockpit/vendor/echarts.min.js` 200; `POST /api/v5/portfolio/optimize` `{}` 200 with 7 weights.
- `smoke_check` requests absolute URLs `base_url + path`, follows redirects, and turns `httpx.HTTPError` into a failure string.
- `main`: `python -m shastralab.deploy [base_url]` (default `http://127.0.0.1:7860`), retries the first request up to 30 times at 2 s intervals, prints failures, exits 0 or 1.

### 6.5 `deploy/hf/Dockerfile`

```dockerfile
FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 user

RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

WORKDIR /home/user/app
COPY --chown=user pyproject.toml README.md LICENSE ./
COPY --chown=user shastralab ./shastralab
RUN pip install --no-cache-dir -e .
COPY --chown=user cockpit ./cockpit
COPY --chown=user tests/fixtures/pit ./tests/fixtures/pit
RUN mkdir -p /home/user/app/data && chown user:user /home/user/app /home/user/app/data

USER user
ENV HOME=/home/user \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 \
    SHASTRA_RAG_BACKEND=cited \
    SHASTRALAB_BROKER=simulated \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/api/v5/health', timeout=4)"
CMD ["uvicorn", "shastralab.deploy:create_demo_app", "--factory", "--host", "0.0.0.0", \
     "--port", "7860", "--workers", "1", "--proxy-headers", "--forwarded-allow-ips", "*"]
```

Why this shape: dependencies install as root and stay read-only to the runtime user; only `data/` must be writable. The editable install keeps `config.ROOT` at the app directory and keeps `schema.sql` reachable (F11). CPU-only torch avoids gigabytes of CUDA wheels; torch is imported by `api/app.py`. One worker, because DuckDB and SQLite state is per container. Extras `kronos`, `ui`, `eval` are omitted. The Cockpit already uses same-origin paths and `wss:` under HTTPS.

### 6.6 `deploy/hf/README.md`

```markdown
---
title: ShastraLab
emoji: 📈
colorFrom: indigo
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Point-in-time quant research and risk cockpit
---

# ShastraLab

Interactive research demo on a fixed 2020-2021 market data slice.
Source: https://github.com/nishanttyagi28/shastralab

API docs: `/docs`. Health: `/api/v5/health`.

Research tooling only. Not investment advice.
```

Keep `short_description` at 60 characters or fewer.

### 6.7 `scripts/build_space.py`

`python scripts/build_space.py OUT_DIR` exposes `build_space(out: Path, root: Path = ROOT) -> Path`. `out` must not exist or be empty (`ValueError` otherwise). Copy `pyproject.toml`, `LICENSE`, `shastralab/` (ignoring `__pycache__`), `cockpit/`, `tests/fixtures/pit/`, then `deploy/hf/Dockerfile` and `deploy/hf/README.md` to the top of `out`.

Operator runbook (goes in `docs/CLI_AND_API.md`):

```bash
python scripts/build_space.py /tmp/space
docker build -t shastralab-space /tmp/space
docker run --rm -d --name sl --cpus 2 --memory 16g -p 7860:7860 shastralab-space
python -m shastralab.deploy http://127.0.0.1:7860
docker stop sl

pip install -U huggingface_hub && hf auth login
hf repos create <user>/shastralab --repo-type space --space-sdk docker
hf upload <user>/shastralab /tmp/space . --repo-type space
python -m shastralab.deploy https://<user>-shastralab.hf.space
```

Use `hf upload` rather than a plain `git push`, since the Hub expects binary files such as Parquet to go through its large-file storage.

### 6.8 Tests — `tests/v5/test_w4_deploy.py`

A module fixture points `config.PIT_PATH`, `V4_DB_PATH`, `LEDGER_PATH` at a tmp dir (via `pytest.MonkeyPatch.context()`), calls `bootstrap()` once and yields `TestClient(create_demo_app())`.

| Test | Assertion |
|---|---|
| `test_bootstrap_idempotent` | First call (in the fixture) reports `pit_bars > 0`; second call returns `{}`. |
| `test_smoke_check` | `smoke_check("http://testserver", client) == []`. |
| `test_smoke_check_reports` | With `httpx.MockTransport` returning 500, the failure list is non-empty. |
| `test_root_redirect` | `GET /` without following → 307, `location == "/cockpit/"`. |
| `test_demo_blocks_mutations` | `POST /api/v5/paper/run` and `/api/v4/paper/tick` → 403; `GET /api/v5/paper/runs` → 200; a `scrub` over `/ws/cockpit` returns `snapshot`. |
| `test_health_degraded` | Plain `create_app(tmp_path)` with `PIT_PATH` missing → 503, `pit_ready is False`. |
| `test_frontmatter` | `yaml.safe_load` of the block: `sdk == "docker"`, `app_port == 7860`, `len(short_description) <= 60`. |
| `test_dockerfile` | Contains `--uid 1000`, `USER user`, `EXPOSE 7860`, `"7860"`, `pip install --no-cache-dir -e .`, `HF_HUB_OFFLINE=1`; contains no `KEY`, `TOKEN`, `SECRET`. |
| `test_build_space` | Load the script with `importlib.util.spec_from_file_location`. Every `COPY` source in the Dockerfile exists in the bundle; `tests/v4` and `data` do not; rebuilding into the non-empty dir raises. |

### 6.9 Docs

`README.md`: a short "v5" section listing the four capabilities and linking this spec. `docs/CLI_AND_API.md`: a "v5" section with the CLI commands, endpoints, environment variables, cron line and the runbook above.

### 6.10 Acceptance criteria

**Done when:** `ruff check . && mypy shastralab && pytest -q tests/v5 && pytest -q tests` passes.

1. Gate passes; root `Dockerfile`, `docker-compose.yml`, `render.yaml` unchanged.
2. Where Docker is available: the image builds from the bundle, `docker exec sl id -u` prints `1000`, and `python -m shastralab.deploy` exits 0 within 60 s of start, including with `--network none` when the check is run inside the container.
3. No environment variable or secret has to be configured in the Space settings.

---

## 7. Out of scope and known limits

- No live-money trading, FX conversion, borrow costs, financing or integer-lot constraints in simulation.
- `paper/book.py` holds raw share quantities and does not adjust them across splits; inherited from v4.
- The event engine trades on dates common to all tickers in the universe.
- The HMM is refit on each decision from the trailing window; there is no persisted model artifact.
- Default alpha (5-day reversal) is a placeholder that exercises the optimizer, not a validated signal.
- v4 endpoints keep their existing, mostly unbounded, compute parameters on the public demo.
