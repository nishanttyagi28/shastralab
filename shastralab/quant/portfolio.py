"""Long-only portfolio allocators, walk-forward backtesting and long/short neutral optimizer."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import OptimizeResult, linprog, minimize
from scipy.spatial.distance import squareform

from shastralab.config import SEED, TRANSACTION_COST_BPS
from shastralab.quant import stats
from shastralab.quant.backtest import (
    PERIODS_PER_YEAR,
    SLIPPAGE_BPS,
    VOLUME_ADV_WINDOW,
    CostModel,
)
from shastralab.quant.regimes import REGIME_NAMES, regime_probs
from shastralab.schemas import BacktestMetrics
from shastralab.wargame.linalg import nearest_psd
from shastralab.wargame.montecarlo import regime_moments

WEIGHT_FLOOR = 1e-12


@dataclass(frozen=True)
class PortfolioBacktestResult:
    weights: pd.DataFrame
    net_returns: pd.Series
    equity: pd.Series
    metrics: BacktestMetrics


def _clean_returns(returns: pd.DataFrame) -> pd.DataFrame:
    frame = returns.astype(float)
    frame = frame.loc[:, frame.notna().any(axis=0)]
    if frame.shape[1] == 0:
        raise ValueError("returns must contain at least one asset")
    return frame.fillna(0.0)


def _normalise_weights(weights: np.ndarray, columns: pd.Index) -> pd.Series:
    w = np.maximum(np.asarray(weights, dtype=float), 0.0)
    total = float(w.sum())
    if not np.isfinite(total) or total <= 0.0:
        w = np.full(len(columns), 1.0 / len(columns))
    else:
        w = w / total
    return pd.Series(w, index=columns, name="weight")


def equal_weight(returns: pd.DataFrame) -> pd.Series:
    frame = _clean_returns(returns)
    n = frame.shape[1]
    return pd.Series(1.0 / n, index=frame.columns, name="weight")


def risk_parity_weights(returns: pd.DataFrame) -> pd.Series:
    """Equal risk contribution weights via SLSQP from an inverse-volatility initial point."""
    frame = _clean_returns(returns)
    n = frame.shape[1]
    if n == 1:
        return _normalise_weights(np.ones(1), frame.columns)
    cov = frame.cov().to_numpy(dtype=float) * PERIODS_PER_YEAR
    vols = np.sqrt(np.maximum(np.diag(cov), 0.0))
    vols = np.where(vols > WEIGHT_FLOOR, vols, 1.0)
    inv_vol = 1.0 / vols
    x0 = inv_vol / inv_vol.sum()
    scale = float(np.mean(np.diag(cov)))
    cov_n = cov / scale if scale > WEIGHT_FLOOR else np.eye(n)

    def objective(w: np.ndarray) -> float:
        rc = w * (cov_n @ w)
        return float(np.sum((rc - rc.mean()) ** 2))

    result = minimize(
        objective,
        x0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=({"type": "eq", "fun": lambda w: float(w.sum()) - 1.0},),
        options={"ftol": 1e-14, "maxiter": 1000},
    )
    return _normalise_weights(result.x, frame.columns)


def _cluster_var(cov: np.ndarray, indices: list[int]) -> float:
    sub = cov[np.ix_(indices, indices)]
    inv_var = 1.0 / np.maximum(np.diag(sub), WEIGHT_FLOOR)
    ivp = inv_var / inv_var.sum()
    return float(ivp @ sub @ ivp)


def hrp_weights(returns: pd.DataFrame) -> pd.Series:
    """Hierarchical Risk Parity: single-linkage clustering on correlation distance."""
    frame = _clean_returns(returns)
    n = frame.shape[1]
    if n == 1:
        return _normalise_weights(np.ones(1), frame.columns)
    cov = (frame.cov() * PERIODS_PER_YEAR).to_numpy(dtype=float)
    corr = np.nan_to_num(frame.corr().to_numpy(dtype=float), nan=0.0)
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    dist = np.sqrt(np.maximum(0.5 * (1.0 - corr), 0.0))
    np.fill_diagonal(dist, 0.0)
    tree = linkage(squareform(dist, checks=False), method="single")
    order = [int(i) for i in leaves_list(tree)]

    def bisect(indices: list[int]) -> dict[int, float]:
        if len(indices) == 1:
            return {indices[0]: 1.0}
        split = len(indices) // 2
        left, right = indices[:split], indices[split:]
        var_left, var_right = _cluster_var(cov, left), _cluster_var(cov, right)
        total = var_left + var_right
        alpha = 1.0 - var_left / total if total > 0.0 else 0.5
        w_left, w_right = bisect(left), bisect(right)
        return {i: alpha * w for i, w in w_left.items()} | {
            i: (1.0 - alpha) * w for i, w in w_right.items()
        }

    allocated = bisect(order)
    raw = np.array([allocated[i] for i in range(n)], dtype=float)
    return _normalise_weights(raw, frame.columns)


def turnover_penalized_weights(
    returns: pd.DataFrame,
    prev_weights: pd.Series | None = None,
    risk_aversion: float = 1.0,
    turnover_penalty: float = 0.005,
) -> pd.Series:
    """Long-only mean-variance weights with an L1/L2 penalty on deviation from prev_weights."""
    frame = _clean_returns(returns)
    columns = frame.columns
    n = frame.shape[1]
    if n == 1:
        return _normalise_weights(np.ones(1), columns)
    mu = frame.mean().to_numpy(dtype=float) * PERIODS_PER_YEAR
    cov = frame.cov().to_numpy(dtype=float) * PERIODS_PER_YEAR
    prev: np.ndarray | None = None
    if prev_weights is not None:
        aligned = np.maximum(
            prev_weights.reindex(columns).fillna(0.0).to_numpy(dtype=float), 0.0
        )
        total = float(aligned.sum())
        prev = aligned / total if total > 0.0 else np.full(n, 1.0 / n)
    x0 = prev.copy() if prev is not None else np.full(n, 1.0 / n)

    def objective(w: np.ndarray) -> float:
        value = 0.5 * risk_aversion * float(w @ cov @ w) - float(w @ mu)
        if prev is not None:
            diff = w - prev
            value += turnover_penalty * (
                float(np.abs(diff).sum()) + float(diff @ diff)
            )
        return value

    result = minimize(
        objective,
        x0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=({"type": "eq", "fun": lambda w: float(w.sum()) - 1.0},),
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    return _normalise_weights(result.x, columns)


_ALLOCATORS: dict[str, Callable[[pd.DataFrame], pd.Series]] = {
    "equal": equal_weight,
    "equal_weight": equal_weight,
    "risk_parity": risk_parity_weights,
    "risk_parity_weights": risk_parity_weights,
    "hrp": hrp_weights,
    "hrp_weights": hrp_weights,
    "turnover": turnover_penalized_weights,
    "turnover_penalized": turnover_penalized_weights,
    "turnover_penalized_weights": turnover_penalized_weights,
}


def _to_wide_prices(
    prices_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    columns = set(prices_df.columns)
    if {"date", "ticker"} <= columns and ("adj_close" in columns or "close" in columns):
        price_col = "adj_close" if "adj_close" in columns else "close"
        frame = prices_df.copy()
        frame["date"] = pd.to_datetime(frame["date"])
        wide = frame.pivot_table(
            index="date", columns="ticker", values=price_col, aggfunc="last"
        ).sort_index()
        volume: pd.DataFrame | None = None
        if "volume" in columns:
            volume = frame.pivot_table(
                index="date", columns="ticker", values="volume", aggfunc="last"
            ).sort_index()
        return wide.astype(float), volume.astype(float) if volume is not None else None
    wide = prices_df.astype(float).copy()
    if not isinstance(wide.index, pd.DatetimeIndex):
        wide.index = pd.to_datetime(wide.index)
    return wide.sort_index(), None


def _align_weights(weights: pd.Series, columns: pd.Index) -> np.ndarray:
    series = weights.reindex(columns).fillna(0.0).astype(float).to_numpy()
    return _normalise_weights(series, columns).to_numpy()


def backtest_portfolio(
    prices_df: pd.DataFrame,
    allocator: str | Callable[[pd.DataFrame], pd.Series] = "hrp",
    rebalance_freq: int = 21,
    lookback: int = 63,
    cost_model: CostModel | None = None,
    cost_bps: float = TRANSACTION_COST_BPS,
    slippage_bps: float = SLIPPAGE_BPS,
    periods_per_year: int = PERIODS_PER_YEAR,
) -> PortfolioBacktestResult:
    """Walk-forward multi-asset backtest: rebalance on trailing returns, charge turnover costs."""
    if rebalance_freq <= 0:
        raise ValueError("rebalance_freq must be positive")
    if lookback <= 1:
        raise ValueError("lookback must be greater than 1")
    wide, volume_wide = _to_wide_prices(prices_df)
    if len(wide) < lookback + 2:
        raise ValueError(f"need at least {lookback + 2} price dates, got {len(wide)}")
    model = cost_model or CostModel(cost_bps=cost_bps, slippage_bps=slippage_bps)
    columns = wide.columns
    n_dates, n_assets = len(wide), len(columns)
    returns = wide.pct_change()
    if isinstance(allocator, str):
        name = allocator.lower()
        if name not in _ALLOCATORS:
            raise ValueError(f"unknown allocator {allocator!r}")
        fn = _ALLOCATORS[name]
        penalized = name in {"turnover", "turnover_penalized", "turnover_penalized_weights"}
    else:
        fn = allocator
        penalized = False

    weights = np.zeros((n_dates, n_assets), dtype=float)
    last = np.zeros(n_assets, dtype=float)
    for t in range(n_dates):
        if t >= lookback and (t - lookback) % rebalance_freq == 0:
            window = returns.iloc[t - lookback + 1 : t + 1].fillna(0.0)
            if penalized:
                prev = pd.Series(last, index=columns) if np.any(last) else None
                target = _align_weights(
                    turnover_penalized_weights(window, prev_weights=prev), columns
                )
            else:
                target = _align_weights(fn(window), columns)
            if model.max_turnover is not None:
                delta = target - last
                gross = float(np.abs(delta).sum())
                if gross > model.max_turnover and gross > 0.0:
                    target = np.maximum(last + delta * (model.max_turnover / gross), 0.0)
            last = target
        weights[t] = last

    weights_df = pd.DataFrame(weights, index=wide.index, columns=columns)
    asset_fwd = wide.pct_change().shift(-1).fillna(0.0)
    gross = (weights_df * asset_fwd).sum(axis=1)
    deltas = weights_df.diff().abs()
    deltas.iloc[0] = weights_df.iloc[0].abs()
    turnover = deltas.sum(axis=1)
    rate = (model.cost_bps + model.slippage_bps + model.bid_ask_bps) / 1e4
    cost = turnover * rate
    if model.volume_impact_bps > 0.0 and volume_wide is not None:
        adv = (
            volume_wide.reindex(index=wide.index, columns=columns)
            .astype(float)
            .rolling(VOLUME_ADV_WINDOW, min_periods=1)
            .mean()
        )
        adv = adv.where(adv > 0.0)
        participation = (deltas / adv).clip(lower=0.0, upper=1.0).fillna(0.0)
        impact_rate = model.volume_impact_bps * np.sqrt(participation) / 1e4
        cost = cost + (deltas * impact_rate).sum(axis=1)
    net = (gross - cost).iloc[:-1].rename("net_return")
    weights_out = weights_df.iloc[:-1].copy()
    turnover_out = turnover.iloc[:-1]
    equity = (1.0 + net).cumprod().rename("equity")
    n = len(net)
    total_return = float(equity.iloc[-1] - 1.0) if n else 0.0
    if n == 0:
        cagr = 0.0
    elif total_return > -1.0:
        cagr = float((1.0 + total_return) ** (periods_per_year / n) - 1.0)
    else:
        cagr = -1.0
    mdd = stats.max_drawdown(net)
    active = net[weights_out.sum(axis=1) != 0.0]
    metrics = BacktestMetrics(
        total_return=total_return,
        cagr=cagr,
        sharpe=stats.sharpe_ratio(net, periods_per_year),
        sortino=stats.sortino_ratio(net, periods_per_year=periods_per_year),
        max_drawdown=mdd,
        calmar=float(cagr / abs(mdd)) if mdd < 0.0 else 0.0,
        volatility=float(net.std(ddof=1) * np.sqrt(periods_per_year)) if n > 1 else 0.0,
        win_rate=float((active > 0.0).mean()) if len(active) else 0.0,
        n_trades=int((turnover_out.to_numpy() > 1e-12).sum()),
    )
    return PortfolioBacktestResult(weights_out, net, equity, metrics)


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

    @model_validator(mode="after")
    def _check_windows(self) -> NeutralConfig:
        if not self.mom_skip < self.mom_lookback <= self.min_obs <= self.lookback:
            raise ValueError("require mom_skip < mom_lookback <= min_obs <= lookback")
        if self.reversal_lookback > self.min_obs:
            raise ValueError("require reversal_lookback <= min_obs")
        return self


class NeutralResult(BaseModel):
    target_weights: dict[str, float]
    regime_probs: dict[str, float]
    exposures: dict[str, float]
    gross: float
    net: float
    turnover: float
    ex_ante_vol: float
    turnover_relaxed: bool
    n_obs: int


def blend_cov(covs: np.ndarray, probs: np.ndarray) -> np.ndarray:
    mat = np.asarray(covs, dtype=float)
    p = np.asarray(probs, dtype=float)
    if mat.ndim != 3 or mat.shape[1] != mat.shape[2]:
        raise ValueError("covs must have shape (K, N, N)")
    if p.ndim != 1 or len(p) != mat.shape[0]:
        raise ValueError("probs length must equal K")
    if np.any(p < 0.0) or abs(float(p.sum()) - 1.0) >= 1e-6:
        raise ValueError("probs must be non-negative and sum to 1")
    return nearest_psd(np.tensordot(p, mat, axes=1))


def _zscore(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    s = float(arr.std())
    return np.zeros_like(arr) if s <= 1e-12 else (arr - arr.mean()) / s


def factor_loadings(
    returns: pd.DataFrame,
    cov: np.ndarray,
    sectors: Mapping[str, str],
    mom_lookback: int = 60,
    mom_skip: int = 5,
) -> pd.DataFrame:
    tickers = list(returns.columns)
    missing = [str(t) for t in tickers if t not in sectors]
    if missing:
        raise ValueError(f"missing sector for tickers: {missing}")
    n_assets = len(tickers)
    m = np.ones(n_assets) / n_assets
    denom = float(m @ cov @ m)
    data: dict[str, np.ndarray] = {"market": (cov @ m) / denom}
    for sector in sorted({sectors[t] for t in tickers}):
        data[f"sector:{sector}"] = np.array(
            [1.0 if sectors[t] == sector else 0.0 for t in tickers], dtype=float
        )
    r = returns.to_numpy(dtype=float)
    momentum = np.prod(1.0 + r[-mom_lookback:-mom_skip], axis=0) - 1.0
    data["momentum"] = _zscore(momentum)
    return pd.DataFrame(data, index=pd.Index(tickers))


def _lp_solve(
    c: np.ndarray,
    a_ub: np.ndarray,
    b_ub: np.ndarray,
    a_eq: np.ndarray,
    b_eq: np.ndarray,
    bounds: list[tuple[float | None, float | None]],
) -> OptimizeResult:
    return linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs")


def _max_violation(
    x: np.ndarray,
    a_ub: np.ndarray,
    b_ub: np.ndarray,
    a_eq: np.ndarray,
    n_assets: int,
    max_weight: float,
) -> float:
    if not np.all(np.isfinite(x)):
        return float("inf")
    v = float(np.max(a_ub @ x - b_ub)) if a_ub.size else 0.0
    if a_eq.size:
        v = max(v, float(np.max(np.abs(a_eq @ x))))
    v = max(v, float(np.max(np.abs(x[:n_assets]) - max_weight)))
    v = max(v, float(np.max(-x[n_assets:])))
    return max(v, 0.0)


def _base_rows(
    n_assets: int, prev: np.ndarray | None, max_gross: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p = np.zeros(n_assets) if prev is None else np.asarray(prev, dtype=float)
    if p.shape != (n_assets,):
        raise ValueError("prev must have shape (N,)")
    eye = np.eye(n_assets)
    zeros = np.zeros((n_assets, n_assets))
    rows = [
        np.hstack([eye, -eye, zeros]),
        np.hstack([-eye, -eye, zeros]),
        np.hstack([eye, zeros, -eye]),
        np.hstack([-eye, zeros, -eye]),
    ]
    b_rows = [np.zeros(n_assets), np.zeros(n_assets), p, -p]
    gross_row = np.zeros((1, 3 * n_assets))
    gross_row[0, n_assets : 2 * n_assets] = 1.0
    base_a = np.vstack(rows + [gross_row])
    base_b = np.concatenate(b_rows + [np.array([max_gross])])
    turnover_row = np.zeros((1, 3 * n_assets))
    turnover_row[0, 2 * n_assets :] = 1.0
    return base_a, base_b, turnover_row


def _bounds(
    n_assets: int, max_weight: float
) -> list[tuple[float | None, float | None]]:
    bounds: list[tuple[float | None, float | None]] = []
    bounds.extend([(-max_weight, max_weight)] * n_assets)
    bounds.extend([(0.0, None)] * n_assets)
    bounds.extend([(0.0, None)] * n_assets)
    return bounds


def _lp_start(
    mu: np.ndarray,
    base_a: np.ndarray,
    base_b: np.ndarray,
    turnover_row: np.ndarray,
    a_eq: np.ndarray,
    b_eq: np.ndarray,
    bounds: list[tuple[float | None, float | None]],
    prev: np.ndarray | None,
    max_turnover: float | None,
    relax_turnover: bool,
) -> tuple[OptimizeResult, np.ndarray, np.ndarray]:
    n_assets = len(mu)
    active = prev is not None and max_turnover is not None
    a_ub, b_ub = base_a, base_b
    if active and max_turnover is not None:
        a_ub = np.vstack([base_a, turnover_row])
        b_ub = np.concatenate([base_b, np.array([float(max_turnover)])])
    c_lp = np.concatenate([-np.asarray(mu, dtype=float), np.zeros(2 * n_assets)])
    res = _lp_solve(c_lp, a_ub, b_ub, a_eq, b_eq, bounds)
    if res.status == 2 and active and relax_turnover:
        c_t = np.concatenate([np.zeros(2 * n_assets), np.ones(n_assets)])
        lo = _lp_solve(c_t, base_a, base_b, a_eq, b_eq, bounds)
        if lo.status != 0:
            raise ValueError(f"infeasible constraints: {lo.message}")
        cap = float(lo.fun) + 1e-6
        a_ub = np.vstack([base_a, turnover_row])
        b_ub = np.concatenate([base_b, np.array([cap])])
        res = _lp_solve(c_lp, a_ub, b_ub, a_eq, b_eq, bounds)
    if res.status != 0:
        raise ValueError(f"infeasible constraints: {res.message}")
    return res, a_ub, b_ub


def _slsqp_refine(
    mu: np.ndarray,
    cov: np.ndarray,
    risk_aversion: float,
    res: OptimizeResult,
    a_ub: np.ndarray,
    b_ub: np.ndarray,
    a_eq: np.ndarray,
    b_eq: np.ndarray,
    bounds: list[tuple[float | None, float | None]],
    max_weight: float,
) -> np.ndarray:
    n_assets = len(mu)
    mu_arr = np.asarray(mu, dtype=float)
    cov_arr = np.asarray(cov, dtype=float)
    scale = max(float(np.abs(mu_arr).max()), float(np.mean(np.diag(cov_arr))), 1e-8)

    def objective(x: np.ndarray) -> float:
        w = x[:n_assets]
        return float(
            (0.5 * risk_aversion * float(w @ cov_arr @ w) - float(mu_arr @ w)) / scale
        )

    def gradient(x: np.ndarray) -> np.ndarray:
        g = np.zeros(3 * n_assets)
        g[:n_assets] = (risk_aversion * (cov_arr @ x[:n_assets]) - mu_arr) / scale
        return g

    constraints: list[dict[str, object]] = [{
        "type": "ineq", "fun": lambda x: b_ub - a_ub @ x, "jac": lambda x: -a_ub,
    }]
    if a_eq.shape[0]:
        constraints.append({
            "type": "eq", "fun": lambda x: a_eq @ x - b_eq, "jac": lambda x: a_eq,
        })
    opt = minimize(
        objective,
        res.x,
        jac=gradient,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 500},
    )
    ok = _max_violation(opt.x, a_ub, b_ub, a_eq, n_assets, max_weight) <= SOLVER_TOL
    if ok and objective(opt.x) <= objective(res.x) + 1e-9:
        return opt.x[:n_assets]
    return res.x[:n_assets]


def factor_neutral_weights(
    mu: np.ndarray,
    cov: np.ndarray,
    loadings: np.ndarray,
    prev: np.ndarray | None = None,
    *,
    risk_aversion: float = 1.0,
    max_weight: float = 0.25,
    max_gross: float = 1.0,
    max_turnover: float | None = None,
    relax_turnover: bool = False,
) -> np.ndarray:
    n_assets = len(mu)
    b = np.asarray(loadings, dtype=float)
    if b.ndim != 2 or b.shape[0] != n_assets:
        raise ValueError("loadings must have shape (N, P)")
    b = b[:, np.any(b != 0.0, axis=0)]
    rank = int(np.linalg.matrix_rank(b)) if b.shape[1] else 0
    if rank >= n_assets:
        raise ValueError(f"no degrees of freedom: rank {rank} >= {n_assets}")
    base_a, base_b, turnover_row = _base_rows(n_assets, prev, max_gross)
    a_eq = np.hstack([b.T, np.zeros((b.shape[1], 2 * n_assets))])
    b_eq = np.zeros(b.shape[1])
    bounds = _bounds(n_assets, max_weight)
    res, a_ub, b_ub = _lp_start(
        mu, base_a, base_b, turnover_row, a_eq, b_eq, bounds,
        prev, max_turnover, relax_turnover,
    )
    return _slsqp_refine(
        mu, cov, risk_aversion, res, a_ub, b_ub, a_eq, b_eq, bounds, max_weight
    )


def _prepare_returns(
    returns: pd.DataFrame, cfg: NeutralConfig
) -> tuple[list[str], pd.DataFrame, np.ndarray]:
    cols = sorted(returns.columns)
    if len(cols) < 2:
        raise ValueError("returns must contain at least two assets")
    r = returns[cols].astype(float).iloc[-cfg.lookback :]
    if len(r) < cfg.min_obs:
        raise ValueError(f"need at least {cfg.min_obs} observations, got {len(r)}")
    x = r.to_numpy(dtype=float)
    if not np.all(np.isfinite(x)):
        raise ValueError("returns contain non-finite values")
    if np.any(np.var(x, axis=0) <= 0.0):
        raise ValueError("returns contain a zero-variance column")
    return cols, r, x


def _alpha_score(
    alpha: Mapping[str, float] | None,
    cols: list[str],
    x: np.ndarray,
    cfg: NeutralConfig,
) -> np.ndarray:
    if alpha is not None:
        missing = [str(c) for c in cols if c not in alpha]
        if missing:
            raise ValueError(f"alpha missing tickers: {missing}")
        return np.array([float(alpha[c]) for c in cols])
    return -(np.prod(1.0 + x[-cfg.reversal_lookback :], axis=0) - 1.0)


def _prev_weights(
    prev_weights: Mapping[str, float] | None, cols: list[str]
) -> np.ndarray | None:
    if not prev_weights:
        return None
    for key, value in prev_weights.items():
        w = float(value)
        if not np.isfinite(w):
            raise ValueError("prev_weights contain non-finite values")
        if key not in cols and abs(w) > 1e-12:
            raise ValueError(f"prev_weights contains unknown ticker {key!r}")
    aligned = np.array([float(prev_weights.get(c, 0.0)) for c in cols], dtype=float)
    return aligned if np.any(aligned != 0.0) else None


def regime_neutral_weights(
    returns: pd.DataFrame,
    sectors: Mapping[str, str],
    prev_weights: Mapping[str, float] | None = None,
    config: NeutralConfig | None = None,
    alpha: Mapping[str, float] | None = None,
) -> NeutralResult:
    cfg = config or NeutralConfig()
    cols, r, x = _prepare_returns(returns, cfg)
    probs = regime_probs(x.mean(axis=1), cfg.n_states, cfg.seed)
    _, covs = regime_moments(x, probs.argmax(axis=1), cfg.n_states, min_obs=MIN_REGIME_OBS)
    cov = blend_cov(covs * PERIODS_PER_YEAR, probs[-1])
    b_frame = factor_loadings(r, cov, sectors, cfg.mom_lookback, cfg.mom_skip)
    b = b_frame.to_numpy(dtype=float)
    mu = cfg.ic * _zscore(_alpha_score(alpha, cols, x, cfg)) * np.sqrt(np.diag(cov))
    prev = _prev_weights(prev_weights, cols)
    w = factor_neutral_weights(
        mu, cov, b, prev, risk_aversion=cfg.risk_aversion, max_weight=cfg.max_weight,
        max_gross=cfg.max_gross, max_turnover=cfg.max_turnover,
        relax_turnover=cfg.relax_turnover,
    )
    w = np.round(w, WEIGHT_DECIMALS) + 0.0
    prev_eval = prev if prev is not None else np.zeros(len(cols))
    turnover = float(np.abs(w - prev_eval).sum())
    exposures = {str(name): float(b[:, j] @ w) for j, name in enumerate(b_frame.columns)}
    return NeutralResult(
        target_weights={str(c): float(w[i]) for i, c in enumerate(cols)},
        regime_probs={
            REGIME_NAMES[cfg.n_states][k]: float(probs[-1][k])
            for k in range(cfg.n_states)
        },
        exposures=exposures,
        gross=float(np.abs(w).sum()),
        net=float(w.sum()),
        turnover=turnover,
        ex_ante_vol=float(np.sqrt(max(float(w @ cov @ w), 0.0))),
        turnover_relaxed=(
            prev is not None
            and cfg.max_turnover is not None
            and turnover > cfg.max_turnover + 1e-5
        ),
        n_obs=len(r),
    )


Weights = dict[str, float]
StrategyFn = Callable[[pd.DataFrame, Mapping[str, float]], Weights]


def decide(
    strategy: StrategyFn,
    history: pd.DataFrame,
    current: Mapping[str, float],
) -> Weights:
    columns = set(history.columns)
    clean: dict[str, float] = {}
    for key, value in current.items():
        if key not in columns:
            raise ValueError(f"unknown ticker in current weights: {key!r}")
        weight = float(value)
        if not np.isfinite(weight):
            raise ValueError(f"non-finite current weight for {key!r}")
        if abs(weight) > 1e-12:
            clean[str(key)] = weight
    out = strategy(history.copy(), clean)
    for key, value in out.items():
        if key not in columns:
            raise ValueError(f"unknown ticker in strategy output: {key!r}")
        if not np.isfinite(float(value)):
            raise ValueError(f"non-finite strategy weight for {key!r}")
    return {str(t): float(out.get(t, 0.0)) for t in history.columns}
