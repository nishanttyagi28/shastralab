"""Combinatorial Purged Cross-Validation (Lopez de Prado) and multiple-testing comparison."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats as sps

from shastralab.quant import stats

PERIODS_PER_YEAR = 252


def cpcv_splits(
    n_samples: int,
    n_groups: int = 6,
    k_test_groups: int = 2,
    purge: int = 5,
    embargo: int = 5,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (train_idx, test_idx) for every combination of `k_test_groups` test groups.

    Training samples within `purge` of either side of a test group, and within `embargo`
    after it, are removed to avoid leakage from overlapping labels.
    """
    if n_groups < 2 or not 0 < k_test_groups < n_groups:
        raise ValueError("need n_groups >= 2 and 1 <= k_test_groups < n_groups")
    if purge < 0 or embargo < 0:
        raise ValueError("purge and embargo must be non-negative")
    if n_samples < n_groups:
        raise ValueError("n_samples must be at least n_groups")
    groups = np.array_split(np.arange(n_samples, dtype=int), n_groups)
    right_gap = max(purge, embargo)
    for test_groups in combinations(range(n_groups), k_test_groups):
        test = np.concatenate([groups[g] for g in test_groups])
        keep = np.ones(n_samples, dtype=bool)
        keep[test] = False
        for g in test_groups:
            segment = groups[g]
            start, stop = int(segment[0]), int(segment[-1]) + 1
            keep[max(0, start - purge) : start] = False
            keep[stop : min(n_samples, stop + right_gap)] = False
        yield np.flatnonzero(keep), test


@dataclass(frozen=True)
class CPCVResult:
    is_sharpe: pd.DataFrame
    oos_sharpe: pd.DataFrame
    pbo: float

    @property
    def n_splits(self) -> int:
        return len(self.oos_sharpe)

    @property
    def oos_sharpe_distribution(self) -> pd.DataFrame:
        return self.oos_sharpe

    @property
    def strategies(self) -> tuple[str, ...]:
        return tuple(str(c) for c in self.oos_sharpe.columns)


def _as_returns_frame(
    returns_matrix_or_strategies: pd.DataFrame | Mapping[str, pd.Series] | pd.Series,
) -> pd.DataFrame:
    if isinstance(returns_matrix_or_strategies, pd.DataFrame):
        frame = returns_matrix_or_strategies.astype(float)
    elif isinstance(returns_matrix_or_strategies, pd.Series):
        name = str(returns_matrix_or_strategies.name or "strategy")
        frame = returns_matrix_or_strategies.astype(float).to_frame(name=name)
    else:
        if not returns_matrix_or_strategies:
            raise ValueError("at least one strategy is required")
        frame = pd.concat(
            {str(name): s.astype(float) for name, s in returns_matrix_or_strategies.items()},
            axis=1,
        )
    if frame.shape[1] == 0 or frame.shape[0] == 0:
        raise ValueError("returns matrix must not be empty")
    return frame.fillna(0.0)


def _pbo(is_sharpe: pd.DataFrame, oos_sharpe: pd.DataFrame) -> float:
    """Fraction of splits where the best in-sample strategy ranks below median out-of-sample."""
    n_strategies = is_sharpe.shape[1]
    if n_strategies < 2 or len(oos_sharpe) == 0:
        return 0.0
    median_rank = (n_strategies + 1.0) / 2.0
    overfit = 0
    for k in range(len(oos_sharpe)):
        best = int(np.argmax(is_sharpe.iloc[k].to_numpy(dtype=float)))
        ranks = sps.rankdata(oos_sharpe.iloc[k].to_numpy(dtype=float), method="average")
        if float(ranks[best]) < median_rank:
            overfit += 1
    return float(overfit / len(oos_sharpe))


def cpcv_evaluate(
    returns_matrix_or_strategies: pd.DataFrame | Mapping[str, pd.Series] | pd.Series,
    n_groups: int = 6,
    k_test_groups: int = 2,
    purge: int = 5,
    embargo: int = 5,
    periods_per_year: int = PERIODS_PER_YEAR,
) -> CPCVResult:
    """IS/OOS Sharpe across all combinatorial splits and Probability of Backtest Overfitting."""
    frame = _as_returns_frame(returns_matrix_or_strategies)
    columns = frame.columns
    is_rows: list[dict[object, float]] = []
    oos_rows: list[dict[object, float]] = []
    for train_idx, test_idx in cpcv_splits(
        len(frame), n_groups, k_test_groups, purge, embargo
    ):
        train = frame.iloc[train_idx]
        test = frame.iloc[test_idx]
        is_rows.append(
            {
                col: stats.sharpe_ratio(train[col].to_numpy(dtype=float), periods_per_year)
                for col in columns
            }
        )
        oos_rows.append(
            {
                col: stats.sharpe_ratio(test[col].to_numpy(dtype=float), periods_per_year)
                for col in columns
            }
        )
    is_sharpe = pd.DataFrame(is_rows, columns=columns)
    oos_sharpe = pd.DataFrame(oos_rows, columns=columns)
    return CPCVResult(
        is_sharpe=is_sharpe,
        oos_sharpe=oos_sharpe,
        pbo=_pbo(is_sharpe, oos_sharpe),
    )


def holm_bonferroni(p_values: np.ndarray | pd.Series | list[float]) -> np.ndarray:
    """Holm-Bonferroni step-down adjusted p-values (FWER control)."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return p
    order = np.argsort(p, kind="stable")
    scaled = (m - np.arange(m)) * p[order]
    adjusted = np.minimum(np.maximum.accumulate(scaled), 1.0)
    out = np.empty(m, dtype=float)
    out[order] = adjusted
    return out


def benjamini_hochberg(p_values: np.ndarray | pd.Series | list[float]) -> np.ndarray:
    """Benjamini-Hochberg step-up adjusted p-values (FDR control)."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return p
    order = np.argsort(p, kind="stable")
    ranks = np.arange(1, m + 1, dtype=float)
    scaled = p[order] * m / ranks
    adjusted = np.minimum(np.minimum.accumulate(scaled[::-1])[::-1], 1.0)
    out = np.empty(m, dtype=float)
    out[order] = adjusted
    return out


@dataclass(frozen=True)
class StrategyComparison:
    records: list[dict[str, object]]
    pbo: float
    cpcv: CPCVResult

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.records)

    @property
    def table(self) -> pd.DataFrame:
        return self.to_dataframe()


def compare_strategies(
    returns_by_name: Mapping[str, pd.Series],
    n_groups: int = 6,
    k_test_groups: int = 2,
    purge: int = 5,
    embargo: int = 5,
    periods_per_year: int = PERIODS_PER_YEAR,
) -> StrategyComparison:
    """Performance, DSR, CPCV PBO and Holm/BH adjusted p-values for a strategy set."""
    if not returns_by_name:
        raise ValueError("returns_by_name must not be empty")
    names = list(returns_by_name)
    frame = _as_returns_frame(returns_by_name)[names]
    result = cpcv_evaluate(
        frame, n_groups, k_test_groups, purge, embargo, periods_per_year
    )
    n_trials = len(names)
    records: list[dict[str, object]] = []
    raw_p: list[float] = []
    for name in names:
        series = frame[name]
        n = len(series)
        n_obs = int(series.count())
        equity_end = float(np.prod(1.0 + series.to_numpy(dtype=float)))
        total_return = equity_end - 1.0
        if n == 0:
            cagr = 0.0
        elif total_return > -1.0:
            cagr = float(equity_end ** (periods_per_year / n) - 1.0)
        else:
            cagr = -1.0
        if n_obs > 2 and float(series.std(ddof=1)) > 0.0:
            t_stat = stats.newey_west_tstat(series)
        else:
            t_stat = 0.0
        if np.isfinite(t_stat):
            p_value = float(2.0 * sps.norm.sf(abs(t_stat)))
        else:
            p_value = 1.0
        raw_p.append(p_value)
        records.append(
            {
                "strategy": name,
                "sharpe": stats.sharpe_ratio(series, periods_per_year),
                "cagr": cagr,
                "max_drawdown": stats.max_drawdown(series),
                "deflated_sharpe": stats.deflated_sharpe_ratio(
                    series, n_trials=n_trials, periods_per_year=periods_per_year
                ),
                "pbo": result.pbo,
                "t_stat": t_stat,
                "p_value": p_value,
                "n_obs": n_obs,
                "oos_sharpe_mean": float(result.oos_sharpe[name].mean()),
                "oos_sharpe_std": float(result.oos_sharpe[name].std(ddof=1))
                if result.n_splits > 1
                else 0.0,
            }
        )
    adjusted_holm = holm_bonferroni(raw_p)
    adjusted_bh = benjamini_hochberg(raw_p)
    for i, record in enumerate(records):
        record["p_value_holm"] = float(adjusted_holm[i])
        record["p_value_bh"] = float(adjusted_bh[i])
    return StrategyComparison(records=records, pbo=result.pbo, cpcv=result)
