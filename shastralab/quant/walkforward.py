"""Walk-forward purged cross-validation with embargo."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from shastralab.quant import stats
from shastralab.quant.backtest import PERIODS_PER_YEAR
from shastralab.quant.cpcv import _as_returns_frame, _pbo


@dataclass(frozen=True)
class WalkForwardResult:
    is_sharpe: pd.DataFrame
    oos_sharpe: pd.DataFrame
    selected: list[str]
    oos_returns: pd.Series
    pbo: float


def _splits(
    blocks: list[np.ndarray],
    n_splits: int,
    purge: int,
    embargo: int,
    max_train_size: int | None,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    for k in range(1, n_splits + 1):
        test = blocks[k]
        stop = int(test[0]) - purge - embargo
        start = 0 if max_train_size is None else max(0, stop - max_train_size)
        yield np.arange(start, stop, dtype=int), test


def walk_forward_splits(
    n_samples: int,
    n_splits: int = 5,
    purge: int = 5,
    embargo: int = 5,
    max_train_size: int | None = None,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    if n_splits < 1:
        raise ValueError("n_splits must be at least 1")
    if purge < 0 or embargo < 0:
        raise ValueError("purge and embargo must be non-negative")
    if max_train_size is not None and max_train_size < 1:
        raise ValueError("max_train_size must be at least 1")
    if n_samples < n_splits + 1:
        raise ValueError("n_samples must be at least n_splits + 1")
    blocks = list(np.array_split(np.arange(n_samples, dtype=int), n_splits + 1))
    first_stop = int(blocks[1][0]) - purge - embargo
    first_start = (
        0 if max_train_size is None else max(0, first_stop - max_train_size)
    )
    if first_stop - first_start < 2:
        raise ValueError("first fold must have at least 2 training samples")
    return _splits(blocks, n_splits, purge, embargo, max_train_size)


def walk_forward_evaluate(
    returns: pd.DataFrame | Mapping[str, pd.Series] | pd.Series,
    n_splits: int = 5,
    purge: int = 5,
    embargo: int = 5,
    max_train_size: int | None = None,
    periods_per_year: int = PERIODS_PER_YEAR,
) -> WalkForwardResult:
    frame = _as_returns_frame(returns)
    splits = walk_forward_splits(
        len(frame), n_splits, purge, embargo, max_train_size
    )
    columns = list(frame.columns)
    is_rows: list[dict[object, float]] = []
    oos_rows: list[dict[object, float]] = []
    selected: list[str] = []
    pieces: list[pd.Series] = []
    for train_idx, test_idx in splits:
        train = frame.iloc[train_idx]
        test = frame.iloc[test_idx]
        is_row = {
            col: stats.sharpe_ratio(train[col].to_numpy(dtype=float), periods_per_year)
            for col in columns
        }
        oos_row = {
            col: stats.sharpe_ratio(test[col].to_numpy(dtype=float), periods_per_year)
            for col in columns
        }
        is_rows.append(is_row)
        oos_rows.append(oos_row)
        values = [is_row[col] for col in columns]
        best_pos = int(np.argmax(values))
        selected.append(str(columns[best_pos]))
        pieces.append(test.iloc[:, best_pos])
    is_sharpe = pd.DataFrame(is_rows, columns=frame.columns)
    oos_sharpe = pd.DataFrame(oos_rows, columns=frame.columns)
    oos_returns = (
        pd.concat(pieces).astype(float).rename("oos_return")
        if pieces
        else pd.Series(dtype=float, name="oos_return")
    )
    return WalkForwardResult(
        is_sharpe=is_sharpe,
        oos_sharpe=oos_sharpe,
        selected=selected,
        oos_returns=oos_returns,
        pbo=_pbo(is_sharpe, oos_sharpe),
    )
