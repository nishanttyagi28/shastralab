import functools
from datetime import date
from typing import Any

import pandas as pd

from arthaquant.config import KRONOS_CUTOFF, SEED
from arthaquant.schemas import QuantileForecast


class KronosUnavailable(RuntimeError):
    pass


def kronos_available() -> bool:
    raise NotImplementedError


@functools.cache
def load_predictor(device: str = "cpu") -> Any:
    raise NotImplementedError


def future_timestamps(as_of: date, horizon: int, ticker: str) -> pd.Series:
    raise NotImplementedError


def kronos_forecast(
    prices: pd.DataFrame,
    ticker: str,
    as_of: date,
    *,
    horizon: int = 5,
    n_samples: int = 64,
    lookback: int = 400,
    seed: int = SEED,
    predictor: Any | None = None,
) -> QuantileForecast:
    raise NotImplementedError


def kronos_walk_forward(
    prices: pd.DataFrame,
    ticker: str,
    *,
    horizon: int = 5,
    n_samples: int = 64,
    step: int = 5,
    start: date = KRONOS_CUTOFF,
    predictor: Any | None = None,
) -> pd.DataFrame:
    raise NotImplementedError


def benchmark_table(forecasts: pd.DataFrame, reference: str = "kronos") -> pd.DataFrame:
    raise NotImplementedError
