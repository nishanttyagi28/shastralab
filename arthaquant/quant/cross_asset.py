from typing import Literal

import pandas as pd


def align_returns(prices: pd.DataFrame, freq: Literal["D", "W-FRI"] = "W-FRI") -> pd.DataFrame:
    raise NotImplementedError


def rolling_correlation(returns: pd.DataFrame, window: int) -> pd.DataFrame:
    raise NotImplementedError
