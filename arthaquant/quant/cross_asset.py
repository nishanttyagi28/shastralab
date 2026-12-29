from typing import Literal

import numpy as np
import pandas as pd

CORR_COLUMNS = ["date", "ticker_a", "ticker_b", "corr"]


def align_returns(prices: pd.DataFrame, freq: Literal["D", "W-FRI"] = "W-FRI") -> pd.DataFrame:
    if freq not in ("D", "W-FRI"):
        raise ValueError(f"unsupported freq {freq!r}")
    frame = prices[["date", "ticker", "adj_close"]].copy()
    frame["date"] = pd.to_datetime(frame["date"])
    wide = (
        frame.pivot_table(index="date", columns="ticker", values="adj_close", aggfunc="last")
        .sort_index()
    )
    if freq == "D":
        wide = wide.dropna(how="any")
    else:
        wide = wide.resample(freq).last()
    return np.log(wide).diff().iloc[1:].dropna(how="any")


def rolling_correlation(returns: pd.DataFrame, window: int) -> pd.DataFrame:
    columns = sorted(returns.columns)
    frames: list[pd.DataFrame] = []
    for i, ticker_a in enumerate(columns):
        for ticker_b in columns[i + 1 :]:
            corr = returns[ticker_a].rolling(window, min_periods=window).corr(returns[ticker_b])
            corr = corr.dropna()
            if corr.empty:
                continue
            frames.append(
                pd.DataFrame(
                    {
                        "date": corr.index,
                        "ticker_a": ticker_a,
                        "ticker_b": ticker_b,
                        "corr": corr.to_numpy(),
                    }
                )
            )
    if not frames:
        return pd.DataFrame(columns=CORR_COLUMNS)
    return pd.concat(frames, ignore_index=True)
