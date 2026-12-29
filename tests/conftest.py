import os

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch) -> None:
    def blocked(*_: object, **__: object) -> None:
        raise RuntimeError("network disabled in tests; monkeypatch yfinance.download")

    monkeypatch.setattr("yfinance.download", blocked)


def _gbm(
    ticker: str, dates: pd.DatetimeIndex, vol: float, volume: float, seed: int
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, vol, len(dates))))
    return pd.DataFrame({
        "date": dates.date, "ticker": ticker, "open": close * 0.999, "high": close * 1.01,
        "low": close * 0.99, "close": close, "adj_close": close, "volume": volume,
    })


@pytest.fixture
def mixed_prices() -> pd.DataFrame:
    end = pd.Timestamp("2026-12-24")
    biz, cal = pd.bdate_range(end=end, periods=700), pd.date_range(end=end, periods=980)
    return pd.concat([
        _gbm("AAPL", biz, 0.015, 5e7, 1), _gbm("TCS.NS", biz, 0.012, 2e6, 2),
        _gbm("BTC-USD", cal, 0.03, 3e10, 3),
    ], ignore_index=True)
