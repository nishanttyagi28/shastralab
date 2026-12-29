from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import pytest

from arthaquant.config import KRONOS_CUTOFF
from arthaquant.models import kronos
from arthaquant.models.kronos import (
    KronosUnavailable,
    benchmark_table,
    future_timestamps,
    kronos_available,
    kronos_forecast,
    kronos_walk_forward,
    load_predictor,
)


class FakePredictor:
    """Deterministic stand-in matching KronosPredictor.predict_batch."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.calls: list[dict[str, Any]] = []

    def predict_batch(
        self,
        df_list: list[pd.DataFrame],
        x_timestamp_list: list[pd.Series],
        y_timestamp_list: list[pd.Series],
        pred_len: int,
        T: float = 1.0,
        top_k: int = 0,
        top_p: float = 0.9,
        sample_count: int = 1,
        verbose: bool = False,
    ) -> list[pd.DataFrame]:
        self.calls.append(
            {
                "df_list": [frame.copy() for frame in df_list],
                "x_timestamp_list": [pd.to_datetime(ts).copy() for ts in x_timestamp_list],
                "y_timestamp_list": [pd.to_datetime(ts).copy() for ts in y_timestamp_list],
                "pred_len": pred_len,
                "T": T,
                "top_p": top_p,
                "sample_count": sample_count,
                "verbose": verbose,
            }
        )
        draws = self.rng.normal(0.0, 0.02, (len(df_list), pred_len)).cumsum(axis=1)
        out = []
        for frame, y_ts, path in zip(df_list, y_timestamp_list, draws, strict=True):
            last = float(frame["close"].iloc[-1])
            close = last * np.exp(path)
            volume = float(frame["volume"].iloc[-1])
            out.append(
                pd.DataFrame(
                    {
                        "open": close,
                        "high": close * 1.01,
                        "low": close * 0.99,
                        "close": close,
                        "volume": volume,
                        "amount": close * volume,
                    },
                    index=pd.DatetimeIndex(y_ts),
                )
            )
        return out


def _prices(
    ticker: str = "AAPL",
    *,
    start: str = "2025-01-02",
    periods: int = 30,
    freq: str = "B",
    adj_factor: float = 1.0,
    seed: int = 7,
) -> pd.DataFrame:
    dates = pd.date_range(start=start, periods=periods, freq=freq)
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, periods)))
    return pd.DataFrame(
        {
            "date": dates.date,
            "ticker": ticker,
            "open": close * 0.999,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "adj_close": close * adj_factor,
            "volume": 1_000_000.0,
        }
    )


def test_predict_batch_uses_n_copies_with_sample_count_one() -> None:
    prices = _prices()
    as_of = prices["date"].iloc[20]
    fake = FakePredictor(seed=1)
    forecast = kronos_forecast(
        prices, "AAPL", as_of, horizon=5, n_samples=32, predictor=fake
    )
    assert len(fake.calls) == 1
    call = fake.calls[0]
    assert len(call["df_list"]) == 32
    assert call["pred_len"] == 5
    assert call["sample_count"] == 1
    assert forecast.n_samples == 32
    assert forecast.model == "kronos"
    assert forecast.q10 <= forecast.q50 <= forecast.q90


def test_no_lookahead_after_as_of() -> None:
    prices = _prices(periods=30)
    as_of = prices["date"].iloc[15]
    fake_first = FakePredictor(seed=2)
    first = kronos_forecast(prices, "AAPL", as_of, predictor=fake_first)
    mutated = prices.copy()
    future_mask = mutated["date"] > as_of
    mutated.loc[future_mask, ["open", "high", "low", "close", "adj_close"]] *= 5.0
    fake_second = FakePredictor(seed=2)
    second = kronos_forecast(mutated, "AAPL", as_of, predictor=fake_second)

    assert first.model_dump() == second.model_dump()
    used_ts = fake_first.calls[0]["x_timestamp_list"][0]
    assert used_ts.max() <= pd.Timestamp(as_of)


def test_forecast_inputs_use_adjusted_ohlc() -> None:
    prices = _prices(periods=25, adj_factor=0.5)
    as_of = prices["date"].iloc[-1]
    fake = FakePredictor(seed=3)
    kronos_forecast(prices, "AAPL", as_of, predictor=fake)
    sent = fake.calls[0]["df_list"][0]
    expected_adj = prices.sort_values("date")["adj_close"].to_numpy(dtype=float)
    assert np.allclose(sent["close"].to_numpy(dtype=float), expected_adj)
    assert np.allclose(sent["open"].to_numpy(dtype=float), prices["open"].to_numpy() * 0.5)


def test_future_timestamps_equity_vs_crypto() -> None:
    as_of = date(2025, 9, 12)  # Friday
    equity = pd.to_datetime(future_timestamps(as_of, 5, "AAPL"))
    crypto = pd.to_datetime(future_timestamps(as_of, 5, "BTC-USD"))
    assert len(equity) == 5 and (equity > pd.Timestamp(as_of)).all()
    assert (equity.dt.day_of_week < 5).all()
    assert equity.iloc[0] == pd.Timestamp("2025-09-15")
    assert len(crypto) == 5 and (crypto > pd.Timestamp(as_of)).all()
    assert (crypto.dt.day_of_week >= 5).any()
    assert (crypto.diff().dropna() == pd.Timedelta(days=1)).all()


def test_forecast_deterministic_for_same_seed() -> None:
    prices = _prices(periods=30)
    as_of = prices["date"].iloc[20]
    first = kronos_forecast(
        prices, "AAPL", as_of, n_samples=16, seed=42, predictor=FakePredictor(seed=5)
    )
    second = kronos_forecast(
        prices, "AAPL", as_of, n_samples=16, seed=42, predictor=FakePredictor(seed=5)
    )
    assert first == second


def test_walk_forward_cutoff_guard_and_spacing(mixed_prices: pd.DataFrame) -> None:
    with pytest.raises(ValueError):
        kronos_walk_forward(
            mixed_prices,
            "BTC-USD",
            start=date(2025, 1, 1),
            predictor=FakePredictor(seed=6),
        )
    out = kronos_walk_forward(
        mixed_prices,
        "BTC-USD",
        horizon=5,
        n_samples=4,
        step=5,
        predictor=FakePredictor(seed=6),
    )
    assert list(out.columns) == [
        "date",
        "ticker",
        "model",
        "horizon_days",
        "pred_return",
        "q10",
        "q50",
        "q90",
        "n_samples",
        "realized_return",
    ]
    assert not out.empty
    dates = pd.to_datetime(out["date"])
    assert (dates.dt.date >= KRONOS_CUTOFF).all()
    assert (dates.diff().dropna() == pd.Timedelta(days=5)).all()


def test_benchmark_table_intersection_coverage_and_dm() -> None:
    dates = list(pd.date_range("2026-01-05", periods=10, freq="B").date)
    realized = np.array(
        [0.01, 0.02, 0.03, 0.04, 0.05, -0.01, -0.02, -0.03, -0.04, -0.05]
    )
    kronos_pred = realized * 0.8
    q10 = realized - 0.01
    q90 = realized + 0.01
    q10[0] = realized[0] + 0.001  # below q10 -> uncovered
    q90[1] = realized[1] - 0.001  # above q90 -> uncovered
    kronos_rows = pd.DataFrame(
        {
            "model": "kronos",
            "ticker": "AAPL",
            "date": dates,
            "pred_return": kronos_pred,
            "realized_return": realized,
            "q10": q10,
            "q90": q90,
        }
    )
    patch_dates = dates + [date(2026, 1, 19)]
    patch_rows = pd.DataFrame(
        {
            "model": "patchtst",
            "ticker": "AAPL",
            "date": patch_dates,
            "pred_return": list(realized * 0.5) + [0.9],
            "realized_return": list(realized) + [0.9],
            "q10": np.nan,
            "q90": np.nan,
        }
    )
    table = benchmark_table(pd.concat([kronos_rows, patch_rows], ignore_index=True))
    indexed = table.set_index("model")
    assert indexed.loc["kronos", "n"] == 10
    assert indexed.loc["patchtst", "n"] == 10
    assert indexed.loc["kronos", "coverage_80"] == pytest.approx(0.8)
    assert pd.notna(indexed.loc["kronos", "pinball"])
    assert pd.isna(indexed.loc["patchtst", "coverage_80"])
    assert pd.isna(indexed.loc["patchtst", "pinball"])
    assert table["dm_pvalue"].notna().all()
    assert np.isfinite(table["dm_pvalue"].to_numpy(dtype=float)).all()
    assert indexed.loc["kronos", "dm_pvalue"] == 1.0


def test_unavailable_without_source(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    load_predictor.cache_clear()
    monkeypatch.setattr(kronos, "KRONOS_SRC", tmp_path)
    assert kronos_available() is False
    with pytest.raises(KronosUnavailable):
        load_predictor()
    load_predictor.cache_clear()


@pytest.mark.skipif(not kronos_available(), reason="Kronos model cache not present")
def test_real_kronos_smoke(mixed_prices: pd.DataFrame) -> None:
    forecast = kronos_forecast(
        mixed_prices,
        "BTC-USD",
        date(2025, 12, 1),
        horizon=5,
        n_samples=8,
    )
    assert forecast.model == "kronos"
    assert forecast.q10 <= forecast.q50 <= forecast.q90
