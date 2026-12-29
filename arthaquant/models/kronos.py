"""Kronos foundation-model benchmark: offline-safe, lazy, and post-cutoff only."""

import functools
import importlib
import sys
from datetime import date
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import torch
from scipy.stats import ttest_rel

from arthaquant.config import (
    HF_HOME,
    KRONOS_CUTOFF,
    KRONOS_MODEL,
    KRONOS_SRC,
    KRONOS_TOKENIZER,
    SEED,
    asset_class,
)
from arthaquant.schemas import QuantileForecast


class KronosUnavailable(RuntimeError):
    pass


def _snapshot_dir(repo: str, revision: str) -> Path:
    return HF_HOME / f"models--{repo.replace('/', '--')}" / "snapshots" / revision


def kronos_available() -> bool:
    if not (KRONOS_SRC / "model" / "__init__.py").is_file():
        return False
    return all(
        _snapshot_dir(repo, revision).is_dir()
        for repo, revision in (KRONOS_MODEL, KRONOS_TOKENIZER)
    )


@functools.cache
def load_predictor(device: str = "cpu") -> Any:
    if not kronos_available():
        raise KronosUnavailable(
            "Kronos source or pinned HF snapshots are missing; run fetch_kronos"
        )
    try:
        if str(KRONOS_SRC) not in sys.path:
            sys.path.insert(0, str(KRONOS_SRC))
        from model import Kronos, KronosPredictor, KronosTokenizer

        tokenizer_repo, tokenizer_revision = KRONOS_TOKENIZER
        model_repo, model_revision = KRONOS_MODEL
        tokenizer = KronosTokenizer.from_pretrained(
            tokenizer_repo,
            revision=tokenizer_revision,
            cache_dir=str(HF_HOME),
            local_files_only=True,
        )
        model = Kronos.from_pretrained(
            model_repo,
            revision=model_revision,
            cache_dir=str(HF_HOME),
            local_files_only=True,
        )
        return KronosPredictor(model, tokenizer, device=device, max_context=512)
    except Exception as exc:
        raise KronosUnavailable(f"failed to load Kronos predictor: {exc}") from exc


def future_timestamps(as_of: date, horizon: int, ticker: str) -> pd.Series:
    start = pd.Timestamp(as_of) + pd.Timedelta(days=1)
    if asset_class(ticker) == "crypto":
        index = pd.date_range(start, periods=horizon, freq="D")
    else:
        index = pd.bdate_range(start, periods=horizon)
    return pd.Series(index)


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
    hist = prices[prices["ticker"] == ticker].copy()
    hist["_dt"] = pd.to_datetime(hist["date"])
    hist = hist[hist["_dt"].dt.date <= as_of].sort_values("_dt").tail(lookback)
    if hist.empty:
        raise ValueError(f"no history for {ticker} on or before {as_of}")

    raw_close = hist["close"].astype(float)
    adj_close = hist["adj_close"].astype(float)
    factor = adj_close / raw_close
    x_df = pd.DataFrame(
        {
            "open": hist["open"].astype(float) * factor,
            "high": hist["high"].astype(float) * factor,
            "low": hist["low"].astype(float) * factor,
            "close": adj_close,
            "volume": hist["volume"].astype(float),
        }
    )
    x_ts = pd.Series(hist["_dt"].to_numpy())
    y_ts = future_timestamps(as_of, horizon, ticker)
    last_adj_close = float(adj_close.iloc[-1])

    if predictor is None:
        predictor = load_predictor()
    torch.manual_seed(seed)
    preds = predictor.predict_batch(
        [x_df] * n_samples,
        [x_ts] * n_samples,
        [y_ts] * n_samples,
        pred_len=horizon,
        T=1.0,
        top_p=0.9,
        sample_count=1,
        verbose=False,
    )
    last_closes = np.array([float(pred["close"].iloc[-1]) for pred in preds], dtype=float)
    returns = np.log(last_closes / last_adj_close)
    q10, q50, q90 = np.quantile(returns, [0.1, 0.5, 0.9])
    return QuantileForecast(
        ticker=ticker,
        as_of=as_of,
        horizon_days=horizon,
        model="kronos",
        pred_return=float(returns.mean()),
        q10=float(q10),
        q50=float(q50),
        q90=float(q90),
        n_samples=n_samples,
    )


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
    if start < KRONOS_CUTOFF:
        raise ValueError(f"start {start} precedes KRONOS_CUTOFF {KRONOS_CUTOFF}")
    columns = [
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
    df = prices[prices["ticker"] == ticker].sort_values("date").reset_index(drop=True)
    if df.empty:
        return pd.DataFrame(columns=columns)
    dates = pd.to_datetime(df["date"]).dt.date
    eligible = np.flatnonzero((dates >= start).to_numpy())
    if len(eligible) == 0:
        return pd.DataFrame(columns=columns)
    adj_close = df["adj_close"].to_numpy(dtype=float)
    rows: list[dict[str, object]] = []
    for i in range(int(eligible[0]), len(df), step):
        if i + horizon >= len(df):
            break
        origin = dates.iloc[i]
        forecast = kronos_forecast(
            df.iloc[: i + 1],
            ticker,
            origin,
            horizon=horizon,
            n_samples=n_samples,
            predictor=predictor,
        )
        rows.append(
            {
                "date": origin,
                "ticker": ticker,
                "model": forecast.model,
                "horizon_days": forecast.horizon_days,
                "pred_return": forecast.pred_return,
                "q10": forecast.q10,
                "q50": forecast.q50,
                "q90": forecast.q90,
                "n_samples": forecast.n_samples,
                "realized_return": float(
                    np.log(adj_close[i + horizon] / adj_close[i])
                ),
            }
        )
    return pd.DataFrame(rows, columns=columns)


def _pinball_loss(y: np.ndarray, q: np.ndarray, tau: float) -> float:
    diff = y - q
    return float(np.mean(np.maximum(tau * diff, (tau - 1.0) * diff)))


def benchmark_table(forecasts: pd.DataFrame, reference: str = "kronos") -> pd.DataFrame:
    columns = [
        "model",
        "n",
        "rmse",
        "mae",
        "dir_acc",
        "ic",
        "coverage_80",
        "pinball",
        "dm_pvalue",
    ]
    if forecasts.empty:
        return pd.DataFrame(columns=columns)

    patch_tst = cast(Any, importlib.import_module("arthaquant.models.patch_tst"))
    keep = ["model", "ticker", "date", "pred_return", "realized_return"]
    keep += [c for c in ("q10", "q50", "q90") if c in forecasts.columns]
    df = forecasts[keep].copy()
    model_keys = {
        str(model): set(zip(group["ticker"], group["date"], strict=False))
        for model, group in df.groupby("model", sort=True)
    }
    common = set.intersection(*model_keys.values()) if model_keys else set()
    if not common:
        return pd.DataFrame(columns=columns)

    ref_se: pd.Series | None = None
    if reference in model_keys:
        ref = df[df["model"] == reference]
        ref_mask = [
            (ticker, dt) in common
            for ticker, dt in zip(ref["ticker"], ref["date"], strict=False)
        ]
        ref = ref.loc[ref_mask]
        ref_se = pd.Series(
            (
                ref["pred_return"].to_numpy(dtype=float)
                - ref["realized_return"].to_numpy(dtype=float)
            )
            ** 2,
            index=pd.MultiIndex.from_arrays([ref["ticker"], ref["date"]]),
        )

    rows: list[dict[str, object]] = []
    for model in sorted(model_keys):
        group = df[df["model"] == model]
        mask = [
            (ticker, dt) in common
            for ticker, dt in zip(group["ticker"], group["date"], strict=False)
        ]
        group = group.loc[mask]
        y_true = group["realized_return"].to_numpy(dtype=float)
        y_pred = group["pred_return"].to_numpy(dtype=float)
        stats = patch_tst.regression_metrics(y_true, y_pred)

        coverage: float | None = None
        pinball: float | None = None
        if "q10" in group.columns and "q90" in group.columns:
            have_q = group["q10"].notna() & group["q90"].notna()
            if bool(have_q.any()):
                valid = group.loc[have_q]
                realized = valid["realized_return"].to_numpy(dtype=float)
                coverage = float(
                    np.mean(
                        (realized >= valid["q10"].to_numpy(dtype=float))
                        & (realized <= valid["q90"].to_numpy(dtype=float))
                    )
                )
                losses = []
                for col, tau in (("q10", 0.1), ("q50", 0.5), ("q90", 0.9)):
                    if col in valid.columns and bool(valid[col].notna().any()):
                        q_mask = valid[col].notna()
                        losses.append(
                            _pinball_loss(
                                valid.loc[q_mask, "realized_return"].to_numpy(dtype=float),
                                valid.loc[q_mask, col].to_numpy(dtype=float),
                                tau,
                            )
                        )
                pinball = float(np.mean(losses)) if losses else None

        dm_pvalue: float | None
        if model == reference:
            dm_pvalue = 1.0
        elif ref_se is None:
            dm_pvalue = float("nan")
        else:
            se = pd.Series(
                (y_pred - y_true) ** 2,
                index=pd.MultiIndex.from_arrays([group["ticker"], group["date"]]),
            )
            ref_aligned = ref_se.reindex(se.index)
            valid_dm = ref_aligned.notna().to_numpy() & ~np.isnan(se.to_numpy(dtype=float))
            if int(valid_dm.sum()) >= 2:
                test = ttest_rel(
                    se.to_numpy(dtype=float)[valid_dm],
                    ref_aligned.to_numpy(dtype=float)[valid_dm],
                )
                p_value = float(test.pvalue)
            else:
                p_value = float("nan")
            if not np.isfinite(p_value):
                diff = (
                    se.to_numpy(dtype=float)[valid_dm]
                    - ref_aligned.to_numpy(dtype=float)[valid_dm]
                )
                p_value = 0.0 if len(diff) and float(np.mean(diff)) != 0.0 else 1.0
            dm_pvalue = p_value

        rows.append(
            {
                "model": model,
                "n": int(len(group)),
                **stats,
                "coverage_80": coverage,
                "pinball": pinball,
                "dm_pvalue": dm_pvalue,
            }
        )
    return pd.DataFrame(rows, columns=columns)
