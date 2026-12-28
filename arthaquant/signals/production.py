from __future__ import annotations

import hashlib
import math
from datetime import date
from typing import cast

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from arthaquant.governance.ledger import AuditLedger
from arthaquant.governance.provenance import Action, DecisionProvenance, record_decision


class ProductionSignalConfig(BaseModel):
    max_abs_position: float = Field(default=1.0, gt=0.0)
    max_data_age_days: int = Field(default=7, ge=0)
    min_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    model_version: str = "v2"
    feature_version: str = "unknown"


def _parse_date(value: date | str | pd.Timestamp) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts.normalize()


def _finite(value: object, default: float = 0.0) -> float:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _action_for(position: float) -> Action:
    if position > 0.0:
        return cast(Action, "BUY")
    if position < 0.0:
        return cast(Action, "SELL")
    return cast(Action, "HOLD")


def generate_production_signals(
    prices_df: pd.DataFrame,
    forecasts_df: pd.DataFrame,
    regimes_df: pd.DataFrame | None = None,
    ledger: AuditLedger | None = None,
    rag_context_hash: str = "",
    config: ProductionSignalConfig | None = None,
    as_of: date | str | None = None,
) -> list[DecisionProvenance]:
    cfg = config or ProductionSignalConfig()
    if forecasts_df is None or forecasts_df.empty:
        return []
    prices = prices_df.copy()
    if not prices.empty and "date" in prices.columns:
        prices["date"] = pd.to_datetime(prices["date"]).dt.tz_localize(None)
    forecasts = forecasts_df.copy()
    if "date" in forecasts.columns:
        forecasts["date"] = pd.to_datetime(forecasts["date"]).dt.tz_localize(None)

    if as_of is not None:
        anchor = _parse_date(as_of)
    elif not prices.empty and "date" in prices.columns:
        anchor = _parse_date(prices["date"].max())
    elif "date" in forecasts.columns and not forecasts.empty:
        anchor = _parse_date(forecasts["date"].max())
    else:
        anchor = _parse_date(date.today())
    anchor_date = anchor.date()

    if "date" in forecasts.columns:
        forecasts = forecasts[forecasts["date"] <= anchor]
    if forecasts.empty:
        return []
    if "model" in forecasts.columns and (forecasts["model"] == "patchtst").any():
        forecasts = forecasts[forecasts["model"] == "patchtst"]
    sort_cols = ["ticker", "date"] if "date" in forecasts.columns else ["ticker"]
    latest_forecasts = forecasts.sort_values(sort_cols, kind="stable").groupby(
        "ticker", sort=True
    ).tail(1)

    price_last: dict[str, pd.Timestamp] = {}
    if not prices.empty and {"ticker", "date"} <= set(prices.columns):
        eligible = prices[prices["date"] <= anchor]
        for ticker, group in eligible.sort_values("date").groupby("ticker"):
            price_last[str(ticker)] = _parse_date(group["date"].iloc[-1])

    regime_by_ticker: dict[str, str] = {}
    if regimes_df is not None and not regimes_df.empty and "ticker" in regimes_df.columns:
        regimes = regimes_df.copy()
        if "date" in regimes.columns:
            regimes["date"] = pd.to_datetime(regimes["date"]).dt.tz_localize(None)
            regimes = regimes[regimes["date"] <= anchor].sort_values("date")
        if "regime_name" in regimes.columns:
            for ticker, group in regimes.groupby("ticker"):
                regime_by_ticker[str(ticker)] = str(group["regime_name"].iloc[-1])
        elif "regime" in regimes.columns:
            for ticker, group in regimes.groupby("ticker"):
                value = group["regime"].iloc[-1]
                regime_by_ticker[str(ticker)] = (
                    "Stress" if value == 0 or str(value).lower() == "stress" else str(value)
                )

    signals: list[DecisionProvenance] = []
    has_confidence = "confidence" in latest_forecasts.columns
    for _, row in latest_forecasts.iterrows():
        ticker = str(row["ticker"])
        pred_return = _finite(row.get("pred_return", 0.0))
        confidence = _finite(row.get("confidence", 0.0)) if has_confidence else abs(pred_return)
        last_price = price_last.get(ticker)
        age_days = int((anchor - last_price).days) if last_price is not None else None
        stale = age_days is None or age_days > cfg.max_data_age_days
        regime = regime_by_ticker.get(ticker)
        is_stress = regime is not None and regime.lower() == "stress"

        rationale_parts: list[str] = [f"pred_return={pred_return:+.4f}"]
        if regime is not None:
            rationale_parts.append(f"regime={regime}")
        if stale:
            position = 0.0
            reason = "no price history" if age_days is None else f"stale data age={age_days}d"
            rationale_parts.append(reason)
        elif confidence < cfg.min_confidence:
            position = 0.0
            rationale_parts.append(
                f"confidence {confidence:.4f} below min_confidence {cfg.min_confidence:.4f}"
            )
        elif pred_return > 0.0:
            position = cfg.max_abs_position
        elif pred_return < 0.0:
            position = -cfg.max_abs_position
        else:
            position = 0.0
            rationale_parts.append("zero forecast return")
        if is_stress and position != 0.0:
            position *= 0.5
            rationale_parts.append("Stress regime dampening 0.5x")
        position = float(np.clip(position, -cfg.max_abs_position, cfg.max_abs_position))
        action = _action_for(position)
        rationale = "; ".join(rationale_parts)
        signal_id = hashlib.sha256(
            (
                f"{ticker}|{anchor_date.isoformat()}|{pred_return:.8f}|"
                f"{cfg.model_version}|{cfg.feature_version}|{rag_context_hash}"
            ).encode()
        ).hexdigest()[:16]
        if ledger is not None:
            signal = record_decision(
                ledger,
                signal_id=signal_id,
                as_of=anchor_date,
                ticker=ticker,
                action=action,
                position=position,
                model_version=cfg.model_version,
                feature_version=cfg.feature_version,
                rag_context_hash=rag_context_hash,
                rationale=rationale,
            )
        else:
            signal = DecisionProvenance(
                signal_id=signal_id,
                as_of=anchor_date,
                ticker=ticker,
                action=action,
                position=position,
                model_version=cfg.model_version,
                feature_version=cfg.feature_version,
                rag_context_hash=rag_context_hash,
                rationale=rationale,
            )
        signals.append(signal)
    return signals
