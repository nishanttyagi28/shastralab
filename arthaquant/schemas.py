from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class OHLCVBar(BaseModel):
    date: date
    ticker: str
    open: float
    high: float
    low: float
    close: float
    adj_close: float
    volume: float


class RegimeSignal(BaseModel):
    date: date
    ticker: str
    regime: int
    regime_name: str
    probability: float


class VolSignal(BaseModel):
    date: date
    ticker: str
    sigma_annual: float
    horizon_days: int = 1


class TransformerForecast(BaseModel):
    ticker: str
    as_of: date
    horizon_days: int
    pred_return: float


class FilingChunk(BaseModel):
    chunk_id: str
    ticker: str
    period: str
    source: str
    section: str
    url: str
    text: str


class Citation(BaseModel):
    chunk_id: str
    ticker: str
    source: str
    url: str
    score: float = Field(ge=0.0)


class AgentEvalScore(BaseModel):
    case_id: str
    grounded: bool
    faithfulness: float = Field(ge=0.0, le=1.0)
    citation_precision: float = Field(ge=0.0, le=1.0)
    answer_relevance: float = Field(ge=0.0, le=1.0)


class AuditEvent(BaseModel):
    seq: int
    timestamp: datetime
    actor: str
    action: str
    payload: dict[str, object]
    prev_hash: str
    hash: str


class BacktestMetrics(BaseModel):
    total_return: float
    cagr: float
    sharpe: float
    sortino: float
    max_drawdown: float
    calmar: float
    volatility: float
    win_rate: float
    n_trades: int


AssetClass = Literal["equity", "crypto"]


class QuantileForecast(BaseModel):
    ticker: str
    as_of: date
    horizon_days: int
    model: str
    pred_return: float  # mean of sampled/quantile 5d log return
    q10: float
    q50: float
    q90: float
    n_samples: int | None = None

    @model_validator(mode="after")
    def _ordered(self) -> "QuantileForecast":
        if not self.q10 <= self.q50 <= self.q90:
            raise ValueError("quantiles not ordered")
        return self


class ExperimentRun(BaseModel):
    run_id: str
    created_at: datetime
    kind: str
    git_sha: str | None
    data_sha256: str
    feature_version: str
    params: dict[str, object]
    metrics: dict[str, float | None]
    ledger_hash: str | None
