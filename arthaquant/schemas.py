from datetime import date, datetime

from pydantic import BaseModel, Field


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
