"""Four deterministic PIT investment-committee agents."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from arch import arch_model
from hmmlearn.hmm import GaussianHMM
from sklearn.linear_model import LogisticRegression

from shastralab.ic.claims import AgentView, Claim, Evidence
from shastralab.ic.evidence import (
    accruals_sql,
    base_rate_sql,
    drawdown_sql,
    growth_sql,
    momentum_sql,
    receivables_sql,
    red_flag_sql,
    regime_conditional_sql,
    sql_evidence,
    vol_percentile_sql,
)
from shastralab.pit.snapshot import Snapshot, bars_tr
from shastralab.quant.regimes import filtered_probs, state_order

AGENT_BULL = "Bull"
AGENT_SHORT = "ForensicShortSeller"
AGENT_REGIME = "RegimeTail"
AGENT_SKEPTIC = "Skeptic"
AGENT_NAMES = (AGENT_BULL, AGENT_SHORT, AGENT_REGIME, AGENT_SKEPTIC)


def _row(snap: Snapshot, sql: str) -> tuple[Evidence, dict[str, Any]]:
    ev = sql_evidence(snap, sql)
    return ev, (ev.result[0] if ev.result else {})


def _num(row: dict[str, Any], key: str) -> float | None:
    value = row.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _model_series(returns: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    if len(returns) < 30:
        return None
    scale = float(np.std(returns)) or 1.0
    obs = ((returns - float(np.mean(returns))) / scale).reshape(-1, 1)
    try:
        model = GaussianHMM(n_components=3, covariance_type="diag", min_covar=1e-6,
                            n_iter=60, random_state=42).fit(obs)
        crisis = filtered_probs(model, state_order(model), obs)[:, 0]
    except ValueError:
        return None
    try:
        fit = arch_model(returns * 100.0, mean="constant", vol="garch", p=1, q=1,
                         dist="normal").fit(disp="off")
        vol = np.asarray(fit.conditional_volatility, dtype=float)
        if len(vol) != len(returns):
            return None
    except (ValueError, RuntimeError, np.linalg.LinAlgError):
        roll = pd.Series(returns).rolling(20, min_periods=5).std().to_numpy(dtype=float)
        vol = np.where(np.isfinite(roll), roll, float(np.nanstd(returns)) or 1e-6)
    return np.asarray(crisis, dtype=float), vol


def _conditional_hit(close: np.ndarray, crisis: np.ndarray, vol: np.ndarray,
                     horizon: int) -> float:
    n = len(crisis)
    if n == 0 or len(close) < 2:
        return 0.5
    cb = np.digitize(crisis, np.quantile(crisis, [1 / 3, 2 / 3]))
    vb = np.digitize(vol, np.quantile(vol, [1 / 3, 2 / 3]))
    cur, pos, total = (int(cb[-1]), int(vb[-1])), 0, 0
    for j in range(n):
        idx = j + 1
        if idx + horizon < len(close) and (int(cb[j]), int(vb[j])) == cur:
            total += 1
            pos += int(close[idx + horizon] > close[idx])
    return float((pos + 1) / (total + 2))


def _add_sql_context(snap: Snapshot, t: str, h: int, ctx: dict[str, Any]) -> None:
    ev, row = _row(snap, red_flag_sql(t))
    ctx["red_flag_hits"], ctx["red_flag_evidence"] = int(row.get("red_flag_hits") or 0), ev
    ev, row = _row(snap, base_rate_sql(t, h))
    ctx["base_rate"], ctx["base_n"], ctx["base_evidence"] = (
        _num(row, "base_rate") or 0.5, int(row.get("n") or 0), ev)
    ev, row = _row(snap, regime_conditional_sql(t, h))
    ctx["regime_hit"], ctx["regime_n"], ctx["regime_evidence"] = (
        _num(row, "hit_rate") or 0.5, int(row.get("n") or 0), ev)
    ev, row = _row(snap, f"SELECT COUNT(*) AS n_fund_rows FROM fund "
                         f"WHERE ticker = '{t.replace(chr(39), chr(39) * 2)}' "
                         "ORDER BY n_fund_rows")
    ctx["fund_count"], ctx["fund_count_evidence"] = int(row.get("n_fund_rows") or 0), ev


def build_context(snap: Snapshot, ticker: str, horizon_days: int = 20) -> dict[str, Any]:
    frame = bars_tr(snap, [ticker]).sort_values("session_date").reset_index(drop=True)
    close = frame["close_tr"].to_numpy(dtype=float) if not frame.empty else np.zeros(0)
    returns = close[1:] / close[:-1] - 1.0 if len(close) > 1 else np.zeros(0)
    fitted = _model_series(returns)
    if fitted is None:
        crisis = np.full(len(returns), 0.5)
        vol = np.full(len(returns), float(np.std(returns)) if len(returns) else 0.0)
    else:
        crisis, vol = fitted
    ctx: dict[str, Any] = {
        "bars": frame, "close": close, "returns": returns,
        "crisis_prob": float(crisis[-1]) if len(crisis) else 0.0,
        "vol_pct": float(np.mean(vol <= vol[-1])) if len(vol) else 0.5,
        "regime_prob": _conditional_hit(close, crisis, vol, int(horizon_days)),
    }
    _add_sql_context(snap, ticker, int(horizon_days), ctx)
    return ctx


def _bull_prob(close: np.ndarray, horizon: int) -> float:
    n, h = len(close), max(1, int(horizon))
    if n < 25 + h:
        if n < 2:
            return 0.5
        z = 3.0 * float(close[-1] / close[max(0, n - 22)] - 1.0)
        return float(np.clip(1.0 / (1.0 + math.exp(-z)), 0.02, 0.98))
    rows, labels = [], []
    for i in range(20, n - h):
        rows.append([float(close[i] / close[max(0, i - 21)] - 1.0),
                     float(close[i] / close[max(0, i - 63)] - 1.0)])
        labels.append(int(close[i + h] > close[i]))
    if len(set(labels)) < 2:
        return 0.5
    model = LogisticRegression(alpha=1.0, max_iter=100, random_state=0)
    model.fit(np.asarray(rows, dtype=float), np.asarray(labels, dtype=int))
    last = np.asarray([[float(close[-1] / close[max(0, n - 22)] - 1.0),
                        float(close[-1] / close[max(0, n - 64)] - 1.0)]])
    return float(np.clip(model.predict_proba(last)[0, 1], 0.02, 0.98))


def agent_bull(snap: Snapshot, ticker: str, ctx: dict[str, Any] | None = None) -> AgentView:
    ctx = ctx or build_context(snap, ticker)
    claims: list[Claim] = []
    ev, row = _row(snap, momentum_sql(ticker))
    mom, trend = _num(row, "momentum_20"), _num(row, "trend_63")
    if mom is not None:
        claims.append(Claim(agent=AGENT_BULL, stance="support", feature="momentum",
                            text=f"Bull: one-month momentum is {mom:.4f}.", evidence=ev))
    if trend is not None:
        claims.append(Claim(agent=AGENT_BULL, stance="support", feature="trend",
                            text=f"Bull: three-month trend is {trend:.4f}.", evidence=ev))
    if ctx["fund_count"] > 0:
        ev2, row2 = _row(snap, growth_sql(ticker))
        growth = _num(row2, "yoy_rev_growth")
        if growth is not None:
            claims.append(Claim(agent=AGENT_BULL, stance="support",
                                feature="revenue_growth", evidence=ev2,
                                text=f"Bull: year-over-year revenue growth is {growth:.4f}."))
        else:
            claims.append(Claim(agent=AGENT_BULL, stance="neutral", feature="fundamentals",
                                text=f"Bull: no comparable PIT revenue history for {ticker}.",
                                evidence=ev2))
    else:
        claims.append(Claim(agent=AGENT_BULL, stance="neutral", feature="fundamentals",
                            text=f"Bull: no PIT fundamentals rows known for {ticker}.",
                            evidence=ctx["fund_count_evidence"]))
    return AgentView(agent=AGENT_BULL, prob_up=_bull_prob(ctx["close"], 20), claims=claims[:5])


def agent_short_seller(snap: Snapshot, ticker: str,
                       ctx: dict[str, Any] | None = None) -> AgentView:
    ctx = ctx or build_context(snap, ticker)
    claims: list[Claim] = []
    features: dict[str, float] = {}
    if ctx["fund_count"] > 0:
        ev, row = _row(snap, accruals_sql(ticker))
        acc = _num(row, "accruals")
        if acc is not None:
            features["accruals"] = float(np.clip(acc, -1.0, 1.0))
            claims.append(Claim(agent=AGENT_SHORT, stance="oppose", feature="accruals",
                                text=f"Forensic: accruals ratio is {acc:.4f}.", evidence=ev))
        ev2, row2 = _row(snap, receivables_sql(ticker))
        gap = _num(row2, "recv_minus_rev_growth")
        if gap is not None:
            features["receivables_growth"] = float(np.clip(gap, -1.0, 1.0))
            claims.append(Claim(agent=AGENT_SHORT, stance="oppose",
                                feature="receivables_growth", evidence=ev2,
                                text=f"Forensic: receivables less revenue growth is {gap:.4f}."))
    evd, rowd = _row(snap, drawdown_sql(ticker))
    dd = _num(rowd, "drawdown_252")
    if dd is not None:
        features["drawdown"] = dd
        claims.append(Claim(agent=AGENT_SHORT, stance="oppose", feature="drawdown",
                            text=f"Forensic: drawdown from the prior one-year high is {dd:.4f}.",
                            evidence=evd))
    hits = int(ctx["red_flag_hits"])
    claims.append(Claim(agent=AGENT_SHORT, stance="oppose", feature="red_flag",
                        text=f"Forensic scan finds {hits} red-flag filing hits.",
                        evidence=ctx["red_flag_evidence"]))
    z = (2.0 * features.get("accruals", 0.0)
         + 1.5 * features.get("receivables_growth", 0.0)
         - min(features.get("drawdown", 0.0), 0.0) + 0.5 * min(hits, 3))
    prob = float(np.clip(1.0 / (1.0 + math.exp(np.clip(z, -510, 510))), 0.02, 0.98))
    return AgentView(agent=AGENT_SHORT, prob_up=prob, claims=claims[:5])


def agent_regime_tail(snap: Snapshot, ticker: str,
                      ctx: dict[str, Any] | None = None) -> AgentView:
    ctx = ctx or build_context(snap, ticker)
    hit, n = float(ctx["regime_hit"]), int(ctx["regime_n"])
    claims = [Claim(agent=AGENT_REGIME, stance="neutral", feature="vol_conditional",
                    evidence=ctx["regime_evidence"],
                    text=f"Regime officer: volatility-tercile hit rate is {hit:.4f} "
                         f"over {n} windows.")]
    ev, row = _row(snap, vol_percentile_sql(ticker))
    pct, nvol = _num(row, "vol_percentile"), row.get("n")
    if pct is not None and isinstance(nvol, (int, float)):
        claims.append(Claim(agent=AGENT_REGIME, stance="neutral", feature="volatility",
                            evidence=ev, text=f"Realized volatility percentile is {pct:.4f} "
                            f"over {int(nvol)} windows."))
    elevated = float(ctx["crisis_prob"]) > 0.5
    claims.append(Claim(agent=AGENT_REGIME, stance="neutral", feature="crisis_regime",
                        evidence=ctx["regime_evidence"],
                        text="Regime officer: HMM crisis probability is "
                             + ("elevated." if elevated else "contained.")))
    return AgentView(agent=AGENT_REGIME, prob_up=float(np.clip(ctx["regime_prob"], 0.02, 0.98)),
                     claims=claims[:5])


def agent_skeptic(snap: Snapshot, ticker: str,
                  ctx: dict[str, Any] | None = None) -> AgentView:
    ctx = ctx or build_context(snap, ticker)
    rate, n = float(ctx["base_rate"]), int(ctx["base_n"])
    claim = Claim(agent=AGENT_SKEPTIC, stance="neutral", feature="base_rate",
                  evidence=ctx["base_evidence"],
                  text=f"Skeptic climatology base rate is {rate:.4f} over {n} windows.")
    return AgentView(agent=AGENT_SKEPTIC, prob_up=float(np.clip(rate, 0.02, 0.98)),
                     claims=[claim])


AGENT_FUNCS = (agent_bull, agent_short_seller, agent_regime_tail, agent_skeptic)
bull, forensic_short_seller = agent_bull, agent_short_seller
regime_tail_officer, quant_skeptic = agent_regime_tail, agent_skeptic


