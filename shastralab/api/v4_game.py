"""v4 War-Game and Contagion Radar REST endpoints."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Annotated, Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from shastralab.api.v4_common import DEFAULT_AS_OF, DEFAULT_BOOK, utc
from shastralab.contagion import align, spillover
from shastralab.pit import snapshot
from shastralab.wargame import hedge, liquidity, montecarlo, reverse, scenarios

router = APIRouter()
HEDGE_TICKERS = ("^NSEI", "SPY", "TLT", "GLD")
DEFAULT_CONTAGION = ("^NSEI", "^GSPC", "BTC-USD")


class WargameRequest(BaseModel):
    weights: dict[str, float] = Field(default_factory=dict)
    scenarios: list[str] | None = None
    aum: float = 1e7
    horizon: int = 10
    n_paths: int = 1000
    seed: int = 42
    loss: float = 0.15
    alpha: float = 0.95
    budget: float = 0.002
    as_of: datetime | None = None


def _book(snap: snapshot.Snapshot, weights: dict[str, float]) -> pd.Series:
    if weights:
        series = pd.Series({str(k): float(v) for k, v in weights.items()}, dtype=float)
        total = float(series.sum())
        if not np.isfinite(total) or abs(total) < 1e-9:
            raise ValueError("weights must sum to a non-zero finite value")
        return series / total
    bars = snapshot.bars_tr(snap, list(DEFAULT_BOOK))
    names = list(dict.fromkeys(str(t) for t in bars["ticker"]))
    if not names:
        all_bars = snapshot.bars_tr(snap)
        names = list(dict.fromkeys(str(t) for t in all_bars["ticker"]))[:3]
    if not names:
        raise ValueError("no bars in snapshot")
    return pd.Series(1.0 / len(names), index=names, dtype=float)


def _killer_state(
    model: montecarlo.RegimeModel, state: int, w: np.ndarray,
    tickers: list[str], loss: float,
) -> dict[str, Any]:
    shock = reverse.killer_shock(model.mus[state], model.covs[state], w, loss)
    prob, one_in_n = reverse.student_tails(shock.distance, model.nu)
    order = np.argsort(w * shock.shock)
    vector = [
        {"ticker": tickers[i], "shock": float(shock.shock[i]),
         "contribution": float(w[i] * shock.shock[i])}
        for i in order
    ]
    return {
        "distance": float(shock.distance), "tail_prob": float(prob),
        "one_in_n": float(one_in_n), "vector": vector,
        "top": reverse.top_contributors(shock.shock, w, tickers, k=5),
    }


def killer_for(
    snap: snapshot.Snapshot, weights: dict[str, float], loss: float
) -> dict[str, Any]:
    book = _book(snap, weights)
    tickers = [str(t) for t in book.index]
    w = book.to_numpy(dtype=float)
    model = montecarlo.regime_model(snap, tickers)
    calm = _killer_state(model, 0, w, tickers, loss)
    crisis = _killer_state(model, 2, w, tickers, loss)
    return {
        "as_of": snap.as_of.isoformat(), "snapshot_hash": snap.hash, "loss": float(loss),
        "tickers": tickers, "nu": float(model.nu), "weights": book.to_dict(),
        "calm": calm, "crisis": crisis, "killer": crisis,
    }


def _hedge_payload(
    snap: snapshot.Snapshot, book: pd.Series, alpha: float, budget: float
) -> dict[str, Any]:
    book_names = [str(t) for t in book.index]
    available = set(snapshot.bars_tr(snap)["ticker"].astype(str))
    hedges = [t for t in HEDGE_TICKERS if t in available]
    if len(hedges) < 1 or any(t not in available for t in book_names):
        return {"available": False, "reason": "insufficient instruments in snapshot"}
    wide = align.returns_panel(
        snapshot.bars_tr(snap, list(dict.fromkeys(book_names + hedges)))
    ).dropna(how="any")
    if len(wide) < 20:
        return {"available": False, "reason": "insufficient aligned returns"}
    w = book.reindex(book_names).to_numpy(dtype=float)
    book_pnl = wide[book_names].to_numpy(dtype=float) @ w
    hedge_pnl = wide[hedges].to_numpy(dtype=float)
    profiles = liquidity.adv_profiles(snap, hedges)
    costs = np.array([0.5 * profiles[t].spread for t in hedges], dtype=float)
    h = hedge.cvar_hedge(book_pnl, hedge_pnl, costs, budget, (-1.0, 1.0), alpha)
    before = hedge.cvar_loss(book_pnl, alpha)
    after = hedge.cvar_loss(book_pnl + hedge_pnl @ h, alpha)
    return {
        "available": True, "instruments": hedges,
        "weights": {t: float(v) for t, v in zip(hedges, h, strict=True)},
        "cvar_before": float(before), "cvar_after": float(after),
        "budget": float(budget), "alpha": float(alpha),
    }


def wargame_payload(req: WargameRequest) -> dict[str, Any]:
    when = utc(req.as_of if req.as_of is not None else DEFAULT_AS_OF)
    with snapshot.freeze(when) as snap:
        book = _book(snap, req.weights)
        library = scenarios.library(snap, list(book.index))
        by_name = {s.name: s for s in library}
        unknown = [n for n in (req.scenarios or []) if n not in by_name]
        if unknown:
            raise ValueError(f"unknown scenarios: {unknown}")
        chosen = [by_name[n] for n in req.scenarios] if req.scenarios else library
        results = []
        for scenario in chosen:
            res = montecarlo.simulate(
                snap, book, scenario, horizon=req.horizon, n_paths=req.n_paths,
                aum=req.aum, seed=req.seed,
            )
            item = res.model_dump(mode="json")
            item["name"] = res.scenario
            results.append(item)
        heatmap = [{"scenario": r["scenario"], "survival": r["survival"],
                    "cvar95": r["cvar95"], "p_liquidation": r["p_liquidation"]}
                   for r in results]
        return {
            "as_of": snap.as_of.isoformat(), "snapshot_hash": snap.hash,
            "weights": {str(k): float(v) for k, v in book.items()},
            "aum": req.aum, "horizon": req.horizon, "n_paths": req.n_paths,
            "seed": req.seed, "scenarios": results, "heatmap": heatmap,
            "hedge": _hedge_payload(snap, book, 0.95, 0.002),
            "killer": killer_for(snap, req.weights, 0.15),
        }


def _matrix_indices(
    frame: pd.DataFrame, names: list[str], window: int
) -> tuple[list[list[float]], float, dict[str, float], dict[str, float], dict[str, float]]:
    zeros = {t: 0.0 for t in names}
    sample = frame.dropna(how="any").tail(window)
    if len(sample) <= len(names) + 3:
        return [[0.0] * len(names) for _ in names], 0.0, dict(zeros), dict(zeros), dict(zeros)
    try:
        theta = spillover.dy_from_returns(sample, lags=2, horizon=10)
        total, to, frm, net = spillover.dy_indices(sample, names, lags=2, horizon=10)
    except (ValueError, np.linalg.LinAlgError):
        return [[0.0] * len(names) for _ in names], 0.0, dict(zeros), dict(zeros), dict(zeros)
    return theta.tolist(), float(total), to, frm, net


def contagion_for(
    snap: snapshot.Snapshot, tickers: tuple[str, ...], window: int
) -> dict[str, Any]:
    names = [str(t) for t in tickers]
    frame = align.info_clock_returns(snap, names)
    matrix, total, to, frm, net = _matrix_indices(frame, names, window)
    rolling = spillover.rolling_dy(snap, names, window=window, lags=2)
    rows: list[dict[str, Any]] = []
    if len(rolling):
        rows = [{"close_utc": pd.Timestamp(ts).isoformat(), "total": float(row["total"])}
                for ts, row in rolling.iterrows()]
        last = rolling.iloc[-1]
        total = float(last["total"])
        to = {t: float(last[f"to_{t}"]) for t in names}
        frm = {t: float(last[f"from_{t}"]) for t in names}
        net = {t: float(last[f"net_{t}"]) for t in names}
    return {
        "as_of": snap.as_of.isoformat(), "snapshot_hash": snap.hash,
        "window": int(window), "tickers": names, "total": float(total),
        "to": to, "from": frm, "net": net, "matrix": matrix, "rolling": rows,
    }


@router.post("/wargame/run")
def wargame_run(req: WargameRequest) -> dict[str, Any]:
    try:
        return wargame_payload(req)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/wargame/killer")
def wargame_killer_post(req: WargameRequest) -> dict[str, Any]:
    when = utc(req.as_of if req.as_of is not None else DEFAULT_AS_OF)
    try:
        with snapshot.freeze(when) as snap:
            return killer_for(snap, req.weights, req.loss)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/wargame/killer")
def wargame_killer(
    loss: Annotated[float, Query(gt=0.0)] = 0.15,
    as_of: Annotated[datetime | None, Query()] = None,
    weights: Annotated[str | None, Query()] = None,
) -> dict[str, Any]:
    try:
        parsed = json.loads(weights) if weights else {}
        if not isinstance(parsed, dict):
            raise ValueError("weights must be a JSON object")
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return wargame_killer_post(WargameRequest(weights=parsed, loss=loss, as_of=as_of))


@router.post("/wargame/hedge")
def wargame_hedge(req: WargameRequest) -> dict[str, Any]:
    when = utc(req.as_of if req.as_of is not None else DEFAULT_AS_OF)
    try:
        with snapshot.freeze(when) as snap:
            book = _book(snap, req.weights)
            payload = _hedge_payload(snap, book, req.alpha, req.budget)
            payload["as_of"] = snap.as_of.isoformat()
            payload["snapshot_hash"] = snap.hash
            return payload
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/contagion/spillover")
def contagion_spillover(
    window: Annotated[int, Query(ge=10, le=500)] = 60,
    as_of: Annotated[datetime | None, Query()] = None,
    tickers: Annotated[str, Query()] = ",".join(DEFAULT_CONTAGION),
) -> dict[str, Any]:
    when = utc(as_of if as_of is not None else DEFAULT_AS_OF)
    names = tuple(t.strip() for t in tickers.split(",") if t.strip())
    if len(names) < 2:
        raise HTTPException(status_code=422, detail="need at least two tickers")
    try:
        with snapshot.freeze(when) as snap:
            return contagion_for(snap, names, window)
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
