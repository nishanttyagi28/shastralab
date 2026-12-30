"""Runtime-calibrated war-game scenarios with window + data-hash provenance."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from arthaquant.contagion import align, spillover
from arthaquant.data.feature_store import _frame_hash
from arthaquant.pit import calendar as cal
from arthaquant.pit import snapshot as snapmod
from arthaquant.pit.snapshot import Snapshot

SCENARIO_ORDER = (
    "gfc_2008_liquidity", "covid_2020", "rate_plus_100bp", "corr_snap_0_9",
    "btc_weekend_gap_30", "india_us_spillover",
)
PROXY_INDICES = ("^GSPC", "^NSEI")
@dataclass(frozen=True)
class Scenario:
    name: str
    vol_mult: float = 1.0
    corr_target: float | None = None
    corr_blend: float = 0.0
    jumps: tuple[tuple[str, int, float], ...] = ()
    force_regime: int | None = None
    adv_mult: float = 1.0
    spread_mult: float = 1.0
    provenance: str = ""
def _wide_returns(bars: pd.DataFrame, cols: Sequence[str] | None = None) -> pd.DataFrame:
    frame = bars if cols is None else bars[bars["ticker"].isin(list(cols))]
    return pd.DataFrame() if frame.empty else align.returns_panel(frame)
def _window(bars: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    dates = pd.to_datetime(bars["session_date"])
    return bars.loc[(dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))].copy()
def _provenance(window: str, used: pd.DataFrame, extra: str = "") -> str:
    frame = used if not used.empty else pd.DataFrame({"window": [window]})
    return f"window={window};hash={_frame_hash(frame)}" + (f";{extra}" if extra else "")
def _vol_corr(win: pd.DataFrame, prior: pd.DataFrame) -> tuple[float, float | None]:
    cols = [c for c in PROXY_INDICES if c in win.columns] or list(win.columns)
    if not cols:
        return 1.0, None
    w = win[cols].stack().dropna()
    p_cols = [c for c in cols if c in prior.columns]
    p = prior[p_cols].stack().dropna() if p_cols else pd.Series(dtype=float)
    vol = 1.0
    if len(w) > 2 and len(p) > 2 and float(p.std(ddof=1)) > 0.0:
        vol = float(np.clip(w.std(ddof=1) / p.std(ddof=1), 0.25, 10.0))
    corr_target: float | None = None
    wide = win[cols].dropna(how="any")
    if len(wide) > 2 and wide.shape[1] > 1:
        corr = wide.corr().to_numpy(dtype=float)
        vals = corr[~np.eye(corr.shape[0], dtype=bool)]
        vals = vals[np.isfinite(vals)]
        if vals.size:
            corr_target = float(np.clip(vals.mean(), -1.0, 1.0))
    return vol, corr_target
def _window_or_fallback(
    bars: pd.DataFrame, start: str, end: str, prior_start: str, prior_end: str
) -> tuple[float, float | None, str, pd.DataFrame]:
    win_bars = _window(bars, start, end)
    cols = [c for c in PROXY_INDICES if c in set(win_bars["ticker"])] or sorted(
        win_bars["ticker"].unique()
    )
    if len(_wide_returns(win_bars, cols).dropna(how="all")) < 5:
        cols = [c for c in PROXY_INDICES if c in set(bars["ticker"])] or sorted(
            bars["ticker"].unique()
        )[:2]
        sub = bars[bars["ticker"].isin(cols)].copy()
        rets = _wide_returns(sub)
        if len(rets) < 2:
            return 1.0, None, "proxy=no_data", sub
        cut = max(1, min(24, len(rets) // 2))
        win = rets.iloc[-cut:] if len(rets) >= 4 else rets
        vol, corr = _vol_corr(win, rets.iloc[:-cut] if len(rets) >= 4 else rets)
        label = f"proxy:last{len(win)}&as_of={bars['session_date'].max()}"
        used = sub[pd.to_datetime(sub["session_date"]) >= pd.Timestamp(win.index[0])]
        return vol, corr, label, used
    prior = _wide_returns(_window(bars, prior_start, prior_end), cols)
    vol, corr = _vol_corr(_wide_returns(win_bars, cols), prior)
    return vol, corr, f"{start}..{end}", win_bars
def calibrate_gfc_2008(snap: Snapshot) -> Scenario:
    from arthaquant.wargame import liquidity
    bars = snapmod.bars_tr(snap)
    vol, corr, label, used = _window_or_fallback(
        bars, "2008-09-01", "2008-11-30", "2007-09-01", "2008-08-31")
    proxy = [c for c in PROXY_INDICES if c in set(bars["ticker"])] or sorted(
        set(bars["ticker"]))[:2]
    cvals = [v for v in liquidity.intraday_range(
        snap, proxy, None, date(2008, 9, 1), date(2008, 11, 30)).values() if v > 0.0]
    pvals = [v for v in liquidity.intraday_range(
        snap, proxy, None, date(2007, 9, 1), date(2008, 8, 31)).values() if v > 0.0]
    ratio = float(np.clip(np.mean(cvals) / np.mean(pvals), 1.0, 10.0)) if cvals and pvals else 1.0
    spread_mult = max(1.0, ratio)
    adv_mult = float(np.clip(1.0 / spread_mult, 0.05, 1.0))
    prov = _provenance(label, used, f"range_ratio={ratio:.4f};adv_mult={adv_mult:.4f}")
    return Scenario(
        "gfc_2008_liquidity", vol_mult=float(vol), corr_target=corr,
        corr_blend=1.0 if corr is not None else 0.0, adv_mult=adv_mult,
        spread_mult=spread_mult, provenance=prov,
    )
def calibrate_covid_2020(snap: Snapshot) -> Scenario:
    bars = snapmod.bars_tr(snap)
    vol, corr, label, used = _window_or_fallback(
        bars, "2020-02-19", "2020-03-23", "2019-02-19", "2020-02-18"
    )
    jumps: list[tuple[str, int, float]] = []
    for ticker in ("BTC-USD", "ETH-USD"):
        sub = bars[bars["ticker"] == ticker].sort_values("session_date")
        if sub.empty:
            continue
        rets = sub["close_tr"].astype(float).pct_change().to_numpy()
        days = pd.to_datetime(sub["session_date"]).dt.date.astype(str).to_numpy()
        if "2020-03-12" in days:
            value = float(rets[int(np.argmax(days == "2020-03-12"))])
            if np.isfinite(value):
                jumps.append((ticker, 1, value))
    prov = _provenance(label, used, f"jumps={len(jumps)}")
    return Scenario(
        "covid_2020", vol_mult=float(vol), corr_target=corr,
        corr_blend=1.0 if corr is not None else 0.0, jumps=tuple(jumps), provenance=prov,
    )
def calibrate_rate_plus_100bp(snap: Snapshot) -> Scenario:
    bars = snapmod.bars_tr(snap)
    dgs = snapmod.macro(snap, "DGS10")
    jumps: list[tuple[str, int, float]] = []
    frame = dgs.copy()
    if not frame.empty and len(frame) >= 20:
        frame["obs_date"] = pd.to_datetime(frame["obs_date"]).dt.date
        frame = frame.sort_values("obs_date")
        frame["dy"] = frame["value"].astype(float).diff() / 100.0
        frame = frame.dropna(subset=["dy"]).tail(252)
        rets = _wide_returns(bars)
        for ticker in rets.columns:
            series = rets[ticker].dropna()
            if series.empty:
                continue
            series.index = pd.to_datetime(series.index).date
            pair = pd.DataFrame({"r": series}).join(
                frame.set_index("obs_date")[["dy"]], how="inner"
            ).dropna()
            var = float(pair["dy"].var(ddof=1)) if len(pair) >= 20 else 0.0
            if var <= 0.0:
                continue
            beta = float(pair["r"].cov(pair["dy"]) / var)
            if np.isfinite(beta) and abs(beta) > 1e-12:
                jumps.append((str(ticker), 1, beta * 0.01))
    last = str(frame["obs_date"].max()) if not frame.empty else "missing"
    prov = _provenance(f"DGS10_252d_ending_{last}", frame, f"n_betas={len(jumps)}")
    return Scenario("rate_plus_100bp", jumps=tuple(jumps), provenance=prov)
def calibrate_corr_snap_0_9(
    snap: Snapshot, tickers: Sequence[str] | None = None
) -> Scenario:
    from arthaquant.wargame import montecarlo
    bars = snapmod.bars_tr(snap)
    cols = list(tickers) if tickers is not None else sorted(bars["ticker"].unique())
    cols = [str(c) for c in cols if c in set(bars["ticker"])]
    model = montecarlo.regime_model(snap, cols)
    rets = _wide_returns(bars, cols).dropna(how="any")
    base = float(np.log1p(rets.to_numpy(float)).mean(axis=1).std(ddof=1)) if len(rets) > 1 else 0.0
    crisis = float(model.state_vols[-1]) if model.state_vols.size else base
    vol_mult = float(np.clip(crisis / (base if base > 0 else 1.0), 0.25, 10.0))
    used = bars[bars["ticker"].isin(cols)]
    prov = _provenance(
        f"crisis_regime@as_of={snap.as_of.isoformat()}", used, f"vol_mult={vol_mult:.4f}"
    )
    return Scenario(
        "corr_snap_0_9", vol_mult=vol_mult, corr_target=0.9, corr_blend=1.0, provenance=prov
    )
def calibrate_btc_weekend_gap(snap: Snapshot) -> Scenario:
    bars = snapmod.bars_tr(snap)
    tickers = sorted(str(t) for t in bars["ticker"].unique())
    crypto = [t for t in tickers if cal.market_of(t) == "CRYPTO"]
    rets = _wide_returns(bars, crypto)
    gap: float | None = None
    if not rets.empty:
        days = pd.to_datetime(rets.index).day_of_week
        weekend = rets.loc[days >= 5].stack().dropna()
        pool = weekend if not weekend.empty else rets.stack().dropna()
        if not pool.empty:
            gap = float(min(pool.min(), -0.01))
    delta = (5 - snap.as_of.date().weekday()) % 7
    sat = delta if delta > 0 else 7
    mon = sat + 2
    jumps: list[tuple[str, int, float]] = []
    if gap is not None:
        jumps.extend((ticker, sat, gap) for ticker in crypto)
        base = crypto[0] if crypto else None
        if base is not None:
            for ticker in [t for t in tickers if cal.market_of(t) != "CRYPTO"]:
                pair = rets[[base, ticker]].dropna() if ticker in rets.columns else pd.DataFrame()
                var = float(pair[base].var(ddof=1)) if len(pair) >= 20 else 0.0
                if var <= 0.0:
                    continue
                beta = float(pair[ticker].cov(pair[base]) / var)
                if np.isfinite(beta) and abs(beta) > 1e-12:
                    jumps.append((ticker, mon, beta * gap))
    prov = _provenance(f"crypto_weekend_gap;sat_day={sat};mon_day={mon}", bars, f"gap={gap}")
    return Scenario("btc_weekend_gap_30", jumps=tuple(jumps), provenance=prov)
def calibrate_india_us_spillover(snap: Snapshot) -> Scenario:
    bars = snapmod.bars_tr(snap)
    tickers = sorted(str(t) for t in bars["ticker"].unique())
    us = next((t for t in ("^GSPC", "SPY") if t in tickers), tickers[0])
    nse = next((t for t in ("^NSEI", "RELIANCE.NS") if t in tickers), tickers[-1])
    ic = align.info_clock_returns(snap, tickers)
    share = 0.0
    if {us, nse} <= set(ic.columns) and len(ic.dropna()) > 10:
        theta = spillover.dy_from_returns(ic[[nse, us]].dropna(), lags=2, horizon=10)
        share = float(theta[0, 1])
    us_rets = _wide_returns(bars, [us])
    us_vol = float(us_rets[us].dropna().std(ddof=1)) if us in us_rets.columns else 0.0
    us_shock = -3.0 * us_vol
    jumps: list[tuple[str, int, float]] = []
    for ticker in tickers:
        market = cal.market_of(ticker)
        if ticker == us or market == "US":
            jumps.append((ticker, 1, us_shock))
            continue
        if ticker not in ic.columns or us not in ic.columns:
            continue
        frame = ic[[us, ticker]].dropna()
        x = frame[us].shift(1) if market == "US" else frame[us]
        pairs = pd.DataFrame({"x": x, "y": frame[ticker]}).dropna()
        var = float(pairs["x"].var(ddof=1)) if len(pairs) >= 20 else 0.0
        if var <= 0.0:
            continue
        beta = float(pairs["y"].cov(pairs["x"]) / var)
        jump = beta * us_shock * (share if market == "NSE" else 0.5 * share)
        if np.isfinite(jump) and abs(jump) > 1e-12:
            jumps.append((ticker, 2 if market == "NSE" else 1, float(jump)))
    prov = _provenance(
        f"info_clock;us={us};nse={nse};k=3", ic.reset_index(), f"dy_share={share:.4f}"
    )
    return Scenario("india_us_spillover", jumps=tuple(jumps), provenance=prov)
def library(snap: Snapshot, tickers: Sequence[str] | None = None) -> list[Scenario]:
    """All six runtime-calibrated scenarios in canonical order."""
    return [
        calibrate_gfc_2008(snap), calibrate_covid_2020(snap),
        calibrate_rate_plus_100bp(snap), calibrate_corr_snap_0_9(snap, tickers),
        calibrate_btc_weekend_gap(snap), calibrate_india_us_spillover(snap),
    ]
