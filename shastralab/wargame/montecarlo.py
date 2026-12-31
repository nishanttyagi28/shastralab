"""Regime-switching multivariate-t war-game Monte Carlo with liquidation costs."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from pydantic import BaseModel
from scipy.stats import kurtosis
from sklearn.covariance import LedoitWolf

from shastralab.contagion import align
from shastralab.pit import snapshot as snapmod
from shastralab.pit.snapshot import Snapshot
from shastralab.wargame import hedge, liquidity
from shastralab.wargame.linalg import blend_corr, corr_to_cov, cov_to_corr, safe_cholesky
from shastralab.wargame.scenarios import SCENARIO_ORDER, Scenario

KILL_DRAWDOWN = 0.20
K_STATES = 3


@dataclass(frozen=True)
class RegimeModel:
    transition: np.ndarray
    startprob: np.ndarray
    mus: np.ndarray
    covs: np.ndarray
    state_vols: np.ndarray
    nu: float


class WarGameResult(BaseModel):
    scenario: str
    provenance: str = ""
    horizon: int
    n_paths: int
    seed: int
    aum: float
    survival: float
    survival_ci: tuple[float, float]
    mc_se: float
    cvar95: float
    cvar99: float
    p_liquidation: float
    median_time_to_ruin: float | None
    mean_return: float
    nu: float


_MODEL_CACHE: dict[tuple[str, tuple[str, ...]], RegimeModel] = {}


def _empirical_labels(factor: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    proxy = pd.Series(factor).rolling(5, min_periods=1).std().fillna(0.0).to_numpy()
    if float(np.nanmax(proxy)) <= 0.0:
        labels = np.zeros(len(factor), dtype=int)
    else:
        q1, q2 = np.quantile(proxy, [1.0 / 3.0, 2.0 / 3.0])
        labels = np.digitize(proxy, [q1, q2]).astype(int)
    counts = np.zeros((K_STATES, K_STATES), dtype=float)
    for prev, nxt in zip(labels[:-1], labels[1:], strict=False):
        counts[prev, nxt] += 1.0
    counts += 1e-3
    start = np.bincount(labels, minlength=K_STATES).astype(float) + 1e-3
    return labels, counts / counts.sum(axis=1, keepdims=True), start / start.sum()


def _hmm_labels(factor: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scale = float(factor.std()) or 1.0
    obs = ((factor - float(factor.mean())) / scale).reshape(-1, 1)
    model = GaussianHMM(
        n_components=K_STATES, covariance_type="diag", min_covar=1e-6,
        n_iter=80, random_state=seed,
    )
    try:
        model.fit(obs)
    except ValueError:
        return _empirical_labels(factor)
    raw = model.predict(obs)
    vols = np.array([
        float(factor[raw == k].std()) if np.any(raw == k) else 0.0
        for k in range(K_STATES)
    ])
    order = np.argsort(vols)
    remap = {int(raw_state): int(new) for new, raw_state in enumerate(order)}
    labels = np.array([remap[int(v)] for v in raw], dtype=int)
    return labels, model.transmat_[order][:, order], model.startprob_[order]


def regime_moments(
    returns: np.ndarray, labels: np.ndarray, n_states: int = K_STATES, min_obs: int = 4
) -> tuple[np.ndarray, np.ndarray]:
    """Per-state (means (K, N), Ledoit-Wolf covariances (K, N, N))."""
    n_assets = returns.shape[1]
    overall = LedoitWolf().fit(returns).covariance_
    overall = 0.5 * (overall + overall.T)
    mus, covs = np.zeros((n_states, n_assets)), np.zeros((n_states, n_assets, n_assets))
    for state in range(n_states):
        rows = returns[labels == state]
        if len(rows) >= min_obs:
            cov = LedoitWolf().fit(rows).covariance_
            mus[state], covs[state] = rows.mean(axis=0), 0.5 * (cov + cov.T)
        else:
            mus[state] = rows.mean(axis=0) if len(rows) else np.zeros(n_assets)
            covs[state] = overall
    return mus, covs


def _fit_regimes(log_returns: np.ndarray, seed: int = 42) -> RegimeModel:
    n_obs, n_assets = log_returns.shape
    factor = log_returns.mean(axis=1)
    if n_obs >= 60:
        labels, transition, start = _hmm_labels(factor, seed)
    else:
        labels, transition, start = _empirical_labels(factor)
    mus, covs = regime_moments(log_returns, labels)
    weights = np.full(n_assets, 1.0 / n_assets)
    state_vols = np.array(
        [float(np.sqrt(max(weights @ covs[s] @ weights, 0.0))) for s in range(K_STATES)]
    )
    excess = float(kurtosis(factor, fisher=True, bias=False)) if n_obs > 4 else 0.0
    nu = 30.0 if not np.isfinite(excess) or excess <= 1e-6 else 4.0 + 6.0 / excess
    return RegimeModel(transition, start, mus, covs, state_vols, float(np.clip(nu, 5.0, 50.0)))


def regime_model(snap: Snapshot, tickers: Sequence[str]) -> RegimeModel:
    """Refit (and cache by snapshot hash) the three-regime model inside the snapshot."""
    names = tuple(str(t) for t in tickers)
    key = (snap.hash, names)
    cached = _MODEL_CACHE.get(key)
    if cached is not None:
        return cached
    bars = snapmod.bars_tr(snap, list(names))
    if bars.empty:
        raise ValueError("no bars for requested tickers in snapshot")
    returns = align.returns_panel(bars).reindex(columns=list(names)).dropna(how="any")
    if len(returns) < 3:
        raise ValueError("not enough aligned return observations for war-game")
    model = _fit_regimes(np.log1p(returns.to_numpy(dtype=float)))
    _MODEL_CACHE[key] = model
    return model


def _rng_for_scenario(seed: int, name: str) -> np.random.Generator:
    children = np.random.SeedSequence(seed).spawn(len(SCENARIO_ORDER) + 1)
    if name in SCENARIO_ORDER:
        child = children[SCENARIO_ORDER.index(name)]
    else:
        digest = int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:8], "big")
        child = np.random.SeedSequence([seed, digest])
    return np.random.default_rng(child)


def _draw_log_returns(
    model: RegimeModel, scenario: Scenario, tickers: Sequence[str],
    horizon: int, n_paths: int, rng: np.random.Generator,
) -> np.ndarray:
    n_assets = model.mus.shape[1]
    if scenario.force_regime is not None:
        state = int(scenario.force_regime)
        if not 0 <= state < K_STATES:
            raise ValueError("force_regime must be 0, 1 or 2")
        states = np.full((n_paths, horizon), state, dtype=int)
    else:
        states = np.empty((n_paths, horizon), dtype=int)
        states[:, 0] = np.searchsorted(
            np.cumsum(model.startprob), rng.random(n_paths)
        ).clip(0, K_STATES - 1)
        for t in range(1, horizon):
            cdf = np.cumsum(model.transition[states[:, t - 1]], axis=1)
            u = rng.random(n_paths)[:, None]
            states[:, t] = (u > cdf).sum(axis=1).clip(0, K_STATES - 1)
    factors = np.empty((K_STATES, n_assets, n_assets))
    for s in range(K_STATES):
        cov = model.covs[s]
        vols = np.sqrt(np.maximum(np.diag(cov), 0.0)) * scenario.vol_mult
        corr = cov_to_corr(cov)
        if scenario.corr_target is not None and scenario.corr_blend > 0.0:
            corr = blend_corr(corr, scenario.corr_target, scenario.corr_blend)
        factors[s] = safe_cholesky(corr_to_cov(corr, vols))
    z = rng.standard_normal((n_paths, horizon, n_assets))
    chi2 = rng.chisquare(model.nu, size=(n_paths, horizon))
    t_scale = np.sqrt((model.nu - 2.0) / model.nu) / np.sqrt(chi2 / model.nu)
    eps = np.empty((n_paths, horizon, n_assets))
    for s in range(K_STATES):
        mask = states == s
        if np.any(mask):
            eps[mask] = z[mask] @ factors[s].T
    log_ret = model.mus[states] + eps * t_scale[..., None]
    index = {str(t): i for i, t in enumerate(tickers)}
    for ticker, day, shock in scenario.jumps:
        if ticker in index and 1 <= day <= horizon:
            log_ret[:, day - 1, index[ticker]] += np.log1p(max(float(shock), -0.999999))
    return log_ret


def _prepare(
    snap: Snapshot, weights: pd.Series, scenario: Scenario, horizon: int,
    n_paths: int, aum: float, seed: int,
) -> tuple[np.ndarray, np.ndarray, RegimeModel]:
    if weights.empty or horizon < 1 or n_paths < 1 or aum <= 0.0:
        raise ValueError("weights non-empty, horizon/n_paths > 0 and aum > 0 required")
    tickers = [str(t) for t in weights.index]
    model = regime_model(snap, tickers)
    log_ret = _draw_log_returns(
        model, scenario, tickers, horizon, n_paths, _rng_for_scenario(seed, scenario.name)
    )
    w = weights.astype(float).reindex(tickers).fillna(0.0).to_numpy()
    cum = np.cumsum(log_ret @ w, axis=1)
    nav = 1.0 + np.expm1(np.concatenate([np.zeros((n_paths, 1)), cum], axis=1))
    nav = np.maximum(nav, np.finfo(float).tiny)
    profiles = liquidity.adv_profiles(snap, tickers)
    cost0 = float(liquidity.liquidation_cost_fraction(
        aum, weights.astype(float), profiles, spread_mult=scenario.spread_mult,
        adv_mult=scenario.adv_mult, vol_scale=scenario.vol_mult,
    ))
    eff = nav - cost0
    return nav, eff, model


def simulate(
    snap: Snapshot, weights: pd.Series, scenario: Scenario, horizon: int = 20,
    n_paths: int = 5000, aum: float = 1e7, seed: int = 42,
) -> WarGameResult:
    """Run one scenario and return survival CI, CVaR, liquidation and ruin metrics."""
    _nav, eff, model = _prepare(snap, weights, scenario, horizon, n_paths, aum, seed)
    safe = np.maximum(eff, 1e-300)
    peaks = np.maximum.accumulate(safe, axis=1)
    breach = (eff <= 0.0) | (safe / peaks - 1.0 < -KILL_DRAWDOWN)
    ruined = breach.any(axis=1)
    n_surv = int((~ruined).sum())
    survival = n_surv / n_paths
    median_ruin = float(np.median(np.argmax(breach[ruined], axis=1))) if ruined.any() else None
    terminal = eff[:, -1] - 1.0
    return WarGameResult(
        scenario=scenario.name, provenance=scenario.provenance, horizon=horizon,
        n_paths=n_paths, seed=seed, aum=aum, survival=float(survival),
        survival_ci=hedge.wilson_ci(n_surv, n_paths), cvar95=hedge.cvar_loss(terminal, 0.95),
        cvar99=hedge.cvar_loss(terminal, 0.99),
        mc_se=float(np.sqrt(survival * (1.0 - survival) / n_paths)),
        p_liquidation=float(ruined.mean()), median_time_to_ruin=median_ruin,
        mean_return=float(terminal.mean()), nu=float(model.nu),
    )


def nav_paths(
    snap: Snapshot, weights: pd.Series, scenario: Scenario, horizon: int = 20,
    n_paths: int = 5000, aum: float = 1e7, seed: int = 42,
) -> np.ndarray:
    """Mark-to-market NAV paths (n_paths, horizon+1), strictly positive by expm1."""
    return _prepare(snap, weights, scenario, horizon, n_paths, aum, seed)[0]
