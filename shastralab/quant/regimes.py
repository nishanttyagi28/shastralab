"""Gaussian HMM market regimes, fitted strictly on data up to each date."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.special import logsumexp

from shastralab import config
from shastralab.config import SEED

logging.getLogger("hmmlearn").setLevel(logging.CRITICAL)

PERIODS_PER_YEAR = 252

REGIME_NAMES: dict[int, tuple[str, ...]] = {
    2: ("Stress", "Bull"),
    3: ("Stress", "Sideways", "Bull"),
}


def _fit_hmm(x: np.ndarray, n_states: int, seed: int, n_init: int = 3) -> GaussianHMM:
    best: tuple[float, GaussianHMM] | None = None
    for k in range(n_init):
        model = GaussianHMM(
            n_components=n_states,
            covariance_type="diag",
            min_covar=1e-6,
            n_iter=200,
            random_state=seed + k,
        )
        try:
            model.fit(x)
            ll = float(model.score(x))
        except ValueError:  # hmmlearn rejects degenerate initialisations
            continue
        if best is None or ll > best[0]:
            best = (ll, model)
    if best is None:
        raise RuntimeError("GaussianHMM did not fit for any initialisation")
    return best[1]


def regime_probs(returns: np.ndarray, n_states: int = 3, seed: int = SEED) -> np.ndarray:
    """(T, n_states) forward-filtered P(state_t | r_<=t); columns follow REGIME_NAMES."""
    if n_states not in REGIME_NAMES:
        raise ValueError(f"n_states must be one of {sorted(REGIME_NAMES)}")
    r = np.asarray(returns, dtype=float)
    x = (r - r.mean()) / (r.std() or 1.0)
    try:
        model = _fit_hmm(x.reshape(-1, 1), n_states, seed)
        p = filtered_probs(model, state_order(model), x)
        if not np.all(np.isfinite(p)):
            raise ValueError("non-finite regime probabilities")
    except (ValueError, RuntimeError):
        return np.full((len(r), n_states), 1.0 / n_states)
    return p


def state_order(model: GaussianHMM) -> np.ndarray:
    """Internal state indices sorted by mean return (Stress -> Bull), ties broken by variance."""
    means = np.asarray(model.means_).ravel()
    variances = np.asarray(model.covars_).reshape(len(means), -1).mean(axis=1)
    return np.array(sorted(range(len(means)), key=lambda k: (means[k], -variances[k])), dtype=int)


def filtered_probs(model: GaussianHMM, order: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Forward-filtered P(state_t | x_<=t) for 1-D series x, columns in regime order."""
    means = np.asarray(model.means_).ravel()
    sd = np.sqrt(np.asarray(model.covars_).reshape(len(means), -1).mean(axis=1))
    log_emit = -0.5 * ((x[:, None] - means[None, :]) / sd[None, :]) ** 2 - np.log(sd)[None, :]
    log_trans = np.log(np.maximum(np.asarray(model.transmat_), 1e-300))
    alpha = np.log(np.maximum(np.asarray(model.startprob_), 1e-300)) + log_emit[0]
    alpha -= logsumexp(alpha)
    out = np.empty_like(log_emit)
    out[0] = alpha
    for t in range(1, len(x)):
        alpha = logsumexp(alpha[:, None] + log_trans, axis=0) + log_emit[t]
        alpha -= logsumexp(alpha)
        out[t] = alpha
    return np.exp(out)[:, order]


def detect_regimes(
    returns: pd.Series,
    n_states: int = 3,
    min_train: int | None = None,
    refit_every: int = 21,
    seed: int = SEED,
    periods_per_year: int = PERIODS_PER_YEAR,
) -> pd.DataFrame:
    """Walk-forward HMM regimes: the regime at t uses returns up to and including t only.

    Refits every `refit_every` dates on an expanding window; between refits the parameters are
    frozen and the state posterior is advanced with the causal forward filter only.
    """
    if n_states not in REGIME_NAMES:
        raise ValueError(f"n_states must be one of {sorted(REGIME_NAMES)}")
    if min_train is None:
        min_train = periods_per_year
    r = np.asarray(returns, dtype=float)
    n = len(r)
    if n <= min_train + 1:
        raise ValueError(f"need more than {min_train + 1} returns, got {n}")
    names = REGIME_NAMES[n_states]
    dates = pd.to_datetime(returns.index).date
    rows: list[tuple[object, int, str, float]] = []
    model: GaussianHMM | None = None
    order = np.zeros(0, dtype=int)
    last_fit = -(10**9)
    mu0, sd0 = 0.0, 1.0
    for t in range(min_train, n):
        if t - last_fit >= refit_every:
            prefix = r[: t + 1]
            mu0 = float(prefix.mean())
            sd0 = float(prefix.std()) or 1.0
            model = _fit_hmm(((prefix - mu0) / sd0).reshape(-1, 1), n_states, seed)
            order = state_order(model)
            last_fit = t
        assert model is not None
        probs = filtered_probs(model, order, (r[last_fit : t + 1] - mu0) / sd0)[-1]
        regime = int(np.argmax(probs))
        rows.append((dates[t], regime, names[regime], float(probs[regime])))
    return pd.DataFrame(rows, columns=["date", "regime", "regime_name", "probability"])


def detect_regimes_panel(
    prices: pd.DataFrame,
    n_states: int = 3,
    min_train: int | None = None,
    refit_every: int = 21,
) -> pd.DataFrame:
    """Long-format prices (date, ticker, adj_close) -> per-date regime labels per ticker."""
    frames: list[pd.DataFrame] = []
    for ticker, g in prices.groupby("ticker", sort=True):
        g = g.sort_values("date")
        close = pd.Series(g["adj_close"].to_numpy(dtype=float), index=pd.to_datetime(g["date"]))
        periods = config.periods_per_year(str(ticker))
        regimes = detect_regimes(
            close.pct_change().iloc[1:], n_states, min_train, refit_every, periods_per_year=periods
        )
        regimes.insert(1, "ticker", ticker)
        frames.append(regimes)
    return pd.concat(frames, ignore_index=True)
