"""Closed-form reverse stress test: the most plausible shock that dies at loss L."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm
from scipy.stats import t as student_t

from shastralab.wargame.linalg import nearest_psd


@dataclass(frozen=True)
class KillerShock:
    shock: np.ndarray
    distance: float
    loss: float
    tail_prob: float
    one_in_n: float


def killer_shock(
    mu: np.ndarray, cov: np.ndarray, w: np.ndarray, loss: float
) -> KillerShock:
    """Minimum Mahalanobis distance r such that w'r = -loss under r ~ (mu, cov)."""
    mean = np.asarray(mu, dtype=float).ravel()
    weights = np.asarray(w, dtype=float).ravel()
    if mean.size != weights.size:
        raise ValueError("mu and w must have the same length")
    sigma = nearest_psd(np.asarray(cov, dtype=float), eigmin=1e-12)
    if sigma.shape != (mean.size, mean.size):
        raise ValueError("cov shape must match mu")
    if loss < 0.0:
        raise ValueError("loss must be non-negative")
    sigma_w = sigma @ weights
    variance = float(weights @ sigma_w)
    if variance <= 0.0:
        raise ValueError("portfolio variance must be positive")
    target = float(loss + weights @ mean)
    kappa = target / variance
    shock = mean - kappa * sigma_w
    distance = max(target, 0.0) / float(np.sqrt(variance))
    tail_prob = float(norm.sf(distance))
    one_in_n = float(1.0 / tail_prob) if tail_prob > 0.0 else float("inf")
    return KillerShock(
        shock=shock, distance=float(distance), loss=float(loss),
        tail_prob=tail_prob, one_in_n=one_in_n,
    )


def student_tails(distance: float, nu: float) -> tuple[float, float]:
    """One-sided tail probability 1 - F_t(d) and its 1-in-N reciprocal."""
    if nu <= 2.0:
        raise ValueError("nu must exceed 2")
    prob = float(student_t.sf(distance, df=nu))
    return prob, (1.0 / prob if prob > 0.0 else float("inf"))


def top_contributors(
    shock: np.ndarray, weights: np.ndarray, tickers: list[str], k: int = 5
) -> list[dict[str, float | str]]:
    """Assets ranked by their contribution w_i * r_i to the killer loss."""
    contrib = np.asarray(weights, float) * np.asarray(shock, float)
    order = np.argsort(contrib)
    rows = [
        {"ticker": tickers[i], "contribution": float(contrib[i]), "shock": float(shock[i])}
        for i in order[:k]
    ]
    return rows
