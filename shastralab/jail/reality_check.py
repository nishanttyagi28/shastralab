"""White's Reality Check and Hansen's SPA test with the stationary bootstrap."""

from __future__ import annotations

import numpy as np

from shastralab.quant.stats import _bootstrap_indices


def _as_matrix(excess: np.ndarray) -> np.ndarray:
    arr = np.asarray(excess, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise ValueError("excess must be 1-D or 2-D (n_obs, n_strategies)")
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def whites_reality_check(
    excess: np.ndarray, n_boot: int = 2000, p: float = 0.1, seed: int = 42
) -> float:
    """P(max_k sqrt(n)*mean(d_k)^* >= observed) under the stationary bootstrap."""
    d = _as_matrix(excess)
    n = d.shape[0]
    if n < 2:
        return 1.0
    means = d.mean(axis=0)
    v_obs = float(np.max(np.sqrt(n) * means))
    centered = d - means
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_boot):
        idx = _bootstrap_indices(rng, n, p)
        v_star = float(np.max(np.sqrt(n) * centered[idx].mean(axis=0)))
        if v_star >= v_obs:
            hits += 1
    return float((hits + 1) / (n_boot + 1))


def hansen_spa(
    excess: np.ndarray, n_boot: int = 2000, p: float = 0.1, seed: int = 42
) -> float:
    """Studentized Hansen SPA p-value using the same stationary bootstrap paths."""
    d = _as_matrix(excess)
    n = d.shape[0]
    if n < 3:
        return 1.0
    means = d.mean(axis=0)
    scale = d.std(axis=0, ddof=1)
    scale = np.where(scale > 0.0, scale, 1.0)
    t_obs = float(np.max(np.sqrt(n) * means / scale))
    centered = d - means
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_boot):
        idx = _bootstrap_indices(rng, n, p)
        draw = centered[idx].mean(axis=0)
        t_star = float(np.max(np.sqrt(n) * draw / scale))
        if t_star >= t_obs:
            hits += 1
    return float((hits + 1) / (n_boot + 1))
