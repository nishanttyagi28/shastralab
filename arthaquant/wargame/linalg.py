"""PSD repair, correlation blending and safe Cholesky for covariance overlays."""

from __future__ import annotations

import numpy as np


def nearest_psd(a: np.ndarray, eigmin: float = 1e-10, max_iter: int = 100) -> np.ndarray:
    """Higham nearest positive semidefinite matrix via alternating projections."""
    mat = np.asarray(a, dtype=float)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError("matrix must be square")
    y = 0.5 * (mat + mat.T)
    if y.shape[0] == 0:
        return y
    delta_s = np.zeros_like(y)
    norm_y = max(1.0, float(np.linalg.norm(y, ord="fro")))
    for _ in range(max_iter):
        r = y - delta_s
        w, v = np.linalg.eigh(0.5 * (r + r.T))
        x = (v * np.maximum(w, eigmin)) @ v.T
        x = 0.5 * (x + x.T)
        if float(np.linalg.norm(x - y, ord="fro")) <= 1e-12 * norm_y:
            return x
        delta_s = x - r
        y = x
    return y


def blend_corr(corr: np.ndarray, target: float, lam: float) -> np.ndarray:
    """Convex blend of correlation matrix C with equicorrelation J(target)."""
    c = np.asarray(corr, dtype=float)
    if c.ndim != 2 or c.shape[0] != c.shape[1]:
        raise ValueError("corr must be square")
    if not 0.0 <= lam <= 1.0:
        raise ValueError("lam must be in [0, 1]")
    n = c.shape[0]
    sym = 0.5 * (c + c.T)
    np.fill_diagonal(sym, 1.0)
    if lam == 0.0:
        out = sym
    else:
        j = np.full((n, n), float(target))
        np.fill_diagonal(j, 1.0)
        out = (1.0 - lam) * sym + lam * j
    out = nearest_psd(out, eigmin=1e-10)
    diag = np.sqrt(np.maximum(np.diag(out), 0.0))
    if np.all(diag > 0.0):
        out = out / np.outer(diag, diag)
    out = 0.5 * (out + out.T)
    np.fill_diagonal(out, 1.0)
    return out


def safe_cholesky(cov: np.ndarray, eigmin: float = 1e-10) -> np.ndarray:
    """Lower Cholesky factor of the Higham-repaired covariance, with jitter fallback."""
    psd = nearest_psd(cov, eigmin=eigmin)
    try:
        return np.linalg.cholesky(psd)
    except np.linalg.LinAlgError:
        n = psd.shape[0]
        jitter = max(eigmin, 1e-12)
        for _ in range(12):
            try:
                return np.linalg.cholesky(psd + jitter * np.eye(n))
            except np.linalg.LinAlgError:
                jitter *= 10.0
    raise RuntimeError("could not factor covariance after PSD repair")


def cov_to_corr(cov: np.ndarray) -> np.ndarray:
    """Correlation matrix from covariance; zero-variance assets become uncorrelated."""
    mat = np.asarray(cov, dtype=float)
    mat = 0.5 * (mat + mat.T)
    n = mat.shape[0]
    vols = np.sqrt(np.maximum(np.diag(mat), 0.0))
    out = np.eye(n)
    pos = vols > 0.0
    if np.any(pos):
        sub = mat[np.ix_(pos, pos)] / np.outer(vols[pos], vols[pos])
        out[np.ix_(pos, pos)] = np.clip(sub, -1.0, 1.0)
        np.fill_diagonal(out, 1.0)
    return 0.5 * (out + out.T)


def corr_to_cov(corr: np.ndarray, vols: np.ndarray) -> np.ndarray:
    """Covariance from correlation and per-asset volatilities."""
    c = np.asarray(corr, dtype=float)
    v = np.asarray(vols, dtype=float).ravel()
    if c.shape != (v.size, v.size):
        raise ValueError("corr shape must match vols")
    out = c * np.outer(v, v)
    return 0.5 * (out + out.T)
