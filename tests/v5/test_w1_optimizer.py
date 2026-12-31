from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from shastralab.api.app import create_app
from shastralab.paper import weights_sha256
from shastralab.quant import (
    NeutralConfig,
    NeutralResult,
    decide,
    portfolio,
    regime_neutral_weights,
    regime_probs,
    regimes,
)
from shastralab.wargame.montecarlo import _fit_regimes, _hmm_labels, regime_moments
from tests.v4.test_paper import _components


@pytest.fixture(scope="module")
def default_result(
    synth_returns: pd.DataFrame, synth_sectors: dict[str, str]
) -> NeutralResult:
    return regime_neutral_weights(synth_returns, synth_sectors)


def test_regime_probs_simplex(synth_returns: pd.DataFrame) -> None:
    probs = regime_probs(synth_returns.mean(axis=1).to_numpy())
    assert probs.shape == (300, 3)
    assert np.allclose(probs.sum(axis=1), 1.0)


def test_regime_probs_fallback(
    synth_returns: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*args: object, **kwargs: object) -> object:
        raise RuntimeError("fit failed")

    monkeypatch.setattr(regimes, "_fit_hmm", boom)
    probs = regime_probs(synth_returns.mean(axis=1).to_numpy())
    assert np.allclose(probs, np.full((300, 3), 1.0 / 3.0))


def test_blend_cov() -> None:
    out = portfolio.blend_cov(np.stack([np.eye(3), 3.0 * np.eye(3)]), np.array([0.25, 0.75]))
    assert np.allclose(out, 2.5 * np.eye(3))
    with pytest.raises(ValueError):
        portfolio.blend_cov(np.stack([np.eye(3), 3.0 * np.eye(3)]), np.array([0.25, 0.25]))


def test_regime_moments_matches_wargame(synth_returns: pd.DataFrame) -> None:
    x = synth_returns.to_numpy()
    labels = _hmm_labels(x.mean(axis=1), 42)[0]
    expected = _fit_regimes(x).covs
    actual = regime_moments(x, labels)[1]
    np.testing.assert_array_equal(actual, expected)


def _solver_inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = np.array([0.10, -0.10, 0.05, -0.05, 0.02, -0.02])
    cov = 0.04 * np.eye(6)
    dummies = np.column_stack([
        np.ones(6),
        np.r_[np.ones(3), np.zeros(3)],
        np.r_[np.zeros(3), np.ones(3)],
    ])
    return mu, cov, dummies


def test_solver_constraints() -> None:
    mu, cov, loadings = _solver_inputs()
    w = portfolio.factor_neutral_weights(mu, cov, loadings)
    assert np.max(np.abs(loadings.T @ w)) < 1e-6
    assert np.max(np.abs(w)) <= 0.25 + 1e-6
    assert np.sum(np.abs(w)) <= 1.0 + 1e-6
    assert w[0] > w[1]


def test_higher_risk_degrosses() -> None:
    mu, cov, loadings = _solver_inputs()
    low_risk = portfolio.factor_neutral_weights(mu, cov, loadings)
    high_risk = portfolio.factor_neutral_weights(mu, cov * 25.0, loadings)
    assert np.sum(np.abs(high_risk)) < np.sum(np.abs(low_risk))


def test_turnover_cap_binds() -> None:
    mu, cov, loadings = _solver_inputs()
    w = portfolio.factor_neutral_weights(mu, cov, loadings)
    prev = 0.5 * w
    w2 = portfolio.factor_neutral_weights(
        mu, cov, loadings, prev, max_turnover=0.1
    )
    assert np.sum(np.abs(w2 - prev)) <= 0.1 + 1e-6


def test_infeasible_turnover(
    synth_returns: pd.DataFrame, synth_sectors: dict[str, str]
) -> None:
    prev = {"T0": 0.2}
    with pytest.raises(ValueError):
        regime_neutral_weights(
            synth_returns,
            synth_sectors,
            prev,
            NeutralConfig(max_turnover=0.01, relax_turnover=False),
        )
    result = regime_neutral_weights(
        synth_returns, synth_sectors, prev, NeutralConfig(max_turnover=0.01)
    )
    assert result.turnover_relaxed
    assert all(abs(v) < 1e-6 for v in result.exposures.values())


def test_no_degrees_of_freedom(synth_returns: pd.DataFrame) -> None:
    sectors = {f"T{i}": f"S{i}" for i in range(8)}
    with pytest.raises(ValueError):
        regime_neutral_weights(synth_returns, sectors)


def test_result_deterministic_and_consumable(
    synth_returns: pd.DataFrame,
    synth_sectors: dict[str, str],
    default_result: NeutralResult,
) -> None:
    again = regime_neutral_weights(synth_returns, synth_sectors)
    assert again == default_result
    comp = _components("c", "t", "s", weights=default_result.target_weights)
    assert comp.target_weights_sha256 == weights_sha256(default_result.target_weights)


def test_decide_rejects_unknown(synth_returns: pd.DataFrame) -> None:
    with pytest.raises(ValueError):
        decide(lambda h, c: {"ZZZ": 1.0}, synth_returns, {})


def test_api_optimize(tmp_path: Path) -> None:
    client = TestClient(create_app(tmp_path))
    resp = client.post("/api/v5/portfolio/optimize", json={})
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["target_weights"]) == 7
    assert all(abs(v) < 1e-6 for v in body["exposures"].values())
    assert len(body["snapshot_hash"]) == 64
    early = client.post(
        "/api/v5/portfolio/optimize", json={"as_of": "2020-03-11T21:00:00Z"}
    )
    assert early.status_code == 422


def test_cockpit_v5_panel(tmp_path: Path) -> None:
    client = TestClient(create_app(tmp_path))
    html = client.get("/cockpit/")
    assert html.status_code == 200
    assert "/cockpit/panels/v5.js" in html.text
    js = client.get("/cockpit/panels/v5.js")
    assert js.status_code == 200
    assert "export function mount" in js.text
