"""Counterfactual war-game: scenarios, Monte Carlo, liquidity, reverse stress and hedges."""
from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from shastralab.pit.snapshot import Snapshot
from shastralab.wargame.hedge import bs_put_price, cvar_hedge, cvar_loss, wilson_ci
from shastralab.wargame.liquidity import AdvProfile, adv_profiles, liquidation_cost_fraction
from shastralab.wargame.montecarlo import (
    KILL_DRAWDOWN,
    RegimeModel,
    WarGameResult,
    nav_paths,
    regime_model,
    simulate,
)
from shastralab.wargame.reverse import KillerShock, killer_shock, student_tails
from shastralab.wargame.scenarios import Scenario, library


def run_scenarios(
    snap: Snapshot, weights: pd.Series, scenarios: Sequence[Scenario],
    horizon: int = 20, n_paths: int = 5000, aum: float = 1e7, seed: int = 42,
) -> dict[str, WarGameResult]:
    """Simulate each scenario with a name-seeded RNG; independent of list order."""
    return {
        scenario.name: simulate(
            snap, weights, scenario, horizon=horizon, n_paths=n_paths, aum=aum, seed=seed
        )
        for scenario in scenarios
    }


def aum_sweep(
    snap: Snapshot, weights: pd.Series, scenario: Scenario, aums: Sequence[float],
    horizon: int = 20, n_paths: int = 2000, seed: int = 42,
) -> pd.DataFrame:
    """Survival vs AUM table; columns: aum, survival, ci_low, ci_high, cvar95."""
    rows: list[dict[str, float]] = []
    for aum in aums:
        result = simulate(
            snap, weights, scenario, horizon=horizon, n_paths=n_paths, aum=float(aum),
            seed=seed,
        )
        rows.append({
            "aum": float(aum), "survival": result.survival,
            "ci_low": result.survival_ci[0], "ci_high": result.survival_ci[1],
            "cvar95": result.cvar95,
        })
    return pd.DataFrame(rows)


__all__ = [
    "AdvProfile", "KILL_DRAWDOWN", "KillerShock", "RegimeModel", "Scenario",
    "WarGameResult", "adv_profiles", "aum_sweep", "bs_put_price", "cvar_hedge",
    "cvar_loss", "killer_shock", "library", "liquidation_cost_fraction", "nav_paths",
    "regime_model", "run_scenarios", "simulate", "student_tails", "wilson_ci",
]
