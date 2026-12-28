"""Quant module: HMM regimes, GARCH volatility, statistics, walk-forward backtest."""

from arthaquant.quant.backtest import (
    BacktestResult,
    backtest_positions,
    momentum_signal,
    run_backtest,
    walk_forward_positions,
)
from arthaquant.quant.regimes import (
    REGIME_NAMES,
    detect_regimes,
    detect_regimes_panel,
)
from arthaquant.quant.stats import (
    ADFResult,
    CointegrationResult,
    adf_test,
    cointegration_test,
    cornish_fisher_cvar,
    cornish_fisher_var,
    deflated_sharpe_ratio,
    half_life,
    historical_cvar,
    historical_var,
    max_drawdown,
    newey_west_tstat,
    sharpe_ratio,
    sortino_ratio,
    stationary_bootstrap_sharpe_ci,
)
from arthaquant.quant.volatility import (
    garch_volatility,
    garch_volatility_panel,
    realized_volatility,
)

__all__ = [
    "ADFResult",
    "BacktestResult",
    "CointegrationResult",
    "REGIME_NAMES",
    "adf_test",
    "backtest_positions",
    "cointegration_test",
    "cornish_fisher_cvar",
    "cornish_fisher_var",
    "deflated_sharpe_ratio",
    "detect_regimes",
    "detect_regimes_panel",
    "garch_volatility",
    "garch_volatility_panel",
    "half_life",
    "historical_cvar",
    "historical_var",
    "max_drawdown",
    "momentum_signal",
    "newey_west_tstat",
    "realized_volatility",
    "run_backtest",
    "sharpe_ratio",
    "sortino_ratio",
    "stationary_bootstrap_sharpe_ci",
    "walk_forward_positions",
]
