# ruff: noqa: E402, I001
from __future__ import annotations

import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from shastralab import config  # noqa: E402
from shastralab.cli import ingest_fixtures  # noqa: E402
from shastralab.contagion import align, spillover  # noqa: E402
from shastralab.pit import snapshot  # noqa: E402
from shastralab.quant.portfolio import hrp_weights  # noqa: E402
from shastralab.wargame import (  # noqa: E402
    aum_sweep, hedge, liquidity, montecarlo, reverse, scenarios,
)
AS_OF = datetime(2020, 2, 14, 23, 59, tzinfo=UTC)
BOOK = ["AAPL", "MSFT", "RELIANCE.NS", "HDFCBANK.NS", "BTC-USD", "ETH-USD", "SPY", "GLD", "TLT"]
HEDGES = ["^NSEI", "SPY", "TLT", "GLD"]

def _panel(snap: snapshot.Snapshot, tickers: list[str]) -> pd.DataFrame:
    return align.returns_panel(snapshot.bars_tr(snap, tickers)).dropna(how="any")

def _killer(snap: snapshot.Snapshot, weights: pd.Series) -> None:
    tickers, w = list(weights.index), weights.to_numpy()
    model = montecarlo.regime_model(snap, tickers)
    for label, state in (("calm", 0), ("crisis", 2)):
        k = reverse.killer_shock(model.mus[state], model.covs[state], w, 0.15)
        _p, one_in = reverse.student_tails(k.distance, model.nu)
        top = reverse.top_contributors(k.shock, w, tickers, k=3)
        print(f"killer[{label}] d={k.distance:.3f} 1-in-{one_in:.1f} top={top}")

def main() -> int:
    if not Path(config.PIT_PATH).exists():
        ingest_fixtures()
    with snapshot.freeze(AS_OF) as snap:
        weights = hrp_weights(_panel(snap, BOOK))
        print("weights", {k: round(float(v), 4) for k, v in weights.items()})
        library = scenarios.library(snap, list(weights.index))
        for scenario in library:
            res = montecarlo.simulate(
                snap, weights, scenario, horizon=10, n_paths=1000, aum=1e7, seed=42
            )
            print(
                f"{res.scenario:22s} surv={res.survival:.3f} "
                f"CI=[{res.survival_ci[0]:.3f},{res.survival_ci[1]:.3f}] "
                f"cvar95={res.cvar95:.4f} cvar99={res.cvar99:.4f} "
                f"p_liq={res.p_liquidation:.3f} ruin_med={res.median_time_to_ruin}"
            )
        _killer(snap, weights)
        sweep = aum_sweep(
            snap, weights, library[0], [1e6, 1e9, 1e10, 1e11],
            horizon=10, n_paths=500, seed=42,
        )
        print(sweep.to_string(index=False))
        dy = spillover.rolling_dy(snap, ["^NSEI", "^GSPC", "BTC-USD"], window=60, lags=2)
        if len(dy):
            last = dy.iloc[-1]
            net = {t: round(float(last[f"net_{t}"]), 2) for t in ("^NSEI", "^GSPC", "BTC-USD")}
            print("dy total", round(float(last["total"]), 2), "net", net)
        tickers = list(weights.index)
        wide = _panel(snap, list(dict.fromkeys(tickers + HEDGES)))
        book_pnl = wide[tickers].to_numpy() @ weights.to_numpy()
        hedge_pnl = wide[HEDGES].to_numpy()
        profiles = liquidity.adv_profiles(snap, HEDGES)
        cost = np.array([0.5 * profiles[t].spread for t in HEDGES])
        h = hedge.cvar_hedge(book_pnl, hedge_pnl, cost, 0.002, (-1.0, 1.0), 0.95)
        before = hedge.cvar_loss(book_pnl, 0.95)
        after = hedge.cvar_loss(book_pnl + hedge_pnl @ h, 0.95)
        print("hedge", dict(zip(HEDGES, np.round(h, 3), strict=False)))
        print(f"hedge cvar95 {before:.4f} -> {after:.4f}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
