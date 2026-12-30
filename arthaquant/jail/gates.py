"""Overfit Jail gates G0..G7 as pure functions returning GateResult."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel

from arthaquant import config
from arthaquant.jail.autopsy import Autopsy
from arthaquant.jail.reality_check import whites_reality_check
from arthaquant.pit import leakage
from arthaquant.quant.cpcv import cpcv_evaluate
from arthaquant.quant.stats import deflated_sharpe_ratio, sharpe_ratio


class GateResult(BaseModel):
    gate: str
    passed: bool
    value: float
    threshold: float
    detail: str


class TrialReport(BaseModel):
    trial_id: str
    family: str
    dsl_text: str
    ast_sha256: str
    snapshot_hash: str
    cert_hash: str | None
    created_at: str
    metrics: dict[str, float]
    gates: list[GateResult]
    verdict: Literal["PROMOTED", "JAILED"]
    autopsy: Autopsy
    oos_returns_path: str


def _result(gate: str, passed: bool, value: float, threshold: float,
            detail: str) -> GateResult:
    return GateResult(gate=gate, passed=passed, value=float(value),
                      threshold=float(threshold), detail=detail)


def gate_g0(cert: leakage.Certificate) -> GateResult:
    passed = cert.verdict == "ZERO_LEAKAGE_DETECTED"
    return _result("G0", passed, 1.0 if passed else 0.0, 1.0, f"verdict={cert.verdict}")


def gate_g1(returns: pd.Series, changes: int) -> GateResult:
    n = len(returns)
    ratio = min(1.0, n / config.JAIL_MIN_OOS_BARS,
                changes / config.JAIL_MIN_POSITION_CHANGES)
    passed = n >= config.JAIL_MIN_OOS_BARS and changes >= config.JAIL_MIN_POSITION_CHANGES
    return _result("G1", passed, ratio, 1.0, f"oos_bars={n} position_changes={changes}")


def gate_g2(returns: pd.Series) -> GateResult:
    if len(returns) < 12:
        return _result("G2", False, 0.0, 0.0, "insufficient returns for CPCV")
    paths = cpcv_evaluate(returns, purge=5, embargo=5).oos_sharpe.iloc[:, 0].to_numpy(float)
    median, frac = float(np.nanmedian(paths)), float(np.mean(paths > 0.0))
    passed = median > config.JAIL_MIN_MEDIAN_SHARPE and frac >= config.JAIL_MIN_POSITIVE_PATH_FRAC
    detail = f"median_oos_sharpe={median:.4f} positive_frac={frac:.3f} splits={len(paths)}"
    return _result("G2", passed, median, 0.0, detail)


def gate_g3(base: pd.Series, variants: pd.DataFrame) -> GateResult:
    frame = pd.concat({"base": base, **{c: variants[c] for c in variants.columns}}, axis=1)
    pbo = float(cpcv_evaluate(frame.sort_index().fillna(0.0), purge=5, embargo=5).pbo)
    detail = f"pbo={pbo:.4f} strategies={frame.shape[1]}"
    return _result("G3", pbo <= config.JAIL_MAX_PBO, pbo, config.JAIL_MAX_PBO, detail)


def gate_g4(returns: pd.Series, n_trials: int) -> GateResult:
    dsr = float(deflated_sharpe_ratio(returns, n_trials=max(1, n_trials)))
    detail = f"dsr={dsr:.4f} n_trials={n_trials}"
    return _result("G4", dsr >= config.JAIL_MIN_DSR, dsr, config.JAIL_MIN_DSR, detail)


def gate_g5(excess: np.ndarray, n_boot: int = 500) -> GateResult:
    p = float(whites_reality_check(excess, n_boot=n_boot))
    arr = np.asarray(excess)
    k = int(arr.shape[-1]) if arr.ndim > 1 else 1
    return _result("G5", p <= config.JAIL_MAX_RC_P, p, config.JAIL_MAX_RC_P,
                   f"white_rc_p={p:.4f} family_size={k}")


def gate_g6(stress_returns: pd.Series) -> GateResult:
    s = float(sharpe_ratio(stress_returns))
    mult = config.JAIL_COST_STRESS_MULT
    return _result("G6", s > 0.0, s, 0.0, f"stress_{mult:g}x_sharpe={s:.4f}")


def gate_g7(variants: pd.DataFrame, base_sharpe: float) -> GateResult:
    if variants.shape[1] == 0:
        frac, detail = 1.0, "no numeric variants"
    else:
        sharpes = [sharpe_ratio(variants[c]) for c in variants.columns]
        frac = float(np.mean([s >= 0.5 * base_sharpe for s in sharpes]))
        detail = f"stable={int(round(frac * len(sharpes)))}/{len(sharpes)}"
    return _result("G7", frac >= config.JAIL_MIN_PARAM_STABLE_FRAC, frac,
                   config.JAIL_MIN_PARAM_STABLE_FRAC, detail)
