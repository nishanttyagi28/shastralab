from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel
from scipy.stats import ks_2samp

PSI_WARN_THRESHOLD = 0.10
PSI_ALERT_THRESHOLD = 0.25
KS_ALPHA = 0.05
_EPS = 1e-6


class DriftAlert(BaseModel):
    kind: str
    metric: str
    statistic: float
    threshold: float
    drifted: bool
    message: str


class MonitoringReport(BaseModel):
    status: Literal["ok", "warning", "alert"]
    alerts: list[DriftAlert]
    feature_metrics: dict[str, dict[str, float]]


def _finite_array(values: Sequence[float] | np.ndarray | pd.Series) -> np.ndarray:
    arr = np.asarray(values, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        raise ValueError("sample has no finite values")
    return arr


def population_stability_index(
    expected: Sequence[float] | np.ndarray | pd.Series,
    actual: Sequence[float] | np.ndarray | pd.Series,
    bins: int = 10,
) -> float:
    if bins < 1:
        raise ValueError("bins must be >= 1")
    exp = _finite_array(expected)
    act = _finite_array(actual)
    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(exp, quantiles))
    if edges.size < 2:
        return 0.0 if bool(np.allclose(act, exp[0])) else 25.0
    full_edges = np.concatenate(([-np.inf], edges[1:-1], [np.inf]))
    exp_counts, _ = np.histogram(exp, bins=full_edges)
    act_counts, _ = np.histogram(act, bins=full_edges)
    exp_pct = np.clip(exp_counts / exp_counts.sum(), _EPS, None)
    act_pct = np.clip(act_counts / act_counts.sum(), _EPS, None)
    psi = np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))
    return float(psi)


def ks_drift_test(
    expected: Sequence[float] | np.ndarray | pd.Series,
    actual: Sequence[float] | np.ndarray | pd.Series,
) -> dict[str, float | bool]:
    exp = _finite_array(expected)
    act = _finite_array(actual)
    result = ks_2samp(exp, act)
    stat = float(result.statistic)
    p_value = float(result.pvalue)
    return {"stat": stat, "p_value": p_value, "drifted": bool(p_value < KS_ALPHA)}


def _z_shift(base: np.ndarray, current: np.ndarray) -> float:
    diff = float(current.mean() - base.mean())
    s_base = float(base.std(ddof=1)) if base.size > 1 else 0.0
    s_cur = float(current.std(ddof=1)) if current.size > 1 else 0.0
    dof = base.size + current.size - 2
    if dof > 0:
        pooled = math.sqrt(
            ((base.size - 1) * s_base**2 + (current.size - 1) * s_cur**2) / dof
        )
    else:
        pooled = 0.0
    se = pooled * math.sqrt(1.0 / base.size + 1.0 / current.size) if pooled > 0.0 else 0.0
    if se == 0.0:
        return 0.0 if diff == 0.0 else math.copysign(1e6, diff)
    return diff / se


def check_prediction_drift(
    baseline_preds: Sequence[float] | np.ndarray | pd.Series,
    current_preds: Sequence[float] | np.ndarray | pd.Series,
    baseline_errors: Sequence[float] | np.ndarray | pd.Series | None = None,
    current_errors: Sequence[float] | np.ndarray | pd.Series | None = None,
    z_threshold: float = 2.0,
) -> DriftAlert:
    base = _finite_array(baseline_preds)
    cur = _finite_array(current_preds)
    z_pred = _z_shift(base, cur)
    statistic = abs(z_pred)
    metric = "prediction_mean"
    message = f"prediction mean shift z={z_pred:+.2f} (threshold {z_threshold:.2f})"
    drifted = abs(z_pred) > z_threshold
    if baseline_errors is not None and current_errors is not None:
        base_err = _finite_array(baseline_errors)
        cur_err = _finite_array(current_errors)
        z_err = _z_shift(base_err, cur_err)
        if z_err > statistic:
            statistic = z_err
            metric = "prediction_error_mean"
            message = f"prediction error mean shift z={z_err:+.2f} (threshold {z_threshold:.2f})"
        if z_err > z_threshold:
            drifted = True
    return DriftAlert(
        kind="prediction",
        metric=metric,
        statistic=float(statistic),
        threshold=float(z_threshold),
        drifted=bool(drifted),
        message=message,
    )


def check_eval_drift(
    current_summary: dict[str, float],
    baseline_summary: dict[str, float],
    max_drop: float = 0.05,
) -> list[DriftAlert]:
    alerts: list[DriftAlert] = []
    for metric in sorted(set(current_summary) & set(baseline_summary)):
        current = float(current_summary[metric])
        baseline = float(baseline_summary[metric])
        drop = baseline - current
        if drop > max_drop:
            alerts.append(
                DriftAlert(
                    kind="eval",
                    metric=metric,
                    statistic=drop,
                    threshold=float(max_drop),
                    drifted=True,
                    message=(
                        f"{metric} dropped {drop:.4f} from {baseline:.4f} to {current:.4f} "
                        f"(max_drop={max_drop:.4f})"
                    ),
                )
            )
    return alerts


def _feature_columns(features: Any) -> dict[str, np.ndarray]:
    if isinstance(features, pd.DataFrame):
        return {str(c): features[c].to_numpy(dtype=float) for c in features.columns}
    if isinstance(features, dict):
        return {str(k): np.asarray(v, dtype=float) for k, v in features.items()}
    arr = np.asarray(features, dtype=float)
    if arr.ndim == 1:
        return {"feature_0": arr}
    if arr.ndim == 2:
        return {f"feature_{i}": arr[:, i] for i in range(arr.shape[1])}
    raise ValueError("features must be 1D, 2D, a dict of columns, or a DataFrame")


def run_monitoring_report(
    expected_features: Any,
    current_features: Any,
    baseline_preds: Sequence[float] | np.ndarray | pd.Series,
    current_preds: Sequence[float] | np.ndarray | pd.Series,
    current_eval: dict[str, float] | None = None,
    baseline_eval: dict[str, float] | None = None,
) -> MonitoringReport:
    expected_cols = _feature_columns(expected_features)
    current_cols = _feature_columns(current_features)
    shared = sorted(set(expected_cols) & set(current_cols))
    if not shared:
        raise ValueError("expected and current features share no columns")
    alerts: list[DriftAlert] = []
    feature_metrics: dict[str, dict[str, float]] = {}
    for name in shared:
        psi = population_stability_index(expected_cols[name], current_cols[name])
        ks = ks_drift_test(expected_cols[name], current_cols[name])
        ks_stat = float(ks["stat"])
        ks_p = float(ks["p_value"])
        feature_metrics[name] = {"psi": psi, "ks_stat": ks_stat, "ks_p_value": ks_p}
        if psi >= PSI_ALERT_THRESHOLD or bool(ks["drifted"]):
            alerts.append(
                DriftAlert(
                    kind="data",
                    metric=name,
                    statistic=psi,
                    threshold=PSI_ALERT_THRESHOLD,
                    drifted=True,
                    message=f"{name}: PSI={psi:.4f}, KS stat={ks_stat:.4f} p={ks_p:.4g}",
                )
            )
        elif psi >= PSI_WARN_THRESHOLD:
            alerts.append(
                DriftAlert(
                    kind="data",
                    metric=name,
                    statistic=psi,
                    threshold=PSI_WARN_THRESHOLD,
                    drifted=False,
                    message=f"{name}: PSI={psi:.4f} above warning level {PSI_WARN_THRESHOLD}",
                )
            )
    pred_alert = check_prediction_drift(baseline_preds, current_preds)
    if pred_alert.drifted:
        alerts.append(pred_alert)
    if current_eval is not None and baseline_eval is not None:
        alerts.extend(check_eval_drift(current_eval, baseline_eval))
    if any(a.drifted for a in alerts):
        status: Literal["ok", "warning", "alert"] = "alert"
    elif alerts:
        status = "warning"
    else:
        status = "ok"
    return MonitoringReport(status=status, alerts=alerts, feature_metrics=feature_metrics)
