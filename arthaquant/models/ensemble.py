"""Quantile/conformal forecasting and regime-conditional stacking ensemble."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from arthaquant.config import SEED

REGIMES = ("Bull", "Sideways", "Stress")
_INT_REGIMES = {0: "Stress", 1: "Sideways", 2: "Bull"}
_EXCLUDED_COLUMNS = {
    "date",
    "ticker",
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
    "regime",
    "regime_name",
    "target",
    "patchtst_pred",
}


@dataclass(frozen=True)
class QuantileForecast:
    ticker: str
    horizon_days: int
    q10: float
    q50: float
    q90: float
    conformal_lower: float
    conformal_upper: float
    model: str


@dataclass(frozen=True)
class MultiHorizonReport:
    forecasts: list[QuantileForecast]
    metrics: dict[int, dict[str, dict[str, float]]]
    regime_weights: pd.DataFrame


def _as_2d(values: Any) -> np.ndarray:
    arr = (
        values.to_numpy(dtype=float)
        if isinstance(values, pd.DataFrame)
        else np.asarray(values, dtype=float)
    )
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError(f"expected 2-D feature array, got shape {arr.shape}")
    return arr


def _as_1d(values: Any) -> np.ndarray:
    if isinstance(values, (pd.Series, pd.DataFrame)):
        arr = values.to_numpy(dtype=float)
    else:
        arr = np.asarray(values, dtype=float)
    arr = arr.reshape(-1)
    return arr


def _column_median(x: np.ndarray) -> np.ndarray:
    med = np.zeros(x.shape[1], dtype=float)
    for j in range(x.shape[1]):
        finite = x[:, j][np.isfinite(x[:, j])]
        if len(finite):
            med[j] = float(np.median(finite))
    return med


def _fill_nonfinite(x: np.ndarray, med: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(x), x, med[None, :])


def fit_lgbm_quantiles(
    X_train: pd.DataFrame | np.ndarray,
    y_train: pd.Series | np.ndarray,
    quantiles: Sequence[float] = (0.1, 0.5, 0.9),
    seed: int = SEED,
) -> dict[float, LGBMRegressor]:
    x = _as_2d(X_train)
    y = _as_1d(y_train)
    if len(x) != len(y):
        raise ValueError("X_train and y_train length mismatch")
    med = _column_median(x)
    xf = _fill_nonfinite(x, med)
    models: dict[float, LGBMRegressor] = {}
    for q in quantiles:
        model = LGBMRegressor(
            objective="quantile",
            alpha=float(q),
            n_estimators=60,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=10,
            random_state=seed,
            n_jobs=1,
            verbosity=-1,
        )
        model.fit(xf, y)
        models[float(q)] = model
    return models


def predict_lgbm_quantiles(
    models: Mapping[float, LGBMRegressor],
    X: pd.DataFrame | np.ndarray,
    quantiles: Sequence[float] | None = None,
) -> np.ndarray:
    x = _as_2d(X)
    qs = (
        sorted(float(q) for q in quantiles)
        if quantiles is not None
        else sorted(float(q) for q in models)
    )
    cols = [np.asarray(models[q].predict(x), dtype=float).reshape(-1) for q in qs]
    preds = np.column_stack(cols)
    return np.maximum.accumulate(preds, axis=1)


def conformal_intervals(
    y_cal: np.ndarray | pd.Series,
    y_pred_cal: np.ndarray | pd.Series,
    y_pred_test: np.ndarray | pd.Series,
    alpha: float = 0.2,
) -> tuple[np.ndarray, np.ndarray, float]:
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    cal = _as_1d(y_cal)
    pred_cal = _as_1d(y_pred_cal)
    pred_test = _as_1d(y_pred_test)
    if len(cal) != len(pred_cal):
        raise ValueError("calibration arrays length mismatch")
    if len(cal) == 0:
        raise ValueError("calibration set is empty")
    scores = np.abs(cal - pred_cal)
    n = len(scores)
    level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha))) / n)
    q_hat = float(np.quantile(scores, level, method="higher"))
    return pred_test - q_hat, pred_test + q_hat, q_hat


def _regime_labels(regimes: Any, n: int) -> np.ndarray:
    if regimes is None:
        return np.full(n, "Sideways", dtype=object)
    if isinstance(regimes, pd.DataFrame) and "regime_name" in regimes.columns:
        values = regimes["regime_name"].to_numpy()
    elif isinstance(regimes, pd.Series):
        values = regimes.to_numpy()
    else:
        values = np.asarray(regimes)
    if len(values) != n:
        raise ValueError("regimes length mismatch")
    labels: list[str] = []
    for value in values:
        if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
            labels.append(_INT_REGIMES.get(int(value), str(int(value))))
        elif isinstance(value, float) and np.isfinite(value) and value.is_integer():
            labels.append(_INT_REGIMES.get(int(value), str(int(value))))
        else:
            labels.append(str(value))
    return np.asarray(labels, dtype=object)


class RegimeConditionalEnsemble:
    """Non-negative ridge stacking of LGBM/Ridge(/external base preds) per regime."""

    def __init__(
        self,
        *,
        min_regime_samples: int = 30,
        ridge_alpha: float = 1.0,
        seed: int = SEED,
        lgbm_params: dict[str, Any] | None = None,
    ) -> None:
        self.min_regime_samples = min_regime_samples
        self.ridge_alpha = ridge_alpha
        self.seed = seed
        self.lgbm_params = lgbm_params or {}
        self.model_names_: list[str] = []
        self.external_names_: list[str] = []
        self.global_weights_ = np.zeros(0)
        self.regime_weights_: dict[str, np.ndarray] = {}
        self.fallback_regimes_: set[str] = set()
        self.regime_counts_: dict[str, int] = {}
        self._median = np.zeros(0)

    def _external_arrays(
        self, n: int, base_predictions: Mapping[str, Any] | pd.DataFrame | None
    ) -> dict[str, np.ndarray]:
        if not self.external_names_:
            return {}
        if base_predictions is None:
            raise ValueError(f"base predictions required for {self.external_names_}")
        out: dict[str, np.ndarray] = {}
        for name in self.external_names_:
            if isinstance(base_predictions, pd.DataFrame):
                if name not in base_predictions.columns:
                    raise ValueError(f"missing base prediction column {name}")
                raw = base_predictions[name].to_numpy(dtype=float)
            else:
                if name not in base_predictions:
                    raise ValueError(f"missing base prediction {name}")
                raw = _as_1d(base_predictions[name])
            if len(raw) != n:
                raise ValueError(f"base prediction {name} length mismatch")
            out[name] = np.nan_to_num(raw.astype(float), nan=0.0, posinf=0.0, neginf=0.0)
        return out

    def _base_predictions(
        self,
        x: np.ndarray,
        base_predictions: Mapping[str, Any] | pd.DataFrame | None,
    ) -> dict[str, np.ndarray]:
        xf = _fill_nonfinite(x, self._median)
        preds = {
            "lgbm": np.asarray(self.lgbm_.predict(xf), dtype=float).reshape(-1),
            "ridge": np.asarray(
                self.ridge_.predict(self.scaler_.transform(xf)), dtype=float
            ).reshape(-1),
        }
        preds.update(self._external_arrays(len(xf), base_predictions))
        return preds

    def _solve_weights(self, P: np.ndarray, y: np.ndarray) -> np.ndarray:
        if P.shape[1] == 1:
            return np.ones(1)
        model = Ridge(alpha=self.ridge_alpha, positive=True, fit_intercept=False)
        model.fit(P, y)
        weights = np.asarray(model.coef_, dtype=float).reshape(-1)
        if not np.all(np.isfinite(weights)) or float(weights.sum()) <= 0.0:
            return np.full(P.shape[1], 1.0 / P.shape[1])
        return weights / float(weights.sum())

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        regimes: Any = None,
        base_predictions: Mapping[str, Any] | pd.DataFrame | None = None,
    ) -> RegimeConditionalEnsemble:
        x = _as_2d(X)
        target = _as_1d(y)
        if len(x) != len(target):
            raise ValueError("X and y length mismatch")
        self._median = _column_median(x)
        xf = _fill_nonfinite(x, self._median)
        self.scaler_ = StandardScaler().fit(xf)
        self.ridge_ = Ridge(alpha=self.ridge_alpha).fit(self.scaler_.transform(xf), target)
        params: dict[str, Any] = {
            "n_estimators": 80,
            "learning_rate": 0.05,
            "num_leaves": 15,
            "min_child_samples": 10,
            "random_state": self.seed,
            "n_jobs": 1,
            "verbosity": -1,
        }
        params.update(self.lgbm_params)
        self.lgbm_ = LGBMRegressor(**params).fit(xf, target)
        if isinstance(base_predictions, pd.DataFrame):
            self.external_names_ = list(base_predictions.columns)
        elif base_predictions is not None:
            self.external_names_ = list(base_predictions.keys())
        else:
            self.external_names_ = []
        self.model_names_ = ["lgbm", "ridge", *self.external_names_]
        train_preds = self._base_predictions(x, base_predictions)
        P = np.column_stack([train_preds[name] for name in self.model_names_])
        labels = _regime_labels(regimes, len(target))
        self.global_weights_ = self._solve_weights(P, target)
        self.regime_weights_ = {}
        self.fallback_regimes_ = set()
        self.regime_counts_ = {reg: int(np.sum(labels == reg)) for reg in REGIMES}
        for reg in REGIMES:
            mask = labels == reg
            if int(mask.sum()) >= self.min_regime_samples:
                self.regime_weights_[reg] = self._solve_weights(P[mask], target[mask])
            else:
                self.regime_weights_[reg] = self.global_weights_.copy()
                self.fallback_regimes_.add(reg)
        return self

    def predict_components(
        self,
        X: pd.DataFrame | np.ndarray,
        regimes: Any = None,
        base_predictions: Mapping[str, Any] | pd.DataFrame | None = None,
    ) -> dict[str, np.ndarray]:
        x = _as_2d(X)
        if x.shape[1] != len(self._median):
            raise ValueError(f"expected {len(self._median)} features, got {x.shape[1]}")
        preds = self._base_predictions(x, base_predictions)
        P = np.column_stack([preds[name] for name in self.model_names_])
        labels = _regime_labels(regimes, len(x))
        weights = np.vstack(
            [self.regime_weights_.get(str(label), self.global_weights_) for label in labels]
        )
        preds["ensemble"] = np.einsum("ij,ij->i", weights, P)
        return preds

    def predict(
        self,
        X: pd.DataFrame | np.ndarray,
        regimes: Any = None,
        base_predictions: Mapping[str, Any] | pd.DataFrame | None = None,
    ) -> np.ndarray:
        return self.predict_components(X, regimes, base_predictions)["ensemble"]

    def regime_weight_table(self) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for reg in REGIMES:
            weights = self.regime_weights_.get(reg, self.global_weights_)
            row: dict[str, Any] = {
                "regime": reg,
                "n_samples": int(self.regime_counts_.get(reg, 0)),
                "fallback": reg in self.fallback_regimes_,
            }
            row.update(
                {name: float(weights[i]) for i, name in enumerate(self.model_names_)}
            )
            rows.append(row)
        return pd.DataFrame(rows)


def _feature_columns(df: pd.DataFrame) -> list[str]:
    cols = [
        c
        for c in df.columns
        if c not in _EXCLUDED_COLUMNS
        and not str(c).startswith("fwd_")
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    if not cols:
        raise ValueError("features_df has no numeric feature columns")
    return cols


def _resolve_regimes(df: pd.DataFrame, regimes: Any) -> np.ndarray | None:
    if regimes is None:
        if "regime_name" in df.columns:
            return df["regime_name"].to_numpy()
        if "regime" in df.columns:
            return df["regime"].to_numpy()
        return None
    if isinstance(regimes, str):
        if regimes not in df.columns:
            raise ValueError(f"regime column {regimes!r} not in features_df")
        return df[regimes].to_numpy()
    if isinstance(regimes, pd.Series):
        if len(regimes) != len(df):
            raise ValueError("regimes length mismatch")
        return regimes.to_numpy()
    if isinstance(regimes, pd.DataFrame):
        col = "regime_name" if "regime_name" in regimes.columns else "regime"
        if col not in regimes.columns:
            raise ValueError("regimes DataFrame needs regime_name or regime column")
        keys = [k for k in ("date", "ticker") if k in df.columns and k in regimes.columns]
        if keys:
            right = regimes[keys + [col]].drop_duplicates(keys)
            return df[keys].merge(right, on=keys, how="left")[col].to_numpy()
        if len(regimes) == len(df):
            return regimes[col].to_numpy()
        raise ValueError("could not align regimes DataFrame with features_df")
    arr = np.asarray(regimes)
    if len(arr) != len(df):
        raise ValueError("regimes length mismatch")
    return arr


def _base_for(
    patch_values: np.ndarray | None, pos: np.ndarray
) -> dict[str, np.ndarray] | None:
    if patch_values is None:
        return None
    return {"patchtst": patch_values[pos]}


def _target_for_horizon(g: pd.DataFrame, horizon: int, single_horizon: bool) -> pd.Series:
    col = f"fwd_ret_{horizon}d"
    if col in g.columns:
        return g[col].astype(float)
    if single_horizon and "target" in g.columns:
        return g["target"].astype(float)
    price_col = "adj_close" if "adj_close" in g.columns else (
        "close" if "close" in g.columns else None
    )
    if price_col is None:
        raise ValueError(
            f"no forward-return column {col} and no adj_close/close price column"
        )
    price = g[price_col].astype(float)
    return price.shift(-horizon) / price - 1.0


def multi_horizon_forecast(
    features_df: pd.DataFrame,
    horizons: Sequence[int] = (1, 5, 21),
    regimes: Any = None,
    seed: int = SEED,
) -> MultiHorizonReport:
    horizons = tuple(int(h) for h in horizons)
    if not horizons or any(h <= 0 for h in horizons):
        raise ValueError("horizons must be positive integers")
    if features_df.empty:
        raise ValueError("features_df is empty")
    df = features_df.copy().reset_index(drop=True)
    if "ticker" not in df.columns:
        df["ticker"] = "UNKNOWN"
    df["ticker"] = df["ticker"].fillna("UNKNOWN")
    if "date" not in df.columns:
        df["date"] = np.arange(len(df))
    regime_values = _resolve_regimes(df, regimes)
    if regime_values is not None:
        df["_regime"] = regime_values
    feature_cols = _feature_columns(df)
    has_patch = "patchtst_pred" in df.columns
    model_order = ["lgbm", "ridge"] + (["patchtst"] if has_patch else []) + ["ensemble"]
    acc: dict[int, dict[str, dict[str, list[np.ndarray]]]] = {
        h: {m: {"y": [], "pred": [], "lo": [], "hi": []} for m in model_order}
        for h in horizons
    }
    weight_rows: list[dict[str, Any]] = []
    forecasts: list[QuantileForecast] = []

    for ticker, group in df.groupby("ticker", sort=True):
        group = group.sort_values("date", kind="mergesort").reset_index(drop=True)
        for h in horizons:
            target = _target_for_horizon(group, h, single_horizon=len(horizons) == 1)
            mask = target.notna().to_numpy()
            g = group[mask].reset_index(drop=True)
            y = target.to_numpy(dtype=float)[mask]
            min_rows = 50 + 2 * h
            if len(g) < min_rows:
                raise ValueError(
                    f"{ticker} horizon {h}: need at least {min_rows} usable rows, got {len(g)}"
                )
            n = len(g)
            n_train = int(n * 0.6)
            cal_start = n_train
            test_start = n_train + int(n * 0.2)
            train_end = cal_start - h
            cal_end = test_start - h
            if train_end <= 20 or cal_end <= cal_start:
                raise ValueError(f"{ticker} horizon {h}: not enough rows for purged split")
            pos_train = np.arange(0, train_end)
            pos_cal = np.arange(cal_start, cal_end)
            pos_test = np.arange(test_start, n)
            X = g[feature_cols].to_numpy(dtype=float)
            X_train, X_cal, X_test = X[pos_train], X[pos_cal], X[pos_test]
            y_train, y_cal, y_test = y[pos_train], y[pos_cal], y[pos_test]
            patch_values = (
                g["patchtst_pred"].to_numpy(dtype=float) if has_patch else None
            )

            if "_regime" in g.columns:
                all_regimes = g["_regime"].to_numpy()
                regimes_train = all_regimes[pos_train]
                regimes_cal = all_regimes[pos_cal]
                regimes_test = all_regimes[pos_test]
            else:
                regimes_train = regimes_cal = regimes_test = None

            ensemble = RegimeConditionalEnsemble(seed=seed).fit(
                X_train,
                y_train,
                regimes=regimes_train,
                base_predictions=_base_for(patch_values, pos_train),
            )
            cal_pred = ensemble.predict_components(
                X_cal,
                regimes=regimes_cal,
                base_predictions=_base_for(patch_values, pos_cal),
            )
            test_pred = ensemble.predict_components(
                X_test,
                regimes=regimes_test,
                base_predictions=_base_for(patch_values, pos_test),
            )
            for name in model_order:
                lo, hi, _ = conformal_intervals(
                    y_cal, cal_pred[name], test_pred[name], alpha=0.2
                )
                acc[h][name]["y"].append(y_test)
                acc[h][name]["pred"].append(test_pred[name])
                acc[h][name]["lo"].append(lo)
                acc[h][name]["hi"].append(hi)

            quantile_models = fit_lgbm_quantiles(X_train, y_train, seed=seed)
            q_cal = predict_lgbm_quantiles(quantile_models, X_cal)
            q_test = predict_lgbm_quantiles(quantile_models, X_test)
            lo_q, hi_q, _ = conformal_intervals(
                y_cal, q_cal[:, 1], q_test[:, 1], alpha=0.2
            )
            forecasts.append(
                QuantileForecast(
                    ticker=str(ticker),
                    horizon_days=h,
                    q10=float(q_test[-1, 0]),
                    q50=float(q_test[-1, 1]),
                    q90=float(q_test[-1, 2]),
                    conformal_lower=float(lo_q[-1]),
                    conformal_upper=float(hi_q[-1]),
                    model="lgbm_quantile",
                )
            )
            table = ensemble.regime_weight_table()
            for _, row in table.iterrows():
                record: dict[str, Any] = {"horizon": h, "ticker": str(ticker)}
                record.update(row.to_dict())
                weight_rows.append(record)

    metrics: dict[int, dict[str, dict[str, float]]] = {}
    for h in horizons:
        metrics[h] = {}
        for name in model_order:
            y_true = np.concatenate(acc[h][name]["y"])
            pred = np.concatenate(acc[h][name]["pred"])
            lo = np.concatenate(acc[h][name]["lo"])
            hi = np.concatenate(acc[h][name]["hi"])
            metrics[h][name] = {
                "rmse": float(np.sqrt(np.mean((pred - y_true) ** 2))),
                "mae": float(np.mean(np.abs(pred - y_true))),
                "coverage": float(np.mean((y_true >= lo) & (y_true <= hi))),
            }
    weights_df = pd.DataFrame(weight_rows)
    if not weights_df.empty:
        leading = ["horizon", "ticker", "regime", "n_samples", "fallback"]
        cols = [c for c in leading if c in weights_df.columns] + [
            c for c in weights_df.columns if c not in leading
        ]
        weights_df = (
            weights_df[cols]
            .sort_values(["horizon", "ticker", "regime"])
            .reset_index(drop=True)
        )
    return MultiHorizonReport(
        forecasts=forecasts, metrics=metrics, regime_weights=weights_df
    )
