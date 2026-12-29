"""PatchTST: patch time-series transformer for 5-day forward return and realized vol."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from torch import Tensor, nn

from arthaquant.config import SEED

FEATURES = ["ret_1d", "vol_5d", "vol_20d", "hl_range", "vol_z", "mom_20d"]
TARGETS = ["fwd_return", "fwd_rv"]
BASELINES = ("naive", "ridge", "patchtst")


@dataclass(frozen=True)
class Scaler:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray) -> Scaler:
        flat = np.asarray(values, dtype=np.float64).reshape(-1, values.shape[-1])
        std = flat.std(axis=0)
        return cls(flat.mean(axis=0), np.where(std > 0, std, 1.0))

    def transform(self, values: np.ndarray) -> np.ndarray:
        return ((np.asarray(values, dtype=np.float64) - self.mean) / self.std).astype(np.float32)

    def inverse(self, values: np.ndarray) -> np.ndarray:
        return (np.asarray(values, dtype=np.float64) * self.std + self.mean).astype(np.float32)


@dataclass(frozen=True)
class Windows:
    x: np.ndarray  # (N, seq_len, n_features)
    y: np.ndarray  # (N, 2 * horizon): interleaved [ret_1d, rv_1d, ..., ret_hd, rv_hd]
    naive: np.ndarray  # (N, 2 * horizon): trailing realized return / vol, causal
    dates: np.ndarray  # date of the last observed bar
    label_end: np.ndarray  # date on which the label window closes
    horizon: int


@dataclass(frozen=True)
class EvalReport:
    metrics: dict[str, dict[str, dict[str, float]]]  # model -> target -> metric
    n_val: int
    n_folds: int
    n_train_last: int


def _panel(prices: pd.DataFrame, ticker: str, horizon: int) -> pd.DataFrame:
    df = prices[prices["ticker"] == ticker].sort_values("date").reset_index(drop=True)
    if df.empty:
        raise ValueError(f"no prices for {ticker}")
    close = df["adj_close"].astype(float)
    logret = np.log(close).diff()
    lvol = np.log1p(df["volume"].astype(float))
    out = pd.DataFrame({"date": df["date"]})
    out["ret_1d"] = logret
    out["vol_5d"] = logret.rolling(5).std()
    out["vol_20d"] = logret.rolling(20).std()
    out["hl_range"] = (df["high"] - df["low"]) / df["close"]
    out["vol_z"] = (lvol - lvol.rolling(20).mean()) / lvol.rolling(20).std()
    out["mom_20d"] = close / close.shift(20) - 1.0
    sq = logret**2
    for k in range(1, horizon + 1):
        out[f"fwd_ret_{k}d"] = close.shift(-k) / close - 1.0
        out[f"rv_{k}d"] = np.sqrt(sq.shift(-k).rolling(k).mean())
        out[f"naive_ret_{k}d"] = close / close.shift(k) - 1.0
        out[f"naive_rv_{k}d"] = np.sqrt(sq.rolling(k).mean())
    return out


def make_windows(
    prices: pd.DataFrame, ticker: str, *, seq_len: int = 32, horizon: int = 5
) -> Windows:
    panel = _panel(prices, ticker, horizon)
    target_cols = [f"{name}_{k}d" for k in range(1, horizon + 1) for name in ("fwd_ret", "rv")]
    naive_cols = [f"naive_{name}_{k}d" for k in range(1, horizon + 1) for name in ("ret", "rv")]
    filled = panel[FEATURES + target_cols + naive_cols].notna().all(axis=1).to_numpy()
    rows = np.flatnonzero(filled)
    if len(rows) < seq_len + 1:
        raise ValueError(f"{ticker}: only {len(rows)} usable rows, need > {seq_len}")
    start, stop = int(rows[0]), int(rows[-1]) + 1
    if not filled[start:stop].all():
        raise ValueError(f"{ticker}: gaps in feature/target panel")
    ends = np.arange(start + seq_len - 1, stop)
    idx = ends[:, None] + np.arange(-seq_len + 1, 1)
    dates = panel["date"].to_numpy()[ends]
    return Windows(
        x=panel[FEATURES].to_numpy(np.float32)[idx],
        y=panel[target_cols].to_numpy(np.float32)[ends],
        naive=panel[naive_cols].to_numpy(np.float32)[ends],
        dates=dates,
        label_end=panel["date"].to_numpy()[ends + horizon],
        horizon=horizon,
    )


def walk_forward_folds(
    dates: np.ndarray, label_end: np.ndarray, *, n_folds: int = 3
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding train folds with a full horizon purge between train labels and val inputs."""
    d = np.asarray(dates)
    lbl = np.asarray(label_end)
    blocks = np.array_split(np.unique(d), n_folds + 1)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for block in blocks[1:]:
        val_mask = (d >= block[0]) & (d <= block[-1])
        train_mask = lbl < block[0]
        folds.append((np.flatnonzero(train_mask), np.flatnonzero(val_mask)))
    return folds


class PatchTST(nn.Module):
    def __init__(
        self,
        n_features: int,
        seq_len: int,
        horizon: int = 5,
        patch_len: int = 8,
        stride: int = 4,
        d_model: int = 32,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if patch_len > seq_len:
            raise ValueError(f"patch_len {patch_len} exceeds seq_len {seq_len}")
        self.config: dict[str, Any] = {
            "n_features": n_features,
            "seq_len": seq_len,
            "horizon": horizon,
            "patch_len": patch_len,
            "stride": stride,
            "d_model": d_model,
            "n_heads": n_heads,
            "n_layers": n_layers,
            "d_ff": d_ff,
            "dropout": dropout,
        }
        self.patch_len = patch_len
        self.stride = stride
        self.n_patches = (seq_len - patch_len) // stride + 1
        self.patch_embed = nn.Linear(patch_len * n_features, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.n_patches, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, horizon * len(TARGETS))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x: Tensor) -> Tensor:
        # x: (batch, seq_len, n_features)
        patches = x.unfold(1, self.patch_len, self.stride).transpose(2, 3).flatten(2)
        h = self.patch_embed(patches) + self.pos_embed
        h = self.encoder(h)
        return self.head(self.norm(h.mean(dim=1)))

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> PatchTST:
        return cls(**config)


def train_model(
    model: PatchTST,
    x: np.ndarray,
    y: np.ndarray,
    *,
    epochs: int = 5,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = SEED,
) -> list[float]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()
    xt = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
    yt = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))
    losses: list[float] = []
    n = len(xt)
    model.train()
    for _ in range(epochs):
        order = rng.permutation(n)
        total = 0.0
        for start in range(0, n, batch_size):
            batch = order[start : start + batch_size]
            opt.zero_grad()
            idx = torch.as_tensor(batch, dtype=torch.long)
            loss = loss_fn(model(xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(batch)
        losses.append(total / n)
    model.eval()
    return losses


def predict(model: PatchTST, x: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))).numpy()


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    true = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    ic = float(spearmanr(true, pred).statistic) if np.std(pred) > 0 else 0.0
    return {
        "rmse": float(np.sqrt(np.mean((pred - true) ** 2))),
        "mae": float(np.mean(np.abs(pred - true))),
        "dir_acc": float(np.mean(np.sign(pred) == np.sign(true))),
        "ic": ic if np.isfinite(ic) else 0.0,
    }


def walk_forward_eval(
    prices: pd.DataFrame,
    ticker: str,
    *,
    seq_len: int = 32,
    horizon: int = 5,
    n_folds: int = 3,
    epochs: int = 5,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = SEED,
    **model_kwargs: Any,
) -> EvalReport:
    w = make_windows(prices, ticker, seq_len=seq_len, horizon=horizon)
    folds = walk_forward_folds(w.dates, w.label_end, n_folds=n_folds)
    preds: dict[str, list[np.ndarray]] = {name: [] for name in BASELINES}
    truths: list[np.ndarray] = []
    n_train_last = 0
    for train_idx, val_idx in folds:
        if len(train_idx) == 0 or len(val_idx) == 0:
            continue
        n_train_last = len(train_idx)
        feat_scaler = Scaler.fit(w.x[train_idx])
        target_scaler = Scaler.fit(w.y[train_idx])
        x_train = feat_scaler.transform(w.x[train_idx])
        y_train = target_scaler.transform(w.y[train_idx])
        x_val = feat_scaler.transform(w.x[val_idx])

        preds["naive"].append(w.naive[val_idx])
        ridge = Ridge(alpha=1.0).fit(x_train.reshape(len(train_idx), -1), y_train)
        preds["ridge"].append(
            target_scaler.inverse(ridge.predict(x_val.reshape(len(val_idx), -1)))
        )

        torch.manual_seed(seed)
        model = PatchTST(
            n_features=w.x.shape[-1], seq_len=seq_len, horizon=horizon, **model_kwargs
        )
        train_model(
            model, x_train, y_train, epochs=epochs, batch_size=batch_size, lr=lr, seed=seed
        )
        preds["patchtst"].append(target_scaler.inverse(predict(model, x_val)))
        truths.append(w.y[val_idx])
    if not truths:
        raise ValueError(f"{ticker}: no walk-forward folds with train and validation samples")

    y_true = np.concatenate(truths)
    step_slice = slice(-len(TARGETS), None)  # columns of the horizon-day forecast
    metrics: dict[str, dict[str, dict[str, float]]] = {}
    for name in BASELINES:
        y_pred = np.concatenate(preds[name])
        metrics[name] = {
            target: regression_metrics(y_true[:, step_slice][:, i], y_pred[:, step_slice][:, i])
            for i, target in enumerate(TARGETS)
        }
    return EvalReport(
        metrics=metrics, n_val=len(y_true), n_folds=len(truths), n_train_last=n_train_last
    )


def fit_patchtst(
    prices: pd.DataFrame,
    ticker: str,
    *,
    seq_len: int = 32,
    horizon: int = 5,
    epochs: int = 5,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = SEED,
    **model_kwargs: Any,
) -> tuple[PatchTST, Scaler, Scaler]:
    """Fit on all available windows; returns (model, feature_scaler, target_scaler)."""
    w = make_windows(prices, ticker, seq_len=seq_len, horizon=horizon)
    feat_scaler = Scaler.fit(w.x)
    target_scaler = Scaler.fit(w.y)
    torch.manual_seed(seed)
    model = PatchTST(n_features=w.x.shape[-1], seq_len=seq_len, horizon=horizon, **model_kwargs)
    train_model(
        model,
        feat_scaler.transform(w.x),
        target_scaler.transform(w.y),
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        seed=seed,
    )
    return model, feat_scaler, target_scaler


def save_checkpoint(
    path: str | Path, model: PatchTST, feature_scaler: Scaler, target_scaler: Scaler
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": model.config,
            "state_dict": model.state_dict(),
            "feature_scaler": {
                "mean": torch.from_numpy(feature_scaler.mean),
                "std": torch.from_numpy(feature_scaler.std),
            },
            "target_scaler": {
                "mean": torch.from_numpy(target_scaler.mean),
                "std": torch.from_numpy(target_scaler.std),
            },
        },
        out,
    )
    return out


def load_checkpoint(path: str | Path) -> tuple[PatchTST, Scaler, Scaler]:
    blob = torch.load(path, map_location="cpu", weights_only=True)
    model = PatchTST.from_config(blob["config"])
    model.load_state_dict(blob["state_dict"])
    model.eval()

    def _scaler(key: str) -> Scaler:
        return Scaler(blob[key]["mean"].numpy(), blob[key]["std"].numpy())

    return model, _scaler("feature_scaler"), _scaler("target_scaler")


def main() -> None:
    from arthaquant.config import TICKERS
    from arthaquant.data.market import load_prices

    prices = load_prices()
    for ticker in TICKERS:
        report = walk_forward_eval(prices, ticker, epochs=8, n_folds=3, seed=SEED)
        print(f"\n{ticker}  val={report.n_val}  folds={report.n_folds}")
        for name, targets in report.metrics.items():
            for target, m in targets.items():
                print(
                    f"  {name:<9} {target:<10} rmse={m['rmse']:.4f} mae={m['mae']:.4f} "
                    f"dir={m['dir_acc']:.3f} ic={m['ic']:.3f}"
                )


if __name__ == "__main__":
    main()
