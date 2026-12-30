"""Versioned feature store with technical, fundamental (as-of safe) and macro features."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from shastralab.config import DATA_DIR
from shastralab.data.macro import compute_vol_skew_and_basis_proxies, macro_to_wide

FEATURE_STORE_DIR = DATA_DIR / "feature_store"

TECH_FEATURES = [
    "ret_1d",
    "ret_5d",
    "ret_21d",
    "vol_5d",
    "vol_21d",
    "rsi_14",
    "volume_z_21d",
    "vol_skew_21d",
    "carry_proxy_21d",
]
FUNDAMENTAL_FEATURES = [
    "filing_count",
    "filing_revenue_yoy_pct",
    "filing_operating_margin_pct",
    "filing_net_margin_pct",
]
MACRO_FEATURES = ["us10y_chg", "dxy_chg", "crude_chg", "india_vix_level", "vix_realized_spread"]
FEATURE_COLUMNS = TECH_FEATURES + FUNDAMENTAL_FEATURES + MACRO_FEATURES


@dataclass(frozen=True)
class FeatureVersion:
    version_hash: str
    name: str
    created_at: str
    rows: int
    cols: int
    feature_names: list[str]
    path: Path


def _rsi(price: pd.Series, window: int = 14) -> pd.Series:
    delta = price.diff()
    gain = delta.clip(lower=0.0).rolling(window).mean()
    loss = (-delta.clip(upper=0.0)).rolling(window).mean()
    rs = gain / loss.replace(0.0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    return rsi.where(loss != 0.0, np.where(gain > 0.0, 100.0, 50.0))


def _macro_features(macro_df: pd.DataFrame | None, dates: pd.Series) -> pd.DataFrame:
    wide = macro_to_wide(macro_df)
    raw_dates = sorted(set(dates.tolist()))
    out = pd.DataFrame({"date": raw_dates})
    left = (
        pd.DataFrame({"_ts": pd.to_datetime(out["date"])})
        .sort_values("_ts")
        .reset_index(drop=True)
    )
    specs = [
        ("us10y_chg", "us10y", "diff"),
        ("dxy_chg", "dxy", "pct"),
        ("crude_chg", "crude", "pct"),
        ("india_vix_level", "india_vix", "level"),
    ]
    for feat, series, kind in specs:
        if series not in wide.columns:
            out[feat] = 0.0 if kind != "level" else np.nan
            continue
        s = wide[series].astype(float).dropna()
        if kind == "diff":
            values = s.diff()
        elif kind == "pct":
            values = s / s.shift(1) - 1.0
        else:
            values = s
        values = values.dropna()
        if values.empty:
            out[feat] = 0.0 if kind != "level" else np.nan
            continue
        right = pd.DataFrame(
            {"_ts": pd.to_datetime(values.index), feat: values.to_numpy(dtype=float)}
        )
        right = right.sort_values("_ts")
        merged = pd.merge_asof(left, right, on="_ts", direction="backward")
        col = merged[feat].to_numpy(dtype=float)
        if kind != "level":
            col = np.where(np.isfinite(col), col, 0.0)
        out[feat] = col
    return out


def _merge_fundamentals(df: pd.DataFrame, filings_df: pd.DataFrame | None) -> pd.DataFrame:
    metric_cols = [
        "filing_revenue_yoy_pct",
        "filing_operating_margin_pct",
        "filing_net_margin_pct",
    ]
    if filings_df is None or filings_df.empty:
        out = df.copy()
        out["filing_count"] = 0
        for col in metric_cols:
            out[col] = np.nan
        return out
    f = filings_df.copy()
    if "date" not in f.columns and "published_date" in f.columns:
        f = f.rename(columns={"published_date": "date"})
    if "ticker" not in f.columns or "date" not in f.columns:
        raise ValueError("filings_df must contain ticker and date columns")
    f = f.rename(
        columns={
            "revenue_yoy_pct": "filing_revenue_yoy_pct",
            "operating_margin_pct": "filing_operating_margin_pct",
            "net_margin_pct": "filing_net_margin_pct",
        }
    )
    for col in metric_cols:
        if col not in f.columns:
            f[col] = np.nan
    f["_ts"] = pd.to_datetime(f["date"])
    agg = (
        f.groupby(["ticker", "_ts"], as_index=False)
        .agg(
            filing_count=("_ts", "size"),
            filing_revenue_yoy_pct=("filing_revenue_yoy_pct", "mean"),
            filing_operating_margin_pct=("filing_operating_margin_pct", "mean"),
            filing_net_margin_pct=("filing_net_margin_pct", "mean"),
        )
        .sort_values("_ts")
    )
    agg["filing_count"] = agg.groupby("ticker")["filing_count"].cumsum()
    frames: list[pd.DataFrame] = []
    for ticker, g in df.groupby("ticker", sort=False):
        g = g.copy()
        g["_ts"] = pd.to_datetime(g["date"])
        src = agg[agg["ticker"] == ticker].drop(columns=["ticker"]).sort_values("_ts")
        if src.empty:
            g["filing_count"] = 0
            for col in metric_cols:
                g[col] = np.nan
        else:
            g = pd.merge_asof(g.sort_values("_ts"), src, on="_ts", direction="backward")
            g["filing_count"] = g["filing_count"].fillna(0).astype(int)
        frames.append(g.drop(columns=["_ts"]))
    return pd.concat(frames, ignore_index=True)


def build_features(
    prices_df: pd.DataFrame,
    macro_df: pd.DataFrame | None = None,
    filings_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build per-ticker technical, as-of fundamental and macro features (no lookahead)."""
    if prices_df.empty:
        raise ValueError("prices_df is empty")
    frames: list[pd.DataFrame] = []
    for ticker, g in prices_df.groupby("ticker", sort=True):
        g = g.sort_values("date").reset_index(drop=True)
        price_col = "adj_close" if "adj_close" in g.columns else "close"
        price = g[price_col].astype(float)
        close = g["close"].astype(float) if "close" in g.columns else price
        logret = np.log(price).diff()
        volume = g["volume"].astype(float)
        vmean = volume.rolling(21).mean()
        vstd = volume.rolling(21).std().replace(0.0, np.nan)
        df = pd.DataFrame(
            {
                "date": g["date"],
                "ticker": ticker,
                "close": close.to_numpy(),
                "adj_close": price.to_numpy(),
                "ret_1d": price / price.shift(1) - 1.0,
                "ret_5d": price / price.shift(5) - 1.0,
                "ret_21d": price / price.shift(21) - 1.0,
                "vol_5d": logret.rolling(5).std() * np.sqrt(252),
                "vol_21d": logret.rolling(21).std() * np.sqrt(252),
                "rsi_14": _rsi(price),
                "volume_z_21d": (volume - vmean) / vstd,
            }
        )
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    proxies = compute_vol_skew_and_basis_proxies(prices_df, macro_df)
    proxy_cols = ["date", "ticker", "vol_skew_21d", "carry_proxy_21d", "vix_realized_spread"]
    out = out.merge(proxies[proxy_cols], on=["date", "ticker"], how="left")
    macro_frame = _macro_features(macro_df, out["date"])
    out = out.merge(macro_frame, on="date", how="left")
    out = _merge_fundamentals(out, filings_df)
    for col in FEATURE_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan
    ordered = ["date", "ticker", "close", "adj_close", *FEATURE_COLUMNS]
    return out[ordered].sort_values(["ticker", "date"]).reset_index(drop=True)


def _frame_hash(df: pd.DataFrame) -> str:
    cols = sorted(df.columns)
    canon = df[cols].copy()
    for col in cols:
        if pd.api.types.is_datetime64_any_dtype(canon[col]):
            canon[col] = canon[col].dt.strftime("%Y-%m-%dT%H:%M:%S")
    canon = canon.sort_values(cols, na_position="first", kind="mergesort").reset_index(drop=True)
    payload = canon.to_csv(index=False, lineterminator="\n", float_format="%.17g")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _version_from_record(record: dict[str, Any], store: Path) -> FeatureVersion:
    return FeatureVersion(
        version_hash=str(record["version_hash"]),
        name=str(record["name"]),
        created_at=str(record["created_at"]),
        rows=int(record["rows"]),
        cols=int(record["cols"]),
        feature_names=[str(x) for x in record["feature_names"]],
        path=store / str(record["path"]),
    )


def save_feature_set(
    df: pd.DataFrame, store_dir: str | Path = FEATURE_STORE_DIR, name: str = "v2_features"
) -> FeatureVersion:
    store = Path(store_dir)
    store.mkdir(parents=True, exist_ok=True)
    version_hash = _frame_hash(df)
    created_at = datetime.now(UTC).isoformat()
    path = store / f"{name}_{version_hash[:12]}.parquet"
    df.to_parquet(path, index=False)
    version = FeatureVersion(
        version_hash=version_hash,
        name=name,
        created_at=created_at,
        rows=len(df),
        cols=len(df.columns),
        feature_names=sorted(str(c) for c in df.columns),
        path=path,
    )
    manifest_path = store / "manifest.json"
    manifest: dict[str, Any] = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else {"versions": []}
    )
    record = {
        "version_hash": version_hash,
        "name": name,
        "created_at": created_at,
        "rows": version.rows,
        "cols": version.cols,
        "feature_names": version.feature_names,
        "path": path.name,
    }
    versions = [
        v
        for v in manifest.get("versions", [])
        if not (v.get("version_hash") == version_hash and v.get("name") == name)
    ]
    versions.append(record)
    manifest["versions"] = versions
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return version


def load_feature_set(
    store_dir: str | Path = FEATURE_STORE_DIR, version_hash: str | None = None
) -> tuple[pd.DataFrame, FeatureVersion]:
    store = Path(store_dir)
    manifest_path = store / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"no feature store manifest at {manifest_path}")
    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = list(manifest.get("versions", []))
    if not records:
        raise ValueError("feature store manifest has no versions")
    if version_hash is None:
        record = max(records, key=lambda r: (r["created_at"], r["version_hash"]))
    else:
        exact = [r for r in records if r["version_hash"] == version_hash]
        matches = exact or [r for r in records if str(r["version_hash"]).startswith(version_hash)]
        if not matches:
            raise KeyError(f"unknown feature version {version_hash}")
        record = matches[-1]
    version = _version_from_record(record, store)
    df = pd.read_parquet(version.path)
    actual_hash = _frame_hash(df)
    if actual_hash != version.version_hash:
        raise ValueError(
            f"feature set hash mismatch: manifest {version.version_hash}, recomputed {actual_hash}"
        )
    return df, version
