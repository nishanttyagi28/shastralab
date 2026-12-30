from __future__ import annotations

import inspect
from collections.abc import Callable
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from arthaquant import config
from arthaquant.hashing import sha256_json
from arthaquant.pit import calendar as cal
from arthaquant.pit.artifacts import Certificate, ProbeResult
from arthaquant.pit.snapshot import Snapshot, bars_tr, freeze
from arthaquant.pit.store import (
    certificate_ledger_seq,
    persist_certificate,
    verify_certificate,
)

__all__ = [
    "BUILTIN_SIGNALS", "Certificate", "ProbeResult", "SignalFn", "audit",
    "certificate_ledger_seq", "centered_sma", "global_zscore", "momentum_20",
    "naive_adjclose_momentum", "persist_certificate", "signal_sha256", "verify_certificate"]

SignalFn = Callable[[pd.DataFrame], pd.Series]
_CACHE: dict[tuple[str, int, int, str], tuple[pd.DataFrame, str, dict[str, float], int]] = {}


def _to_date(value: object) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return pd.Timestamp(value).date()


def _indexed(frame: pd.DataFrame, values: object) -> pd.Series:
    idx = pd.MultiIndex.from_arrays(
        [[_to_date(v) for v in frame["session_date"]], frame["ticker"].astype(str)],
        names=["session_date", "ticker"],
    )
    arr = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
    return pd.Series(arr, index=idx)


def _sorted(bars: pd.DataFrame) -> pd.DataFrame:
    out = bars.copy()
    out["session_date"] = [_to_date(v) for v in out["session_date"]]
    return out.sort_values(["ticker", "session_date"], kind="mergesort").reset_index(drop=True)


def momentum_20(bars: pd.DataFrame) -> pd.Series:
    frame = _sorted(bars)
    vals = frame.groupby("ticker", sort=False)["close_tr"].pct_change(20)
    return _indexed(frame, vals.to_numpy())


def naive_adjclose_momentum(bars: pd.DataFrame) -> pd.Series:
    """v3-style dollar momentum on back-adjusted close levels (scale-sensitive)."""
    frame = _sorted(bars)
    vals = frame.groupby("ticker", sort=False)["close_tr"].diff(20)
    return _indexed(frame, vals.to_numpy())


def centered_sma(bars: pd.DataFrame) -> pd.Series:
    frame = _sorted(bars)
    grouped = frame.groupby("ticker", sort=False)["close_tr"]
    sma = grouped.transform(lambda s: s.rolling(20, center=True, min_periods=20).mean())
    return _indexed(frame, (frame["close_tr"] / sma - 1.0).to_numpy())


def global_zscore(bars: pd.DataFrame) -> pd.Series:
    frame = _sorted(bars)
    grouped = frame.groupby("ticker", sort=False)["close_tr"]
    mean, std = grouped.transform("mean"), grouped.transform(lambda s: s.std(ddof=1))
    return _indexed(frame, ((frame["close_tr"] - mean) / std.replace(0.0, np.nan)).to_numpy())


BUILTIN_SIGNALS: dict[str, SignalFn] = {
    "momentum_20": momentum_20, "naive_adjclose_momentum": naive_adjclose_momentum,
    "centered_sma": centered_sma, "global_zscore": global_zscore}


def _canon(sig: pd.Series) -> pd.Series:
    if not isinstance(sig, pd.Series):
        sig = pd.Series(sig)
    idx = sig.index
    if not isinstance(idx, pd.MultiIndex) or idx.nlevels != 2:
        raise ValueError("signal must be indexed by (session_date, ticker)")
    out_index = pd.MultiIndex.from_arrays(
        [[_to_date(v) for v in idx.get_level_values(0)], idx.get_level_values(1).astype(str)],
        names=["session_date", "ticker"],
    )
    vals = pd.to_numeric(sig.to_numpy(), errors="coerce").astype(float)
    return pd.Series(vals, index=out_index)


def _shift_signal(signal: SignalFn) -> SignalFn:
    def shifted(bars: pd.DataFrame) -> pd.Series:
        frame = _canon(signal(bars)).rename("value").reset_index()
        frame["session_date"] = [_to_date(v) for v in frame["session_date"]]
        frame = frame.sort_values(["ticker", "session_date"], kind="mergesort")
        curved = frame.groupby("ticker", sort=False)["value"].shift(-1)
        return _indexed(frame, curved.to_numpy())
    return shifted


def _key(as_of: datetime, path: Path) -> tuple[str, int, int, str]:
    stat = path.stat()
    return (str(path), stat.st_mtime_ns, stat.st_size, cal.require_utc(as_of).isoformat())


def _revision_flips(snap: Snapshot) -> int:
    frame = snap.con.execute(
        "SELECT series, obs_date, known_at, value FROM macro_vintages "
        "ORDER BY series, obs_date, known_at"
    ).fetchdf()
    return int(sum(
        abs(float(g["value"].iloc[-1]) - float(g["value"].iloc[0])) > 1e-9
        for _, g in frame.groupby(["series", "obs_date"], sort=False)
    ))


def _full_for(as_of: datetime, path: Path) -> tuple[pd.DataFrame, str, dict[str, float], int]:
    key = _key(as_of, path)
    if key not in _CACHE:
        with freeze(as_of, path) as snap:
            _CACHE[key] = (
                bars_tr(snap), snap.hash, dict(snap.quality_mix), _revision_flips(snap)
            )
    return _CACHE[key]


def _cutoff(day: date) -> datetime:
    return datetime.combine(day + timedelta(days=1), time(0, 2), tzinfo=UTC)


def _poisons(bars: pd.DataFrame, cutoff: datetime, seed: int) -> list[tuple[str, pd.DataFrame]]:
    mask = pd.to_datetime(bars["known_at"], utc=True) > pd.Timestamp(cutoff)
    cols = ["open", "close", "close_tr", "volume"]
    scale, shuffle, nan_panel = bars.copy(), bars.copy(), bars.copy()
    scale.loc[mask, cols] = scale.loc[mask, cols] * 1000.0
    if mask.any():
        vals = shuffle.loc[mask, cols].to_numpy(dtype=float, copy=True)
        np.random.default_rng(seed).shuffle(vals, axis=0)
        shuffle.loc[mask, cols] = vals
    nan_panel.loc[mask, cols] = np.nan
    return [("future_scale", scale), ("future_shuffle", shuffle), ("future_nan", nan_panel)]


def _compare(expected: pd.Series, actual: pd.Series, tol: float) -> tuple[bool, float, str | None]:
    if len(expected) == 0:
        return True, 0.0, None
    x, y = expected.to_numpy(dtype=float), actual.reindex(expected.index).to_numpy(dtype=float)
    xn, yn = np.isnan(x), np.isnan(y)
    diff = np.abs(x - y)
    bad = ~(xn & yn) & ((diff > tol) | (xn ^ yn))
    if not bad.any():
        return True, 0.0, None
    diffs = np.where(np.isnan(diff) | (xn ^ yn), 1e6, diff)
    at = int(np.argmax(np.where(bad, diffs, -1.0)))
    day, ticker = expected.index[at]
    return False, float(diffs[at]), f"{ticker}@{pd.Timestamp(day).date().isoformat()}"


def _probe_suite(
    signal: SignalFn, full_bars: pd.DataFrame, panels: dict[date, pd.DataFrame],
    sel: list[date], seed: int, tol: float,
) -> tuple[dict[str, bool], ProbeResult | None]:
    families = {
        "truncation": True, "future_scale": True, "future_shuffle": True,
        "future_nan": True, "execution_timing": True,
    }
    first: ProbeResult | None = None
    full_sig = _canon(signal(full_bars))
    level = full_sig.index.get_level_values(0)

    def fail(family: str, cutoff: datetime, diff: float, key: str | None) -> None:
        nonlocal first
        families[family] = False
        if first is None:
            first = ProbeResult(
                family=family, t=cutoff, max_abs_diff=diff, passed=False, first_bad_key=key
            )

    for i, day in enumerate(sel):
        cutoff = _cutoff(day)
        if families["truncation"]:
            ok, diff, key = _compare(
                full_sig.loc[full_sig.index[level == day]], _canon(signal(panels[day])), tol
            )
            if not ok:
                fail("truncation", cutoff, diff, key)
        if any(families[f] for f in ("future_scale", "future_shuffle", "future_nan")):
            past = full_sig.loc[full_sig.index[level <= day]]
            for family, panel in _poisons(full_bars, cutoff, seed + i):
                if families[family]:
                    ok, diff, key = _compare(past, _canon(signal(panel)), tol)
                    if not ok:
                        fail(family, cutoff, diff, key)
    ok_exec, key_exec = cal.execution_timing_ok(full_bars)
    if not ok_exec:
        t_last = cal.require_utc(pd.Timestamp(full_bars["known_at"].max()).to_pydatetime())
        fail("execution_timing", t_last, 1.0, key_exec)
    return families, first


def audit(
    signal: SignalFn, subject_sha256: str, as_of_end: datetime,
    n_probes: int = 24, seed: int = 42, tol: float = 1e-12,
) -> Certificate:
    as_of_end = cal.require_utc(as_of_end)
    path = Path(config.PIT_PATH)
    full_bars, snap_hash, mix, flips = _full_for(as_of_end, path)
    if full_bars.empty:
        raise ValueError("snapshot has no bars")
    dates = sorted({_to_date(v) for v in full_bars["session_date"]})
    if n_probes >= len(dates):
        sel = dates
    else:
        picked = np.sort(
            np.random.default_rng(seed).choice(len(dates), size=n_probes, replace=False)
        )
        sel = [dates[int(i)] for i in picked]
    panels = {day: _full_for(_cutoff(day), path)[0] for day in sel}
    families, first = _probe_suite(signal, full_bars, panels, sel, seed, tol)
    canary_families, canary_first = _probe_suite(
        _shift_signal(signal), full_bars, panels, sel, seed, tol
    )
    canary_detected = canary_first is not None or not all(canary_families.values())
    verdict: Literal["ZERO_LEAKAGE_DETECTED", "LEAKAGE_DETECTED", "INVALID_AUDITOR"]
    if not canary_detected:
        verdict = "INVALID_AUDITOR"
    elif first is None and all(families.values()):
        verdict = "ZERO_LEAKAGE_DETECTED"
    else:
        verdict = "LEAKAGE_DETECTED"
    return Certificate(
        subject_sha256=subject_sha256, snapshot_hash=snap_hash, as_of_end=as_of_end,
        n_probes=len(sel), seed=seed, families=families, canary_detected=canary_detected,
        quality_mix={k: float(mix[k]) for k in sorted(mix)}, revision_flips=flips,
        verdict=verdict, first_violation=first,
    )


def signal_sha256(signal: SignalFn) -> str:
    return sha256_json({"source": inspect.getsource(signal)})
