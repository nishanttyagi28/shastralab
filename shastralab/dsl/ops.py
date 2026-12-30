"""Allowed DSL operators, their causal SQL templates, and static causality checker.

Every template is a strictly backward-looking expression: window frames are
`ROWS BETWEEN {n-1} PRECEDING AND CURRENT ROW`, cross-sectional ranking partitions by
session_date only, and macro/fund join on `known_at <= decision_known_at` via ASOF JOIN.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

from shastralab.pit.snapshot import Snapshot, bars_tr

WINDOW_MIN = 1
WINDOW_MAX = 756
_FRAME = "ROWS BETWEEN {n_1} PRECEDING AND CURRENT ROW"
_PART = "(PARTITION BY ticker ORDER BY session_date {frame})"
_ALLOWED_FUNCS = {
    "LAG", "AVG", "STDDEV_SAMP", "CORR", "RANK", "MAX", "MIN", "SUM", "ABS",
    "COALESCE", "NULLIF", "LAST_VALUE", "DATE_TRUNC", "CAST", "IN", "OVER", "ARG_MAX",
    "AS", "JOIN", "FROM", "SQRT",
}
_FUNC_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_FRAME_RE = re.compile(r"ROWS BETWEEN (\d+) PRECEDING AND CURRENT ROW")


@dataclass(frozen=True)
class OpSpec:
    name: str
    arity: int
    kinds: tuple[str, ...]
    template: str


def _rolling(fn: str) -> str:
    return f"{fn}(val) OVER {_PART.format(frame=_FRAME.format(n_1='{n_1}'))}"


OPS: dict[str, OpSpec] = {
    "ret": OpSpec(
        "ret", 2, ("expr", "window"),
        "val / NULLIF(LAG(val, {n}) OVER (PARTITION BY ticker ORDER BY session_date "
        "ROWS BETWEEN {n_1} PRECEDING AND CURRENT ROW), 0) - 1.0",
    ),
    "lag": OpSpec(
        "lag", 2, ("expr", "window"),
        "LAG(val, {n}) OVER (PARTITION BY ticker ORDER BY session_date "
        "ROWS BETWEEN {n_1} PRECEDING AND CURRENT ROW)",
    ),
    "sma": OpSpec("sma", 2, ("expr", "window"), _rolling("AVG")),
    "ema": OpSpec(
        "ema", 2, ("expr", "window"),
        "weighted fixed-length EMA over ROWS BETWEEN {n_1} PRECEDING AND CURRENT ROW",
    ),
    "vol": OpSpec(
        "vol", 2, ("expr", "window"),
        "STDDEV_SAMP(ret) OVER (PARTITION BY ticker ORDER BY session_date "
        "ROWS BETWEEN {n_1} PRECEDING AND CURRENT ROW)",
    ),
    "zscore": OpSpec(
        "zscore", 2, ("expr", "window"),
        "(val - AVG(val) OVER {part}) / NULLIF(STDDEV_SAMP(val) OVER {part}, 0)",
    ),
    "max": OpSpec("max", 2, ("expr", "window"), _rolling("MAX")),
    "min": OpSpec("min", 2, ("expr", "window"), _rolling("MIN")),
    "rank": OpSpec(
        "rank", 1, ("expr",),
        "RANK() OVER (PARTITION BY session_date ORDER BY val "
        "ROWS BETWEEN 0 PRECEDING AND CURRENT ROW)",
    ),
    "corr": OpSpec(
        "corr", 3, ("expr", "expr", "window"),
        "CORR(l.val, r.val) OVER (PARTITION BY ticker ORDER BY session_date "
        "ROWS BETWEEN {n_1} PRECEDING AND CURRENT ROW)",
    ),
    "regime_prob": OpSpec(
        "regime_prob", 1, ("string",),
        "COALESCE(rg.probability, 0.0) from snapshot-refit regimes table",
    ),
    "macro": OpSpec(
        "macro", 1, ("string",),
        "m.value from ASOF LEFT JOIN macro m ON decision_known_at >= m.known_at",
    ),
    "fund": OpSpec(
        "fund", 1, ("string",),
        "f.value from ASOF LEFT JOIN fund f ON ticker = f.ticker "
        "AND decision_known_at >= f.known_at",
    ),
    "spillover": OpSpec(
        "spillover", 0, (),
        "COALESCE(sp.value, 0.0) from information-clock rolling DY spillover table",
    ),
}

_SPILL_PANEL = ("^NSEI", "^GSPC", "BTC-USD")
_SPILL_CACHE: dict[str, pd.DataFrame] = {}


def _asof_spillover(bars: pd.DataFrame, rolling: pd.DataFrame) -> pd.DataFrame:
    series = rolling["total"].reset_index()
    series["close_utc"] = pd.to_datetime(series["close_utc"], utc=True)
    series = series[["close_utc", "total"]].sort_values("close_utc")
    left = bars[["ticker", "session_date", "known_at"]].copy()
    left["known_ts"] = pd.to_datetime(left["known_at"], utc=True)
    merged = pd.merge_asof(
        left.sort_values("known_ts"), series, left_on="known_ts",
        right_on="close_utc", direction="backward",
    )
    merged["value"] = merged["total"].fillna(0.0).astype(float)
    cols = ["ticker", "session_date", "value"]
    return merged[cols].sort_values(["ticker", "session_date"]).reset_index(drop=True)


def spillover_panel(snap: Snapshot) -> pd.DataFrame:
    """Causal DY spillover per bar. columns: ticker, session_date, value"""
    cached = _SPILL_CACHE.get(snap.hash)
    if cached is not None:
        return cached
    bars = bars_tr(snap)
    names = [t for t in _SPILL_PANEL if t in set(bars["ticker"])]
    out = pd.DataFrame(columns=["ticker", "session_date", "value"])
    if len(names) >= 2:
        from shastralab.contagion import spillover as dy

        rolling = dy.rolling_dy(snap, names, window=60, lags=2)
        if not rolling.empty:
            out = _asof_spillover(bars, rolling)
    _SPILL_CACHE[snap.hash] = out
    return out

def assert_causal_sql(sql: str) -> str:
    upper = sql.upper()
    if "FOLLOWING" in upper:
        raise ValueError("causality violation: FOLLOWING frame in compiled SQL")
    if re.search(r"\bLEAD\s*\(", upper):
        raise ValueError("causality violation: LEAD( in compiled SQL")
    if "ROWS BETWEEN" in upper and not _FRAME_RE.search(upper):
        raise ValueError("window frame must be ROWS BETWEEN n PRECEDING AND CURRENT ROW")
    for match in _FUNC_RE.finditer(sql):
        name = match.group(1).upper()
        if name not in _ALLOWED_FUNCS:
            raise ValueError(f"causality violation: function {name} is not allowlisted")
    return sql


# Causal rolling regime proxy table `regimes(ticker, session_date, regime_name, probability)`.
REGIMES_SQL = """
CREATE OR REPLACE TEMP TABLE regimes AS
WITH r AS (
  SELECT ticker, session_date,
    close / NULLIF(LAG(close, 1) OVER (PARTITION BY ticker ORDER BY session_date
      ROWS BETWEEN 0 PRECEDING AND CURRENT ROW), 0) - 1.0 AS ret
  FROM bars
), f AS (
  SELECT ticker, session_date,
    AVG(ret) OVER (PARTITION BY ticker ORDER BY session_date
      ROWS BETWEEN 19 PRECEDING AND CURRENT ROW) AS mu,
    STDDEV_SAMP(ret) OVER (PARTITION BY ticker ORDER BY session_date
      ROWS BETWEEN 19 PRECEDING AND CURRENT ROW) AS sd
  FROM r
), s AS (
  SELECT ticker, session_date, COALESCE(mu / NULLIF(sd, 0), 0.0) AS sr FROM f
), w AS (
  SELECT ticker, session_date, sr, 1.0 / (1.0 + EXP(2.0 * sr)) AS pc,
    1.0 / (1.0 + EXP(-2.0 * sr)) AS pcal, 1.0 AS pn FROM s
), n AS (
  SELECT ticker, session_date, pc / (pc + pcal + pn) AS pc,
    pcal / (pc + pcal + pn) AS pcal, pn / (pc + pcal + pn) AS pn FROM w
)
SELECT ticker, session_date, 'crisis' AS regime_name, pc AS probability FROM n
UNION ALL
SELECT ticker, session_date, 'calm' AS regime_name, pcal AS probability FROM n
UNION ALL
SELECT ticker, session_date, 'normal' AS regime_name, pn AS probability FROM n
"""


def op_names() -> tuple[str, ...]:
    return tuple(OPS)
