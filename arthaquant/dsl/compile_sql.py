"""Compile the causal DSL AST into deterministic, backward-looking DuckDB SQL."""

from __future__ import annotations

from datetime import date

import duckdb
import pandas as pd

from arthaquant.dsl import ast as dsl_ast
from arthaquant.dsl.ops import OPS, REGIMES_SQL, assert_causal_sql, spillover_panel
from arthaquant.pit.snapshot import Snapshot


def _lit(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"

def _add(ctes: list[str], body: str, name: str | None = None) -> str:
    cte = name or f"n{len(ctes)}"
    ctes.append(f"{cte} AS (\n  {body}\n)")
    return cte

def _ema_expr(n: int) -> str:
    alpha = 2.0 / (n + 1.0)
    parts = [f"(PARTITION BY ticker ORDER BY session_date ROWS BETWEEN {n - 1} PRECEDING "
             "AND CURRENT ROW)"]
    terms = []
    for k in range(n):
        w = (1.0 - alpha) ** k
        val = "val" if k == 0 else f"COALESCE(LAG(val, {k}) OVER {parts[0]}, val)"
        terms.append(f"{w!r} * {val}")
    total = sum((1.0 - alpha) ** k for k in range(n))
    return f"({' + '.join(terms)}) / {total!r}"

def _call_expr(op: str, args: tuple[dsl_ast.Expr, ...], ctes: list[str]) -> str:
    if op in ("macro", "fund", "regime_prob", "spillover"):
        return _join_call(op, args, ctes)
    child = _compile_expr(args[0], ctes)
    if op == "ema":
        n = int(args[1].value)  # type: ignore[union-attr]
        return _add(ctes, f"SELECT ticker, session_date, known_at, {_ema_expr(n)} AS val "
                          f"FROM {child}")
    if op == "vol":
        n = int(args[1].value)  # type: ignore[union-attr]
        frame = f"ROWS BETWEEN {n - 1} PRECEDING AND CURRENT ROW"
        body = (
            "SELECT ticker, session_date, known_at, STDDEV_SAMP(ret) OVER "
            f"(PARTITION BY ticker ORDER BY session_date {frame}) AS val FROM (SELECT ticker, "
            "session_date, known_at, val / NULLIF(LAG(val, 1) OVER (PARTITION BY ticker "
            "ORDER BY session_date ROWS BETWEEN 0 PRECEDING AND CURRENT ROW), 0) - 1.0 AS ret "
            f"FROM {child}) q"
        )
        return _add(ctes, body)
    if op == "rank":
        body = ("SELECT ticker, session_date, known_at, RANK() OVER (PARTITION BY session_date "
                f"ORDER BY val ROWS BETWEEN 0 PRECEDING AND CURRENT ROW) AS val FROM {child}")
        return _add(ctes, body)
    if op == "corr":
        right = _compile_expr(args[1], ctes)
        n = int(args[2].value)  # type: ignore[union-attr]
        frame = f"ROWS BETWEEN {n - 1} PRECEDING AND CURRENT ROW"
        body = (
            "SELECT l.ticker, l.session_date, l.known_at, CORR(l.val, r.val) OVER "
            f"(PARTITION BY l.ticker ORDER BY l.session_date {frame}) AS val "
            f"FROM {child} l JOIN {right} r ON l.ticker = r.ticker "
            "AND l.session_date = r.session_date"
        )
        return _add(ctes, body)
    n = int(args[1].value)  # type: ignore[union-attr]
    frame = f"ROWS BETWEEN {n - 1} PRECEDING AND CURRENT ROW"
    part = f"(PARTITION BY ticker ORDER BY session_date {frame})"
    expr = OPS[op].template.format(n=n, n_1=n - 1, part=part)
    return _add(ctes, f"SELECT ticker, session_date, known_at, {expr} AS val FROM {child}")

def _join_call(op: str, args: tuple[dsl_ast.Expr, ...], ctes: list[str]) -> str:
    if op == "macro":
        body = (
            "SELECT b.ticker, b.session_date, b.known_at, CAST(m.value AS DOUBLE) AS val "
            "FROM b0 b ASOF LEFT JOIN (SELECT known_at, value FROM macro WHERE series = "
            f"{_lit(str(getattr(args[0], 'value', '')))} ORDER BY known_at) m "
            "ON b.known_at >= m.known_at"
        )
    elif op == "fund":
        body = (
            "SELECT b.ticker, b.session_date, b.known_at, f.value AS val FROM b0 b ASOF "
            "LEFT JOIN (SELECT ticker, known_at, ARG_MAX(value, period_end) AS value FROM fund "
            f"WHERE concept = {_lit(str(getattr(args[0], 'value', '')))} GROUP BY ticker, known_at "
            "ORDER BY ticker, known_at) f ON b.ticker = f.ticker AND b.known_at >= f.known_at"
        )
    elif op == "regime_prob":
        body = (
            "SELECT b.ticker, b.session_date, b.known_at, COALESCE(rg.probability, 0.0) AS val "
            "FROM b0 b LEFT JOIN regimes rg ON rg.ticker = b.ticker "
            "AND rg.session_date = b.session_date AND rg.regime_name = "
            f"{_lit(str(getattr(args[0], 'value', '')))}"
        )
    else:
        body = (
            "SELECT b.ticker, b.session_date, b.known_at, COALESCE(sp.value, 0.0) AS val "
            "FROM b0 b LEFT JOIN spillover sp ON sp.ticker = b.ticker "
            "AND sp.session_date = b.session_date"
        )
    return _add(ctes, body)

def _compile_expr(node: dsl_ast.Expr, ctes: list[str]) -> str:
    if isinstance(node, dsl_ast.Number):
        return _add(ctes, f"SELECT ticker, session_date, known_at, {node.value!r} AS val FROM b0")
    if isinstance(node, dsl_ast.FieldRef):
        return _add(ctes, f"SELECT ticker, session_date, known_at, {node.name} AS val FROM b0")
    if isinstance(node, dsl_ast.Call):
        return _call_expr(node.op, node.args, ctes)
    if isinstance(node, dsl_ast.Unary):
        child = _compile_expr(node.operand, ctes)
        return _add(ctes, f"SELECT ticker, session_date, known_at, -val AS val FROM {child}")
    if isinstance(node, dsl_ast.Binary):
        left, right = _compile_expr(node.left, ctes), _compile_expr(node.right, ctes)
        body = (
            f"SELECT l.ticker, l.session_date, l.known_at, l.val {node.op} r.val AS val "
            f"FROM {left} l JOIN {right} r ON l.ticker = r.ticker "
            "AND l.session_date = r.session_date"
        )
        return _add(ctes, body)
    raise ValueError(f"cannot compile bare {type(node).__name__} as an expression")

def _compile_cond(node: dsl_ast.Cond, ctes: list[str]) -> str:
    if isinstance(node, dsl_ast.Compare):
        left, right = (_compile_expr(node.left, ctes), _compile_expr(node.right, ctes))
        expr = f"l.val {node.op} r.val"
    elif isinstance(node, dsl_ast.CondOp):
        left = _compile_cond(node.left, ctes)
        right = _compile_cond(node.right, ctes)
        expr = f"l.val {node.op} r.val"
    else:
        raise ValueError(f"unknown cond node {type(node).__name__}")
    body = (
        f"SELECT l.ticker, l.session_date, l.known_at, ({expr}) AS val "
        f"FROM {left} l JOIN {right} r ON l.ticker = r.ticker "
        "AND l.session_date = r.session_date"
    )
    return _add(ctes, body)

def _sizing_ctes(strategy: dsl_ast.Strategy, ctes: list[str], scored: str) -> str:
    size = strategy.size
    if isinstance(size, dsl_ast.VolTargetSizing):
        sizing = _add(ctes, (
            "SELECT ticker, session_date, SQRT(252.0) * STDDEV_SAMP(ret) OVER "
            "(PARTITION BY ticker ORDER BY session_date ROWS BETWEEN 19 PRECEDING AND "
            "CURRENT ROW) AS ann_vol FROM (SELECT ticker, session_date, close / NULLIF("
            "LAG(close, 1) OVER (PARTITION BY ticker ORDER BY session_date ROWS BETWEEN "
            "0 PRECEDING AND CURRENT ROW), 0) - 1.0 AS ret FROM b0) q"
        ), name="sizing")
        body = (
            "SELECT s.ticker, s.session_date, s.known_at, s.signal, s.raw_pos * "
            f"{size.target!r} / NULLIF(z.ann_vol, 0.0) AS target FROM {scored} s JOIN "
            f"{sizing} z ON s.ticker = z.ticker AND s.session_date = z.session_date"
        )
        return _add(ctes, body, name="weighted")
    if isinstance(size, dsl_ast.RankWeightSizing):
        body = (
            "SELECT ticker, session_date, known_at, signal, raw_pos / NULLIF(SUM(ABS(raw_pos)) "
            "OVER (PARTITION BY session_date ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW), "
            f"0.0) AS target FROM {scored}"
        )
        return _add(ctes, body, name="weighted")
    if isinstance(size, dsl_ast.EqualSizing):
        return _add(ctes, f"SELECT ticker, session_date, known_at, signal, raw_pos AS target "
                          f"FROM {scored}", name="weighted")
    raise ValueError("unknown sizing")

def _scored_cte(s: dsl_ast.Strategy, ctes: list[str], sig: str, long_id: str) -> str:
    if s.short is None:
        body = (
            "SELECT e.ticker, e.session_date, e.known_at, e.val AS signal, "
            "CASE WHEN l.val THEN 1.0 ELSE 0.0 END AS raw_pos "
            f"FROM {sig} e JOIN {long_id} l ON e.ticker = l.ticker "
            "AND e.session_date = l.session_date"
        )
    else:
        short_id = _compile_cond(s.short, ctes)
        body = (
            "SELECT e.ticker, e.session_date, e.known_at, e.val AS signal, "
            "CASE WHEN l.val THEN 1.0 WHEN COALESCE(t.val, FALSE) THEN -1.0 ELSE 0.0 "
            f"END AS raw_pos FROM {sig} e JOIN {long_id} l ON e.ticker = l.ticker "
            f"AND e.session_date = l.session_date LEFT JOIN {short_id} t "
            "ON e.ticker = t.ticker AND e.session_date = t.session_date"
        )
    return _add(ctes, body, name="scored")

def _held_cte(s: dsl_ast.Strategy, ctes: list[str], weighted: str) -> str:
    if s.rebalance == "daily":
        return _add(ctes, f"SELECT ticker, session_date, signal, target AS held FROM {weighted}",
                    name="held")
    rebal = _add(ctes, (
        "SELECT ticker, session_date, signal, CASE WHEN DATE_TRUNC('week', session_date) <> "
        "LAG(DATE_TRUNC('week', session_date), 1) OVER (PARTITION BY ticker ORDER BY "
        "session_date ROWS BETWEEN 0 PRECEDING AND CURRENT ROW) THEN target ELSE NULL END "
        f"AS decision FROM {weighted}"
    ), name="rebal")
    return _add(ctes, (
        "SELECT ticker, session_date, signal, LAST_VALUE(decision IGNORE NULLS) OVER "
        "(PARTITION BY ticker ORDER BY session_date ROWS BETWEEN UNBOUNDED PRECEDING AND "
        f"CURRENT ROW) AS held FROM {rebal}"
    ), name="held")


def compile_sql(s: dsl_ast.Strategy) -> str:
    universe = ", ".join(_lit(t) for t in s.universe)
    ctes = [f"b0 AS (\n  SELECT ticker, session_date, known_at, open, close, volume "
            f"FROM bars WHERE ticker IN ({universe})\n)"]
    sig = _compile_expr(s.signal, ctes)
    long_id = _compile_cond(s.long, ctes)
    scored = _scored_cte(s, ctes, sig, long_id)
    weighted = _sizing_ctes(s, ctes, scored)
    held = _held_cte(s, ctes, weighted)
    final = (
        "SELECT session_date, ticker, signal, LAG(held, 1) OVER (PARTITION BY ticker "
        "ORDER BY session_date ROWS BETWEEN 0 PRECEDING AND CURRENT ROW) AS position "
        f"FROM {held} ORDER BY session_date, ticker"
    )
    return assert_causal_sql("WITH\n" + ",\n".join(ctes) + "\n" + final)


def _to_date(value: object) -> date:
    if isinstance(value, date) and not isinstance(value, pd.Timestamp):
        return value
    return pd.Timestamp(value).date()


def _frame_to_strategy_df(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["session_date"] = [_to_date(v) for v in out["session_date"]]
    out = out[["session_date", "ticker", "signal", "position"]]
    return out.sort_values(["session_date", "ticker"]).reset_index(drop=True)


def prepare_aux(con: duckdb.DuckDBPyConnection, sql: str, snap: Snapshot | None = None) -> None:
    if "JOIN regimes" in sql or "FROM regimes" in sql:
        con.execute(REGIMES_SQL)
    if "spillover" in sql.lower():
        frame = spillover_panel(snap) if snap is not None else pd.DataFrame(
            columns=["ticker", "session_date", "value"])
        con.register("_spill_df", frame)
        con.execute("CREATE OR REPLACE TEMP VIEW spillover AS SELECT * FROM _spill_df")


def run_strategy(snap: Snapshot, s: dsl_ast.Strategy) -> pd.DataFrame:
    """columns: session_date, ticker, signal, position (next-session LAG)."""
    sql = compile_sql(s)
    prepare_aux(snap.con, sql, snap)
    return _frame_to_strategy_df(snap.con.execute(sql).fetchdf())
