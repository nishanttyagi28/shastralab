"""Causal strategy DSL: parse, unparse, SQL compile, run, and NL templates."""

from __future__ import annotations

from datetime import date

import duckdb
import pandas as pd

from arthaquant.dsl.ast import Strategy, unparse
from arthaquant.dsl.compile_sql import compile_sql, prepare_aux, run_strategy
from arthaquant.dsl.nl import TEMPLATES, NLUnmatched, nl_to_dsl
from arthaquant.dsl.ops import OPS, OpSpec, assert_causal_sql, op_names
from arthaquant.dsl.parser import ParseError, parse
from arthaquant.pit.leakage import SignalFn
from arthaquant.pit.snapshot import Snapshot


def _to_date(value: object) -> date:
    if isinstance(value, date) and not isinstance(value, pd.Timestamp):
        return value
    return pd.Timestamp(value).date()


def make_signal_fn(s: Strategy, snap: Snapshot) -> SignalFn:
    """Build a Wave-1 SignalFn (bars panel -> signal) from a compiled strategy."""
    sql = compile_sql(s)
    macro_df = snap.con.execute("SELECT * FROM macro").fetchdf()
    fund_df = snap.con.execute("SELECT * FROM fund").fetchdf()

    needs_macro = "FROM macro" in sql
    needs_fund = "FROM fund" in sql

    def signal(bars: pd.DataFrame) -> pd.Series:
        con = duckdb.connect(":memory:")
        try:
            con.execute("SET TimeZone = 'UTC'")
            con.register("bars", bars)
            if needs_macro:
                con.register("_macro_df", macro_df)
                con.execute("CREATE OR REPLACE TEMP VIEW macro AS SELECT * FROM _macro_df")
            if needs_fund:
                con.register("_fund_df", fund_df)
                con.execute("CREATE OR REPLACE TEMP VIEW fund AS SELECT * FROM _fund_df")
            prepare_aux(con, sql, snap)
            frame = con.execute(sql).fetchdf()
        finally:
            con.close()
        dates = [_to_date(v) for v in frame["session_date"]]
        idx = pd.MultiIndex.from_arrays(
            [dates, frame["ticker"].astype(str)], names=["session_date", "ticker"])
        return pd.Series(frame["signal"].to_numpy(dtype=float), index=idx, name="signal")

    return signal


__all__ = [
    "NLUnmatched", "OPS", "OpSpec", "ParseError", "Strategy", "TEMPLATES",
    "assert_causal_sql", "compile_sql", "make_signal_fn", "nl_to_dsl", "op_names",
    "parse", "prepare_aux", "run_strategy", "unparse",
]
