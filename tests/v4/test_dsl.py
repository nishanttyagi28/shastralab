from __future__ import annotations

import re
from datetime import UTC, datetime

import pandas as pd
import pytest

from arthaquant.dsl import (
    OPS,
    TEMPLATES,
    NLUnmatched,
    ParseError,
    assert_causal_sql,
    compile_sql,
    make_signal_fn,
    nl_to_dsl,
    parse,
    run_strategy,
    unparse,
)
from arthaquant.dsl import nl as nl_mod
from arthaquant.pit import leakage, snapshot

AS_OF_END = datetime(2022, 1, 2, tzinfo=UTC)
UNIVERSE = "AAPL"
SAMPLE_CALLS = {
    "ret": "ret(close, 20)",
    "lag": "lag(close, 5)",
    "sma": "sma(close, 20)",
    "ema": "ema(close, 10)",
    "vol": "vol(close, 20)",
    "zscore": "zscore(close, 20)",
    "max": "max(close, 20)",
    "min": "min(close, 20)",
    "rank": "rank(close)",
    "corr": "corr(close, volume, 20)",
    "regime_prob": 'regime_prob("crisis")',
    "macro": 'macro("DGS10")',
    "fund": 'fund("NetIncomeLoss")',
    "spillover": "spillover()",
}


def _dsl(expr: str) -> str:
    return (
        f"universe: {UNIVERSE}\n"
        f"signal: {expr}\n"
        "long: close > 0\n"
        "short: close < 0\n"
        "size: equal\n"
        "rebalance: daily"
    )


@pytest.mark.parametrize("name", [t.name for t in TEMPLATES])
def test_parse_unparse_roundtrip(name: str) -> None:
    template = next(t for t in TEMPLATES if t.name == name)
    strategy = parse(template.dsl)
    assert parse(unparse(strategy)) == strategy
    assert len(TEMPLATES) == 12


def test_reject_negative_lag_with_position() -> None:
    text = _dsl("lag(close, -1)")
    with pytest.raises(ParseError) as exc:
        parse(text)
    assert exc.value.pos == text.index("-1")
    zero_text = _dsl("lag(close, 0)")
    with pytest.raises(ParseError) as zero:
        parse(zero_text)
    assert zero.value.pos == zero_text.index("0", zero_text.index("lag"))


def test_reject_unknown_op_and_oversized_window() -> None:
    unknown = _dsl("mystery(close, 5)")
    with pytest.raises(ParseError) as exc:
        parse(unknown)
    assert "unknown op" in exc.value.msg
    assert exc.value.pos == unknown.index("mystery")
    oversized = _dsl("sma(close, 757)")
    with pytest.raises(ParseError) as big:
        parse(oversized)
    assert big.value.pos == oversized.index("757")
    assert parse(_dsl("sma(close, 756)")).signal.op == "sma"


@pytest.mark.parametrize("op", list(OPS))
def test_compiled_sql_static_causality(op: str) -> None:
    strategy = parse(_dsl(SAMPLE_CALLS[op]))
    sql = compile_sql(strategy)
    assert assert_causal_sql(sql) == sql
    assert "FOLLOWING" not in sql.upper()
    assert not re.search(r"\bLEAD\s*\(", sql.upper())
    assert "ROWS BETWEEN" in sql


def test_static_checker_rejects_bad_sql() -> None:
    bad = [
        "SELECT LAG(x, 1) OVER (ORDER BY d ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING) FROM t",
        "SELECT LEAD(x, 1) OVER (ORDER BY d) FROM t",
        "SELECT MEDIAN(x) OVER (ORDER BY d ROWS BETWEEN 0 PRECEDING AND CURRENT ROW) FROM t",
    ]
    for sql in bad:
        with pytest.raises(ValueError):
            assert_causal_sql(sql)


@pytest.mark.parametrize("op", list(OPS))
def test_every_op_passes_leakage_auditor(op: str) -> None:
    strategy = parse(_dsl(SAMPLE_CALLS[op]))
    with snapshot.freeze(AS_OF_END) as snap:
        signal = make_signal_fn(strategy, snap)
        cert = leakage.audit(signal, op, AS_OF_END, n_probes=2)
    assert cert.verdict == "ZERO_LEAKAGE_DETECTED", cert.first_violation
    assert cert.canary_detected is True


@pytest.mark.parametrize("name,expr", [
    ("sma", "sma(close, 20)"),
    ("zscore", "zscore(close, 20)"),
    ("ret", "ret(close, 20)"),
    ("vol", "vol(close, 20)"),
])
def test_sql_matches_pandas_reference(name: str, expr: str) -> None:
    with snapshot.freeze(AS_OF_END) as snap:
        raw = snap.con.execute(
            "SELECT ticker, session_date, close FROM bars WHERE ticker IN ('AAPL', 'MSFT')"
        ).fetchdf()
        strategy = parse(
            "universe: AAPL, MSFT\n"
            f"signal: {expr}\n"
            "long: close > 0\n"
            "size: equal\n"
            "rebalance: daily"
        )
        frame = run_strategy(snap, strategy)
    raw["session_date"] = [pd.Timestamp(v).date() for v in raw["session_date"]]
    raw = raw.sort_values(["ticker", "session_date"]).reset_index(drop=True)
    parts = []
    for _, group in raw.groupby("ticker", sort=True):
        g = group.copy()
        if name == "ret":
            g["ref"] = g["close"].pct_change(20)
        elif name == "sma":
            g["ref"] = g["close"].rolling(20, min_periods=1).mean()
        elif name == "zscore":
            mean = g["close"].rolling(20, min_periods=1).mean()
            std = g["close"].rolling(20, min_periods=1).std(ddof=1)
            g["ref"] = (g["close"] - mean) / std
        else:
            g["ref"] = g["close"].pct_change().rolling(20, min_periods=1).std(ddof=1)
        parts.append(g[["ticker", "session_date", "ref"]])
    merged = frame.merge(pd.concat(parts), on=["ticker", "session_date"], how="left")
    assert (merged["signal"].isna() == merged["ref"].isna()).all()
    diff = (merged["signal"] - merged["ref"]).abs().dropna()
    assert float(diff.max()) < 1e-8


def test_asof_macro_uses_known_at_not_event_time() -> None:
    with snapshot.freeze(AS_OF_END) as snap:
        strategy = parse(
            "universe: AAPL, RELIANCE.NS\n"
            'signal: macro("DGS10")\n'
            "long: close > 0\n"
            "size: equal\n"
            "rebalance: daily"
        )
        frame = run_strategy(snap, strategy)
        bars = snap.con.execute(
            "SELECT ticker, session_date, known_at FROM bars "
            "WHERE ticker IN ('AAPL', 'RELIANCE.NS') ORDER BY known_at"
        ).fetchdf()
        macro = snap.con.execute(
            "SELECT known_at, value FROM macro WHERE series = 'DGS10' ORDER BY known_at"
        ).fetchdf()
    bars["known_at"] = pd.to_datetime(bars["known_at"], utc=True)
    macro["known_at"] = pd.to_datetime(macro["known_at"], utc=True)
    expected = pd.merge_asof(
        bars.sort_values("known_at"), macro, on="known_at", direction="backward"
    )
    expected["session_date"] = [pd.Timestamp(v).date() for v in expected["session_date"]]
    merged = frame.merge(
        expected[["ticker", "session_date", "value"]], on=["ticker", "session_date"],
        how="left",
    )
    assert (merged["signal"].isna() == merged["value"].isna()).all()
    diff = (merged["signal"] - merged["value"]).abs().dropna()
    assert float(diff.max()) < 1e-12
    aapl = merged[(merged["ticker"] == "AAPL")
                  & (merged["session_date"] == datetime(2020, 1, 2).date())]
    assert pd.isna(aapl["signal"].iloc[0])


def test_nl_templates_and_unmatched_suggestions() -> None:
    for template in TEMPLATES:
        assert parse(template.dsl)
    matched = nl_to_dsl("momentum 20-day return trend above")
    assert parse(matched).signal.op == "ret"
    with pytest.raises(NLUnmatched) as exc:
        nl_to_dsl("zebra quokka platypus wombat")
    names = {t.name for t in TEMPLATES}
    assert len(exc.value.suggestions) == 3
    assert set(exc.value.suggestions) <= names


def test_nl_optional_llm_retries_and_validates(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    valid = TEMPLATES[0].dsl

    def fake_llm(url: str, sentence: str) -> str:
        calls.append(url)
        return "not dsl at all" if len(calls) < 3 else valid

    monkeypatch.setenv("ARTHAQUANT_LLM_URL", "http://localhost:9999/v1")
    monkeypatch.setattr(nl_mod, "_call_llm", fake_llm)
    out = nl_to_dsl("zebra quokka platypus")
    assert len(calls) == 3
    assert parse(out) == parse(valid)

    calls.clear()

    def always_bad(url: str, sentence: str) -> str:
        calls.append(url)
        return "still invalid"

    monkeypatch.setattr(nl_mod, "_call_llm", always_bad)
    with pytest.raises(NLUnmatched):
        nl_to_dsl("zebra quokka platypus")
    assert len(calls) == 3
