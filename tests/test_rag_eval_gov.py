from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest

from shastralab.data.filings import load_filings
from shastralab.evals.suite import (
    DEFAULT_CONFIGS,
    AgentEval,
    EvalCase,
    GeneratedAnswer,
    evaluate_answer,
)
from shastralab.governance.ledger import AuditLedger, PolicyViolation
from shastralab.rag.grounding import verify_claims
from shastralab.rag.hybrid import HybridRetriever, load_chunks


@pytest.fixture(scope="module")
def retriever() -> HybridRetriever:
    return HybridRetriever()


def test_retriever_returns_cited_chunk(retriever: HybridRetriever) -> None:
    hits = retriever.retrieve("TCS Q1 FY2026 revenue and operating margin", top_k=3)
    assert hits
    assert hits[0].chunk_id == "TCS.NS-Q1FY26"
    assert hits[0].ticker == "TCS.NS"
    assert "Q1 FY2026" in hits[0].period
    assert hits[0].section and hits[0].url.startswith("https://")
    assert "63,437" in hits[0].text
    citation = hits[0].citation()
    assert citation.chunk_id == hits[0].chunk_id
    assert citation.score >= 0.0
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= s <= 1.0 for s in scores)


def test_ticker_filter_and_empty_query(retriever: HybridRetriever) -> None:
    hits = retriever.retrieve("revenue and margin", top_k=10, ticker="AAPL")
    assert len(hits) == 2
    assert all(h.ticker == "AAPL" for h in hits)
    assert retriever.retrieve("   ") == []
    assert retriever.retrieve("revenue", ticker="NO_SUCH_TICKER") == []


def test_grounding_supports_real_filing_numbers() -> None:
    tcs = load_filings()[0]
    memo = (
        "TCS reported revenue of ₹63,437 crore, an operating margin of 24.5%, "
        "and net income of ₹12,760 crore."
    )
    report = verify_claims(memo, [tcs.text])
    assert report.grounded
    assert report.accuracy == 1.0
    assert len(report.claims) == 3
    assert report.hallucinated == []


def test_grounding_flags_hallucinated_number() -> None:
    tcs = load_filings()[0]
    memo = "TCS reported revenue of ₹63,437 crore and net income of ₹19,999 crore."
    report = verify_claims(memo, [tcs.text])
    assert not report.grounded
    assert len(report.claims) == 2
    assert len(report.unsupported) == 1
    assert report.accuracy == pytest.approx(0.5)
    assert any("19,999" in raw for raw in report.hallucinated)


def test_grounding_strict_units_and_currency() -> None:
    tcs = load_filings()[0].text
    assert verify_claims("Operating margin was 24.5 percent.", [tcs]).grounded
    assert verify_claims("Operating margin was 25.0%.", [tcs]).grounded is False
    assert verify_claims("Revenue was 63,437 million.", [tcs]).grounded is False
    assert verify_claims("Revenue was $63,437 crore.", [tcs]).grounded is False
    assert verify_claims("Revenue was ₹63,437 crore.", [tcs]).grounded


def test_agent_eval_scores_and_report(tmp_path: Path) -> None:
    evaluator = AgentEval()
    report = evaluator.run()
    assert report["corpus"] == {"chunks": 12, "cases": 12}
    assert report["baseline"] == DEFAULT_CONFIGS[0].name
    assert set(report["configs"]) == {c.name for c in DEFAULT_CONFIGS}
    metrics = (
        "faithfulness",
        "citation_precision",
        "citation_recall",
        "numerical_grounding_accuracy",
        "answer_relevance",
    )
    for cfg in report["configs"].values():
        agg = cfg["aggregate"]
        for metric in metrics:
            assert 0.0 <= agg[metric] <= 1.0
        assert len(cfg["cases"]) == 12
        assert all(case["case_id"] for case in cfg["cases"])
    baseline = report["configs"][report["baseline"]]
    assert baseline["drift_vs_baseline"] == {}
    assert baseline["aggregate"]["numerical_grounding_accuracy"] > 0.5
    assert baseline["aggregate"]["answer_relevance"] > 0.3
    json_path, md_path = evaluator.write_report(report, tmp_path)
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["corpus"]["chunks"] == 12
    markdown = md_path.read_text(encoding="utf-8")
    assert "AgentEval report" in markdown
    assert "faithfulness" in markdown
    assert DEFAULT_CONFIGS[0].name in markdown


def test_eval_flags_hallucinated_answer() -> None:
    chunk = next(c for c in load_chunks() if c.chunk_id == "TCS.NS-Q1FY26")
    case = EvalCase(
        case_id="hallucination",
        query="TCS Q1 FY2026 revenue",
        ticker="TCS.NS",
        gold_chunk_ids=("TCS.NS-Q1FY26",),
    )
    answer = GeneratedAnswer(
        text="TCS revenue was ₹99,123 crore. [TCS.NS-Q1FY26]",
        citations=("TCS.NS-Q1FY26",),
    )
    score = evaluate_answer(case, answer, {"TCS.NS-Q1FY26": chunk})
    assert not score.grounded
    assert score.numerical_grounding_accuracy == 0.0
    assert score.faithfulness == 0.0
    assert score.unsupported_numbers == ["₹99,123 crore"]


def test_ledger_hash_chain_and_tamper_detection(tmp_path: Path) -> None:
    db = tmp_path / "audit.db"
    ledger = AuditLedger(db)
    first = ledger.append("research-agent", "rag_query", {"query": "TCS revenue", "top_k": 3})
    second = ledger.append(
        "agent",
        "trade_signal",
        {"ticker": "TCS.NS", "faithfulness": 0.92, "as_of": "2025-07-10"},
    )
    assert first.seq == 1
    assert first.prev_hash == "0" * 64
    assert second.seq == 2
    assert second.prev_hash == first.hash
    assert ledger.verify_chain()
    assert AuditLedger(db).verify_chain()
    events = ledger.events()
    assert [e.seq for e in events] == [1, 2]
    assert events[1].action == "trade_signal"

    conn = sqlite3.connect(db)
    conn.execute("UPDATE audit_events SET payload = ? WHERE seq = ?", ('{"tampered": true}', 2))
    conn.commit()
    conn.close()
    assert not ledger.verify_chain()


def test_ledger_policy_blocks_lookahead_and_ungrounded_signal(tmp_path: Path) -> None:
    ledger = AuditLedger(tmp_path / "audit.db")
    with pytest.raises(PolicyViolation):
        ledger.append("agent", "backtest", {"as_of": "2024-01-01", "data_end": "2025-01-01"})
    with pytest.raises(PolicyViolation):
        ledger.append("agent", "trade_signal", {"ticker": "TCS.NS", "faithfulness": 0.5})
    with pytest.raises(PolicyViolation):
        ledger.append("agent", "trade_signal", {"ticker": "TCS.NS"})
    with pytest.raises(PolicyViolation):
        ledger.append("agent", "rag_note", {"as_of": "2030-01-01"})
    assert ledger.events() == []
    ok = ledger.append(
        "agent",
        "trade_signal",
        {"ticker": "TCS.NS", "faithfulness": 0.9, "as_of": "2025-07-10"},
        timestamp=datetime(2025, 7, 15, tzinfo=UTC),
    )
    assert ok.seq == 1
    assert ledger.verify_chain()


def test_ledger_redacts_secrets(tmp_path: Path) -> None:
    db = tmp_path / "audit.db"
    ledger = AuditLedger(db)
    event = ledger.append(
        "ops",
        "config_update",
        {
            "api_key": "sk-live-1234567890abcdef",
            "note": "token=supersecret123",
            "nested": {"password": "hunter2"},
            "ok": "visible",
        },
    )
    assert event.payload["api_key"] == "[REDACTED]"
    assert event.payload["nested"] == {"password": "[REDACTED]"}
    assert event.payload["ok"] == "visible"
    serialized = json.dumps(event.payload)
    assert "sk-live-1234567890abcdef" not in serialized
    assert "supersecret123" not in serialized
    assert "hunter2" not in serialized
    conn = sqlite3.connect(db)
    stored = conn.execute("SELECT payload FROM audit_events").fetchone()[0]
    conn.close()
    assert "supersecret123" not in stored
    assert ledger.verify_chain()
