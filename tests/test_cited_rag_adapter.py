from __future__ import annotations

import pytest

from shastralab.evals.suite import DEFAULT_CONFIGS, AgentEval
from shastralab.rag.cited_adapter import CitedRagRetriever
from shastralab.rag.hybrid import HybridRetriever, default_retriever


def test_default_retriever_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SHASTRA_RAG_BACKEND", raising=False)
    assert isinstance(default_retriever(), HybridRetriever)
    monkeypatch.setenv("SHASTRA_RAG_BACKEND", "cited")
    assert isinstance(default_retriever(), CitedRagRetriever)


def test_refuses_out_of_scope_queries() -> None:
    retriever = CitedRagRetriever()
    assert retriever.retrieve("What is the weather in Paris?", top_k=3) == []
    assert retriever.retrieve("TCS.NS", top_k=3) == []


def test_retrieves_gold_filing_without_off_period_noise() -> None:
    hits = CitedRagRetriever().retrieve(
        "TCS Q1 FY2026 revenue and operating margin", top_k=3, ticker="TCS.NS"
    )
    assert [h.chunk_id for h in hits] == ["TCS.NS-Q1FY26"]


def test_agent_eval_with_cited_retriever() -> None:
    report = AgentEval(retriever=CitedRagRetriever()).run()
    baseline = report["configs"][DEFAULT_CONFIGS[0].name]["aggregate"]
    assert baseline["faithfulness"] == 1.0
    assert baseline["numerical_grounding_accuracy"] == 1.0
    assert baseline["citation_precision"] >= 0.85
    assert baseline["citation_recall"] >= 0.85
