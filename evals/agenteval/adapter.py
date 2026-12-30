from __future__ import annotations

import os
import time
from pathlib import Path

from agenteval.adapters.base import AgentAdapter, AgentResponse
from shastralab.evals.suite import DEFAULT_CONFIGS, generate_answer
from shastralab.rag.cited_adapter import CitedRagRetriever


class ShastraLabAdapter(AgentAdapter):
    def __init__(self, repo_path: str | Path | None = None, **_: object) -> None:
        os.environ.setdefault("SHASTRA_RAG_BACKEND", "cited")
        self.retriever = CitedRagRetriever()
        self.config = DEFAULT_CONFIGS[0]

    def run(self, prompt: str, **_: object) -> AgentResponse:
        started = time.perf_counter()
        answer = generate_answer(prompt, self.retriever, self.config)
        latency_ms = (time.perf_counter() - started) * 1000
        hits = self.retriever.retrieve(prompt, top_k=self.config.top_k)
        return AgentResponse(
            output=answer.text,
            tool_calls=["retrieve"],
            latency_ms=latency_ms,
            raw={"citations": list(answer.citations), "config": self.config.name},
            retrieved_context=[
                {"id": hit.chunk_id, "text": hit.text, "ticker": hit.ticker}
                for hit in hits
            ],
            citations=list(answer.citations),
        )
