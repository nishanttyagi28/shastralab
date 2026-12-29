from __future__ import annotations

import json
import math
import re
import tempfile
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from pydantic import Field

from arthaquant.data.filings import FilingExcerpt, load_filings
from arthaquant.rag.grounding import verify_claims
from arthaquant.rag.hybrid import RetrievedChunk, default_retriever, tokenize
from arthaquant.schemas import AgentEvalScore, FilingChunk


class Retriever(Protocol):
    chunks: list[FilingChunk]

    def retrieve(
        self, query: str, top_k: int = 5, ticker: str | None = None
    ) -> list[RetrievedChunk]: ...

_METRICS = (
    "faithfulness",
    "citation_precision",
    "citation_recall",
    "numerical_grounding_accuracy",
    "answer_relevance",
)
_SENTENCE_SPLIT = re.compile(r"\s*•\s*|\s+-\s+|(?<=[.!?])\s+")
_MARKER_RE = re.compile(r"\[([^\]]+)\]")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "did",
        "for",
        "from",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "what",
        "with",
    }
)


class CaseScore(AgentEvalScore):
    citation_recall: float = Field(ge=0.0, le=1.0)
    numerical_grounding_accuracy: float = Field(ge=0.0, le=1.0)
    unsupported_numbers: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class EvalCase:
    case_id: str
    query: str
    ticker: str
    gold_chunk_ids: tuple[str, ...]


@dataclass(frozen=True)
class AgentConfig:
    name: str
    model: str
    prompt: str
    top_k: int = 3
    max_sentences: int = 3


@dataclass(frozen=True)
class GeneratedAnswer:
    text: str
    citations: tuple[str, ...]


DEFAULT_CONFIGS: tuple[AgentConfig, ...] = (
    AgentConfig(
        name="hybrid-strict-v1",
        model="extractive-template-v1",
        prompt="Answer only with exact figures from the cited filing excerpts.",
        top_k=3,
        max_sentences=3,
    ),
    AgentConfig(
        name="hybrid-loose-v2",
        model="extractive-template-v2",
        prompt="Use the top five filing excerpts and include every relevant detail.",
        top_k=5,
        max_sentences=5,
    ),
)


def _query_for(filing: FilingExcerpt) -> str:
    metrics = ", ".join(dict.fromkeys(fig.metric.replace("_", " ") for fig in filing.figures[:3]))
    return f"What did {filing.ticker} report for {metrics} in {filing.period}?"


def default_cases() -> list[EvalCase]:
    return [
        EvalCase(
            case_id=f.id,
            query=_query_for(f),
            ticker=f.ticker,
            gold_chunk_ids=(f.id,),
        )
        for f in load_filings()
    ]


def _sentences(text: str) -> list[str]:
    parts = [p.strip(" -–—") for p in _SENTENCE_SPLIT.split(text)]
    return [p for p in parts if p]


def _content_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if len(t) > 1 and t not in _STOPWORDS]


def _cosine(a_tokens: list[str], b_tokens: list[str]) -> float:
    a, b = Counter(a_tokens), Counter(b_tokens)
    if not a or not b:
        return 0.0
    dot = sum(count * b[tok] for tok, count in a.items())
    norm = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))
    return dot / norm if norm else 0.0


def generate_answer(
    query: str, retriever: Retriever, config: AgentConfig, ticker: str | None = None
) -> GeneratedAnswer:
    hits: list[RetrievedChunk] = retriever.retrieve(query, top_k=config.top_k, ticker=ticker)
    q_tokens = set(tokenize(query))
    candidates: list[tuple[float, int, int, str, RetrievedChunk]] = []
    for hit_rank, hit in enumerate(hits):
        for sent_rank, sentence in enumerate(_sentences(hit.text)):
            overlap = len(q_tokens & set(tokenize(sentence)))
            if overlap == 0:
                continue
            score = overlap + 0.01 * (len(hits) - hit_rank) - 0.001 * sent_rank
            candidates.append((score, hit_rank, sent_rank, sentence, hit))
    if not candidates:
        if not hits:
            return GeneratedAnswer(text="", citations=())
        sentences = _sentences(hits[0].text) or [hits[0].text]
        return GeneratedAnswer(
            text=f"{sentences[0]} [{hits[0].chunk_id}]", citations=(hits[0].chunk_id,)
        )
    candidates.sort(key=lambda t: (-t[0], t[1], t[2]))
    picked = candidates[: config.max_sentences]
    picked.sort(key=lambda t: (t[1], t[2]))
    seen: set[str] = set()
    parts: list[str] = []
    cited: list[str] = []
    for _, _, _, sentence, hit in picked:
        if sentence in seen:
            continue
        seen.add(sentence)
        parts.append(f"{sentence} [{hit.chunk_id}]")
        if hit.chunk_id not in cited:
            cited.append(hit.chunk_id)
    return GeneratedAnswer(text=" ".join(parts), citations=tuple(cited))


def _statements(answer_text: str) -> list[tuple[str, list[str]]]:
    out: list[tuple[str, list[str]]] = []
    for part in re.split(r"(?<=\])\s+", answer_text.strip()):
        if not part.strip():
            continue
        cites = [
            c.strip()
            for group in _MARKER_RE.findall(part)
            for c in group.split(",")
            if c.strip()
        ]
        text = _MARKER_RE.sub("", part).strip()
        if text:
            out.append((text, cites))
    return out


def evaluate_answer(
    case: EvalCase, answer: GeneratedAnswer, chunks_by_id: dict[str, FilingChunk]
) -> CaseScore:
    text = _MARKER_RE.sub("", answer.text).strip()
    cited_texts = [chunks_by_id[cid].text for cid in answer.citations if cid in chunks_by_id]
    grounding = verify_claims(text, cited_texts)
    statements = _statements(answer.text)
    faithful = 0
    for statement, cite_ids in statements:
        statement_sources = [chunks_by_id[c].text for c in cite_ids if c in chunks_by_id]
        if not statement_sources:
            continue
        statement_report = verify_claims(statement, statement_sources)
        if not statement_report.grounded:
            continue
        words = [t for t in _content_tokens(statement) if not t.isdigit()]
        if not words:
            faithful += 1
            continue
        source_tokens = set(tokenize(" ".join(statement_sources)))
        coverage = sum(tok in source_tokens for tok in words) / len(words)
        if coverage >= 0.5:
            faithful += 1
    faithfulness = faithful / len(statements) if statements else 0.0
    cited = set(answer.citations)
    gold = set(case.gold_chunk_ids)
    precision = len(cited & gold) / len(cited) if cited else 0.0
    recall = len(cited & gold) / len(gold) if gold else 1.0
    relevance = _cosine(_content_tokens(case.query), _content_tokens(text))
    return CaseScore(
        case_id=case.case_id,
        grounded=grounding.grounded and faithfulness >= 1.0 and bool(cited),
        faithfulness=min(1.0, max(0.0, faithfulness)),
        citation_precision=min(1.0, max(0.0, precision)),
        answer_relevance=min(1.0, max(0.0, relevance)),
        citation_recall=min(1.0, max(0.0, recall)),
        numerical_grounding_accuracy=min(1.0, max(0.0, grounding.accuracy)),
        unsupported_numbers=grounding.hallucinated,
    )


def _aggregate(scores: list[CaseScore]) -> dict[str, float]:
    if not scores:
        return {m: 0.0 for m in _METRICS}
    return {m: sum(float(getattr(s, m)) for s in scores) / len(scores) for m in _METRICS}


class AgentEval:
    def __init__(
        self,
        retriever: Retriever | None = None,
        cases: list[EvalCase] | None = None,
    ) -> None:
        self.retriever = retriever if retriever is not None else default_retriever()
        self.cases = cases if cases is not None else default_cases()
        self.chunks_by_id = {c.chunk_id: c for c in self.retriever.chunks}

    def run(self, configs: list[AgentConfig] | None = None) -> dict[str, Any]:
        active = list(configs) if configs is not None else list(DEFAULT_CONFIGS)
        baseline_name = active[0].name
        baseline_agg: dict[str, float] | None = None
        configs_out: dict[str, Any] = {}
        for cfg in active:
            scores = [
                evaluate_answer(
                    case,
                    generate_answer(case.query, self.retriever, cfg, ticker=case.ticker),
                    self.chunks_by_id,
                )
                for case in self.cases
            ]
            agg = _aggregate(scores)
            drift = (
                {}
                if baseline_agg is None
                else {m: agg[m] - baseline_agg[m] for m in _METRICS}
            )
            if baseline_agg is None:
                baseline_agg = agg
            configs_out[cfg.name] = {
                "name": cfg.name,
                "model": cfg.model,
                "prompt": cfg.prompt,
                "top_k": cfg.top_k,
                "max_sentences": cfg.max_sentences,
                "aggregate": agg,
                "drift_vs_baseline": drift,
                "cases": [s.model_dump() for s in scores],
            }
        return {
            "generated_at": datetime.now(UTC).isoformat(),
            "corpus": {"chunks": len(self.retriever.chunks), "cases": len(self.cases)},
            "baseline": baseline_name,
            "configs": configs_out,
        }

    def write_report(
        self, report: dict[str, Any], out_dir: Path | str | None = None
    ) -> tuple[Path, Path]:
        return write_report(report, out_dir)


def render_markdown(report: dict[str, Any]) -> str:
    corpus = report["corpus"]
    lines = [
        "# ArthaQuant AgentEval report",
        "",
        f"- Generated: {report['generated_at']}",
        f"- Corpus chunks: {corpus['chunks']}",
        f"- Eval cases: {corpus['cases']}",
        f"- Baseline config: {report['baseline']}",
        "",
        "## Aggregate scores",
        "",
        "| config | " + " | ".join(_METRICS) + " |",
        "|---|" + "|".join("---" for _ in _METRICS) + "|",
    ]
    for name, data in report["configs"].items():
        agg = data["aggregate"]
        cells = " | ".join(f"{agg[m]:.4f}" for m in _METRICS)
        lines.append(f"| {name} | {cells} |")
    lines += [
        "",
        "## Regression drift vs baseline",
        "",
        "| config | " + " | ".join(_METRICS) + " |",
        "|---|" + "|".join("---" for _ in _METRICS) + "|",
    ]
    for name, data in report["configs"].items():
        drift = data["drift_vs_baseline"]
        cells = " | ".join(f"{drift.get(m, 0.0):+.4f}" for m in _METRICS)
        lines.append(f"| {name} | {cells} |")
    for name, data in report["configs"].items():
        lines += [
            "",
            f"## Cases: {name}",
            "",
            "| case | grounded | faithfulness | citation_precision | citation_recall | "
            "numerical_grounding_accuracy | answer_relevance |",
            "|---|---|---|---|---|---|---|",
        ]
        for score in data["cases"]:
            lines.append(
                f"| {score['case_id']} | {score['grounded']} | "
                f"{score['faithfulness']:.4f} | {score['citation_precision']:.4f} | "
                f"{score['citation_recall']:.4f} | "
                f"{score['numerical_grounding_accuracy']:.4f} | "
                f"{score['answer_relevance']:.4f} |"
            )
    return "\n".join(lines) + "\n"


def write_report(
    report: dict[str, Any], out_dir: Path | str | None = None
) -> tuple[Path, Path]:
    directory = (
        Path(out_dir)
        if out_dir is not None
        else Path(tempfile.gettempdir()) / "arthaquant_evals"
    )
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / "agent_eval_report.json"
    md_path = directory / "agent_eval_report.md"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, md_path


if __name__ == "__main__":
    evaluator = AgentEval()
    result = evaluator.run()
    json_file, md_file = evaluator.write_report(result)
    print(json.dumps({k: v["aggregate"] for k, v in result["configs"].items()}, indent=2))
    print(f"report: {json_file} {md_file}")
