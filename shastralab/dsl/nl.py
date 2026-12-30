"""Deterministic NL -> DSL templates, token-overlap suggestions, optional LLM fallback."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

import httpx

from shastralab.dsl.ast import unparse
from shastralab.dsl.parser import parse


class NLUnmatched(ValueError):
    def __init__(self, suggestions: list[str]) -> None:
        self.suggestions = suggestions
        super().__init__("no NL template matched; suggestions=" + ", ".join(suggestions))


@dataclass(frozen=True)
class NlTemplate:
    name: str
    keywords: tuple[str, ...]
    dsl: str


def _dsl(signal: str, long: str, short: str | None, size: str, rebalance: str,
         universe: str = "AAPL, MSFT, SPY, RELIANCE.NS") -> str:
    lines = [f"universe: {universe}", f"signal: {signal}", f"long: {long}"]
    if short is not None:
        lines.append(f"short: {short}")
    lines.extend([f"size: {size}", f"rebalance: {rebalance}"])
    return "\n".join(lines)


TEMPLATES: tuple[NlTemplate, ...] = (
    NlTemplate("momentum", ("momentum", "return", "trend", "20-day", "above", "winner"),
               _dsl("ret(close, 20)", "ret(close, 20) > 0", "ret(close, 20) < 0",
                    "equal", "weekly")),
    NlTemplate("mean_reversion", ("reversion", "reversal", "oversold", "drop", "bounce"),
               _dsl("ret(close, 5)", "ret(close, 5) < -0.02", "ret(close, 5) > 0.02",
                    "equal", "daily")),
    NlTemplate("breakout", ("breakout", "high", "channel", "max", "new"),
               _dsl("close / max(close, 20) - 1", "close >= max(close, 20)", None,
                    "equal", "weekly")),
    NlTemplate("vol_scaled_trend", ("vol", "volatility", "scaled", "risk", "target"),
               _dsl("ret(close, 20) / (vol(close, 20) + 0.000001)",
                    "ret(close, 20) > 0", "ret(close, 20) < 0", "vol_target(10)", "weekly")),
    NlTemplate("vix_spike_derisk", ("vix", "spike", "fear", "derisk", "de-risk"),
               _dsl('macro("VIXCLS")', 'macro("VIXCLS") < 30',
                    'macro("VIXCLS") > 35', "equal", "daily")),
    NlTemplate("india_vix_regime_filter", ("india", "vix", "regime", "filter", "nifty"),
               _dsl('regime_prob("calm")', 'macro("VIXCLS") < 25', None, "equal", "weekly")),
    NlTemplate("rate_shock_filter", ("rate", "rates", "yield", "dgs10", "shock", "fed"),
               _dsl('macro("DGS10") - lag(macro("DGS10"), 5)',
                    'macro("DGS10") < 3.0', 'macro("DGS10") > 4.5', "equal", "weekly")),
    NlTemplate("earnings_growth_tilt", ("earnings", "growth", "income", "fundamental",
                                         "netincome"),
               _dsl('fund("NetIncomeLoss")', 'fund("NetIncomeLoss") > 0', None,
                    "equal", "weekly", "AAPL, MSFT")),
    NlTemplate("accruals_short", ("accruals", "receivables", "short", "forensic",
                                   "balance"),
               _dsl('fund("AccountsReceivableNetCurrent") / fund("Assets")',
                    'fund("AccountsReceivableNetCurrent") / fund("Assets") < 0.2',
                    'fund("AccountsReceivableNetCurrent") / fund("Assets") > 0.3',
                    "equal", "weekly", "AAPL, MSFT")),
    NlTemplate("crisis_regime_flat", ("crisis", "flat", "risk-off", "stress", "regime"),
               _dsl('regime_prob("crisis")', 'regime_prob("crisis") < 0.5', None,
                    "equal", "daily")),
    NlTemplate("cross_sectional_rank_momentum",
               ("cross-sectional", "rank", "relative", "breadth", "momentum"),
               _dsl("rank(ret(close, 20))", "rank(ret(close, 20)) >= 2",
                    "rank(ret(close, 20)) < 2", "rank_weight", "weekly")),
    NlTemplate("pairs_spread_z", ("pairs", "spread", "z-score", "zscore", "convergence"),
               _dsl("zscore(close / sma(close, 20) - 1, 60)",
                    "zscore(close / sma(close, 20) - 1, 60) < -1",
                    "zscore(close / sma(close, 20) - 1, 60) > 1", "equal", "weekly")),
)


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_-]+", text.lower()))


def _overlap(template: NlTemplate, tokens: set[str]) -> int:
    words = _tokens(template.name) | {w for k in template.keywords for w in _tokens(k)}
    return len(tokens & words)


def suggestions(sentence: str, k: int = 3) -> list[str]:
    tokens = _tokens(sentence)
    scored = sorted(enumerate(TEMPLATES), key=lambda p: (-_overlap(p[1], tokens), p[0]))
    return [tpl.name for _, tpl in scored[:k]]


def _strip_code(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\n?", "", cleaned)
        cleaned = re.sub(r"\n?```$", "", cleaned)
    return cleaned.strip()


def _call_llm(url: str, sentence: str) -> str:
    prompt = (
        "Translate this strategy sentence into ShastraLab causal DSL exactly matching "
        "GRAMMAR.md (sections universe/signal/long/short/size/rebalance). "
        "Use only allowlisted ops. Output DSL text only.\n\n" + sentence
    )
    body = {
        "model": os.environ.get("SHASTRALAB_LLM_MODEL", "local-model"),
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
    }
    resp = httpx.post(url, json=body, timeout=10.0)
    resp.raise_for_status()
    payload = resp.json()
    return str(payload["choices"][0]["message"]["content"])


def _try_llm(sentence: str, url: str, suggestions_list: list[str]) -> str:
    last_error: Exception | None = None
    for _ in range(3):  # initial attempt + 2 retries
        try:
            candidate = _strip_code(_call_llm(url, sentence))
            return unparse(parse(candidate))
        except Exception as exc:  # invalid LLM output or transport failure
            last_error = exc
    raise NLUnmatched(suggestions_list) from last_error


def nl_to_dsl(sentence: str) -> str:
    tokens = _tokens(sentence)
    best = max(TEMPLATES, key=lambda tpl: _overlap(tpl, tokens))
    score = _overlap(best, tokens)
    if score > 0:
        return best.dsl
    sugg = suggestions(sentence)
    url = os.environ.get("SHASTRALAB_LLM_URL")
    if url:
        return _try_llm(sentence, url, sugg)
    raise NLUnmatched(sugg)
