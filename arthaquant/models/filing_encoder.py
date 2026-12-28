"""Filing text transformer: fast CPU sentiment / risk-tone classifier, optional FinBERT loader."""

from __future__ import annotations

import re
import zlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from arthaquant.config import SEED
from arthaquant.data.filings import FilingExcerpt, load_filings

SENTIMENT_LABELS = ("negative", "neutral", "positive")
RISK_LABELS = ("low_risk", "high_risk")

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_POSITIVE = {
    "growth", "grew", "increase", "increased", "improved", "up", "strong", "record",
    "highest", "milestone", "expansion", "surpassed", "reaching", "profit",
}
_NEGATIVE = {
    "decline", "declined", "decrease", "decreased", "attrition", "lower", "drop",
    "dropped", "loss", "weak", "down", "divestment",
}
_RISK = {
    "risk", "risks", "uncertain", "uncertainty", "decline", "declined", "attrition",
    "divestment", "loss", "litigation", "pressure", "impairment", "volatility", "exposure",
}
_RISK_THRESHOLD = 2


class HashingTokenizer:
    """Deterministic hashing tokenizer: 0 is padding, ids in [1, vocab_size)."""

    def __init__(self, vocab_size: int = 4096, max_len: int = 64) -> None:
        self.vocab_size = vocab_size
        self.max_len = max_len

    def encode(self, text: str) -> list[int]:
        ids = [
            1 + zlib.crc32(token.encode()) % (self.vocab_size - 1)
            for token in _TOKEN_RE.findall(text.lower())
        ][: self.max_len]
        return ids + [0] * (self.max_len - len(ids))

    def encode_batch(self, texts: Sequence[str]) -> Tensor:
        return torch.tensor([self.encode(t) for t in texts], dtype=torch.long)


class FilingTransformer(nn.Module):
    def __init__(
        self,
        n_classes: int = len(SENTIMENT_LABELS),
        vocab_size: int = 4096,
        max_len: int = 64,
        d_model: int = 32,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.config: dict[str, Any] = {
            "n_classes": n_classes,
            "vocab_size": vocab_size,
            "max_len": max_len,
            "d_model": d_model,
            "n_heads": n_heads,
            "n_layers": n_layers,
            "d_ff": d_ff,
            "dropout": dropout,
        }
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_len, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, input_ids: Tensor) -> Tensor:
        pad = input_ids == 0
        h = self.embed(input_ids) + self.pos_embed[:, : input_ids.shape[1]]
        h = self.norm(self.encoder(h, src_key_padding_mask=pad))
        keep = (~pad).unsqueeze(-1).type_as(h)
        pooled = (h * keep).sum(dim=1) / keep.sum(dim=1).clamp(min=1.0)
        return self.head(pooled)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> FilingTransformer:
        return cls(**config)


def weak_labels(filings: Sequence[FilingExcerpt]) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic lexicon-derived weak labels: sentiment (0/1/2) and risk tone (0/1)."""
    sentiment: list[int] = []
    risk: list[int] = []
    for filing in filings:
        tokens = _TOKEN_RE.findall(filing.text.lower())
        pos = sum(t in _POSITIVE for t in tokens)
        neg = sum(t in _NEGATIVE for t in tokens)
        sentiment.append(2 if pos > neg else 0 if neg > pos else 1)
        risk.append(int(sum(t in _RISK for t in tokens) >= _RISK_THRESHOLD))
    return np.asarray(sentiment), np.asarray(risk)


def predict_proba(
    model: FilingTransformer, tokenizer: HashingTokenizer, texts: Sequence[str]
) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        logits = model(tokenizer.encode_batch(texts))
    return torch.softmax(logits, dim=-1).numpy()


def train_filing_classifier(
    texts: Sequence[str],
    labels: Sequence[int] | np.ndarray,
    *,
    n_classes: int = len(SENTIMENT_LABELS),
    epochs: int = 20,
    lr: float = 5e-3,
    seed: int = SEED,
    vocab_size: int = 4096,
    max_len: int = 64,
    **model_kwargs: Any,
) -> tuple[FilingTransformer, HashingTokenizer, list[float]]:
    torch.manual_seed(seed)
    tokenizer = HashingTokenizer(vocab_size=vocab_size, max_len=max_len)
    model = FilingTransformer(
        n_classes=n_classes, vocab_size=vocab_size, max_len=max_len, **model_kwargs
    )
    ids = tokenizer.encode_batch(texts)
    target = torch.tensor(list(labels), dtype=torch.long)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    losses: list[float] = []
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(model(ids), target)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    model.eval()
    return model, tokenizer, losses


def load_finbert(model_name: str = "ProsusAI/finbert") -> tuple[Any, Any]:
    """Load the HuggingFace FinBERT model + tokenizer on explicit request only."""
    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "FinBERT is optional: install the 'transformers' package to load it"
        ) from exc
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()
    return tokenizer, model


def save_filing_checkpoint(path: str | Path, model: FilingTransformer) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": model.config, "state_dict": model.state_dict()}, out)
    return out


def load_filing_checkpoint(path: str | Path) -> tuple[FilingTransformer, HashingTokenizer]:
    blob = torch.load(path, map_location="cpu", weights_only=True)
    model = FilingTransformer.from_config(blob["config"])
    model.load_state_dict(blob["state_dict"])
    model.eval()
    tokenizer = HashingTokenizer(
        vocab_size=model.config["vocab_size"], max_len=model.config["max_len"]
    )
    return model, tokenizer


def main() -> None:
    filings = load_filings()
    texts = [f.text for f in filings]
    sentiment, risk = weak_labels(filings)
    for labels, name, n_classes in (
        (sentiment, "sentiment", len(SENTIMENT_LABELS)),
        (risk, "risk", len(RISK_LABELS)),
    ):
        model, tokenizer, losses = train_filing_classifier(
            texts, labels, n_classes=n_classes, epochs=20, seed=SEED
        )
        probs = predict_proba(model, tokenizer, texts)
        accuracy = float(np.mean(probs.argmax(axis=1) == labels))
        print(
            f"{name}: n={len(texts)} classes={n_classes} "
            f"loss={losses[0]:.4f}->{losses[-1]:.4f} weak-label accuracy={accuracy:.3f}"
        )


if __name__ == "__main__":
    main()
