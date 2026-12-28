from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from arthaquant.config import SEED
from arthaquant.data.filings import load_filings
from arthaquant.data.market import synthetic_prices
from arthaquant.models import filing_encoder, patch_tst

TINY_MODEL = {"patch_len": 4, "stride": 2, "d_model": 16, "n_heads": 2, "d_ff": 32}


@pytest.fixture(scope="module")
def prices():
    return synthetic_prices(seed=SEED)


@pytest.fixture(scope="module")
def report(prices):
    return patch_tst.walk_forward_eval(
        prices, "TCS.NS", seq_len=16, horizon=5, n_folds=3, epochs=2, seed=SEED, **TINY_MODEL
    )


def test_make_windows_alignment_and_forward_targets(prices):
    seq_len, horizon = 8, 5
    w = patch_tst.make_windows(prices, "TCS.NS", seq_len=seq_len, horizon=horizon)
    assert w.x.shape == (len(w.dates), seq_len, len(patch_tst.FEATURES))
    assert w.y.shape == (len(w.dates), 2 * horizon)
    df = prices[prices["ticker"] == "TCS.NS"].sort_values("date").reset_index(drop=True)
    pos = {d: i for i, d in enumerate(df["date"])}
    i = len(w.dates) // 2
    idx = pos[w.dates[i]]
    close = df["adj_close"].to_numpy()
    assert w.y[i, -2] == pytest.approx(close[idx + horizon] / close[idx] - 1.0, rel=1e-5)
    assert w.label_end[i] == df["date"][idx + horizon]
    # last input bar is the observation date, with a 1-day log return that cannot see the future
    assert w.x[i, -1, 0] == pytest.approx(np.log(close[idx] / close[idx - 1]), rel=1e-5)


def test_patchtst_forward_shape():
    model = patch_tst.PatchTST(
        n_features=len(patch_tst.FEATURES), seq_len=16, horizon=5, **TINY_MODEL
    )
    x = torch.from_numpy(np.random.default_rng(0).normal(size=(3, 16, 6)).astype(np.float32))
    assert model(x).shape == (3, 2 * 5)


def test_patchtst_seeded_determinism():
    cfg = {
        "n_features": len(patch_tst.FEATURES),
        "seq_len": 16,
        "horizon": 5,
        **TINY_MODEL,
    }
    rng = np.random.default_rng(1)
    x = rng.normal(size=(24, 16, 6)).astype(np.float32)
    y = rng.normal(size=(24, 10)).astype(np.float32)
    torch.manual_seed(11)
    m1 = patch_tst.PatchTST(**cfg)
    torch.manual_seed(11)
    m2 = patch_tst.PatchTST(**cfg)
    patch_tst.train_model(m1, x, y, epochs=2, seed=3)
    patch_tst.train_model(m2, x, y, epochs=2, seed=3)
    assert np.array_equal(patch_tst.predict(m1, x), patch_tst.predict(m2, x))


def test_checkpoint_roundtrip(prices, tmp_path: Path):
    model, feat_scaler, target_scaler = patch_tst.fit_patchtst(
        prices, "TCS.NS", seq_len=16, horizon=5, epochs=1, seed=SEED, **TINY_MODEL
    )
    path = patch_tst.save_checkpoint(tmp_path / "patchtst.pt", model, feat_scaler, target_scaler)
    loaded, feat2, target2 = patch_tst.load_checkpoint(path)
    x = np.random.default_rng(2).normal(size=(5, 16, 6)).astype(np.float32)
    assert np.allclose(patch_tst.predict(model, x), patch_tst.predict(loaded, x))
    assert np.allclose(feat_scaler.transform(x), feat2.transform(x))
    assert np.allclose(target_scaler.mean, target2.mean)
    assert np.allclose(target_scaler.std, target2.std)
    assert loaded.config == model.config


def test_walk_forward_split_has_no_overlap_or_leakage(prices):
    w = patch_tst.make_windows(prices, "TCS.NS", seq_len=16, horizon=5)
    folds = patch_tst.walk_forward_folds(w.dates, w.label_end, n_folds=3)
    assert len(folds) == 3
    seen: set[int] = set()
    prev_val_max = None
    for train_idx, val_idx in folds:
        assert len(train_idx) > 0 and len(val_idx) > 0
        assert not set(train_idx.tolist()) & set(val_idx.tolist())
        # every train label window closes strictly before the first validation input bar
        assert w.label_end[train_idx].max() < w.dates[val_idx].min()
        assert w.dates[train_idx].max() < w.dates[val_idx].min()
        val_set = set(val_idx.tolist())
        assert not seen & val_set
        seen |= val_set
        if prev_val_max is not None:
            assert w.dates[val_idx].min() > prev_val_max
        prev_val_max = w.dates[val_idx].max()


def test_scaler_uses_train_statistics_only():
    rng = np.random.default_rng(3)
    train = rng.normal(5.0, 2.0, size=(40, 8, 3))
    scaler = patch_tst.Scaler.fit(train)
    assert np.allclose(scaler.mean, train.reshape(-1, 3).mean(axis=0))
    assert np.allclose(scaler.std, train.reshape(-1, 3).std(axis=0))
    transformed = scaler.transform(train).reshape(-1, 3)
    assert np.allclose(transformed.mean(axis=0), 0.0, atol=1e-5)
    assert np.allclose(transformed.std(axis=0), 1.0, atol=1e-5)


def test_baseline_comparison_metrics(report):
    assert set(report.metrics) == set(patch_tst.BASELINES)
    assert report.n_val > 0
    assert report.n_folds == 3
    assert report.n_train_last > 0
    for by_target in report.metrics.values():
        assert set(by_target) == {"fwd_return", "fwd_rv"}
        for metrics in by_target.values():
            assert set(metrics) == {"rmse", "mae", "dir_acc", "ic"}
            assert all(np.isfinite(v) for v in metrics.values())
            assert metrics["rmse"] >= 0.0
            assert metrics["mae"] >= 0.0
            assert 0.0 <= metrics["dir_acc"] <= 1.0
            assert -1.0 <= metrics["ic"] <= 1.0


def test_hashing_tokenizer_deterministic_and_padded():
    tokenizer = filing_encoder.HashingTokenizer(vocab_size=256, max_len=12)
    ids = tokenizer.encode("Revenue grew 12% year on year")
    assert len(ids) == 12
    assert all(0 <= i < 256 for i in ids)
    assert ids[:6] == [i for i in ids if i != 0]
    assert ids == tokenizer.encode("Revenue grew 12% year on year")
    long_ids = tokenizer.encode("revenue " * 50)
    assert len(long_ids) == 12
    assert all(i != 0 for i in long_ids)


def test_filing_weak_labels_and_training_determinism():
    filings = load_filings()
    texts = [f.text for f in filings]
    sentiment, risk = filing_encoder.weak_labels(filings)
    assert len(sentiment) == len(risk) == len(filings)
    assert set(sentiment.tolist()) <= {0, 1, 2}
    assert set(risk.tolist()) == {0, 1}
    kwargs = {"epochs": 3, "seed": SEED, "d_model": 16, "n_heads": 2, "n_layers": 1, "d_ff": 32}
    m1, tok1, losses1 = filing_encoder.train_filing_classifier(texts, sentiment, **kwargs)
    m2, tok2, losses2 = filing_encoder.train_filing_classifier(texts, sentiment, **kwargs)
    p1 = filing_encoder.predict_proba(m1, tok1, texts)
    p2 = filing_encoder.predict_proba(m2, tok2, texts)
    assert p1.shape == (len(texts), len(filing_encoder.SENTIMENT_LABELS))
    assert np.allclose(p1.sum(axis=1), 1.0, atol=1e-5)
    assert np.allclose(p1, p2)
    assert np.allclose(losses1, losses2)


def test_filing_risk_head_checkpoint_roundtrip(tmp_path: Path):
    filings = load_filings()
    texts = [f.text for f in filings]
    _, risk = filing_encoder.weak_labels(filings)
    model, tokenizer, _ = filing_encoder.train_filing_classifier(
        texts,
        risk,
        n_classes=len(filing_encoder.RISK_LABELS),
        epochs=2,
        seed=SEED,
        d_model=16,
        n_heads=2,
        n_layers=1,
        d_ff=32,
    )
    path = filing_encoder.save_filing_checkpoint(tmp_path / "filing_risk.pt", model)
    loaded, loaded_tokenizer = filing_encoder.load_filing_checkpoint(path)
    probs = filing_encoder.predict_proba(model, tokenizer, texts)
    assert probs.shape == (len(texts), len(filing_encoder.RISK_LABELS))
    assert np.allclose(probs, filing_encoder.predict_proba(loaded, loaded_tokenizer, texts))
    assert loaded.config == model.config


def test_finbert_is_optional_and_never_imported_by_default(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(ImportError):
        filing_encoder.load_finbert()
