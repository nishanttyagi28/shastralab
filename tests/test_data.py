import pandas as pd

from arthaquant.config import ALL_TICKERS, TICKERS
from arthaquant.data.filings import load_filings
from arthaquant.data.market import COLUMNS, load_prices, synthetic_prices


def test_load_prices_cache():
    df = load_prices()
    assert list(df.columns) == COLUMNS
    tickers = set(df["ticker"].unique())
    assert set(TICKERS).issubset(tickers)
    assert tickers.issubset(set(ALL_TICKERS))
    assert df["close"].notna().all()
    assert df["adj_close"].notna().all()
    for ticker, group in df.groupby("ticker"):
        dates = list(group["date"])
        assert dates == sorted(dates), ticker
        assert len(dates) > 200


def test_synthetic_prices_deterministic():
    a = synthetic_prices(seed=7)
    b = synthetic_prices(seed=7)
    c = synthetic_prices(seed=8)
    pd.testing.assert_frame_equal(a, b)
    assert not a["close"].equals(c["close"])
    assert list(a.columns) == COLUMNS
    assert set(a["ticker"].unique()) == set(TICKERS)
    assert len(a) == 260 * len(TICKERS)


def test_filings_corpus_integrity():
    filings = load_filings()
    by_ticker = {t: [f for f in filings if f.ticker == t] for t in TICKERS}
    for ticker in TICKERS:
        assert len(by_ticker[ticker]) >= 2, ticker
    for f in filings:
        assert f.url.startswith("https://")
        assert f.text and f.figures
        for fig in f.figures:
            assert fig.value in f.text, (f.id, fig.metric, fig.value)
