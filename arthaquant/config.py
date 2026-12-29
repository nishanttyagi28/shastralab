import os
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
BI_DIR = DATA_DIR / "bi_marts"
DUCKDB_PATH = DATA_DIR / "arthaquant.duckdb"
PRICES_PATH = RAW_DIR / "prices.parquet"

TICKERS = ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "AAPL", "MSFT"]
LOOKBACK_YEARS = 3
SEED = 42
TRANSACTION_COST_BPS = 10.0

CRYPTO_TICKERS = ["BTC-USD", "ETH-USD", "SOL-USD"]
ALL_TICKERS = TICKERS + CRYPTO_TICKERS  # TICKERS stays the 6-equity list
ANNUALIZATION = {"equity": 252, "crypto": 365}


def asset_class(ticker: str) -> str:
    return "crypto" if ticker in CRYPTO_TICKERS else "equity"


def periods_per_year(ticker: str) -> int:
    return ANNUALIZATION[asset_class(ticker)]


PRICE_TTL_HOURS = 20.0
EXPERIMENTS_PATH = DATA_DIR / "experiments.sqlite"
MODEL_CACHE = Path(os.environ.get("ARTHAQUANT_MODEL_CACHE", ROOT / ".model_cache"))
HF_HOME = MODEL_CACHE / "hf"
KRONOS_SRC = MODEL_CACHE / "kronos_src"
KRONOS_SRC_COMMIT = "67b630e67f6a18c9e9be918d9b4337c960db1e9a"
KRONOS_MODEL = ("NeoQuasar/Kronos-small", "901c26c1332695a2a8f243eb2f37243a37bea320")
KRONOS_TOKENIZER = ("NeoQuasar/Kronos-Tokenizer-base", "0e0117387f39004a9016484a186a908917e22426")
# day after last HF weight update; Kronos never scored before this
KRONOS_CUTOFF = date(2025, 9, 10)
