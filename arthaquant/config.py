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
