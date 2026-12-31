import os
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
BI_DIR = DATA_DIR / "bi_marts"
DUCKDB_PATH = DATA_DIR / "shastralab.duckdb"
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
MODEL_CACHE = Path(os.environ.get("SHASTRALAB_MODEL_CACHE", ROOT / ".model_cache"))
HF_HOME = MODEL_CACHE / "hf"
KRONOS_SRC = MODEL_CACHE / "kronos_src"
KRONOS_SRC_COMMIT = "67b630e67f6a18c9e9be918d9b4337c960db1e9a"
KRONOS_MODEL = ("NeoQuasar/Kronos-small", "901c26c1332695a2a8f243eb2f37243a37bea320")
KRONOS_TOKENIZER = ("NeoQuasar/Kronos-Tokenizer-base", "0e0117387f39004a9016484a186a908917e22426")
# day after last HF weight update; Kronos never scored before this
KRONOS_CUTOFF = date(2025, 9, 10)

# v4 PIT store and governance
PIT_PATH = DATA_DIR / "pit.duckdb"
V4_DB_PATH = DATA_DIR / "v4.sqlite"
LEDGER_PATH = DATA_DIR / "audit_ledger.sqlite"
SESSION_OPEN = {"NSE": (9, 15), "US": (9, 30)}
SESSION_CLOSE = {"NSE": (15, 30), "US": (16, 0)}
INDEX_SERIES = ["^NSEI", "^GSPC", "^VIX", "^INDIAVIX"]
FRED_SERIES = ["DGS10", "VIXCLS", "PAYEMS", "CPIAUCSL"]
PUBLICATION_LAG = {"CPIAUCSL": 45, "PAYEMS": 35, "GDP": 60, "DGS10": 1, "VIXCLS": 1}

# Overfit Jail thresholds
JAIL_MIN_OOS_BARS = 500
JAIL_MIN_POSITION_CHANGES = 30
JAIL_MIN_MEDIAN_SHARPE = 0.0
JAIL_MIN_POSITIVE_PATH_FRAC = 0.60
JAIL_MAX_PBO = 0.30
JAIL_MIN_DSR = 0.95
JAIL_MAX_RC_P = 0.05
JAIL_COST_STRESS_MULT = 3.0
JAIL_MAX_PARAM_VARIANTS = 32
JAIL_MIN_PARAM_STABLE_FRAC = 0.70
JAIL_THRESHOLDS = {
    "min_oos_bars": JAIL_MIN_OOS_BARS,
    "min_position_changes": JAIL_MIN_POSITION_CHANGES,
    "min_median_sharpe": JAIL_MIN_MEDIAN_SHARPE,
    "min_positive_path_frac": JAIL_MIN_POSITIVE_PATH_FRAC,
    "max_pbo": JAIL_MAX_PBO,
    "min_dsr": JAIL_MIN_DSR,
    "max_rc_p": JAIL_MAX_RC_P,
    "cost_stress_mult": JAIL_COST_STRESS_MULT,
    "max_param_variants": JAIL_MAX_PARAM_VARIANTS,
    "min_param_stable_frac": JAIL_MIN_PARAM_STABLE_FRAC,
}

# v5: default sleeves for the factor-neutral book (each sleeve needs >= 2 names to trade)
SECTORS = {
    "AAPL": "US Equity", "MSFT": "US Equity", "SPY": "US Equity",
    "HDFCBANK.NS": "India Equity", "RELIANCE.NS": "India Equity",
    "GLD": "Macro Hedge", "TLT": "Macro Hedge",
}
