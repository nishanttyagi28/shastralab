"""Download real 2020-2021 market/EDGAR/macro fixtures into tests/fixtures/pit/."""

from __future__ import annotations

import hashlib
import html
import json
import re
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "tests" / "fixtures" / "pit"
START, END = "2020-01-01", "2022-01-01"
TICKERS = ("RELIANCE.NS", "HDFCBANK.NS", "AAPL", "MSFT", "BTC-USD", "ETH-USD", "^NSEI",
           "^GSPC", "^VIX", "^INDIAVIX", "SPY", "TLT", "GLD")
SEC_EMAIL = "nishanttyagi28@users.noreply.github.com"
SEC_CIK = {"AAPL": "0000320193", "MSFT": "0000789019"}
CONCEPTS = ("Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "NetIncomeLoss",
            "NetCashProvidedByUsedInOperatingActivities", "AccountsReceivableNetCurrent", "Assets")
CHUNK_FILINGS = (("AAPL", "0000320193", "0000320193-20-000062"),
                 ("AAPL", "0000320193", "0000320193-20-000096"),
                 ("MSFT", "0000789019", "0001564590-20-034944"))
VINTAGES = {s: [f"{y}-{m:02d}-{d}" for y in (2020, 2021) for m in range(1, 13)]
            for s, d in (("PAYEMS", "08"), ("CPIAUCSL", "15"))}
ET = ZoneInfo("America/New_York")
NOTES = ["PAYEMS/CPIAUCSL: ALFRED monthly vintages day 8/15, 08:30 ET (>= BLS release)"]
BROWSER_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36", "Accept": "text/html",
                   "sec-ch-ua": '"Chromium";v="124"', "Sec-Fetch-Site": "none", "From": SEC_EMAIL}

def _get(url: str, headers: dict[str, str] | None = None, timeout: float = 30,
         fallback: dict[str, str] | None = None) -> httpx.Response:
    resp = httpx.get(url, headers=headers, timeout=timeout, follow_redirects=True)
    if resp.status_code == 403 and fallback is not None:
        note = "SEC UA blocked from this IP; retried with browser UA + From header"
        if note not in NOTES:
            NOTES.append(note)
        resp = _get(url, fallback, timeout)
    resp.raise_for_status()
    return resp

def _sec(url: str) -> httpx.Response:
    return _get(url, {"User-Agent": f"ArthaQuantResearch {SEC_EMAIL}"}, 60, BROWSER_HEADERS)

def _et_to_utc(day: str | date, hour: int, minute: int = 0) -> datetime:
    d = date.fromisoformat(day) if isinstance(day, str) else day
    return datetime(d.year, d.month, d.day, hour, minute, tzinfo=ET).astimezone(UTC)

def _yf_frames(tickers: tuple[str, ...], start: str, end: str) -> dict[str, pd.DataFrame]:
    raw = yf.download(list(tickers), start=start, end=end, auto_adjust=False, actions=True,
                      group_by="ticker", progress=False, threads=True)
    return {t: raw[t] for t in tickers}

def _market(frames: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    bars, adjs, acts = [], [], []
    for ticker, df in frames.items():
        d = df.dropna(subset=["Close"])
        base = {"ticker": ticker, "session_date": d.index.date, "close": d["Close"].to_numpy()}
        bars.append(pd.DataFrame({**base, "open": d["Open"].to_numpy(),
            "high": d["High"].to_numpy(), "low": d["Low"].to_numpy(),
            "volume": d["Volume"].to_numpy(), "source": "yfinance"}))
        adjs.append(pd.DataFrame({**base, "adj_close": d["Adj Close"].to_numpy(),
                                  "source": "yfinance"}))
        for col, kind in (("Stock Splits", "split"), ("Dividends", "dividend")):
            for day, val in d.loc[d[col] > 0, col].items():
                acts.append({"ticker": ticker, "ex_date": day.date(), "kind": kind,
                             "value": float(val), "source": "yfinance"})
    return (pd.concat(bars, ignore_index=True), pd.DataFrame(acts),
            pd.concat(adjs, ignore_index=True))

def _binance_klines(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    start = int(datetime(2020, 1, 1, tzinfo=UTC).timestamp() * 1000)
    end = int(datetime(2022, 1, 1, tzinfo=UTC).timestamp() * 1000) - 1
    cols = ("open", "high", "low", "close", "volume")
    try:
        parts = []
        for sym in ("BTCUSDT", "ETHUSDT"):
            url = (f"https://api.binance.com/api/v3/klines?symbol={sym}&interval=1d"
                   f"&startTime={start}&endTime={end}&limit=1000")
            parts.append(pd.DataFrame([{"symbol": sym, "source": "binance",
                "open_time": pd.Timestamp(b[0], unit="ms", tz="UTC"),
                "close_time": pd.Timestamp(b[6], unit="ms", tz="UTC"),
                **{c: float(b[i]) for i, c in enumerate(cols, 1)}} for b in _get(url).json()]))
        return pd.concat(parts, ignore_index=True)
    except (httpx.HTTPError, ValueError, KeyError):
        NOTES.append("Binance klines unreachable; fell back to yfinance BTC-USD/ETH-USD")
    parts = []
    for sym, t in (("BTCUSDT", "BTC-USD"), ("ETHUSDT", "ETH-USD")):
        d = frames[t].dropna(subset=["Close"])
        idx = pd.to_datetime(d.index, utc=True)
        parts.append(pd.DataFrame({"symbol": sym, "open_time": idx,
            "close_time": idx + pd.Timedelta(days=1), "source": "yfinance_fallback",
            **{c: d[c.capitalize()].to_numpy() for c in cols}}))
    return pd.concat(parts, ignore_index=True)

def _sec_filings(cik: str) -> dict[str, dict[str, str]]:
    sub = _sec(f"https://data.sec.gov/submissions/CIK{cik}.json").json()
    blocks = [sub["filings"]["recent"]] + [
        _sec(f"https://data.sec.gov/submissions/{f['name']}").json()
        for f in sub["filings"].get("files", [])]
    out: dict[str, dict[str, str]] = {}
    for blk in blocks:
        for i, acc in enumerate(blk["accessionNumber"]):
            out[acc] = {"form": blk["form"][i], "acceptance": blk["acceptanceDateTime"][i],
                        "report_date": blk["reportDate"][i], "doc": blk["primaryDocument"][i]}
    return out

def build_edgar_facts() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    lo, hi = pd.Timestamp("2019-01-01", tz="UTC"), pd.Timestamp("2022-01-01", tz="UTC")
    for ticker, cik in SEC_CIK.items():
        filings = _sec_filings(cik)
        url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
        gaap = _sec(url).json()["facts"]["us-gaap"]
        entries = [(c, u, it) for c in CONCEPTS for u, items in gaap.get(c, {}).get(
            "units", {}).items() for it in items]
        for concept, unit, it in entries:
            acc, end = str(it.get("accn", "")), pd.Timestamp(it["end"])
            meta = filings.get(acc)
            if not meta or not meta["acceptance"] or end < pd.Timestamp("2018-09-01"):
                continue
            known = pd.Timestamp(meta["acceptance"]).tz_convert("UTC")
            if not lo <= known <= hi:
                continue
            start = it.get("start")
            rows.append({"ticker": ticker, "cik": cik, "concept": concept, "unit": unit,
                "period_start": pd.Timestamp(start).date() if start else None,
                "period_end": end.date(), "fp": it.get("fp"), "form": meta["form"],
                "accession": acc, "value": float(it["val"]), "source": "SEC companyfacts",
                "event_time": _et_to_utc(end.date(), 23, 59), "known_at": known.to_pydatetime()})
    keys = ["cik", "concept", "unit", "period_end", "accession"]
    df = pd.DataFrame(rows).drop_duplicates(keys, keep="last")
    return df.sort_values(["ticker", "period_end", "known_at", "concept"]).reset_index(drop=True)

def build_filing_chunks() -> pd.DataFrame:
    rows, filings = [], {cik: _sec_filings(cik) for _, cik, _ in CHUNK_FILINGS}
    for ticker, cik, acc in CHUNK_FILINGS:
        meta = filings[cik][acc]
        url = (f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/"
               f"{acc.replace('-', '')}/{meta['doc']}")
        raw = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", _sec(url).text)
        text = re.sub(r"\s+", " ", html.unescape(re.sub(r"(?s)<[^>]+>", " ", raw))).strip()
        start = max(0, text.rfind("Results of Operations"))
        for i in range(4):
            chunk = text[start + i * 600:start + (i + 1) * 600].strip()
            rows.append({"chunk_id": f"{ticker}-{acc}-{i:02d}", "ticker": ticker, "url": url,
                "accession": acc, "section": "MD&A Results of Operations", "text": chunk,
                "text_sha256": hashlib.sha256(chunk.encode()).hexdigest(), "pit_quality": "exact",
                "event_time": _et_to_utc(meta["report_date"], 23, 59),
                "known_at": pd.Timestamp(meta["acceptance"]).to_pydatetime()})
    return pd.DataFrame(rows)

def _fred(url: str, lo: date, hi: date) -> pd.DataFrame:
    df = pd.read_csv(url, names=["obs_date", "value"], header=0, parse_dates=[0],
                     na_values=["."])
    df["obs_date"] = df["obs_date"].dt.date
    return df[(df["obs_date"] >= lo) & (df["obs_date"] <= hi)].dropna(subset=["value"])

def _macro_row(series: str, obs: date, value: float, known: datetime, vintage: date,
               source: str, quality: str) -> dict[str, object]:
    return {"series": series, "obs_date": obs, "value": value, "known_at": known,
            "vintage_date": vintage, "source": source, "pit_quality": quality,
            "event_time": datetime(obs.year, obs.month, obs.day, tzinfo=UTC)}

def build_macro() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    lo, hi = date(2020, 1, 1), date(2021, 12, 31)
    for series, vint in [(s, v) for s in ("PAYEMS", "CPIAUCSL") for v in VINTAGES[s]]:
        url = ("https://alfred.stlouisfed.org/graph/alfredgraph.csv"
               f"?id={series}&vintage_date={vint}")
        known, vday = _et_to_utc(vint, 8, 30), date.fromisoformat(vint)
        src = f"ALFRED alfredgraph.csv vintage_date={vint}"
        for r in _fred(url, lo, hi).itertuples(index=False):
            rows.append(_macro_row(series, r.obs_date, float(r.value), known, vday, src,
                                   "vintage"))
    for series in ("DGS10", "VIXCLS"):
        lag = {"DGS10": 1, "VIXCLS": 1}[series]
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
        for r in _fred(url, lo, hi).itertuples(index=False):
            day = r.obs_date + timedelta(days=lag)
            rows.append(_macro_row(series, r.obs_date, float(r.value), _et_to_utc(day, 8, 30),
                                   day, f"FRED fredgraph.csv id={series} lag={lag}d",
                                   "lagged_proxy"))
    df = pd.DataFrame(rows).drop_duplicates(subset=["series", "obs_date", "known_at"])
    return df.sort_values(["series", "obs_date", "known_at"]).reset_index(drop=True)

def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    frames = _yf_frames(TICKERS, START, END)
    bars, acts, adjs = _market(frames)
    yf_src = ["https://query1.finance.yahoo.com/v8/finance/chart/{ticker} (yfinance)"]
    index = _market(_yf_frames(("^GSPC", "^NSEI"), "2007-01-01", "2009-07-01"))[0]
    outputs = [
        (bars, "market_bars.parquet", yf_src), (acts, "corp_actions.parquet", yf_src),
        (index, "index_2008.parquet", yf_src), (adjs, "adj_close_reference.parquet", yf_src),
        (_binance_klines(frames), "binance_klines.parquet", ["https://api.binance.com/api/v3/klines"]),
        (build_edgar_facts(), "edgar_facts.parquet",
         ["https://data.sec.gov/submissions/", "https://data.sec.gov/api/xbrl/companyfacts/"]),
        (build_filing_chunks(), "filing_chunks.parquet", ["https://www.sec.gov/Archives/edgar/"]),
        (build_macro(), "macro_vintages.parquet", ["https://fred.stlouisfed.org/graph/fredgraph.csv",
                                                   "https://alfred.stlouisfed.org/graph/alfredgraph.csv"])]
    files: dict[str, dict[str, object]] = {}
    for df, name, sources in outputs:
        df.to_parquet(OUT / name, index=False)
        files[name] = {"sha256": hashlib.sha256((OUT / name).read_bytes()).hexdigest(),
            "rows": int(len(df)), "source_urls": sorted(set(sources))}
    manifest = {"generated_at": datetime.now(UTC).isoformat(), "files": files, "notes": NOTES}
    (OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {len(outputs)} parquet files to {OUT}\nnotes: {NOTES}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
