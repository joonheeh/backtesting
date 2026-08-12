"""
Fetch daily historical OHLCV data from Alpha Vantage and cache locally as Parquet.

Setup:
    export ALPHAVANTAGE_API_KEY="your_key_here"
    pip install requests pandas pyarrow

Usage:
    python fetch_daily_data.py AAPL MSFT GOOGL

Notes:
    - Free tier is capped at 25 requests/day. Each symbol = 1 request.
    - Uses outputsize=compact: the last ~100 daily bars only (~5 months).
      outputsize=full is now premium-only, same as TIME_SERIES_DAILY_ADJUSTED.
      This is NOT enough data for a real backtest -- use it to validate
      your engine mechanics, then switch to a source with deeper free
      history (e.g. Stooq) once the plumbing works.
    - Uses TIME_SERIES_DAILY (unadjusted). TIME_SERIES_DAILY_ADJUSTED is now
      a premium-only endpoint on Alpha Vantage's free tier.
    - IMPORTANT: unadjusted data does NOT account for splits/dividends.
      A stock split will show up as a fake price cliff. Fine for testing
      engine mechanics; do not trust results from this data for any symbol
      with a split or large dividend in your date range.
"""

import os
import sys
import time
import requests
import pandas as pd
from pathlib import Path

API_KEY = os.environ.get("ALPHAVANTAGE_API_KEY")
BASE_URL = "https://www.alphavantage.co/query"
DATA_DIR = Path("data/daily")
REQUEST_DELAY_SECONDS = 12  # be polite to the free tier, avoid rate-limit errors


def fetch_daily(symbol: str) -> pd.DataFrame:
    """Fetch full daily (unadjusted) history for a single symbol.

    Note: uses TIME_SERIES_DAILY, not TIME_SERIES_DAILY_ADJUSTED --
    the adjusted endpoint is premium-only on the free tier as of 2026.
    """
    params = {
        "function": "TIME_SERIES_DAILY",
        "symbol": symbol,
        "outputsize": "compact",  # free tier only allows compact (~100 bars)
        "apikey": API_KEY,
    }
    resp = requests.get(BASE_URL, params=params, timeout=30)
    resp.raise_for_status()
    payload = resp.json()

    if "Time Series (Daily)" not in payload:
        # Common causes: bad symbol, rate limit hit, invalid API key,
        # or a premium-only endpoint (check payload["Information"] if present)
        raise ValueError(f"Unexpected response for {symbol}: {payload}")

    raw = payload["Time Series (Daily)"]
    df = pd.DataFrame.from_dict(raw, orient="index")
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()

    df = df.rename(columns={
        "1. open": "open",
        "2. high": "high",
        "3. low": "low",
        "4. close": "close",
        "5. volume": "volume",
    })
    df = df.astype(float)
    df.index.name = "date"
    return df


def main(symbols: list[str]) -> None:
    if not API_KEY:
        print("ERROR: Set ALPHAVANTAGE_API_KEY as an environment variable first.")
        sys.exit(1)

    if len(symbols) > 25:
        print(f"WARNING: {len(symbols)} symbols requested, but free tier allows "
              f"25 requests/day. Only the first 25 will be fetched.")
        symbols = symbols[:25]

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    for i, symbol in enumerate(symbols):
        out_path = DATA_DIR / f"{symbol}.parquet"
        if out_path.exists():
            print(f"[{symbol}] already cached, skipping.")
            continue

        print(f"[{symbol}] fetching...")
        try:
            df = fetch_daily(symbol)
            df.to_parquet(out_path)
            print(f"[{symbol}] saved {len(df)} rows to {out_path}")
        except Exception as e:
            print(f"[{symbol}] FAILED: {e}")

        # Don't sleep after the last request
        if i < len(symbols) - 1:
            time.sleep(REQUEST_DELAY_SECONDS)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python fetch_daily_data.py SYMBOL [SYMBOL ...]")
        sys.exit(1)
    main(sys.argv[1:])