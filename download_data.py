"""
Download BTCUSDT 5m spot klines from Binance Data Vision (public, no auth).
Saves one parquet file per month in data/raw/ with Binance's kline columns.
Each zip is checked against Binance's published SHA-256 checksum, and network
errors are retried. Exits non-zero if any month could not be downloaded.

Usage:
    python download_data.py
    python download_data.py --start 2020-01-01 --end 2026-04-30
"""

import argparse
import calendar
import hashlib
import io
import time
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import requests

BINANCE_KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "trades",
    "taker_buy_base",
    "taker_buy_quote",
    "ignore",
]

BASE_URL = "https://data.binance.vision/data/spot/monthly/klines"
RETRIES = 4
BARS_PER_DAY = {"1m": 1440, "5m": 288, "15m": 96, "1h": 24}


def iter_months(start, end):
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        yield y, m
        m += 1
        if m > 12:
            m, y = 1, y + 1


def get(url):
    """GET with retries on connection errors and 5xx. Returns None on 404."""
    for attempt in range(RETRIES):
        try:
            r = requests.get(url, timeout=60)
            if r.status_code == 404:
                return None
            if r.status_code < 500:
                r.raise_for_status()
                return r.content
        except (requests.ConnectionError, requests.Timeout):
            if attempt == RETRIES - 1:
                raise
        time.sleep(2**attempt)
    raise RuntimeError(f"{url}: server error after {RETRIES} tries")


def download_month(symbol, interval, year, month, out_dir):
    """Returns True if the month is on disk afterwards."""
    name = f"{symbol}-{interval}-{year}-{month:02d}"
    out_path = out_dir / f"{name}.parquet"
    if out_path.exists():
        print(f"  skip {out_path.name} (already exists)")
        return True

    url = f"{BASE_URL}/{symbol}/{interval}/{name}.zip"
    content = get(url)
    if content is None:
        print(f"  not found: {url}")
        return False
    checksum = get(url + ".CHECKSUM")
    if checksum is None:
        print(f"  warning: no checksum published for {name}.zip")
    elif hashlib.sha256(content).hexdigest() != checksum.decode().split()[0]:
        print(f"  checksum mismatch for {name}.zip; not saved")
        return False

    with ZipFile(io.BytesIO(content)) as zf:
        members = [m for m in zf.namelist() if m.endswith(".csv")]
        if not members:
            print(f"  no CSV inside {url}")
            return False
        with zf.open(members[0]) as f:
            df = pd.read_csv(f, header=None, names=BINANCE_KLINE_COLUMNS)

    expected = calendar.monthrange(year, month)[1] * BARS_PER_DAY.get(interval, 0)
    note = f", {expected - len(df)} bars short of a full month" if len(df) < expected else ""
    tmp = out_path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(out_path)  # never leave a half-written parquet behind
    print(f"  saved {out_path.name}  ({len(df):,} rows{note})")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--interval", default="5m")
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", default="2026-04-30")
    parser.add_argument("--out-dir", default="data/raw")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    start = datetime.strptime(args.start, "%Y-%m-%d").date()
    end = datetime.strptime(args.end, "%Y-%m-%d").date()

    months = list(iter_months(start, end))
    print(f"Downloading {args.symbol} {args.interval} klines from {start} to {end} ({len(months)} months)")

    missing = [
        f"{y}-{m:02d}" for y, m in months if not download_month(args.symbol, args.interval, y, m, out_dir)
    ]
    print(f"\nDone: {len(months) - len(missing)}/{len(months)} months in {out_dir}/")
    if missing:
        raise SystemExit(f"missing months: {', '.join(missing)}")


if __name__ == "__main__":
    main()
