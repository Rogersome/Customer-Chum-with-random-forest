"""Real BTC/USDT 4-hour price history for the exam.

Source: Binance's free public data archive (https://data.binance.vision).
This is a download of past prices only. It needs no account and places no trades.
Every file is checked against the SHA-256 fingerprint Binance publishes next to it,
so a corrupted or altered file is rejected instead of silently used.

Missing bars (exchange outages) are NOT invented: they are filled as flat bars
with zero volume and marked `filled=True`, and the kill switch treats them as
stale data, exactly as it would treat a dead live feed.
"""
from __future__ import annotations

import hashlib
import io
import zipfile
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

ARCHIVE = "https://data.binance.vision/data/spot"
SYMBOL = "BTCUSDT"
INTERVAL = "4h"
BAR = pd.Timedelta(hours=4)
COLUMNS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
           "quote_volume", "trades", "taker_buy_volume", "taker_buy_quote_volume", "ignore"]
FIRST_MONTH = date(2017, 8, 1)  # BTCUSDT spot history starts 2017-08-17


def _get(url: str) -> bytes | None:
    r = requests.get(url, timeout=60)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    return r.content


def _fetch_verified(url: str, cache: Path) -> bytes | None:
    """Download a zip (or use the cached copy) and verify its SHA-256 checksum."""
    if cache.exists():
        return cache.read_bytes()
    blob = _get(url)
    if blob is None:
        return None
    checksum = _get(url + ".CHECKSUM")
    if checksum is None:
        raise RuntimeError(f"No checksum published for {url}; refusing to use it.")
    expected = checksum.decode().split()[0].strip().lower()
    actual = hashlib.sha256(blob).hexdigest()
    if actual != expected:
        raise RuntimeError(f"Checksum mismatch for {url}: expected {expected}, got {actual}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(blob)
    return blob


def _parse_zip(blob: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        name = z.namelist()[0]
        raw = z.read(name)
    df = pd.read_csv(io.BytesIO(raw), header=None, names=COLUMNS)
    if not str(df.iloc[0, 0]).isdigit():  # some files carry a header row
        df = df.iloc[1:]
    t = df["open_time"].astype("int64")
    # Binance switched spot timestamps from milliseconds to microseconds in 2025.
    t = t.where(t < 10**14, t // 1000)
    out = pd.DataFrame({
        "open": df["open"].astype(float).values,
        "high": df["high"].astype(float).values,
        "low": df["low"].astype(float).values,
        "close": df["close"].astype(float).values,
        "volume": df["volume"].astype(float).values,
    }, index=pd.to_datetime(t.values, unit="ms", utc=True))
    out.index.name = "open_time"
    return out


def _months(start: date, end: date):
    d = start
    while d <= end:
        yield d
        d = date(d.year + (d.month == 12), d.month % 12 + 1, 1)


def download(data_dir: Path, until: date | None = None, log=print) -> pd.DataFrame:
    """Download (or load cached) history up to `until` (default: yesterday, UTC)."""
    until = until or (pd.Timestamp.now(tz="UTC").date() - timedelta(days=1))
    raw_dir = data_dir / "binance_raw"
    frames, missing_months = [], []
    for m in _months(FIRST_MONTH, until):
        fname = f"{SYMBOL}-{INTERVAL}-{m:%Y-%m}.zip"
        url = f"{ARCHIVE}/monthly/klines/{SYMBOL}/{INTERVAL}/{fname}"
        blob = _fetch_verified(url, raw_dir / fname)
        if blob is None:
            missing_months.append(m)
            continue
        frames.append(_parse_zip(blob))
    # Months not yet published as a monthly file: use the daily files.
    for m in missing_months:
        d = m
        while d.month == m.month and d <= until:
            fname = f"{SYMBOL}-{INTERVAL}-{d:%Y-%m-%d}.zip"
            url = f"{ARCHIVE}/daily/klines/{SYMBOL}/{INTERVAL}/{fname}"
            blob = _fetch_verified(url, raw_dir / fname)
            if blob is not None:
                frames.append(_parse_zip(blob))
            d += timedelta(days=1)
    df = pd.concat(frames).sort_index()
    df = df[~df.index.duplicated(keep="first")]
    return fill_gaps(df, log=log)


def fill_gaps(df: pd.DataFrame, log=print) -> pd.DataFrame:
    """Put every bar on a regular 4-hour grid. Missing bars become flat, zero-volume,
    `filled=True` bars (never invented prices)."""
    grid = pd.date_range(df.index[0], df.index[-1], freq=BAR, tz="UTC")
    out = df.reindex(grid)
    filled = out["close"].isna()
    prev_close = out["close"].ffill()
    for col in ("open", "high", "low", "close"):
        out[col] = out[col].fillna(prev_close)
    out["volume"] = out["volume"].fillna(0.0)
    out["filled"] = filled
    out.index.name = "open_time"
    if filled.any():
        log(f"history: {int(filled.sum())} missing bars filled flat and marked as stale data")
    return out


def load(data_dir: Path, refresh: bool = False, log=print) -> pd.DataFrame:
    """Load the combined history from data/, downloading it if needed."""
    path = data_dir / "btcusdt_4h_binance.csv"
    if path.exists() and not refresh:
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        df.index = pd.to_datetime(df.index, utc=True)
        df["filled"] = df["filled"].astype(bool)
        return df
    df = download(data_dir, log=log)
    data_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)
    return df
