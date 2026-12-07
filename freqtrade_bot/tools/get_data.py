"""Download real Binance spot candles from Binance's free public archive (data.binance.vision)
and save them in freqtrade's format (user_data/data/binance/*.feather).

- No account, no API key, no trading. Past prices only.
- Every zip is checked against the SHA-256 fingerprint Binance publishes next to it.
- 4h and 1d candles are built from the 1h candles (exact: first open, highest high, lowest low,
  last close, summed volume).
- Missing candles are NOT invented here; freqtrade reports and handles them.

Usage:  python tools/get_data.py            (pairs from user_data/config.json)
"""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent.parent
ARCHIVE = "https://data.binance.vision/data/spot"
COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "trades",
        "taker_buy_volume", "taker_buy_quote_volume", "ignore"]
FIRST = date(2017, 8, 1)


def _get(url):
    for attempt in range(4):
        try:
            r = requests.get(url, timeout=60)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            if attempt == 3:
                raise


def _verified(url, cache: Path):
    if cache.exists():
        return cache.read_bytes()
    blob = _get(url)
    if blob is None:
        return None
    chk = _get(url + ".CHECKSUM")
    if chk is None:
        raise RuntimeError(f"no checksum published for {url}; refusing it")
    if hashlib.sha256(blob).hexdigest() != chk.decode().split()[0].strip().lower():
        raise RuntimeError(f"checksum mismatch for {url}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(blob)
    return blob


def _parse(blob):
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        df = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])), header=None, names=COLS)
    if not str(df.iloc[0, 0]).isdigit():
        df = df.iloc[1:]
    t = df["open_time"].astype("int64")
    t = t.where(t < 10**14, t // 1000)  # Binance moved to microseconds in 2025
    return pd.DataFrame({"date": pd.to_datetime(t.values, unit="ms", utc=True),
                         **{c: df[c].astype(float).values for c in ("open", "high", "low", "close", "volume")}})


def _months(a, b):
    d = a
    while d <= b:
        yield d
        d = date(d.year + (d.month == 12), d.month % 12 + 1, 1)


def download(pair: str, until: date, log=print) -> pd.DataFrame:
    sym = pair.replace("/", "")
    raw = HERE / "user_data" / "data" / "binance_raw" / sym
    frames, started = [], False
    for m in _months(FIRST, until):
        name = f"{sym}-1h-{m:%Y-%m}.zip"
        blob = _verified(f"{ARCHIVE}/monthly/klines/{sym}/1h/{name}", raw / name)
        if blob is not None:
            frames.append(_parse(blob))
            started = True
            continue
        if not started:
            continue  # pair not listed yet
        d = m  # month not yet published as one file: use daily files
        while d.month == m.month and d <= until:
            name = f"{sym}-1h-{d:%Y-%m-%d}.zip"
            blob = _verified(f"{ARCHIVE}/daily/klines/{sym}/1h/{name}", raw / name)
            if blob is not None:
                frames.append(_parse(blob))
            d += timedelta(days=1)
    df = pd.concat(frames).drop_duplicates("date").sort_values("date").reset_index(drop=True)
    expected = int((df["date"].iloc[-1] - df["date"].iloc[0]) / pd.Timedelta(hours=1)) + 1
    log(f"{pair}: {len(df)} hourly candles {df['date'].iloc[0]:%Y-%m-%d} .. {df['date'].iloc[-1]:%Y-%m-%d %H:%M} UTC "
        f"({expected - len(df)} hours missing in Binance's own data)")
    return df


def resample(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    g = df.set_index("date").resample(rule, label="left", closed="left", origin="epoch")
    out = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                        "close": g["close"].last(), "volume": g["volume"].sum()}).dropna()
    return out.reset_index()


def main():
    from freqtrade.data.history import get_datahandler
    from freqtrade.enums import CandleType
    cfg = json.loads((HERE / "user_data" / "config.json").read_text())
    until = pd.Timestamp.now(tz="UTC").date() - timedelta(days=1)
    dh = get_datahandler(HERE / "user_data" / "data" / "binance", "feather")
    for pair in cfg["exchange"]["pair_whitelist"]:
        df = download(pair, until)
        # drop the last 1h candle's partial day only if incomplete aggregates would result
        dh.ohlcv_store(pair, "1h", df, CandleType.SPOT)
        for tf, rule in (("4h", "4h"), ("1d", "1D")):
            r = resample(df, rule)
            last_full = r["date"].iloc[-1] + pd.Timedelta(rule) - pd.Timedelta(hours=1) <= df["date"].iloc[-1]
            if not last_full:
                r = r.iloc[:-1]
            dh.ohlcv_store(pair, tf, r, CandleType.SPOT)


if __name__ == "__main__":
    main()
