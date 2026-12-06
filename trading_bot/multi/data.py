"""Real daily data for the US stocks + crypto research.

Sources
  Prices  Yahoo Finance chart API (query1.finance.yahoo.com), daily bars.
          Stock prices are adjusted for dividends and splits (Yahoo's adjclose),
          so buy-and-hold includes dividends, as an investor would receive them.
  Cash    FRED series DTB3, 3-month US T-bill rate (fred.stlouisfed.org).

Every download is saved raw and listed in data/multi/manifest.json with its URL,
time, row count, date range and SHA-256 fingerprint, so any number can be traced back.
Nothing is invented: rows with missing prices are dropped and counted.
Today's still-open bar is never used.
"""
from __future__ import annotations

import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from bot.settings import DATA_DIR

DIR = DATA_DIR / "multi"
SYMBOLS = {"SPY": "SPY", "QQQ": "QQQ", "BTC": "BTC-USD", "ETH": "ETH-USD"}
CRYPTO = {"BTC", "ETH"}
HEADERS = {"User-Agent": "Mozilla/5.0 (research backtest)"}


def _get(url: str, headers: dict | None = None) -> requests.Response:
    """GET with up to 4 tries (the network proxy sometimes drops a connection)."""
    import time
    for attempt in range(4):
        try:
            r = requests.get(url, headers=HEADERS if headers is None else headers, timeout=60)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2 ** (attempt + 1))


def _save(name: str, url: str, blob: bytes, rows: int, first: str, last: str) -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    (DIR / name).write_bytes(blob)
    path = DIR / "manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else {}
    manifest[name] = {"url": url, "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                      "rows": rows, "first": first, "last": last, "sha256": hashlib.sha256(blob).hexdigest()}
    path.write_text(json.dumps(manifest, indent=2))


def fetch_yahoo(asset: str, log=print) -> pd.DataFrame:
    sym = SYMBOLS[asset]
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}?period1=0&period2=9999999999"
           f"&interval=1d&events=div%2Csplit&includeAdjustedClose=true")
    r = _get(url)
    res = r.json()["chart"]["result"][0]
    tz = ZoneInfo(res["meta"]["exchangeTimezoneName"]) if asset not in CRYPTO else timezone.utc
    q = res["indicators"]["quote"][0]
    adj = res["indicators"]["adjclose"][0]["adjclose"]
    df = pd.DataFrame({"open": q["open"], "high": q["high"], "low": q["low"], "close": q["close"],
                       "adjclose": adj, "volume": q["volume"]},
                      index=[datetime.fromtimestamp(t, tz).date() for t in res["timestamp"]], dtype=float)
    n0 = len(df)
    df = df.dropna(subset=["open", "high", "low", "close", "adjclose"])
    df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)]
    df = df[~df.index.duplicated(keep="last")]
    dropped = n0 - len(df)
    # adjust OHLC for dividends/splits with Yahoo's own factor
    factor = df["adjclose"] / df["close"]
    for c in ("open", "high", "low", "close"):
        df[c] = df[c] * factor
    df["high"] = df[["open", "high", "close"]].max(axis=1)
    df["low"] = df[["open", "low", "close"]].min(axis=1)
    # never use the bar that is still forming
    today = datetime.now(tz).date()
    df = df[df.index < today]
    df.index = pd.to_datetime(df.index)
    df.index.name = "date"
    _save(f"{asset}.json", url, r.content, len(df), str(df.index[0].date()), str(df.index[-1].date()))
    log(f"{asset}: {len(df)} daily bars {df.index[0].date()}..{df.index[-1].date()} (dropped {dropped} incomplete rows)")
    return df[["open", "high", "low", "close", "volume"]]


def fetch_tbill(log=print) -> pd.Series:
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3"
    r = _get(url, headers={})  # FRED closes connections that send a browser-like User-Agent
    s = pd.read_csv(io.BytesIO(r.content), index_col=0, parse_dates=True, na_values=".").iloc[:, 0].dropna()
    _save("DTB3.csv", url, r.content, len(s), str(s.index[0].date()), str(s.index[-1].date()))
    log(f"T-bill rate: {len(s)} days {s.index[0].date()}..{s.index[-1].date()}, latest {s.iloc[-1]:.2f}%")
    return s / 100.0


def load(refresh: bool = False, log=print) -> dict:
    """Returns {"prices": {asset: DataFrame}, "tbill": Series}; cached as CSV in data/multi."""
    DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for a in SYMBOLS:
        p = DIR / f"{a}.csv"
        if p.exists() and not refresh:
            out[a] = pd.read_csv(p, index_col=0, parse_dates=True)
        else:
            out[a] = fetch_yahoo(a, log)
            out[a].to_csv(p)
    p = DIR / "DTB3_clean.csv"
    if p.exists() and not refresh:
        tb = pd.read_csv(p, index_col=0, parse_dates=True).iloc[:, 0]
    else:
        tb = fetch_tbill(log)
        tb.to_csv(p)
    return {"prices": out, "tbill": tb}


def panel(raw: dict, cash_fee: float) -> dict:
    """Align everything on one calendar (every day). Stocks are tradable only on days they traded;
    on other days their last close is carried (no movement, not tradable)."""
    prices = raw["prices"]
    start = min(df.index[0] for df in prices.values())
    end = min(df.index[-1] for df in prices.values() if True)  # last day all sources cover
    end = max(df.index[-1] for df in prices.values())
    cal = pd.date_range(start, end, freq="D")
    assets = list(prices)
    O, H, L, C, T = (pd.DataFrame(index=cal, columns=assets, dtype=float) for _ in range(5))
    for a, df in prices.items():
        d = df.reindex(cal)
        traded = d["close"].notna()
        last = d["close"].ffill()
        O[a] = d["open"].fillna(last)
        H[a] = d["high"].fillna(last)
        L[a] = d["low"].fillna(last)
        C[a] = last
        T[a] = traded & (cal <= df.index[-1])
    # cash: annual T-bill rate minus fund fee, accrued per calendar day; carried over weekends
    rate = raw["tbill"].reindex(cal).ffill().fillna(0.0)
    cash_daily = np.maximum(rate - cash_fee, 0.0) / 365.0
    return {"index": cal, "assets": assets, "open": O, "high": H, "low": L, "close": C,
            "tradable": T.astype(bool), "cash_daily": cash_daily,
            "first_trade": {a: prices[a].index[0] for a in assets}}


def cross_check_btc(log=print) -> dict:
    """Compare Yahoo BTC-USD daily closes with Binance BTC/USDT (4h bars, already downloaded)."""
    y = pd.read_csv(DIR / "BTC.csv", index_col=0, parse_dates=True)["close"]
    b = pd.read_csv(DATA_DIR / "btcusdt_4h_binance.csv", index_col=0, parse_dates=True)
    b.index = pd.to_datetime(b.index, utc=True)
    # the 20:00 UTC bar closes at 00:00 UTC = end of the UTC day
    bd = b["close"][b.index.hour == 20]
    bd.index = bd.index.tz_localize(None).normalize()
    both = pd.concat([y, bd], axis=1, keys=["yahoo", "binance"]).dropna()
    diff = (both["yahoo"] / both["binance"] - 1).abs()
    out = {"days": int(len(both)), "median_abs_diff": float(diff.median()), "p99_abs_diff": float(diff.quantile(0.99)),
           "max_abs_diff": float(diff.max()), "max_day": str(diff.idxmax().date())}
    log(f"BTC cross-check vs Binance: {out['days']} days, median gap {out['median_abs_diff']:.3%}, "
        f"99th pct {out['p99_abs_diff']:.3%}, max {out['max_abs_diff']:.2%} on {out['max_day']}")
    return out
