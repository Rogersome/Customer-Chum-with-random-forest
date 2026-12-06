"""Market context: aligned prices + cached indicators. Every value at day t uses data up to t only.

Stock indicators are computed on the stock's own trading days (a 200-day average = 200 trading
days), then carried over weekends and holidays. Crypto indicators use every calendar day.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import data

CRYPTO = data.CRYPTO


class Ctx:
    def __init__(self, raw: dict, cash_fee: float):
        p = data.panel(raw, cash_fee)
        self.index: pd.DatetimeIndex = p["index"]
        self.assets: list[str] = p["assets"]
        self.open = p["open"]
        self.high = p["high"]
        self.low = p["low"]
        self.close = p["close"]
        self.tradable = p["tradable"]
        self.cash_daily = np.asarray(p["cash_daily"], dtype=float)
        self.raw = raw["prices"]
        self.n = len(self.index)
        self.weekday = self.index.weekday.values
        self.month = self.index.month.values
        # first US trading day of each month / each Monday that is a US trading day
        us = self.tradable["SPY"].values
        self.us_day = us
        self.month_start = np.zeros(self.n, bool)
        seen = set()
        for i in range(self.n):
            key = (self.index[i].year, self.index[i].month)
            if us[i] and key not in seen:
                seen.add(key)
                self.month_start[i] = True
        self.monday = us & (self.weekday == 0)
        self.week_start = np.zeros(self.n, bool)  # first US trading day of each ISO week
        seen = set()
        for i in range(self.n):
            key = tuple(self.index[i].isocalendar()[:2])
            if us[i] and key not in seen:
                seen.add(key)
                self.week_start[i] = True
        self._np = {k: getattr(self, k)[self.assets].values.astype(float) for k in ("open", "high", "low", "close")}
        self._trad = self.tradable[self.assets].values
        self._cache: dict = {}

    def arr(self, kind: str) -> np.ndarray:
        """open/high/low/close as a (days x assets) array."""
        return self._np[kind]

    def col(self, a: str) -> int:
        return self.assets.index(a)

    def available(self, a: str, t: int) -> bool:
        """Asset has real history at day t (it had started trading)."""
        return not np.isnan(self._np["close"][t, self.col(a)])

    # ---- indicators (cached) -----------------------------------------
    def _own(self, a: str) -> pd.DataFrame:
        return self.raw[a]

    def _to_cal(self, s: pd.Series) -> np.ndarray:
        return s.reindex(self.index).ffill().values

    def ind(self, name: str, a: str, n: float = 0) -> np.ndarray:
        key = (name, a, n)
        if key in self._cache:
            return self._cache[key]
        df = self._own(a)
        c = df["close"]
        n_int = int(round(n)) if n else 0
        if name == "sma":
            s = c.rolling(n_int).mean()
        elif name == "atr":
            pc = c.shift(1)
            tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
            s = tr.rolling(n_int).mean()
        elif name == "vol":  # annualised volatility of daily returns over n bars
            ann = 365 if a in CRYPTO else 252
            s = c.pct_change().rolling(n_int).std() * np.sqrt(ann)
        elif name == "rsi":
            d = c.diff()
            up = d.clip(lower=0).ewm(alpha=1 / n_int, adjust=False, min_periods=n_int).mean()
            dn = (-d.clip(upper=0)).ewm(alpha=1 / n_int, adjust=False, min_periods=n_int).mean()
            s = 100 - 100 / (1 + up / dn.replace(0, np.nan))
            s = s.fillna(100.0).where(up.notna())
        elif name == "prior_max":  # highest close of the n bars BEFORE this one
            s = c.shift(1).rolling(n_int).max()
        elif name == "prior_min":
            s = c.shift(1).rolling(n_int).min()
        elif name == "ret_months":  # total return over the last n calendar months
            cal = self.close[a]
            past = cal.reindex(self.index - pd.DateOffset(months=n_int)).values
            out = cal.values / past - 1
            self._cache[key] = out
            return out
        else:
            raise KeyError(name)
        out = self._to_cal(s)
        self._cache[key] = out
        return out

    def cash_return_months(self, t: int, months: int) -> float:
        """Approximate cash (T-bill) return over the last `months` months ending at day t."""
        start = self.index[t] - pd.DateOffset(months=months)
        s = int(self.index.searchsorted(start))
        return float(np.prod(1 + self.cash_daily[s:t + 1]) - 1)

    def port_vol(self, weights: dict, t: int, days: int = 90) -> float:
        """Annualised volatility of a weight mix, from the last `days` calendar-day returns."""
        if not weights:
            return 0.0
        names = list(weights)
        cols = [self.col(a) for a in names]
        c = self._np["close"][max(0, t - days):t + 1, cols]
        r = np.diff(c, axis=0) / c[:-1]
        r = np.nan_to_num(r)
        w = np.array([weights[a] for a in names])
        return float(np.std(r @ w) * np.sqrt(365))

    def index_at(self, ts) -> int:
        return int(self.index.searchsorted(pd.Timestamp(ts)))
