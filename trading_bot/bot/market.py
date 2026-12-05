"""Price bars + regime features as fast arrays, with cached indicators.

Every cached indicator at row i uses bars 0..i only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import regime
from .kill_switch import taipei_day


class Market:
    def __init__(self, df: pd.DataFrame, cfg: dict):
        self.df = df
        self.index = df.index
        self.bar = pd.Timedelta(hours=cfg["market"]["bar_hours"])
        self.open = df["open"].values.astype(float)
        self.high = df["high"].values.astype(float)
        self.low = df["low"].values.astype(float)
        self.close = df["close"].values.astype(float)
        self.f = regime.detect(df, cfg["regime"])
        self.f_atr = self.f["atr"].values
        self.f_trend_atrs = self.f["trend_atrs"].values
        self.regime = self.f["regime"].values
        self.signals_agree = self.f["signals_agree"].values
        filled = df["filled"].values if "filled" in df else np.zeros(len(df), bool)
        age, run = np.zeros(len(df), dtype=int), 0
        for i, is_filled in enumerate(filled):
            run = run + 1 if is_filled else 0
            age[i] = run
        self.data_age = age  # bars since the last real (non-filled) bar
        self.close_time = self.index + self.bar
        self.day = np.array([taipei_day(t.to_pydatetime()) for t in self.close_time])
        self._cache: dict = {}

    def __len__(self) -> int:
        return len(self.close)

    def _cached(self, key, make):
        if key not in self._cache:
            self._cache[key] = make()
        return self._cache[key]

    def prior_max_close(self, n: int) -> np.ndarray:
        """Highest close of the n bars BEFORE bar i."""
        return self._cached(("pmax", n), lambda: pd.Series(self.close).shift(1).rolling(n).max().values)

    def sma(self, n: int) -> np.ndarray:
        return self._cached(("sma", n), lambda: pd.Series(self.close).rolling(n).mean().values)

    def std(self, n: int) -> np.ndarray:
        return self._cached(("std", n), lambda: pd.Series(self.close).rolling(n).std(ddof=0).values)

    def index_at(self, ts) -> int:
        """First bar whose open time is at or after ts."""
        ts = pd.Timestamp(ts)
        ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
        return int(self.index.searchsorted(ts))
