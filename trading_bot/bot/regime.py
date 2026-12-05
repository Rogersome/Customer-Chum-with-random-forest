"""Regime detector: sorts every bar into CALM, RANGING, NERVOUS, FREE FALL or UNKNOWN.

Plain-English rules (numbers come from config.yaml, section "regime"):

  The label for a bar is decided at that bar's CLOSE, using only that bar and
  bars before it. The bot acts on it from the NEXT bar on, so it never sees the
  bar it trades in. (tests/test_no_lookahead.py checks this.)

  Measures:
    volatility       ATR (average bar size, 14 bars) as a share of price,
                     ranked against the past year (0% = quietest, 100% = wildest).
    rising fast      volatility now vs one day (6 bars) ago.
    trend            straight-line fit through the last 50 closes; how far that
                     line moved, counted in ATRs. Positive = up, negative = down.
    drop             how far the close is below the highest high of the last 20 days.
    band             width of the last 30 bars' high-low range, counted in ATRs.

  Raw label, checked in this order:
    FREE FALL  drop of 10%+ from the 20-day high AND volatility in its top 10%.
    NERVOUS    volatility 25%+ higher than one day ago.
    CALM       low volatility (below the past year's middle) AND a clear trend
               (line moved 2+ ATRs, up or down).
    RANGING    low volatility AND no trend (line moved under 1 ATR) AND the last
               30 bars stayed inside a band no wider than 6 ATRs.
    UNKNOWN    anything else: the signals conflict, or there is not enough history.

  Switching: the confirmed regime only changes after 3 bars in a row agree on
  the same new raw label, so one noisy candle never flips it.
  While the raw label disagrees with the confirmed one, signals conflict:
  nothing new opens (open trades are still managed).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CALM, RANGING, NERVOUS, FREE_FALL, UNKNOWN = "CALM", "RANGING", "NERVOUS", "FREE FALL", "UNKNOWN"


def atr(df: pd.DataFrame, n: int) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"],
                    (df["high"] - prev_close).abs(),
                    (df["low"] - prev_close).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def rolling_slope(y: np.ndarray, n: int) -> np.ndarray:
    """Least-squares slope per bar of y over the last n values (NaN until n values exist)."""
    out = np.full(len(y), np.nan)
    if len(y) < n:
        return out
    x = np.arange(n, dtype=float)
    x -= x.mean()
    windows = np.lib.stride_tricks.sliding_window_view(y, n)
    out[n - 1:] = windows @ x / (x @ x)
    return out


def features(df: pd.DataFrame, rc: dict) -> pd.DataFrame:
    """Every column at row t uses bars 0..t only."""
    close = df["close"]
    f = pd.DataFrame(index=df.index)
    f["close"] = close
    f["atr"] = atr(df, int(rc["atr_bars"]))
    f["atr_pct"] = f["atr"] / close
    lookback = int(rc["volatility_lookback_bars"])
    f["vol_rank"] = f["atr_pct"].rolling(lookback, min_periods=lookback // 2).rank(pct=True)
    f["vol_change"] = f["atr_pct"] / f["atr_pct"].shift(6)
    n = int(rc["trend_bars"])
    slope = rolling_slope(np.log(close.values), n)
    f["trend_atrs"] = slope * (n - 1) / f["atr_pct"]
    f["drop"] = 1.0 - close / df["high"].rolling(int(rc["twenty_days_in_bars"])).max()
    b = int(rc["band_bars"])
    f["band_atrs"] = (df["high"].rolling(b).max() - df["low"].rolling(b).min()) / f["atr"]
    return f


def raw_labels(f: pd.DataFrame, rc: dict) -> np.ndarray:
    vol_rank = f["vol_rank"].values
    ready = ~np.isnan(vol_rank) & ~np.isnan(f["trend_atrs"].values) & ~np.isnan(f["drop"].values) \
        & ~np.isnan(f["vol_change"].values) & ~np.isnan(f["band_atrs"].values)
    low_vol = vol_rank < rc["low_volatility_below_percentile"]
    trend = np.abs(f["trend_atrs"].values)
    free_fall = (f["drop"].values >= rc["free_fall_drop_from_20_day_high"]) & \
                (vol_rank >= rc["free_fall_volatility_percentile"])
    nervous = f["vol_change"].values >= rc["rising_fast_ratio"]
    calm = low_vol & (trend >= rc["clear_trend_atrs"])
    ranging = low_vol & (trend < rc["no_trend_atrs"]) & (f["band_atrs"].values <= rc["band_max_width_atrs"])
    labels = np.select([~ready, free_fall, nervous, calm, ranging],
                       [UNKNOWN, FREE_FALL, NERVOUS, CALM, RANGING], default=UNKNOWN)
    return labels.astype(object)


def confirm(raw: np.ndarray, bars_needed: int) -> np.ndarray:
    """Confirmed regime: changes only after `bars_needed` bars in a row agree."""
    confirmed = np.empty(len(raw), dtype=object)
    current, candidate, streak = UNKNOWN, None, 0
    for i, label in enumerate(raw):
        if label == current:
            candidate, streak = None, 0
        elif label == candidate:
            streak += 1
        else:
            candidate, streak = label, 1
        if candidate is not None and streak >= bars_needed:
            current, candidate, streak = candidate, None, 0
        confirmed[i] = current
    return confirmed


def detect(df: pd.DataFrame, rc: dict) -> pd.DataFrame:
    """Features + raw label + confirmed regime + whether new entries are allowed."""
    f = features(df, rc)
    f["raw"] = raw_labels(f, rc)
    f["regime"] = confirm(f["raw"].values, int(rc["bars_that_must_agree_before_switching"]))
    f["signals_agree"] = f["raw"] == f["regime"]
    return f


def explain(row: pd.Series, rc: dict) -> str:
    """One plain-English line on why a bar got its label (for reports and Telegram)."""
    return (f"{row['regime']} (raw {row['raw']}): volatility rank {row['vol_rank']:.0%}, "
            f"vs 1 day ago x{row['vol_change']:.2f}, trend {row['trend_atrs']:+.1f} ATRs, "
            f"{row['drop']:.1%} below 20-day high, 30-bar band {row['band_atrs']:.1f} ATRs")
