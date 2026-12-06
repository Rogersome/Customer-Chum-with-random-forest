"""C4 Short-term dip buying (SPY, QQQ).

WHEN     Every US trading day, at the close.
BUY      A fund whose 2-day RSI is below X (tuned: 5/10/15), meaning two sharp down days,
         while its close is above its 200-day average (only dips inside an uptrend).
         Half of equity per fund, so at most 2 positions.
SELL     When the close is back above the 5-day average, or after 10 trading days held.
STOP     Trailing: highest close since entry - 3 x ATR(20).
"""
import numpy as np

from ..sim import KEEP
from .common import price

NAME = "C4 Dip buying"
UNIVERSE = ["SPY", "QQQ"]
GRID = {"X": [5, 10, 15]}
FIXED = {"trend": 200, "exit_sma": 5, "max_days": 10, "rsi_days": 2, "stop_atr": 3.0}


def targets(ctx, t, p, held, state):
    if not ctx.us_day[t]:
        return None
    days = state.setdefault("days", {})
    out = {}
    for a in UNIVERSE:
        if not ctx.available(a, t):
            continue
        c = price(ctx, a, t)
        if a in held:
            days[a] = days.get(a, 0) + 1
            exit_now = c > ctx.ind("sma", a, p["exit_sma"])[t] or days[a] >= p["max_days"]
            if not exit_now:
                out[a] = KEEP
            else:
                days.pop(a, None)
        else:
            days.pop(a, None)
            rsi = ctx.ind("rsi", a, p["rsi_days"])[t]
            sma = ctx.ind("sma", a, p["trend"])[t]
            if np.isfinite(rsi) and np.isfinite(sma) and rsi < p["X"] and c > sma:
                out[a] = 0.5
    return out
