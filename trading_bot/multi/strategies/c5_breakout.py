"""C5 Breakout (SPY, QQQ, BTC, ETH).

WHEN     Every day at the close (stocks only change on US trading days).
BUY      An asset that closes above the highest close of the previous N days
         (N tuned: 20/55/100), if fewer than 3 positions are open.
SIZE     Each position aims for about 10% yearly volatility on its own:
         weight = 0.10 / the asset's 60-day volatility, capped at 1/3 of equity.
         Positions are not rebalanced while held.
SELL     When it closes below the lowest close of the previous N/2 days.
STOP     Trailing: highest close since entry - 3 x ATR(20).
"""
import numpy as np

from ..sim import KEEP
from .common import price

NAME = "C5 Breakout"
UNIVERSE = ["SPY", "QQQ", "BTC", "ETH"]
GRID = {"N": [20, 55, 100]}
FIXED = {"risk_vol": 0.10, "cap": 1 / 3, "vol_days": 60, "stop_atr": 3.0}


def targets(ctx, t, p, held, state):
    n = int(round(p["N"]))
    out, slots = {}, 3
    for a in UNIVERSE:
        if a in held:
            c = price(ctx, a, t)
            low = ctx.ind("prior_min", a, max(2, n // 2))[t]
            if not (np.isfinite(low) and c < low):
                out[a] = KEEP
                slots -= 1
    for a in UNIVERSE:
        if a in held or slots <= 0 or not ctx.available(a, t):
            continue
        if a not in ("BTC", "ETH") and not ctx.us_day[t]:
            continue
        c = price(ctx, a, t)
        high = ctx.ind("prior_max", a, n)[t]
        vol = ctx.ind("vol", a, p["vol_days"])[t]
        if np.isfinite(high) and np.isfinite(vol) and vol > 0 and c > high:
            out[a] = min(p["cap"], p["risk_vol"] / vol)
            slots -= 1
    return out
