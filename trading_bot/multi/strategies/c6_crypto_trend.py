"""C6 Crypto trend, volatility-targeted (BTC, ETH).

WHEN     Every Monday at the close (crypto trades every day).
HOLD     BTC and/or ETH when its close is above its L-day average (L tuned: 50/100/200),
         in equal weights.
SCALE    Shrink the mix so its expected yearly volatility (last 90 days) is at most 15%.
         Never more than 100% invested. The rest sits in cash (T-bills).
STOP     Trailing: highest close since entry - 3 x ATR(20).
"""
from .common import above_average

NAME = "C6 Crypto trend"
UNIVERSE = ["BTC", "ETH"]
GRID = {"L": [50, 100, 200]}
FIXED = {"target_vol": 0.15, "cov_days": 90, "stop_atr": 3.0}


def targets(ctx, t, p, held, state):
    if ctx.weekday[t] != 0:
        return None
    names = [a for _, a in above_average(ctx, UNIVERSE, t, p["L"])]
    if not names:
        return {}
    w = {a: 1.0 / len(names) for a in names}
    vol = ctx.port_vol(w, t, int(p["cov_days"]))
    scale = min(1.0, p["target_vol"] / vol) if vol > 0 else 1.0
    return {a: x * scale for a, x in w.items()}
