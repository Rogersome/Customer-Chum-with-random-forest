"""C3 Trend filter + volatility target (SPY, QQQ, BTC, ETH).

WHEN     First US trading day of each week, at the close.
HOLD     Exactly as C1 (assets above their L-day average, best 3, inverse-volatility weights).
SCALE    Then shrink the whole portfolio so its expected yearly volatility (from the last
         90 days) is at most T (tuned: 8%/10%/12%). Never more than 100% invested, never
         borrowed. The rest sits in cash (T-bills).
STOP     Trailing: highest close since entry - 3 x ATR(20).
"""
from .common import above_average, inverse_vol

NAME = "C3 Trend + volatility target"
UNIVERSE = ["SPY", "QQQ", "BTC", "ETH"]
GRID = {"L": [100, 150, 200, 250], "T": [0.08, 0.10, 0.12]}
FIXED = {"vol_days": 60, "cov_days": 90, "stop_atr": 3.0}


def targets(ctx, t, p, held, state):
    if not ctx.week_start[t]:
        return None
    top = [a for _, a in above_average(ctx, UNIVERSE, t, p["L"])[:3]]
    w = inverse_vol(ctx, top, t, p["vol_days"])
    vol = ctx.port_vol(w, t, int(p["cov_days"]))
    scale = min(1.0, p["T"] / vol) if vol > 0 else 1.0
    return {a: x * scale for a, x in w.items()}
