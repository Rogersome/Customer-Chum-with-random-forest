"""C1 Trend filter (SPY, QQQ, BTC, ETH).

WHEN     First US trading day of each week (usually Monday), at the close.
HOLD     Every asset whose close is above its L-day average (L tuned: 100/150/200/250;
         stocks count trading days, crypto counts calendar days).
         If more than 3 qualify, keep the 3 furthest above their average.
WEIGHTS  Inverse volatility over the last 60 days: calmer assets get more. Fully invested
         in the qualifiers; nothing qualifies -> all cash (T-bills).
STOP     Trailing: highest close since entry - 3 x ATR(20). After a stop, the asset can come
         back only at the next weekly decision.
"""
from .common import above_average, inverse_vol

NAME = "C1 Trend filter"
UNIVERSE = ["SPY", "QQQ", "BTC", "ETH"]
GRID = {"L": [100, 150, 200, 250]}
FIXED = {"vol_days": 60, "stop_atr": 3.0}


def targets(ctx, t, p, held, state):
    if not ctx.week_start[t]:
        return None
    top = [a for _, a in above_average(ctx, UNIVERSE, t, p["L"])[:3]]
    return inverse_vol(ctx, top, t, p["vol_days"])
