"""C2 Dual momentum (SPY, QQQ, BTC, ETH).

WHEN     First US trading day of each month, at the close.
RANK     Each asset by its total return over the last M months (M tuned: 3/6/9/12).
HOLD     The top K assets (K tuned: 1/2) in equal weights, but only those whose return
         beat cash (T-bills) over the same months. The rest stays in cash.
STOP     Trailing: highest close since entry - 3 x ATR(20). After a stop, the asset can
         come back only at the next monthly decision.
"""
import numpy as np

NAME = "C2 Dual momentum"
UNIVERSE = ["SPY", "QQQ", "BTC", "ETH"]
GRID = {"M": [3, 6, 9, 12], "K": [1, 2]}
FIXED = {"stop_atr": 3.0}


def targets(ctx, t, p, held, state):
    if not ctx.month_start[t]:
        return None
    m, k = int(round(p["M"])), int(round(p["K"]))
    cash = ctx.cash_return_months(t, m)
    ranked = []
    for a in UNIVERSE:
        r = ctx.ind("ret_months", a, m)[t]
        if np.isfinite(r):
            ranked.append((r, a))
    winners = [a for r, a in sorted(ranked, reverse=True)[:k] if r > cash]
    return {a: 1.0 / k for a in winners}
