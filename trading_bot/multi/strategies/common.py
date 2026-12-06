"""Small helpers shared by the strategy files."""
import numpy as np


def price(ctx, a, t):
    return ctx.arr("close")[t, ctx.col(a)]


def inverse_vol(ctx, names, t, days):
    """Weights proportional to 1 / volatility, summing to 1 (calmer assets get more)."""
    inv = {}
    for a in names:
        v = ctx.ind("vol", a, days)[t]
        if np.isfinite(v) and v > 0:
            inv[a] = 1.0 / v
    total = sum(inv.values())
    return {a: x / total for a, x in inv.items()} if total else {}


def above_average(ctx, universe, t, length):
    """[(distance above the average, asset)] for assets closing above their `length`-bar average."""
    out = []
    for a in universe:
        if not ctx.available(a, t):
            continue
        sma = ctx.ind("sma", a, length)[t]
        c = price(ctx, a, t)
        if np.isfinite(sma) and np.isfinite(c) and c > sma:
            out.append((c / sma - 1, a))
    return sorted(out, reverse=True)
