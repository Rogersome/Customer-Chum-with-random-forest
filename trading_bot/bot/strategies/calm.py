"""CALM playbook: trend following with a trailing stop.

ENTRY  Only in an UPtrend (spot only: the bot cannot profit from a downtrend).
       When a bar closes above the highest close of the previous
       `breakout_bars` bars (default 20, about 3 days), place a POST-ONLY
       LIMIT buy at that close. It waits in the order book for the next bar
       only, and fills only if the price dips 0.05% below it. Otherwise cancelled.
STOP   `stop_atrs` ATRs (default 3) below the fill price.
TRAIL  After every bar, the stop moves up to (close - `stop_atrs` ATRs)
       if that is higher. It never moves down.
EXIT   Stop hit, or 60 bars (10 days) held, or the kill switch fires.
SIZE   Lose at most 1% of equity if the stop is hit,
       and never more than 1/3 of equity in the trade.
"""
from __future__ import annotations

from .base import EntryPlan


def plan_entry(m, i: int, cfg: dict) -> EntryPlan | None:
    p = cfg["strategies"]["calm"]
    n = int(round(p["breakout_bars"]))
    if m.f_trend_atrs[i] <= 0:
        return None
    prior_high = m.prior_max_close(n)[i]
    if not m.close[i] > prior_high:
        return None
    atr = m.f_atr[i]
    return EntryPlan(
        strategy="calm",
        stop_distance=p["stop_atrs"] * atr,
        trailing_atr_mult=p["stop_atrs"],
        target_price=None,
        risk_fraction=cfg["money"]["max_risk_per_trade"],
        reason=f"CALM uptrend breakout: close {m.close[i]:.0f} > {n}-bar high {prior_high:.0f}",
    )
