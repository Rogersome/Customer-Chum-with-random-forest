"""RANGING playbook: mean reversion at the bottom edge of the band, tight stop.

BAND   20-bar average of the close, plus/minus `band_width_sd` (default 2)
       standard deviations.
ENTRY  When a bar closes BELOW the lower edge of the band, place a LIMIT buy
       0.10% above that close, valid for the next bar only.
       (Spot only: the bot never sells short at the top edge.)
STOP   Tight: `stop_atrs` ATRs (default 1) below the fill price. Fixed.
TARGET LIMIT sell at the band's middle line, as it stood when the signal fired.
EXIT   Target or stop hit, or 30 bars (5 days) held, or the kill switch fires.
SIZE   Lose at most 1% of equity if the stop is hit,
       and never more than 1/3 of equity in the trade.
"""
from __future__ import annotations

from .base import EntryPlan


def plan_entry(m, i: int, cfg: dict) -> EntryPlan | None:
    p = cfg["strategies"]["ranging"]
    n = int(round(p["band_bars"]))
    mid, sd = m.sma(n)[i], m.std(n)[i]
    lower = mid - p["band_width_sd"] * sd
    if not m.close[i] < lower:
        return None
    return EntryPlan(
        strategy="ranging",
        stop_distance=p["stop_atrs"] * m.f_atr[i],
        trailing_atr_mult=None,
        target_price=mid,
        risk_fraction=cfg["money"]["max_risk_per_trade"],
        reason=f"RANGING: close {m.close[i]:.0f} below lower band {lower:.0f}; target middle {mid:.0f}",
    )
