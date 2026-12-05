"""NERVOUS playbook: the CALM trend trade, but half size, wider stop, fewer entries.

ENTRY  Only in an uptrend. The breakout must beat the highest close of the
       previous (CALM breakout_bars x `breakout_multiplier`) bars
       (default 20 x 2 = 40 bars), so entries are rarer.
       POST-ONLY LIMIT buy at that close, next bar only, same as CALM.
STOP   (CALM stop_atrs x `stop_multiplier`) ATRs below the fill price
       (default 3 x 1.5 = 4.5 ATRs), trailing up like CALM.
EXIT   Stop hit, or 60 bars (10 days) held, or the kill switch fires.
SIZE   Half the normal risk: lose at most 0.5% of equity if the stop is hit,
       and never more than 1/3 of equity in the trade.
"""
from __future__ import annotations

from .base import EntryPlan


def plan_entry(m, i: int, cfg: dict) -> EntryPlan | None:
    calm, p = cfg["strategies"]["calm"], cfg["strategies"]["nervous"]
    n = int(round(calm["breakout_bars"] * p["breakout_multiplier"]))
    if m.f_trend_atrs[i] <= 0:
        return None
    prior_high = m.prior_max_close(n)[i]
    if not m.close[i] > prior_high:
        return None
    mult = calm["stop_atrs"] * p["stop_multiplier"]
    return EntryPlan(
        strategy="nervous",
        stop_distance=mult * m.f_atr[i],
        trailing_atr_mult=mult,
        target_price=None,
        risk_fraction=cfg["money"]["max_risk_per_trade"] * p["size_multiplier"],
        reason=f"NERVOUS breakout (half size): close {m.close[i]:.0f} > {n}-bar high {prior_high:.0f}",
    )
