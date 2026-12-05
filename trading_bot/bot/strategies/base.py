"""What every strategy hands to the bot: one planned entry, or nothing."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class EntryPlan:
    strategy: str              # which playbook file made it
    stop_distance: float       # stop sits this many USDT below the fill price (always > 0)
    trailing_atr_mult: float | None  # trailing stop distance in ATRs, or None for a fixed stop
    target_price: float | None # sell limit (take profit), or None
    risk_fraction: float       # share of equity lost if the stop is hit (before costs)
    reason: str                # plain English, for the log and Telegram
