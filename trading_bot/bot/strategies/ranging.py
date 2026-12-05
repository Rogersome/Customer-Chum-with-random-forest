"""RANGING playbook: NO new trades (since exam attempt 2).

Attempt 1 traded mean reversion here (buy below the lower band, tight stop,
sell at the middle). On unseen data it won 23% of its trades and lost money,
so with your OK it was removed on 2026-12-05.

OPEN TRADES keep their stops, trailing and 10-day limit exactly as before.
"""
from __future__ import annotations


def plan_entry(m, i: int, cfg: dict):
    return None
