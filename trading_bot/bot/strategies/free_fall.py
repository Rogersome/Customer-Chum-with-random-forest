"""FREE FALL playbook: no new trades. Only manage exits.

ENTRY  Never.
OPEN TRADES keep their stops, trailing and 10-day limit exactly as before.
       Stops are never loosened.
UNKNOWN regime (signals conflict) is handled the same way: nothing new opens.
"""
from __future__ import annotations


def plan_entry(m, i: int, cfg: dict):
    return None
