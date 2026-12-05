"""Kill switch. Plain code, no AI, no overrides.

Checked BEFORE EVERY ORDER and again after every bar (live: every minute):

  1. Drawdown from the equity peak is under 15%.
       Breach -> stays OFF until you restart it by hand.
  2. Today's loss is under 3% (today = Taiwan calendar day, open trades included).
       Breach -> off until Taiwan midnight.
  3. Fewer than 3 losing trades in a row today.
       Breach -> off until Taiwan midnight.
  4. No more than 3 open positions (an order may not make a 4th).
       Breach -> means a bug -> OFF until you restart it by hand.
  5. Every entry order has a stop below its price.
       Breach -> means a bug -> OFF until you restart it by hand.
  6. Price data is no older than 2 bars (8 hours).
       Breach -> off until fresh data returns.
  (Live only, earlier warning step: no fresh price for 10 minutes -> nothing new
   opens and you get a message, but open trades are not closed.)

Any breach: cancel all orders, close all positions (market orders allowed for
these emergency exits), pause, and send you the reason.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

TAIPEI = ZoneInfo("Asia/Taipei")
MANUAL = "manual restart"
NEXT_DAY = "Taiwan midnight"
FRESH_DATA = "fresh data"


def taipei_day(t: datetime) -> int:
    """Taiwan calendar day as an integer (days since 0001-01-01)."""
    return t.astimezone(TAIPEI).date().toordinal()


@dataclass
class Failure:
    code: str
    message: str
    until: str  # MANUAL, NEXT_DAY or FRESH_DATA


@dataclass
class KillSwitch:
    cfg: dict
    peak: float | None = None
    day: int | None = None
    day_start_equity: float | None = None
    losses_in_a_row_today: int = 0
    halted: bool = False                 # needs a restart by hand
    paused_until_day: int | None = None
    stale: bool = False
    events: list = field(default_factory=list)

    # ---- bookkeeping -------------------------------------------------
    def update(self, day: int, equity: float) -> None:
        if self.day is None or day != self.day:
            self.day, self.day_start_equity, self.losses_in_a_row_today = day, equity, 0
            if self.paused_until_day is not None and day >= self.paused_until_day:
                self.paused_until_day = None
        self.peak = equity if self.peak is None else max(self.peak, equity)

    def record_trade_close(self, pnl: float) -> None:
        self.losses_in_a_row_today = self.losses_in_a_row_today + 1 if pnl < 0 else 0

    # ---- checks ------------------------------------------------------
    def state_failures(self, equity: float, n_open: int, data_age_bars: int) -> list[Failure]:
        c, out = self.cfg, []
        dd = 1.0 - equity / self.peak if self.peak else 0.0
        if dd >= c["max_drawdown_from_peak"]:
            out.append(Failure("drawdown", f"drawdown from peak {dd:.1%} reached the {c['max_drawdown_from_peak']:.0%} brake", MANUAL))
        day_loss = 1.0 - equity / self.day_start_equity if self.day_start_equity else 0.0
        if day_loss >= c["max_loss_today"]:
            out.append(Failure("daily_loss", f"today's loss {day_loss:.1%} reached the {c['max_loss_today']:.0%} limit", NEXT_DAY))
        if self.losses_in_a_row_today >= c["max_losses_in_a_row_today"]:
            out.append(Failure("loss_streak", f"{self.losses_in_a_row_today} losing trades in a row today", NEXT_DAY))
        if n_open > c["max_open_positions"]:
            out.append(Failure("too_many_positions", f"{n_open} open positions (max {c['max_open_positions']})", MANUAL))
        if data_age_bars > c["max_data_age_in_bars"]:
            out.append(Failure("stale_data", f"price data is {data_age_bars} bars old (max {c['max_data_age_in_bars']})", FRESH_DATA))
        return out

    def order_failures(self, price: float, stop: float | None, equity: float,
                       n_open: int, data_age_bars: int) -> list[Failure]:
        out = self.state_failures(equity, n_open, data_age_bars)
        if n_open + 1 > self.cfg["max_open_positions"]:
            out.append(Failure("too_many_positions", f"order would open position #{n_open + 1} (max {self.cfg['max_open_positions']})", MANUAL))
        if self.cfg["every_order_needs_a_stop"] and (stop is None or not stop < price):
            out.append(Failure("no_stop", f"order at {price:.2f} has no valid stop below it (stop={stop})", MANUAL))
        return out

    # ---- actions -----------------------------------------------------
    def trip(self, failures: list[Failure], when, day: int) -> None:
        for f in failures:
            if f.until == MANUAL:
                self.halted = True
            elif f.until == NEXT_DAY:
                self.paused_until_day = max(self.paused_until_day or 0, day + 1)
            elif f.until == FRESH_DATA:
                self.stale = True
        self.events.append({"time": str(when), "reasons": [f.message for f in failures],
                            "off_until": sorted({f.until for f in failures})})

    def allows_trading(self, day: int, data_age_bars: int) -> bool:
        if self.stale and data_age_bars <= self.cfg["max_data_age_in_bars"]:
            self.stale = False
        if self.paused_until_day is not None and day >= self.paused_until_day:
            self.paused_until_day = None
        return not self.halted and self.paused_until_day is None and not self.stale

    def restart_by_hand(self, equity: float, when=None) -> None:
        """Only you trigger this (bot/run.py --restart). Resets the peak to today's equity."""
        self.halted, self.paused_until_day, self.stale = False, None, False
        self.peak = equity
        self.events.append({"time": str(when or datetime.now(timezone.utc)), "reasons": ["restarted by hand"], "off_until": []})
