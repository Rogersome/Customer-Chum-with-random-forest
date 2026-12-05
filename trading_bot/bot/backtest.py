"""Bar-by-bar simulator. The same rules the live bot follows, on past bars.

Timeline for every bar i:
  DURING bar i  (prices: open, high, low, close of bar i)
    1. emergency / time-limit exits fill at the open (market order, slippage charged)
    2. the entry POST-ONLY LIMIT order placed at the previous close fills only if
       price trades through it (0.05% below); it then pays the maker fee, no slippage
    3. stops are checked (a gap below the stop fills at the open, worse than the stop);
       targets fill as limit orders. If stop and target are both touched in one bar,
       the STOP is assumed to have come first (the worse outcome).
       In the bar a trade opens, only its stop is checked (worst case).
  AT THE CLOSE of bar i
    4. equity is marked to the close; kill switch checks run
    5. trailing stops move up; trades held 60 bars (10 days) are told to exit at the next open
    6. the regime and playbook may place ONE new entry LIMIT order for bar i+1,
       after the kill switch has checked that order

Costs: entry_fee (maker) on entries; fee_per_fill (taker) + slippage_per_fill on every
stop, time-limit and emergency exit; fee_per_fill only on target limit sells.
`delay` (exam test 3) makes every signal and trailing-stop update one bar late.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .kill_switch import KillSwitch
from .market import Market
from .regime import CALM, NERVOUS, RANGING
from .strategies import PLAYBOOK

TRADING_REGIMES = (CALM, RANGING, NERVOUS)


@dataclass
class Position:
    strategy: str
    regime: str
    qty: float
    entry_price: float
    entry_fee: float
    entry_i: int
    stop: float
    trailing_mult: float | None
    target: float | None
    position_fraction: float
    reason: str
    exit_next_open: str | None = None


@dataclass
class Order:
    plan: object
    regime: str
    limit: float
    qty: float
    placed_i: int


@dataclass
class SimResult:
    equity: pd.Series
    trades: list
    ks: KillSwitch
    end_equity: float
    exposure: float


@dataclass
class Sim:
    m: Market
    cfg: dict
    fee_mult: float = 1.0
    delay: int = 0
    ks: KillSwitch | None = None
    trades: list = field(default_factory=list)

    def __post_init__(self):
        c = self.cfg
        self.fee = c["costs"]["fee_per_fill"] * self.fee_mult
        self.entry_fee = c["costs"]["entry_fee"] * self.fee_mult
        self.slip = c["costs"]["slippage_per_fill"]
        self.through = c["costs"]["entry_must_trade_through"]
        self.max_bars = int(c["holding"]["max_bars"])
        self.max_share = c["money"]["max_share_of_capital_per_trade"]
        self.min_order = c["broker"]["min_order_usdt"]
        self.max_open = int(c["kill_switch"]["max_open_positions"])
        if self.ks is None:
            self.ks = KillSwitch(c["kill_switch"])

    # ---- fills -------------------------------------------------------
    def _close_position(self, pos: Position, px: float, i: int, why: str):
        fee = pos.qty * px * self.fee
        self.cash += pos.qty * px - fee
        pnl = pos.qty * (px - pos.entry_price) - pos.entry_fee - fee
        self.positions.remove(pos)
        self.ks.record_trade_close(pnl)
        m = self.m
        self.trades.append({
            "strategy": pos.strategy, "regime": pos.regime,
            "entry_time": m.index[pos.entry_i], "exit_time": m.close_time[i] if why == "end of period" else m.index[i],
            "entry_price": pos.entry_price, "exit_price": px, "qty": pos.qty,
            "pnl": pnl, "return": pnl / (pos.qty * pos.entry_price),
            "bars_held": i - pos.entry_i + 1, "exit_reason": why,
            "position_fraction": pos.position_fraction, "entry_i": pos.entry_i, "exit_i": i,
            "reason": pos.reason,
        })

    def run(self, start: int, end: int, equity0: float, close_at_end: bool = True) -> SimResult:
        m, ks = self.m, self.ks
        o, h, l, c = m.open, m.high, m.low, m.close
        self.cash, self.positions = equity0, []
        pending: Order | None = None
        emergency = False
        eq = np.empty(end - start)
        in_market = 0
        for i in range(start, end):
            # ---------------- during bar i ----------------
            if emergency:
                for pos in list(self.positions):
                    self._close_position(pos, o[i] * (1 - self.slip), i, "kill switch")
                emergency = False
            for pos in [p for p in self.positions if p.exit_next_open]:
                self._close_position(pos, o[i] * (1 - self.slip), i, pos.exit_next_open)
            new_pos = None
            if pending is not None:
                px = pending.limit if l[i] <= pending.limit * (1 - self.through) else None
                if px is not None:
                    qty = min(pending.qty, self.cash / (px * (1 + self.entry_fee)))
                    if qty * px >= self.min_order:
                        fee = qty * px * self.entry_fee
                        self.cash -= qty * px + fee
                        plan = pending.plan
                        equity_now = self.cash + qty * px + sum(p.qty * px for p in self.positions)
                        new_pos = Position(plan.strategy, pending.regime, qty, px, fee, i,
                                           px - plan.stop_distance, plan.trailing_atr_mult, plan.target_price,
                                           qty * px / equity_now, plan.reason)
                        self.positions.append(new_pos)
                pending = None
            for pos in list(self.positions):
                if pos is new_pos:
                    if l[i] <= pos.stop:
                        self._close_position(pos, pos.stop * (1 - self.slip), i, "stop")
                    continue
                if o[i] <= pos.stop:
                    self._close_position(pos, o[i] * (1 - self.slip), i, "stop (gap)")
                elif l[i] <= pos.stop:
                    self._close_position(pos, pos.stop * (1 - self.slip), i, "stop")
                elif pos.target is not None and h[i] > pos.target:
                    self._close_position(pos, pos.target, i, "target")

            # ---------------- at the close of bar i ----------------
            equity = self.cash + sum(p.qty * c[i] for p in self.positions)
            day, age = m.day[i], m.data_age[i]
            ks.update(day, equity)
            if self.positions:
                in_market += 1
            if ks.allows_trading(day, age):
                fails = ks.state_failures(equity, len(self.positions), age)
                if fails:
                    ks.trip(fails, m.close_time[i], day)
                    emergency = bool(self.positions)
            j = i - self.delay
            for pos in self.positions:
                if i - pos.entry_i + 1 >= self.max_bars + self.delay:
                    pos.exit_next_open = "10-day limit"
                if pos.trailing_mult is not None and j >= pos.entry_i:
                    pos.stop = max(pos.stop, c[j] - pos.trailing_mult * m.f_atr[j])
            if (not emergency and ks.allows_trading(day, age) and j >= 0
                    and m.signals_agree[j] and m.regime[j] in TRADING_REGIMES):
                below_entry = any(c[i] < p.entry_price for p in self.positions)
                if len(self.positions) < self.max_open and not below_entry:
                    plan = PLAYBOOK[m.regime[j]](m, j, self.cfg)
                    if plan is not None and plan.stop_distance > 0:
                        lim = c[i]
                        qty = min(plan.risk_fraction * equity / plan.stop_distance,
                                  self.max_share * equity / lim,
                                  self.cash / (lim * (1 + self.entry_fee)))
                        if qty * lim >= self.min_order:
                            fails = ks.order_failures(lim, lim - plan.stop_distance, equity, len(self.positions), age)
                            if fails:
                                ks.trip(fails, m.close_time[i], day)
                                emergency = bool(self.positions)
                            else:
                                pending = Order(plan, m.regime[j], lim, qty, i)
            eq[i - start] = equity
        if close_at_end:
            for pos in list(self.positions):
                self._close_position(pos, c[end - 1] * (1 - self.slip), end - 1, "end of period")
            eq[-1] = self.cash
        end_equity = self.cash + sum(p.qty * c[end - 1] for p in self.positions)
        series = pd.Series(eq, index=m.close_time[start:end])
        return SimResult(series, self.trades, ks, end_equity, in_market / max(1, end - start))


def buy_and_hold(m: Market, cfg: dict, start: int, end: int, equity0: float, fee_mult: float = 1.0) -> pd.Series:
    fee = cfg["costs"]["fee_per_fill"] * fee_mult
    slip = cfg["costs"]["slippage_per_fill"]
    px = m.open[start] * (1 + slip)
    qty = equity0 / (px * (1 + fee))
    eq = qty * m.close[start:end]
    exit_px = m.close[end - 1] * (1 - slip)
    eq[-1] = qty * exit_px * (1 - fee)
    return pd.Series(eq, index=m.close_time[start:end])


def metrics(equity: pd.Series, equity0: float) -> dict:
    """Sharpe uses daily (Taiwan day) returns x sqrt(365): crypto trades every day."""
    days = equity.groupby((equity.index + pd.Timedelta(hours=8)).date).last()
    days = pd.concat([pd.Series([equity0]), days.reset_index(drop=True)])
    r = days.pct_change().dropna()
    sharpe = float(r.mean() / r.std() * np.sqrt(365)) if r.std() > 0 else 0.0
    curve = np.concatenate([[equity0], equity.values])
    peak = np.maximum.accumulate(curve)
    max_dd = float(np.max(1 - curve / peak))
    years = max(1e-9, (equity.index[-1] - equity.index[0]).total_seconds() / (365.25 * 86400))
    total = float(equity.values[-1] / equity0 - 1)
    cagr = float((equity.values[-1] / equity0) ** (1 / years) - 1) if equity.values[-1] > 0 else -1.0
    return {"total_return": total, "cagr": cagr, "sharpe": sharpe, "max_drawdown": max_dd, "years": years}
