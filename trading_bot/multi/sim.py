"""Daily portfolio simulator: the same rules a live bot would follow, on past days.

Each day t:
  AT THE OPEN   1. kill-switch liquidations, then strategy orders decided at the previous
                   close, fill at the open of the next day the asset can trade
                   (stocks: US market days only; crypto: every day). Sells before buys.
                2. trailing stops: a gap below the stop fills at the open; otherwise a touch of
                   the stop fills at the stop. A position opened today is checked too (worst case).
  AT THE CLOSE  3. cash earns the day's T-bill interest; equity is marked to the close
                4. trailing stops move up: highest close since entry - 3 x ATR(20)
                5. kill switch checks (15% drawdown, 3% day loss, 3 losses in a row today,
                   max 3 positions). A breach sells everything at the next open.
                6. on its schedule, the strategy sets target weights for the next open.
Costs: per asset class, on every fill (fee + slippage). Rebalances under 2% of equity are skipped.
`delay` (exam test 3) makes every decision use data one day older.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from bot.kill_switch import KillSwitch

from .context import CRYPTO, Ctx

KEEP = "keep"  # a strategy returns this weight to hold a position without rebalancing it


@dataclass
class Pos:
    qty: float
    cost: float          # money paid incl. fees
    entry_t: int
    entry_px: float
    stop: float
    high_close: float
    entry_weight: float
    proceeds: float = 0.0  # money received from partial sells


@dataclass
class Result:
    equity: pd.Series
    trades: list
    orders: list
    ks_events: list
    end_equity: float


class Sim:
    def __init__(self, ctx: Ctx, strategy, params: dict, cfg: dict, cost_mult: float = 1.0, delay: int = 0,
                 ks: KillSwitch | None = None, use_stops: bool = True, use_kill_switch: bool = True):
        self.ctx, self.s, self.p, self.cfg = ctx, strategy, params, cfg
        c = cfg["costs"]
        self.cost = {a: (c["crypto_per_fill"] if a in CRYPTO else c["stock_per_fill"]) * cost_mult for a in ctx.assets}
        self.delay = delay
        self.ks = ks or KillSwitch(cfg["kill_switch"])
        self.use_stops, self.use_ks = use_stops, use_kill_switch
        self.stop_atr = params.get("stop_atr", cfg["stops"]["atr_multiple"])
        self.atr_n = cfg["stops"]["atr_days"]
        self.min_rebalance = cfg["min_rebalance_share"]
        self.max_pos = int(cfg["kill_switch"]["max_open_positions"])

    # ---- fills -------------------------------------------------------
    def _fill(self, a, t, qty, px, why):
        """qty > 0 buy, < 0 sell, at price px before costs."""
        cost = self.cost[a]
        if qty > 0:
            paid = qty * px * (1 + cost)
            self.cash -= paid
            pos = self.pos.get(a)
            if pos is None:
                atr = self.ctx.ind("atr", a, self.atr_n)[t]
                stop = px - self.stop_atr * atr if np.isfinite(atr) else px * 0.8
                self.pos[a] = Pos(qty, paid, t, px, stop, px, qty * px / max(self.equity_ref, 1e-9))
            else:
                pos.qty += qty
                pos.cost += paid
        else:
            pos = self.pos[a]
            q = min(-qty, pos.qty)
            got = q * px * (1 - cost)
            self.cash += got
            pos.qty -= q
            pos.proceeds += got
            if pos.qty <= 1e-12:
                self._close(a, t, px, why)
        self.orders.append({"date": self.ctx.index[t].date(), "asset": a, "side": "buy" if qty > 0 else "sell",
                            "qty": abs(qty), "price": px, "cost_rate": cost, "reason": why})

    def _close(self, a, t, px, why):
        pos = self.pos.pop(a)
        pnl = pos.proceeds - pos.cost
        self.ks.record_trade_close(pnl)
        self.trades.append({"asset": a, "entry_date": self.ctx.index[pos.entry_t].date(), "exit_date": self.ctx.index[t].date(),
                            "entry_t": pos.entry_t, "exit_t": t, "days_held": t - pos.entry_t,
                            "entry_price": pos.entry_px, "exit_price": px, "cost_paid": pos.cost, "received": pos.proceeds,
                            "pnl": pnl, "return": pnl / pos.cost, "weight_at_entry": pos.entry_weight, "exit_reason": why})

    # ---- main loop ---------------------------------------------------
    def run(self, start: int, end: int, equity0: float, close_at_end: bool = True) -> Result:
        ctx = self.ctx
        O, H, L, C = ctx.arr("open"), ctx.arr("high"), ctx.arr("low"), ctx.arr("close")
        T = ctx._trad
        col = {a: ctx.col(a) for a in ctx.assets}
        self.cash, self.pos, self.trades, self.orders = equity0, {}, [], []
        self.equity_ref = equity0
        pending: dict[str, float] = {}      # asset -> qty to trade at next tradable open (+ buy / - sell)
        liquidate = False
        state: dict = {}                     # strategy's own memory (e.g. days held)
        eq = np.empty(end - start)
        prev_equity = equity0
        for t in range(start, end):
            if self.use_ks:
                self.ks.update(t, prev_equity)  # a new day starts from yesterday's closing equity
            # ---------------- at the open ----------------
            if liquidate:
                for a in list(self.pos):
                    if T[t, col[a]]:
                        self._fill(a, t, -self.pos[a].qty, O[t, col[a]], "kill switch")
                if not self.pos:
                    liquidate = False
            else:
                sells = [(a, q) for a, q in pending.items() if q < 0 and T[t, col[a]]]
                buys = [(a, q) for a, q in pending.items() if q > 0 and T[t, col[a]]]
                for a, q in sells:
                    if a in self.pos:
                        self._fill(a, t, q, O[t, col[a]], "strategy")
                    pending.pop(a)
                # a new position waits while 3 are still open (e.g. a stock sell that can only fill on
                # Monday): the bot never sends an order that would make a 4th position
                waiting, room = [], (self.max_pos - len(self.pos)) if self.use_ks else len(buys)
                for a, q in list(buys):
                    if a not in self.pos:
                        if room > 0:
                            room -= 1
                        else:
                            buys.remove((a, q))
                            waiting.append(a)
                need = sum(q * O[t, col[a]] * (1 + self.cost[a]) for a, q in buys)
                scale = min(1.0, max(self.cash, 0) / need) if need > 0 else 1.0
                for a, q in buys:
                    if q * scale * O[t, col[a]] >= 1.0:  # ignore dust
                        self._fill(a, t, q * scale, O[t, col[a]], "strategy")
                    pending.pop(a)
            # stops (on days the asset trades)
            if self.use_stops:
                for a in list(self.pos):
                    j = col[a]
                    if not T[t, j]:
                        continue
                    p = self.pos[a]
                    if O[t, j] <= p.stop and p.entry_t != t:
                        self._fill(a, t, -p.qty, O[t, j], "stop (gap)")
                    elif L[t, j] <= p.stop:
                        self._fill(a, t, -p.qty, p.stop, "stop")
                    if a not in self.pos:
                        pending.pop(a, None)
                        state.setdefault("stopped", set()).add(a)

            # ---------------- at the close ----------------
            self.cash += max(self.cash, 0.0) * ctx.cash_daily[t]
            equity = self.cash + sum(p.qty * C[t, col[a]] for a, p in self.pos.items())
            self.equity_ref = equity
            for a, p in self.pos.items():
                j = col[a]
                if T[t, j]:
                    p.high_close = max(p.high_close, C[t, j])
                    atr = ctx.ind("atr", a, self.atr_n)[t]
                    if np.isfinite(atr):
                        p.stop = max(p.stop, p.high_close - self.stop_atr * atr)
            day = t  # one calendar day per row
            if self.use_ks:
                self.ks.update(day, equity)        # same day: only moves the peak
                if self.ks.allows_trading(day, 0):
                    fails = self.ks.state_failures(equity, len(self.pos), 0)
                    if fails:
                        self.ks.trip(fails, ctx.index[t].date(), day)
                        pending.clear()
                        liquidate = bool(self.pos)
            allowed = (not self.use_ks) or self.ks.allows_trading(day, 0)
            d = t - self.delay
            if allowed and not liquidate and d >= 0:
                targets = self.s.targets(ctx, d, self.p, held=set(self.pos), state=state)
                keep = set()
                if targets is not None:
                    keep = {a for a, w in targets.items() if w == KEEP and a in self.pos}
                    targets = {a: w for a, w in targets.items() if w != KEEP and w > 0}
                    if len(targets) + len(keep) > self.max_pos:  # a strategy bug: the kill switch refuses a 4th position
                        fails = self.ks.order_failures(1.0, 0.5, equity, len(targets) + len(keep) - 1, 0) if self.use_ks else []
                        if fails:
                            self.ks.trip(fails, ctx.index[t].date(), day)
                            liquidate = bool(self.pos)
                            targets = None
                if targets is not None and not liquidate:
                    pending = {}
                    for a in (set(targets) | set(self.pos)) - keep:
                        j = col[a]
                        price = C[t, j]
                        if not np.isfinite(price):
                            continue
                        want = targets.get(a, 0.0) * equity / price
                        have = self.pos[a].qty if a in self.pos else 0.0
                        dq = want - have
                        full_exit = want == 0 and have > 0
                        new_entry = have == 0 and want > 0
                        if full_exit or new_entry or abs(dq) * price >= self.min_rebalance * equity:
                            if abs(dq) > 1e-12:
                                pending[a] = -have if full_exit else dq
            eq[t - start] = equity
            prev_equity = equity
        if close_at_end:
            for a in list(self.pos):
                self._fill(a, end - 1, -self.pos[a].qty, C[end - 1, col[a]], "end of period")
            eq[-1] = self.cash
        end_equity = self.cash + sum(p.qty * C[end - 1, col[a]] for a, p in self.pos.items())
        return Result(pd.Series(eq, index=ctx.index[start:end]), self.trades, self.orders, list(self.ks.events), end_equity)


def metrics(equity: pd.Series, equity0: float) -> dict:
    curve = np.concatenate([[equity0], equity.values])
    r = np.diff(curve) / curve[:-1]
    sharpe = float(r.mean() / r.std() * np.sqrt(365)) if r.std() > 0 else 0.0
    peak = np.maximum.accumulate(curve)
    max_dd = float(np.max(1 - curve / peak))
    years = max(1e-9, len(equity) / 365.25)
    total = float(curve[-1] / equity0 - 1)
    cagr = float((curve[-1] / equity0) ** (1 / years) - 1) if curve[-1] > 0 else -1.0
    return {"total_return": total, "cagr": cagr, "sharpe": sharpe, "max_drawdown": max_dd, "years": years}
