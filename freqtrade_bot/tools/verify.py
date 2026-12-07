"""Independent check of freqtrade's backtest numbers, from the exported trades and the raw candles.

For each strategy:
  1. Every entry price equals the open of its candle; every signal exit equals the open of its
     candle; every stop exit lies inside that candle's low..high range.
  2. 300 USDT + the sum of all trade profits equals freqtrade's final balance.
  3. Rebuild the daily account value (open trades valued at the day's close, minus the exit fee)
     and measure the worst drop from a high, to compare with freqtrade's wallet-based number.

Usage:  python tools/verify.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from tools.run_all import FEE, STRATEGIES  # noqa: E402


def candles(pair, tf):
    from freqtrade.data.history import get_datahandler
    from freqtrade.enums import CandleType
    dh = get_datahandler(HERE / "user_data" / "data" / "binance", "feather")
    return dh.ohlcv_load(pair, tf, candle_type=CandleType.SPOT).set_index("date")


def check(strategy: str) -> dict:
    stats = json.loads((HERE / "results" / strategy / "stats.json").read_text())
    tf = stats["timeframe"]
    t = pd.read_csv(HERE / "results" / strategy / "trades.csv", parse_dates=["open_date", "close_date"])
    bad_entry = bad_exit = 0
    cache = {}
    for _, r in t.iterrows():
        c = cache.setdefault(r["pair"], candles(r["pair"], tf))
        o = c.loc[r["open_date"]]
        if abs(r["open_rate"] / o["open"] - 1) > 1e-6:
            bad_entry += 1
        x = c.loc[r["close_date"]]
        if r["exit_reason"] in ("exit_signal", "force_exit"):
            ok = abs(r["close_rate"] / x["open"] - 1) < 1e-6 or abs(r["close_rate"] / x["close"] - 1) < 1e-6
        else:
            ok = x["low"] * (1 - 1e-6) <= r["close_rate"] <= x["high"] * (1 + 1e-6)
        bad_exit += not ok
    start = stats["starting_balance"]
    final = start + t["profit_abs"].sum()
    # daily account value
    days = pd.date_range(t["open_date"].min().normalize(), pd.Timestamp(stats["backtest_end"], tz="UTC"), freq="D")
    daily = {p: candles(p, "1d")["close"] for p in t["pair"].unique()}
    eq = np.full(len(days), start, dtype=float)
    for _, r in t.iterrows():
        close_day = r["close_date"].normalize()
        eq[days >= close_day] += r["profit_abs"]
        held = (days >= r["open_date"].normalize()) & (days < close_day)
        if held.any():
            px = daily[r["pair"]].reindex(days[held]).ffill().values
            stake = r["stake_amount"]
            eq[held] += r["amount"] * px * (1 - FEE) - stake * (1 + FEE)
    drop = float(np.max(1 - eq / np.maximum.accumulate(eq)))
    w = stats["wallet_stats"]
    return {"strategy": strategy, "trades": len(t), "entry_price_mismatches": bad_entry,
            "exit_price_mismatches": bad_exit, "final_from_trades": round(final, 2),
            "final_freqtrade": round(stats["final_balance"], 2),
            "worst_drop_rebuilt": round(drop, 4), "worst_drop_freqtrade_wallet": round(w["max_relative_drawdown"], 4)}


if __name__ == "__main__":
    out = [check(s) for s in STRATEGIES if (HERE / "results" / s / "stats.json").exists()]
    print(pd.DataFrame(out).to_string(index=False))
    (HERE / "results" / "verification.json").write_text(json.dumps(out, indent=1))
