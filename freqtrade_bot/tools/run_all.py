"""Backtest every strategy in user_data/strategies with freqtrade's own backtester, on real
Binance prices, and write plain results to results/:

  results/SUMMARY.md               all strategies side by side, with buy-and-hold
  results/<Strategy>/trades.csv    EVERY trade (pair, open/close time and price, profit, exit reason)
  results/<Strategy>/stats.json    freqtrade's full statistics

Costs: --fee 0.0015 per fill = Binance spot fee 0.10% + 0.05% slippage (ESTIMATE).
Freqtrade fills market orders at the open of the candle after the signal.

Usage:  python tools/run_all.py [--timerange 20180101-]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from tools.offline import install  # noqa: E402

FEE = 0.0015
STRATEGIES = ["DailyTrend", "DonchianBreakout", "EmaCross", "RsiDip", "BollingerReversion"]
SPLITS = [("2018-2022", "20180101-20230101"), ("2023-now", "20230101-")]


def backtest(strategy: str, timerange: str, pairs: list[str] | None = None) -> dict:
    from freqtrade.configuration import setup_utils_configuration  # noqa: F401
    from freqtrade.enums import RunMode
    from freqtrade.optimize.backtesting import Backtesting
    from freqtrade.optimize.optimize_reports import generate_backtest_stats  # noqa: F401
    from freqtrade.configuration.configuration import Configuration

    args = {"config": [str(HERE / "user_data" / "config.json")], "user_data_dir": str(HERE / "user_data"),
            "strategy": strategy, "timerange": timerange, "fee": FEE, "export": "none", "cache": "none",
            "breakdown": ["year"], "strategy_path": str(HERE / "user_data" / "strategies")}
    config = Configuration(args, RunMode.BACKTEST).get_config()
    config["export"] = "none"
    if pairs:
        config["exchange"]["pair_whitelist"] = list(pairs)
        config["pairs"] = list(pairs)
    bt = Backtesting(config)
    bt.start()
    return bt.results["strategy"][strategy]


def buy_and_hold(pairs, start, end=None) -> dict:
    """Equal-weight buy-and-hold of the pairs (each joins when listed), rebalanced monthly, from daily closes."""
    from freqtrade.data.history import get_datahandler
    from freqtrade.enums import CandleType
    dh = get_datahandler(HERE / "user_data" / "data" / "binance", "feather")
    closes = {}
    for p in pairs:
        df = dh.ohlcv_load(p, "1d", candle_type=CandleType.SPOT)
        closes[p] = df.set_index("date")["close"]
    c = pd.DataFrame(closes)
    c = c[c.index >= pd.Timestamp(start, tz="UTC")]
    if end:
        c = c[c.index < pd.Timestamp(end, tz="UTC")]
    r = c.pct_change()
    month = c.index.to_period("M")
    eq, w, vals = 1.0, None, []
    for i in range(len(c)):
        if i == 0 or month[i] != month[i - 1]:
            live = c.iloc[i].notna()
            w = live / live.sum()
        else:
            day = r.iloc[i].fillna(0.0)
            growth = (w * (1 + day)).sum()
            eq *= growth
            w = w * (1 + day) / growth
        vals.append(eq)
    s = pd.Series(vals, index=c.index)
    btc = c["BTC/USDT"].dropna()
    dd = lambda x: float((1 - x / x.cummax()).max())
    dr = s.pct_change().dropna()
    return {"equal_weight_return": float(s.iloc[-1] - 1), "equal_weight_max_dd": dd(s),
            "equal_weight_sharpe": float(dr.mean() / dr.std() * np.sqrt(365)),
            "btc_return": float(btc.iloc[-1] / btc.iloc[0] - 1), "btc_max_dd": dd(btc)}


def write_trades(stats: dict, path: Path) -> pd.DataFrame:
    t = pd.DataFrame(stats["trades"])
    cols = ["pair", "open_date", "close_date", "trade_duration", "open_rate", "close_rate", "amount",
            "stake_amount", "profit_ratio", "profit_abs", "exit_reason", "enter_tag", "min_rate", "max_rate"]
    t = t[[c for c in cols if c in t.columns]].rename(columns={"trade_duration": "minutes_held"})
    path.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(path, index=False)
    return t


def pick(stats: dict) -> dict:
    """Headline numbers. Drawdown and Sharpe come from the DAILY WALLET BALANCE (open trades marked to
    market), not from closed trades only: freqtrade's default 'max_drawdown_account' reports the
    largest drop in USDT, which on a growing account can hide a bigger drop in percent."""
    keys = ["total_trades", "profit_total", "profit_total_abs", "cagr", "market_change", "winrate", "holding_avg",
            "backtest_start", "backtest_end", "starting_balance", "final_balance", "profit_factor",
            "max_consecutive_losses"]
    out = {k: stats.get(k) for k in keys}
    w = stats.get("wallet_stats") or {}
    out["worst_drop"] = w.get("max_relative_drawdown")
    out["sharpe"] = w.get("sharpe")
    out["low_balance"] = w.get("low_balance")
    out["low_date"] = w.get("low_date")
    out["closed_trade_drawdown"] = stats.get("max_drawdown_account")
    out["per_pair"] = {r["key"]: {"trades": r["trades"], "profit_abs": r["profit_total_abs"]}
                       for r in stats.get("results_per_pair", []) if r["key"] != "TOTAL"}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timerange", default="20180101-")
    a = ap.parse_args()
    install()
    cfg = json.loads((HERE / "user_data" / "config.json").read_text())
    pairs = cfg["exchange"]["pair_whitelist"]
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    core = ["BTC/USDT", "ETH/USDT"]
    rows, split_rows, core_rows = [], [], []
    for s in STRATEGIES:
        st = backtest(s, a.timerange)
        write_trades(st, out / s / "trades.csv")
        keep = {k: v for k, v in st.items() if k not in ("trades", "locks")}
        (out / s / "stats.json").write_text(json.dumps(keep, indent=1, default=str))
        rows.append({"strategy": s, "timeframe": st.get("timeframe"), **pick(st),
                     "years": st.get("periodic_breakdown", {}).get("year", [])})
        for label, tr in SPLITS:
            split_rows.append({"strategy": s, "period": label, **pick(backtest(s, tr))})
        cs = backtest(s, a.timerange, core)
        write_trades(cs, out / s / "trades_btc_eth_only.csv")
        core_rows.append({"strategy": s, **pick(cs)})
        print(f"{s}: done", flush=True)
    start = rows[0]["backtest_start"][:10]
    summary = {"fee_per_fill": FEE, "pairs": pairs, "rows": rows, "splits": split_rows, "btc_eth_only": core_rows,
               "buy_and_hold": buy_and_hold(pairs, start),
               "buy_and_hold_btc_eth": buy_and_hold(core, start),
               "buy_and_hold_splits": {label: buy_and_hold(pairs, tr.split("-")[0], (tr.split("-")[1] or None))
                                       for label, tr in SPLITS}}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    from tools.report import write_summary
    write_summary(summary, out / "SUMMARY.md")
    print((out / "SUMMARY.md").read_text())


if __name__ == "__main__":
    main()
