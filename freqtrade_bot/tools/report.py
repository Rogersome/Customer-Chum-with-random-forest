"""Writes results/SUMMARY.md from results/summary.json (plain English)."""
from __future__ import annotations

import json
from pathlib import Path


def p(x, sign=True):
    if x is None:
        return "n/a"
    return f"{x:+.1%}" if sign else f"{x:.1%}"


def write_summary(s: dict, path: Path) -> None:
    rows, bh, bh2 = s["rows"], s["buy_and_hold"], s["buy_and_hold_btc_eth"]
    first = rows[0]
    L = ["# Freqtrade backtests on real Binance prices", "",
         f"Period {first['backtest_start'][:10]} .. {first['backtest_end'][:10]}. Pairs: {', '.join(s['pairs'])}. "
         f"Start: {first['starting_balance']:.0f} USDT (about NT$10,000, ESTIMATE). At most 3 trades open, equal shares, "
         f"profits reinvested. Cost per buy or sell: {s['fee_per_fill']:.2%} (Binance fee 0.10% + 0.05% slippage ESTIMATE).", "",
         "## All five strategies, same data, same costs", "",
         "| Strategy | Candles | Trades | Total profit | Per year | Worst drop | Sharpe | Win rate | Avg hold | 300 USDT became |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| [{r['strategy']}](../user_data/strategies/{r['strategy']}.py) | {r['timeframe']} | {r['total_trades']} | "
                 f"{p(r['profit_total'])} | {p(r['cagr'])} | {p(r['worst_drop'], False)} | {r['sharpe']:.2f} | "
                 f"{p(r['winrate'], False)} | {r['holding_avg']} | {r['final_balance']:,.0f} USDT |")
    L.append(f"| Buy and hold all 5 (equal weights, monthly rebalance) | 1d | - | {p(bh['equal_weight_return'])} | | "
             f"{p(bh['equal_weight_max_dd'], False)} | {bh['equal_weight_sharpe']:.2f} | | | "
             f"{300 * (1 + bh['equal_weight_return']):,.0f} USDT |")
    L.append(f"| Buy and hold BTC only | 1d | - | {p(bh['btc_return'])} | | {p(bh['btc_max_dd'], False)} | | | | "
             f"{300 * (1 + bh['btc_return']):,.0f} USDT |")
    L += ["", "Worst drop = the largest fall of the account from a high, measured on the daily balance with open trades "
              "valued at market (freqtrade's 'max relative drawdown'). Sharpe uses the daily balance.", "",
          "## Two halves: does it hold up?", "",
          "| Strategy | 2018-2022 profit | worst drop | 2023-now profit | worst drop |", "|---|---|---|---|---|"]
    by = {}
    for r in s["splits"]:
        by.setdefault(r["strategy"], {})[r["period"]] = r
    for name, d in by.items():
        a, b = d["2018-2022"], d["2023-now"]
        L.append(f"| {name} | {p(a['profit_total'])} | {p(a['worst_drop'], False)} | {p(b['profit_total'])} | {p(b['worst_drop'], False)} |")
    hs = s["buy_and_hold_splits"]
    L.append(f"| Buy and hold all 5 | {p(hs['2018-2022']['equal_weight_return'])} | {p(hs['2018-2022']['equal_weight_max_dd'], False)} | "
             f"{p(hs['2023-now']['equal_weight_return'])} | {p(hs['2023-now']['equal_weight_max_dd'], False)} |")
    L += ["", "## Hindsight check: only BTC and ETH", "",
          "SOL, BNB and XRP are in the list because they are big today. In 2018 nobody knew which coins would survive, "
          "so their past gains flatter any strategy. BTC and ETH were already the two largest coins in 2018.", "",
          "| Strategy | Trades | Total profit | Worst drop | Sharpe |", "|---|---|---|---|---|"]
    for r in s["btc_eth_only"]:
        L.append(f"| {r['strategy']} | {r['total_trades']} | {p(r['profit_total'])} | {p(r['worst_drop'], False)} | {r['sharpe']:.2f} |")
    L.append(f"| Buy and hold BTC+ETH (equal, monthly rebalance) | - | {p(bh2['equal_weight_return'])} | "
             f"{p(bh2['equal_weight_max_dd'], False)} | {bh2['equal_weight_sharpe']:.2f} |")
    L += ["", "## Profit by pair (USDT, whole period)", "",
          "| Strategy | " + " | ".join(s["pairs"]) + " |", "|---|" + "---|" * len(s["pairs"])]
    for r in rows:
        L.append(f"| {r['strategy']} | " + " | ".join(f"{r['per_pair'].get(pp, {}).get('profit_abs', 0):+,.0f}" for pp in s["pairs"]) + " |")
    L += ["", "## Profit by year (USDT, closed trades)", ""]
    years = sorted({y["date"][-4:] for r in rows for y in r["years"]})
    L += ["| Strategy | " + " | ".join(years) + " |", "|---|" + "---|" * len(years)]
    for r in rows:
        yy = {y["date"][-4:]: y["profit_abs"] for y in r["years"]}
        L.append(f"| {r['strategy']} | " + " | ".join(f"{yy.get(y, 0):+,.0f}" for y in years) + " |")
    la = s.get("lookahead")
    if la:
        L += ["", "## Look-ahead check (freqtrade lookahead-analysis)", "", "| Strategy | Uses future data? |", "|---|---|"]
        for k, v in la.items():
            L.append(f"| {k} | {v} |")
    ver = path.parent / "verification.json"
    if ver.exists():
        v = json.loads(ver.read_text())
        L += ["", "## Independent check of freqtrade's numbers (tools/verify.py)", "",
              "| Strategy | Trades | Entry prices not matching the candle | Exit prices outside the candle | "
              "Final balance from trades / freqtrade | Worst drop rebuilt / freqtrade |", "|---|---|---|---|---|---|"]
        for r in v:
            L.append(f"| {r['strategy']} | {r['trades']} | {r['entry_price_mismatches']} | {r['exit_price_mismatches']} | "
                     f"{r['final_from_trades']:,.2f} / {r['final_freqtrade']:,.2f} | "
                     f"{r['worst_drop_rebuilt']:.1%} / {r['worst_drop_freqtrade_wallet']:.1%} |")
    sens = path.parent / "sensitivity.md"
    if sens.exists():
        L += ["", "## Settings moved 20% and 40%", "", "See [sensitivity.md](sensitivity.md): each setting of the three trend "
              "strategies moved down and up, one at a time."]
    L += ["", "## Read before trusting these numbers", "",
          "- Real Binance candles from Binance's public archive, each file checked against Binance's SHA-256 fingerprint.",
          "- Backtests ran on a cloud server that Binance's live API refuses (restricted location), so freqtrade got an "
          "offline market list: price/amount rounding is not modelled and the minimum order is assumed to be 5 USDT. "
          "On your own computer freqtrade loads Binance's real rules.",
          "- Slippage (0.05%) is an ESTIMATE. Orders fill at the next candle's open; stops fill at the stop price, which "
          "can be better than reality in a fast crash.",
          "- Hindsight: the coin list and the strategy ideas were picked in 2026, knowing how crypto went. A backtest "
          "is not a forecast, and none of this is a promise of profit.",
          "- Profits are in USDT; NT$/US$ moves and Taiwan taxes are not included.",
          "- Every trade is in results/<Strategy>/trades.csv (and trades_btc_eth_only.csv).", ""]
    path.write_text("\n".join(L))


if __name__ == "__main__":
    here = Path(__file__).resolve().parent.parent / "results"
    write_summary(json.loads((here / "summary.json").read_text()), here / "SUMMARY.md")
