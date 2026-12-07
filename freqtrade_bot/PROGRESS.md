# PROGRESS (freqtrade bot)

Read this first in every new session.

## Status (2026-12-08)

**STOPPED by your decision on 2026-12-08.** Nothing runs here. api.binance.com and data.binance.vision were removed
from the cloud environment's allowed hosts. On your computer: stop the bot with Ctrl+C; optionally delete the Telegram
bot in @BotFather and delete user_data/config-private.json (it holds the token and is never committed).

## Earlier status (2026-12-07)

- Paper trading only. `dry_run: true`, no API keys anywhere. Nothing is running: this cloud server is temporary,
  and Binance's live API refuses it (HTTP 451, "restricted location"). The bot runs on your own computer.
- Five strategies written and backtested on real Binance prices, 2018-01-01 .. 2026-12-06: `results/SUMMARY.md`.
- No look-ahead found by freqtrade's `lookahead-analysis` in any strategy (`results/lookahead_analysis.csv`).
- freqtrade's numbers checked independently against the raw candles (`results/verification.json`): all match.
- Settings sensitivity for the three trend strategies: `results/sensitivity.md`.

## Decisions

| Date | Decision | Reason |
|---|---|---|
| 2026-12-07 | Old rules dropped (5-test exam, 15% kill switch, MAX only, US stocks) | Your words: "forget about those rules, focus on this one" |
| 2026-12-07 | Freqtrade 2026.11 (latest stable), Binance spot | Free, open source, backtesting + paper trading + Telegram built in. MAX is not supported by freqtrade or its exchange library (ccxt 4.5.96) |
| 2026-12-07 | Pairs BTC, ETH, BNB, SOL, XRP against USDT | Large and liquid with long histories. Chosen with hindsight: see the BTC+ETH-only check |
| 2026-12-07 | 300 USDT paper wallet, at most 3 trades, equal shares, profits reinvested | About NT$10,000 (ESTIMATE ~32 NT$/US$) |
| 2026-12-07 | Cost 0.15% per fill in backtests | Binance's standard 0.10% spot fee + 0.05% slippage ESTIMATE |
| 2026-12-07 | Prices from Binance's public archive (data.binance.vision), SHA-256 checked; offline market list for backtests here | Binance's live API refuses this server; not worked around. On your computer freqtrade loads the real market list |
| 2026-12-07 | Worst drop reported from the daily wallet balance (freqtrade's "max relative drawdown") | freqtrade's default "max drawdown" is the largest drop in USDT, which hid a 62% drop as 29% for DailyTrend |
| 2026-12-07 | Network: api.binance.com and data.binance.vision allowed again | Needed for price data; the API itself still answers 451 from this server |

## Next (your choice)

- Paper trade a strategy on your computer (README: "Run it on your own computer").
- Telegram alerts: README section "Telegram alerts".
- Real money: not set up; see README "Real money".
