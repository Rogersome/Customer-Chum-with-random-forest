# Freqtrade paper bot (Binance spot)

[Freqtrade](https://github.com/freqtrade/freqtrade) is a free, open-source crypto trading bot.
This folder holds its setup, five strategies, and real-data backtests of all of them.

**Status: paper trading only.** `dry_run` is `true` in `user_data/config.json` and there are no API
keys anywhere. Nothing here can place a real order.

## What is in here

| Path | What |
|---|---|
| `user_data/config.json` | Bot settings: Binance spot, 5 pairs, 300 USDT paper wallet (about NT$10,000), at most 3 trades |
| `user_data/strategies/*.py` | The five strategies, each with its rules in plain English at the top |
| `results/SUMMARY.md` | Backtest results for every strategy next to buy-and-hold |
| `results/<Strategy>/trades.csv` | Every backtest trade: pair, entry/exit time and price, profit, exit reason |
| `results/verification.json` | Independent check of freqtrade's numbers against the raw prices |
| `tools/get_data.py` | Downloads real Binance candles from Binance's public archive (checksum-verified) |
| `tools/run_all.py` | Backtests every strategy and writes `results/` |
| `tools/verify.py` | Rebuilds the account value from the trades to check freqtrade's figures |
| `tools/offline.py` | Only for the cloud server these backtests ran on (Binance's live API refuses it). Not needed on your computer |

## Run it on your own computer (Windows, macOS or Linux)

Binance's live API works from Taiwan, so on your computer freqtrade runs normally.

1. Install Python 3.12 or newer, then in a terminal, inside this `freqtrade_bot` folder:
   ```
   pip install freqtrade
   ```
   (Or use Docker: see freqtrade's "Docker quickstart" page.)
2. Download prices (no account or key needed):
   ```
   freqtrade download-data --config user_data/config.json --userdir user_data --timeframes 1h 4h 1d --timerange 20180101-
   ```
3. Backtest one strategy yourself:
   ```
   freqtrade backtesting --config user_data/config.json --userdir user_data --strategy DailyTrend --fee 0.0015
   ```
4. Paper trade (fake money, real live prices, runs until you stop it with Ctrl+C):
   ```
   freqtrade trade --config user_data/config.json --userdir user_data --strategy DailyTrend
   ```
   Your computer has to stay on for the bot to run. For 24/7, use a small server in a country Binance serves.

## Telegram alerts (optional)

1. In Telegram, talk to `@BotFather`, send `/newbot`, and copy the token it gives you.
2. Send any message to your new bot, then find your chat id (for example with `@userinfobot`).
3. Put both in environment variables, never in a file you share or commit:
   ```
   FREQTRADE__TELEGRAM__ENABLED=true
   FREQTRADE__TELEGRAM__TOKEN=<your token>
   FREQTRADE__TELEGRAM__CHAT_ID=<your chat id>
   ```
   The bot then messages you on every trade, and `/status`, `/profit` and `/stop` work from your phone.

## Real money

Not set up, on purpose. If you ever decide to:

- Paper trade first, long enough to see the strategy lose as well as win (the backtests had drops of 30-60%).
- Create a Binance API key with **trading only, withdrawals OFF**, restricted to your own IP address.
- Pass the key as environment variables (`FREQTRADE__EXCHANGE__KEY`, `FREQTRADE__EXCHANGE__SECRET`), never in a file.
- Only then set `"dry_run": false`.
- Check that using Binance is allowed for you under Taiwan's rules, and how gains are taxed.

## Honest limits

- Backtests are history, not a forecast. Nothing here promises profit.
- The coin list and the strategy ideas were chosen in 2026, knowing how crypto went (hindsight). `results/SUMMARY.md`
  includes a BTC+ETH-only check that reduces this.
- Slippage (0.05% per fill) is an estimate. Stops fill at the stop price in a backtest, and can be worse in a fast crash.
