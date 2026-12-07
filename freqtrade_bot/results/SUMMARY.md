# Freqtrade backtests on real Binance prices

Period 2018-01-01 .. 2026-12-06. Pairs: BTC/USDT, ETH/USDT, BNB/USDT, SOL/USDT, XRP/USDT. Start: 300 USDT (about NT$10,000, ESTIMATE). At most 3 trades open, equal shares, profits reinvested. Cost per buy or sell: 0.15% (Binance fee 0.10% + 0.05% slippage ESTIMATE).

## All five strategies, same data, same costs

| Strategy | Candles | Trades | Total profit | Per year | Worst drop | Sharpe | Win rate | Avg hold | 300 USDT became |
|---|---|---|---|---|---|---|---|---|---|
| [DailyTrend](../user_data/strategies/DailyTrend.py) | 1d | 315 | +6053.4% | +58.6% | 61.6% | 1.19 | 23.5% | 16 days, 21:57:00 | 18,460 USDT |
| [DonchianBreakout](../user_data/strategies/DonchianBreakout.py) | 4h | 1191 | +1359.0% | +35.0% | 55.6% | 0.93 | 37.3% | 2 days, 16:16:00 | 4,377 USDT |
| [EmaCross](../user_data/strategies/EmaCross.py) | 4h | 393 | +10856.5% | +69.2% | 58.2% | 1.37 | 33.3% | 9 days, 14:41:00 | 32,869 USDT |
| [RsiDip](../user_data/strategies/RsiDip.py) | 1h | 245 | -18.3% | -2.2% | 29.7% | -0.26 | 62.9% | 1 day, 3:42:00 | 245 USDT |
| [BollingerReversion](../user_data/strategies/BollingerReversion.py) | 1h | 980 | -95.9% | -30.0% | 96.6% | -1.47 | 51.5% | 12:23:00 | 12 USDT |
| Buy and hold all 5 (equal weights, monthly rebalance) | 1d | - | +1214.0% | | 80.3% | 0.77 | | | 3,942 USDT |
| Buy and hold BTC only | 1d | - | +247.0% | | 81.2% | | | | 1,041 USDT |

Worst drop = the largest fall of the account from a high, measured on the daily balance with open trades valued at market (freqtrade's 'max relative drawdown'). Sharpe uses the daily balance.

## Two halves: does it hold up?

| Strategy | 2018-2022 profit | worst drop | 2023-now profit | worst drop |
|---|---|---|---|---|
| DailyTrend | +1119.4% | 61.5% | +404.6% | 39.5% |
| DonchianBreakout | +731.8% | 52.3% | +76.0% | 36.7% |
| EmaCross | +2545.2% | 47.7% | +369.8% | 39.4% |
| RsiDip | -15.5% | 20.9% | -3.3% | 23.2% |
| BollingerReversion | -95.9% | 96.6% | -93.9% | 94.4% |
| Buy and hold all 5 | +267.0% | 80.3% | +258.0% | 67.4% |

## Hindsight check: only BTC and ETH

SOL, BNB and XRP are in the list because they are big today. In 2018 nobody knew which coins would survive, so their past gains flatter any strategy. BTC and ETH were already the two largest coins in 2018.

| Strategy | Trades | Total profit | Worst drop | Sharpe |
|---|---|---|---|---|
| DailyTrend | 167 | +1205.0% | 44.0% | 1.05 |
| DonchianBreakout | 622 | +294.5% | 20.3% | 0.84 |
| EmaCross | 191 | +343.8% | 33.5% | 0.81 |
| RsiDip | 133 | -20.1% | 24.3% | -0.48 |
| BollingerReversion | 1212 | -95.8% | 96.2% | -1.68 |
| Buy and hold BTC+ETH (equal, monthly rebalance) | - | +121.8% | 86.9% | 0.49 |

## Profit by pair (USDT, whole period)

| Strategy | BTC/USDT | ETH/USDT | BNB/USDT | SOL/USDT | XRP/USDT |
|---|---|---|---|---|---|
| DailyTrend | +5,764 | +5,120 | +1,071 | +9,450 | -3,245 |
| DonchianBreakout | +1,314 | +50 | +1,374 | +801 | +539 |
| EmaCross | +3,594 | -3,121 | +2,275 | +13,989 | +15,832 |
| RsiDip | -27 | -31 | +8 | -4 | -1 |
| BollingerReversion | -68 | -129 | -49 | +0 | -42 |

## Profit by year (USDT, closed trades)

| Strategy | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|
| DailyTrend | -105 | +187 | +422 | +5,372 | -2,517 | +1,774 | +10,313 | +1,771 | +944 |
| DonchianBreakout | +114 | +241 | +726 | +1,627 | -512 | +883 | +2,079 | +511 | -1,591 |
| EmaCross | -55 | +229 | +804 | +8,860 | -2,202 | +3,625 | +27,659 | -6,316 | -34 |
| RsiDip | -5 | +2 | -3 | -4 | -38 | +25 | -31 | -2 | -1 |
| BollingerReversion | -257 | -24 | -7 | +0 | +0 | +0 | +0 | +0 | +0 |

## Look-ahead check (freqtrade lookahead-analysis)

| Strategy | Uses future data? |
|---|---|
| DailyTrend | No (0 of 20 signals changed) |
| DonchianBreakout | No (0 of 20 signals changed) |
| EmaCross | No (0 of 20 signals changed) |
| RsiDip | No (0 of 20 signals changed) |
| BollingerReversion | No (0 of 20 signals changed) |

## Independent check of freqtrade's numbers (tools/verify.py)

| Strategy | Trades | Entry prices not matching the candle | Exit prices outside the candle | Final balance from trades / freqtrade | Worst drop rebuilt / freqtrade |
|---|---|---|---|---|---|
| DailyTrend | 315 | 0 | 0 | 18,460.18 / 18,460.18 | 61.7% / 61.6% |
| DonchianBreakout | 1191 | 0 | 0 | 4,377.11 / 4,377.11 | 54.8% / 55.6% |
| EmaCross | 393 | 0 | 0 | 32,869.47 / 32,869.47 | 57.3% / 58.2% |
| RsiDip | 245 | 0 | 0 | 245.03 / 245.03 | 29.0% / 29.7% |
| BollingerReversion | 980 | 0 | 0 | 12.36 / 12.36 | 96.6% / 96.6% |

## Settings moved 20% and 40%

See [sensitivity.md](sensitivity.md): each setting of the three trend strategies moved down and up, one at a time.

## Read before trusting these numbers

- Real Binance candles from Binance's public archive, each file checked against Binance's SHA-256 fingerprint.
- Backtests ran on a cloud server that Binance's live API refuses (restricted location), so freqtrade got an offline market list: price/amount rounding is not modelled and the minimum order is assumed to be 5 USDT. On your own computer freqtrade loads Binance's real rules.
- Slippage (0.05%) is an ESTIMATE. Orders fill at the next candle's open; stops fill at the stop price, which can be better than reality in a fast crash.
- Hindsight: the coin list and the strategy ideas were picked in 2026, knowing how crypto went. A backtest is not a forecast, and none of this is a promise of profit.
- Profits are in USDT; NT$/US$ moves and Taiwan taxes are not included.
- Every trade is in results/<Strategy>/trades.csv (and trades_btc_eth_only.csv).
