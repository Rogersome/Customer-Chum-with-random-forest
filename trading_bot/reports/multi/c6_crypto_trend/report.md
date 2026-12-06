# C6 Crypto trend  (BTC, ETH)

**Verdict: FAILED, so not traded** (1/5)

## Rules (the strategy file, word for word)

```
C6 Crypto trend, volatility-targeted (BTC, ETH).

WHEN     Every Monday at the close (crypto trades every day).
HOLD     BTC and/or ETH when its close is above its L-day average (L tuned: 50/100/200),
         in equal weights.
SCALE    Shrink the mix so its expected yearly volatility (last 90 days) is at most 15%.
         Never more than 100% invested. The rest sits in cash (T-bills).
STOP     Trailing: highest close since entry - 3 x ATR(20).
```

Tuned on training data only: {'L': [50, 100, 200]}. Fixed: {'target_vol': 0.15, 'cov_days': 90, 'stop_atr': 3.0}.

## Results on unseen test months (2018-07-01 .. 2025-06-30), after costs

| | This strategy | Buy and hold the same assets |
|---|---|---|
| Total return | +58.0% | +1143.4% |
| Per year | +6.8% | +43.3% |
| Sharpe (above cash) | 0.50 | 0.84 |
| Max drawdown | 15.5% | 76.3% |
| NT$10,000 became (USD returns, currency moves ignored) | NT$15,802 | NT$124,338 |

## The five tests

| Test | Result |
|---|---|
| 1 Walk-forward: profitable on unseen months, no 15% brake | fail |
| 2 Beats buy-and-hold in most periods (Sharpe AND drawdown) | fail |
| 3 Double costs + one day late: still profitable, no brake | fail |
| 4 Every setting -20%/+20%: profitable, 70%+ of the Sharpe | PASS |
| 5 Beats 95% of 1,000 random versions | fail |

Why it failed: hit the 15% brake; beat buy-and-hold on Sharpe in 2/14 periods, on drawdown in 14/14 (needs 8+ in both); stress run hit the 15% brake; beat only 62% of random versions (needs 95%).

## Each 6-month test period

| Period | Settings picked | Trades opened | Return | Sharpe | Max DD | B&H return | B&H Sharpe | B&H max DD |
|---|---|---|---|---|---|---|---|---|
| 2018-07-01 .. 2018-12-31 | {'L': 50} | 4 | -3.9% | -1.39 | 7.8% | -57.2% | -1.78 | 73.4% |
| 2019-01-01 .. 2019-06-30 | {'L': 200} | 6 | +18.6% | 2.71 | 3.4% | +156.3% | 2.93 | 25.1% |
| 2019-07-01 .. 2019-12-31 | {'L': 100} | 5 | -4.3% | -1.45 | 7.0% | -44.0% | -1.44 | 53.1% |
| 2020-01-01 .. 2020-06-30 | {'L': 100} | 12 | +0.9% | 0.17 | 11.3% | +51.6% | 1.40 | 56.5% |
| 2020-07-01 .. 2020-12-31 | {'L': 100} | 8 | +26.2% | 3.17 | 5.9% | +231.7% | 4.28 | 23.6% |
| 2021-01-01 .. 2021-06-30 | {'L': 100} | 14 | +5.5% | 0.69 | 9.7% | +106.2% | 1.93 | 50.5% |
| 2021-07-01 .. 2021-12-31 | {'L': 100} | 10 | +2.1% | 0.41 | 9.6% | +47.9% | 1.47 | 27.8% |
| 2022-01-01 .. 2022-06-30 | {'L': 50} | 6 | -3.2% | -1.15 | 5.6% | -64.6% | -2.35 | 67.5% |
| 2022-07-01 .. 2022-12-31 | {'L': 50} | 7 | -3.1% | -1.31 | 6.3% | -1.9% | 0.25 | 39.6% |
| 2023-01-01 .. 2023-06-30 | {'L': 50} | 0 | +2.4% | 0.00 | 0.0% | +72.8% | 2.44 | 19.6% |
| 2023-07-01 .. 2023-12-31 | {'L': 50} | 0 | +2.6% | 0.00 | 0.0% | +28.5% | 1.37 | 21.4% |
| 2024-01-01 .. 2024-06-30 | {'L': 50} | 0 | +2.6% | 0.00 | 0.0% | +49.4% | 1.63 | 23.3% |
| 2024-07-01 .. 2024-12-31 | {'L': 200} | 0 | +2.3% | 0.00 | 0.0% | +21.2% | 0.88 | 29.1% |
| 2025-01-01 .. 2025-06-30 | {'L': 200} | 0 | +2.1% | 0.00 | 0.0% | -5.7% | 0.04 | 44.7% |

Higher Sharpe than buy-and-hold in 2/14 periods; smaller drawdown in 14/14.

## Stress (double costs, every decision one day late)

Return +65.5%, Sharpe 0.56, max drawdown 15.5%, 15% brake hit: yes.

## Every setting moved 20% (one at a time, same tuned picks otherwise)

| Setting | Change | Return | Sharpe | Max DD | 15% brake hit | OK |
|---|---|---|---|---|---|---|
| L | tuned value x0.8 | +118.0% | 0.83 | 15.6% | YES | PASS |
| L | tuned value x1.2 | +70.8% | 0.53 | 15.0% | YES | PASS |
| target_vol | 0.15 -> 0.12 | +61.4% | 0.51 | 14.1% | no | PASS |
| target_vol | 0.15 -> 0.18 | +74.3% | 0.57 | 15.4% | YES | PASS |
| cov_days | 90 -> 72 | +59.6% | 0.51 | 15.1% | YES | PASS |
| cov_days | 90 -> 108 | +83.3% | 0.62 | 15.1% | YES | PASS |
| stop_atr | 3 -> 2.4 | +75.0% | 0.69 | 15.3% | YES | PASS |
| stop_atr | 3 -> 3.6 | +81.9% | 0.70 | 16.1% | YES | PASS |
| stops.atr_days | 20 -> 16 | +55.9% | 0.47 | 15.6% | YES | PASS |
| stops.atr_days | 20 -> 24 | +66.9% | 0.58 | 15.4% | YES | PASS |

## Random test

Score (sum of size x trade return) 0.314; random median 0.247, random 95th percentile 0.604. Beat 61.6% of 1,000 random versions.

## Crashes

| Window | Strategy return | Strategy max DD | B&H return | B&H max DD |
|---|---|---|---|---|
| Covid crash (2020-02-01 .. 2020-04-30) | -3.0% | 11.3% | +5.1% | 56.5% |
| 2022 bear market (2022-01-01 .. 2022-12-31) | -6.2% | 7.5% | -65.2% | 68.3% |

## Trades

72 trades, 42% winners, held 18.8 days on average, in the market 53% of position-days / calendar days. 175 orders; costs paid about 624 (NT$ equivalent, ESTIMATE).

| Asset | Trades | Profit |
|---|---|---|
| BTC | 34 | +1,881 |
| ETH | 38 | +1,574 |

| Exit reason | Trades | Profit |
|---|---|---|
| kill switch | 3 | -595 |
| stop | 61 | +5,116 |
| stop (gap) | 1 | -184 |
| strategy | 7 | -881 |

## Kill switch (6 events)

- 2020-03-08: today's loss 3.0% reached the 3% limit (off until Taiwan midnight)
- 2020-03-12: today's loss 3.4% reached the 3% limit (off until Taiwan midnight)
- 2021-01-11: today's loss 4.2% reached the 3% limit (off until Taiwan midnight)
- 2021-01-21: today's loss 3.3% reached the 3% limit (off until Taiwan midnight)
- 2021-05-19: today's loss 4.8% reached the 3% limit (off until Taiwan midnight)
- 2022-11-08: drawdown from peak 15.5% reached the 15% brake (off until manual restart)

## Files

- `trades.csv`: every trade (entry, exit, prices, costs, profit, exit reason)
- `orders.csv`: every order (date, side, quantity, price, cost rate, reason)
- `trades_stress.csv`: every trade of the stress run
- `equity.csv`: daily equity, strategy vs buy-and-hold vs stress
- `orders_buy_and_hold.csv`: the benchmark's orders
- `result.json`: all numbers above
