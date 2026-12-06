# C1 Trend filter  (SPY, QQQ, BTC, ETH)

**Verdict: FAILED, so not traded** (0/5)

## Rules (the strategy file, word for word)

```
C1 Trend filter (SPY, QQQ, BTC, ETH).

WHEN     First US trading day of each week (usually Monday), at the close.
HOLD     Every asset whose close is above its L-day average (L tuned: 100/150/200/250;
         stocks count trading days, crypto counts calendar days).
         If more than 3 qualify, keep the 3 furthest above their average.
WEIGHTS  Inverse volatility over the last 60 days: calmer assets get more. Fully invested
         in the qualifiers; nothing qualifies -> all cash (T-bills).
STOP     Trailing: highest close since entry - 3 x ATR(20). After a stop, the asset can come
         back only at the next weekly decision.
```

Tuned on training data only: {'L': [100, 150, 200, 250]}. Fixed: {'vol_days': 60, 'stop_atr': 3.0}.

## Results on unseen test months (2018-07-01 .. 2025-06-30), after costs

| | This strategy | Buy and hold the same assets |
|---|---|---|
| Total return | +22.4% | +761.3% |
| Per year | +2.9% | +36.0% |
| Sharpe (above cash) | 0.10 | 0.92 |
| Max drawdown | 17.5% | 56.4% |
| NT$10,000 became (USD returns, currency moves ignored) | NT$12,245 | NT$86,126 |

## The five tests

| Test | Result |
|---|---|
| 1 Walk-forward: profitable on unseen months, no 15% brake | fail |
| 2 Beats buy-and-hold in most periods (Sharpe AND drawdown) | fail |
| 3 Double costs + one day late: still profitable, no brake | fail |
| 4 Every setting -20%/+20%: profitable, 70%+ of the Sharpe | fail |
| 5 Beats 95% of 1,000 random versions | fail |

Why it failed: hit the 15% brake; beat buy-and-hold on Sharpe in 4/14 periods, on drawdown in 13/14 (needs 8+ in both); stress run hit the 15% brake; 1 of 8 setting changes broke it (e.g. L tuned value x1.2); beat only 24% of random versions (needs 95%).

## Each 6-month test period

| Period | Settings picked | Trades opened | Return | Sharpe | Max DD | B&H return | B&H Sharpe | B&H max DD |
|---|---|---|---|---|---|---|---|---|
| 2018-07-01 .. 2018-12-31 | {'L': 100} | 9 | +0.6% | -0.08 | 5.2% | -32.6% | -1.84 | 47.5% |
| 2019-01-01 .. 2019-06-30 | {'L': 200} | 16 | +12.1% | 1.23 | 13.6% | +82.5% | 3.26 | 10.1% |
| 2019-07-01 .. 2019-12-31 | {'L': 150} | 18 | +0.4% | 0.01 | 12.8% | -19.4% | -1.22 | 27.2% |
| 2020-01-01 .. 2020-06-30 | {'L': 150} | 8 | -5.8% | -0.77 | 17.5% | +29.0% | 1.16 | 43.4% |
| 2020-07-01 .. 2020-12-31 | {'L': 100} | 0 | +0.0% | 0.00 | 0.0% | +111.0% | 4.44 | 16.7% |
| 2021-01-01 .. 2021-06-30 | {'L': 100} | 0 | +0.0% | 0.00 | 0.0% | +61.8% | 2.06 | 26.1% |
| 2021-07-01 .. 2021-12-31 | {'L': 100} | 0 | +0.0% | 0.00 | 0.0% | +31.7% | 1.63 | 15.5% |
| 2022-01-01 .. 2022-06-30 | {'L': 150} | 0 | +0.3% | 0.00 | 0.0% | -45.5% | -2.46 | 48.2% |
| 2022-07-01 .. 2022-12-31 | {'L': 150} | 0 | +1.6% | 0.00 | 0.0% | -2.8% | -0.02 | 27.6% |
| 2023-01-01 .. 2023-06-30 | {'L': 100} | 0 | +2.4% | 0.00 | 0.0% | +49.6% | 2.89 | 11.3% |
| 2023-07-01 .. 2023-12-31 | {'L': 250} | 0 | +2.6% | 0.00 | 0.0% | +19.3% | 1.55 | 12.0% |
| 2024-01-01 .. 2024-06-30 | {'L': 100} | 0 | +2.6% | 0.00 | 0.0% | +33.6% | 1.90 | 14.0% |
| 2024-07-01 .. 2024-12-31 | {'L': 100} | 0 | +2.3% | 0.00 | 0.0% | +16.1% | 0.94 | 16.7% |
| 2025-01-01 .. 2025-06-30 | {'L': 200} | 0 | +2.1% | 0.00 | 0.0% | +1.9% | 0.18 | 31.8% |

Higher Sharpe than buy-and-hold in 4/14 periods; smaller drawdown in 13/14.

## Stress (double costs, every decision one day late)

Return +28.7%, Sharpe 0.19, max drawdown 18.7%, 15% brake hit: yes.

## Every setting moved 20% (one at a time, same tuned picks otherwise)

| Setting | Change | Return | Sharpe | Max DD | 15% brake hit | OK |
|---|---|---|---|---|---|---|
| L | tuned value x0.8 | +32.9% | 0.30 | 15.6% | YES | PASS |
| L | tuned value x1.2 | +18.4% | 0.03 | 15.5% | YES | fail |
| vol_days | 60 -> 48 | +21.4% | 0.08 | 17.6% | YES | PASS |
| vol_days | 60 -> 72 | +23.0% | 0.11 | 17.6% | YES | PASS |
| stop_atr | 3 -> 2.4 | +25.9% | 0.15 | 15.1% | YES | PASS |
| stop_atr | 3 -> 3.6 | +29.7% | 0.21 | 16.0% | YES | PASS |
| stops.atr_days | 20 -> 16 | +20.7% | 0.07 | 17.5% | YES | PASS |
| stops.atr_days | 20 -> 24 | +24.4% | 0.13 | 18.3% | YES | PASS |

## Random test

Score (sum of size x trade return) 0.088; random median 0.207, random 95th percentile 0.485. Beat 24.1% of 1,000 random versions.

## Crashes

| Window | Strategy return | Strategy max DD | B&H return | B&H max DD |
|---|---|---|---|---|
| Covid crash (2020-02-01 .. 2020-04-30) | -6.9% | 17.5% | +0.7% | 43.4% |
| 2022 bear market (2022-01-01 .. 2022-12-31) | +1.9% | 0.0% | -47.0% | 49.7% |

## Trades

51 trades, 45% winners, held 19.7 days on average, in the market 39% of position-days / calendar days. 148 orders; costs paid about 397 (NT$ equivalent, ESTIMATE).

| Asset | Trades | Profit |
|---|---|---|
| BTC | 12 | +143 |
| ETH | 10 | -133 |
| QQQ | 17 | -123 |
| SPY | 12 | +659 |

| Exit reason | Trades | Profit |
|---|---|---|
| kill switch | 11 | -996 |
| stop | 29 | +213 |
| stop (gap) | 7 | +1,159 |
| strategy | 4 | +171 |

## Kill switch (7 events)

- 2019-05-17: today's loss 3.1% reached the 3% limit (off until Taiwan midnight)
- 2019-06-04: today's loss 5.5% reached the 3% limit (off until Taiwan midnight)
- 2019-06-27: today's loss 3.8% reached the 3% limit (off until Taiwan midnight)
- 2019-07-16: today's loss 3.6% reached the 3% limit (off until Taiwan midnight)
- 2020-02-24: today's loss 3.5% reached the 3% limit (off until Taiwan midnight)
- 2020-03-08: today's loss 4.8% reached the 3% limit (off until Taiwan midnight)
- 2020-03-09: drawdown from peak 17.5% reached the 15% brake; today's loss 4.3% reached the 3% limit (off until Taiwan midnight, manual restart)

## Files

- `trades.csv`: every trade (entry, exit, prices, costs, profit, exit reason)
- `orders.csv`: every order (date, side, quantity, price, cost rate, reason)
- `trades_stress.csv`: every trade of the stress run
- `equity.csv`: daily equity, strategy vs buy-and-hold vs stress
- `orders_buy_and_hold.csv`: the benchmark's orders
- `result.json`: all numbers above
