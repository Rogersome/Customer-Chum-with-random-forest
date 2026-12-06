# C5 Breakout  (SPY, QQQ, BTC, ETH)

**Verdict: FAILED, so not traded** (4/5)

## Rules (the strategy file, word for word)

```
C5 Breakout (SPY, QQQ, BTC, ETH).

WHEN     Every day at the close (stocks only change on US trading days).
BUY      An asset that closes above the highest close of the previous N days
         (N tuned: 20/55/100), if fewer than 3 positions are open.
SIZE     Each position aims for about 10% yearly volatility on its own:
         weight = 0.10 / the asset's 60-day volatility, capped at 1/3 of equity.
         Positions are not rebalanced while held.
SELL     When it closes below the lowest close of the previous N/2 days.
STOP     Trailing: highest close since entry - 3 x ATR(20).
```

Tuned on training data only: {'N': [20, 55, 100]}. Fixed: {'risk_vol': 0.1, 'cap': 0.3333333333333333, 'vol_days': 60, 'stop_atr': 3.0}.

## Results on unseen test months (2018-07-01 .. 2025-06-30), after costs

| | This strategy | Buy and hold the same assets |
|---|---|---|
| Total return | +234.3% | +761.3% |
| Per year | +18.8% | +36.0% |
| Sharpe (above cash) | 1.19 | 0.92 |
| Max drawdown | 14.7% | 56.4% |
| NT$10,000 became (USD returns, currency moves ignored) | NT$33,431 | NT$86,126 |

## The five tests

| Test | Result |
|---|---|
| 1 Walk-forward: profitable on unseen months, no 15% brake | PASS |
| 2 Beats buy-and-hold in most periods (Sharpe AND drawdown) | fail |
| 3 Double costs + one day late: still profitable, no brake | PASS |
| 4 Every setting -20%/+20%: profitable, 70%+ of the Sharpe | PASS |
| 5 Beats 95% of 1,000 random versions | PASS |

Why it failed: beat buy-and-hold on Sharpe in 6/14 periods, on drawdown in 14/14 (needs 8+ in both).

## Each 6-month test period

| Period | Settings picked | Trades opened | Return | Sharpe | Max DD | B&H return | B&H Sharpe | B&H max DD |
|---|---|---|---|---|---|---|---|---|
| 2018-07-01 .. 2018-12-31 | {'N': 20} | 11 | -1.9% | -0.84 | 5.7% | -32.6% | -1.84 | 47.5% |
| 2019-01-01 .. 2019-06-30 | {'N': 20} | 14 | +35.0% | 3.06 | 7.4% | +82.5% | 3.26 | 10.1% |
| 2019-07-01 .. 2019-12-31 | {'N': 20} | 10 | +3.8% | 0.98 | 3.5% | -19.4% | -1.22 | 27.2% |
| 2020-01-01 .. 2020-06-30 | {'N': 20} | 12 | +12.9% | 1.92 | 7.2% | +29.0% | 1.16 | 43.4% |
| 2020-07-01 .. 2020-12-31 | {'N': 20} | 16 | +33.2% | 2.89 | 9.0% | +111.0% | 4.44 | 16.7% |
| 2021-01-01 .. 2021-06-30 | {'N': 20} | 17 | +8.1% | 0.96 | 11.6% | +61.8% | 2.06 | 26.1% |
| 2021-07-01 .. 2021-12-31 | {'N': 55} | 10 | +0.1% | 0.07 | 6.0% | +31.7% | 1.63 | 15.5% |
| 2022-01-01 .. 2022-06-30 | {'N': 20} | 6 | -5.9% | -1.55 | 6.5% | -45.5% | -2.46 | 48.2% |
| 2022-07-01 .. 2022-12-31 | {'N': 55} | 4 | -1.9% | -1.38 | 4.4% | -2.8% | -0.02 | 27.6% |
| 2023-01-01 .. 2023-06-30 | {'N': 55} | 12 | +20.4% | 2.05 | 9.2% | +49.6% | 2.89 | 11.3% |
| 2023-07-01 .. 2023-12-31 | {'N': 55} | 7 | +16.7% | 2.05 | 3.3% | +19.3% | 1.55 | 12.0% |
| 2024-01-01 .. 2024-06-30 | {'N': 55} | 14 | -1.2% | -0.52 | 8.5% | +33.6% | 1.90 | 14.0% |
| 2024-07-01 .. 2024-12-31 | {'N': 55} | 6 | +14.4% | 1.72 | 4.0% | +16.1% | 0.94 | 16.7% |
| 2025-01-01 .. 2025-06-30 | {'N': 55} | 7 | +2.0% | 0.01 | 4.4% | +1.9% | 0.18 | 31.8% |

Higher Sharpe than buy-and-hold in 6/14 periods; smaller drawdown in 14/14.

## Stress (double costs, every decision one day late)

Return +227.1%, Sharpe 1.15, max drawdown 12.9%, 15% brake hit: no.

## Every setting moved 20% (one at a time, same tuned picks otherwise)

| Setting | Change | Return | Sharpe | Max DD | 15% brake hit | OK |
|---|---|---|---|---|---|---|
| N | tuned value x0.8 | +131.1% | 0.96 | 15.2% | YES | PASS |
| N | tuned value x1.2 | +227.4% | 1.17 | 12.4% | no | PASS |
| risk_vol | 0.1 -> 0.08 | +175.0% | 1.12 | 14.8% | no | PASS |
| risk_vol | 0.1 -> 0.12 | +166.3% | 1.00 | 15.2% | YES | PASS |
| cap | 0.333333 -> 0.266667 | +235.7% | 1.23 | 12.8% | no | PASS |
| cap | 0.333333 -> 0.4 | +129.4% | 0.95 | 15.2% | YES | PASS |
| vol_days | 60 -> 48 | +226.7% | 1.17 | 14.2% | no | PASS |
| vol_days | 60 -> 72 | +130.1% | 0.96 | 15.1% | YES | PASS |
| stop_atr | 3 -> 2.4 | +240.6% | 1.30 | 9.8% | no | PASS |
| stop_atr | 3 -> 3.6 | +128.8% | 0.93 | 15.4% | YES | PASS |
| stops.atr_days | 20 -> 16 | +233.1% | 1.20 | 14.3% | no | PASS |
| stops.atr_days | 20 -> 24 | +266.3% | 1.29 | 14.1% | no | PASS |

## Random test

Score (sum of size x trade return) 1.186; random median 0.642, random 95th percentile 1.147. Beat 96.0% of 1,000 random versions.

## Crashes

| Window | Strategy return | Strategy max DD | B&H return | B&H max DD |
|---|---|---|---|---|
| Covid crash (2020-02-01 .. 2020-04-30) | +7.6% | 7.2% | +0.7% | 43.4% |
| 2022 bear market (2022-01-01 .. 2022-12-31) | -7.7% | 8.4% | -47.0% | 49.7% |

## Trades

146 trades, 53% winners, held 24.2 days on average, in the market 138% of position-days / calendar days. 292 orders; costs paid about 1,780 (NT$ equivalent, ESTIMATE).

| Asset | Trades | Profit |
|---|---|---|
| BTC | 36 | +12,606 |
| ETH | 35 | +5,772 |
| QQQ | 36 | +975 |
| SPY | 39 | +1,604 |

| Exit reason | Trades | Profit |
|---|---|---|
| end of period | 2 | +864 |
| kill switch | 17 | +11,109 |
| stop | 79 | +10,779 |
| stop (gap) | 10 | +154 |
| strategy | 38 | -1,948 |

## Kill switch (10 events)

- 2019-05-17: today's loss 4.4% reached the 3% limit (off until Taiwan midnight)
- 2020-09-03: today's loss 3.5% reached the 3% limit (off until Taiwan midnight)
- 2020-11-26: today's loss 4.8% reached the 3% limit (off until Taiwan midnight)
- 2021-01-11: today's loss 6.8% reached the 3% limit (off until Taiwan midnight)
- 2021-02-22: today's loss 3.3% reached the 3% limit (off until Taiwan midnight)
- 2021-05-12: today's loss 3.6% reached the 3% limit (off until Taiwan midnight)
- 2023-01-30: today's loss 3.3% reached the 3% limit (off until Taiwan midnight)
- 2023-11-16: today's loss 3.0% reached the 3% limit (off until Taiwan midnight)
- 2024-03-05: today's loss 3.8% reached the 3% limit (off until Taiwan midnight)
- 2024-12-18: today's loss 3.4% reached the 3% limit (off until Taiwan midnight)

## Files

- `trades.csv`: every trade (entry, exit, prices, costs, profit, exit reason)
- `orders.csv`: every order (date, side, quantity, price, cost rate, reason)
- `trades_stress.csv`: every trade of the stress run
- `equity.csv`: daily equity, strategy vs buy-and-hold vs stress
- `orders_buy_and_hold.csv`: the benchmark's orders
- `result.json`: all numbers above
