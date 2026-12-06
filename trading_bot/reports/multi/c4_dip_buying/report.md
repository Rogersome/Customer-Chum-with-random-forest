# C4 Dip buying  (SPY, QQQ)

**Verdict: FAILED, so not traded** (2/5)

## Rules (the strategy file, word for word)

```
C4 Short-term dip buying (SPY, QQQ).

WHEN     Every US trading day, at the close.
BUY      A fund whose 2-day RSI is below X (tuned: 5/10/15), meaning two sharp down days,
         while its close is above its 200-day average (only dips inside an uptrend).
         Half of equity per fund, so at most 2 positions.
SELL     When the close is back above the 5-day average, or after 10 trading days held.
STOP     Trailing: highest close since entry - 3 x ATR(20).
```

Tuned on training data only: {'X': [5, 10, 15]}. Fixed: {'trend': 200, 'exit_sma': 5, 'max_days': 10, 'rsi_days': 2, 'stop_atr': 3.0}.

## Results on unseen test months (2018-07-01 .. 2025-06-30), after costs

| | This strategy | Buy and hold the same assets |
|---|---|---|
| Total return | +37.0% | +196.0% |
| Per year | +4.6% | +16.8% |
| Sharpe (above cash) | 0.44 | 0.70 |
| Max drawdown | 6.8% | 30.7% |
| NT$10,000 became (USD returns, currency moves ignored) | NT$13,703 | NT$29,597 |

## The five tests

| Test | Result |
|---|---|
| 1 Walk-forward: profitable on unseen months, no 15% brake | PASS |
| 2 Beats buy-and-hold in most periods (Sharpe AND drawdown) | fail |
| 3 Double costs + one day late: still profitable, no brake | PASS |
| 4 Every setting -20%/+20%: profitable, 70%+ of the Sharpe | fail |
| 5 Beats 95% of 1,000 random versions | fail |

Why it failed: beat buy-and-hold on Sharpe in 5/14 periods, on drawdown in 14/14 (needs 8+ in both); 2 of 14 setting changes broke it (e.g. exit_sma 5 -> 4); beat only 88% of random versions (needs 95%).

## Each 6-month test period

| Period | Settings picked | Trades opened | Return | Sharpe | Max DD | B&H return | B&H Sharpe | B&H max DD |
|---|---|---|---|---|---|---|---|---|
| 2018-07-01 .. 2018-12-31 | {'X': 15} | 11 | +1.4% | 0.13 | 4.6% | -7.6% | -0.75 | 20.8% |
| 2019-01-01 .. 2019-06-30 | {'X': 15} | 11 | -3.3% | -1.32 | 6.8% | +19.8% | 2.43 | 8.8% |
| 2019-07-01 .. 2019-12-31 | {'X': 5} | 5 | +3.8% | 1.14 | 2.1% | +12.5% | 1.67 | 6.7% |
| 2020-01-01 .. 2020-06-30 | {'X': 15} | 10 | +2.8% | 0.69 | 5.6% | +6.7% | 0.51 | 30.7% |
| 2020-07-01 .. 2020-12-31 | {'X': 15} | 12 | +3.4% | 0.86 | 4.1% | +24.6% | 2.32 | 11.1% |
| 2021-01-01 .. 2021-06-30 | {'X': 5} | 6 | +3.9% | 1.59 | 1.9% | +14.2% | 1.71 | 6.9% |
| 2021-07-01 .. 2021-12-31 | {'X': 5} | 7 | +2.4% | 1.25 | 1.4% | +12.1% | 1.72 | 6.3% |
| 2022-01-01 .. 2022-06-30 | {'X': 5} | 3 | +0.9% | 0.46 | 2.0% | -24.7% | -1.82 | 27.8% |
| 2022-07-01 .. 2022-12-31 | {'X': 5} | 0 | +1.6% | 0.00 | 0.0% | -1.2% | -0.08 | 19.0% |
| 2023-01-01 .. 2023-06-30 | {'X': 5} | 3 | +3.9% | 0.81 | 0.7% | +27.5% | 2.74 | 7.4% |
| 2023-07-01 .. 2023-12-31 | {'X': 5} | 6 | +2.8% | 0.09 | 1.9% | +9.7% | 1.05 | 9.9% |
| 2024-01-01 .. 2024-06-30 | {'X': 5} | 4 | +3.6% | 0.52 | 1.6% | +16.3% | 2.04 | 6.1% |
| 2024-07-01 .. 2024-12-31 | {'X': 5} | 7 | +6.1% | 2.40 | 0.9% | +7.7% | 0.68 | 10.7% |
| 2025-01-01 .. 2025-06-30 | {'X': 5} | 3 | -1.0% | -1.47 | 3.2% | +7.1% | 0.49 | 20.8% |

Higher Sharpe than buy-and-hold in 5/14 periods; smaller drawdown in 14/14.

## Stress (double costs, every decision one day late)

Return +34.3%, Sharpe 0.36, max drawdown 8.4%, 15% brake hit: no.

## Every setting moved 20% (one at a time, same tuned picks otherwise)

| Setting | Change | Return | Sharpe | Max DD | 15% brake hit | OK |
|---|---|---|---|---|---|---|
| X | tuned value x0.8 | +35.7% | 0.42 | 6.9% | no | PASS |
| X | tuned value x1.2 | +36.7% | 0.39 | 7.4% | no | PASS |
| trend | 200 -> 160 | +35.8% | 0.42 | 6.8% | no | PASS |
| trend | 200 -> 240 | +32.8% | 0.34 | 6.8% | no | PASS |
| exit_sma | 5 -> 4 | +28.6% | 0.27 | 6.7% | no | fail |
| exit_sma | 5 -> 6 | +27.5% | 0.22 | 7.3% | no | fail |
| max_days | 10 -> 8 | +37.0% | 0.44 | 6.8% | no | PASS |
| max_days | 10 -> 12 | +37.0% | 0.44 | 6.8% | no | PASS |
| rsi_days | 2 -> 2 (whole number: unchanged) | +37.0% | 0.44 | 6.8% | no | PASS |
| rsi_days | 2 -> 2 (whole number: unchanged) | +37.0% | 0.44 | 6.8% | no | PASS |
| stop_atr | 3 -> 2.4 | +37.9% | 0.47 | 5.8% | no | PASS |
| stop_atr | 3 -> 3.6 | +36.4% | 0.41 | 8.0% | no | PASS |
| stops.atr_days | 20 -> 16 | +37.5% | 0.45 | 6.5% | no | PASS |
| stops.atr_days | 20 -> 24 | +37.4% | 0.45 | 6.4% | no | PASS |

## Random test

Score (sum of size x trade return) 0.163; random median 0.046, random 95th percentile 0.196. Beat 88.5% of 1,000 random versions.

## Crashes

| Window | Strategy return | Strategy max DD | B&H return | B&H max DD |
|---|---|---|---|---|
| Covid crash (2020-02-01 .. 2020-04-30) | +0.3% | 5.6% | -4.5% | 30.7% |
| 2022 bear market (2022-01-01 .. 2022-12-31) | +2.6% | 2.0% | -25.6% | 29.6% |

## Trades

88 trades, 67% winners, held 4.1 days on average, in the market 14% of position-days / calendar days. 176 orders; costs paid about 489 (NT$ equivalent, ESTIMATE).

| Asset | Trades | Profit |
|---|---|---|
| QQQ | 41 | +1,147 |
| SPY | 47 | +607 |

| Exit reason | Trades | Profit |
|---|---|---|
| kill switch | 2 | -386 |
| stop | 10 | -2,012 |
| stop (gap) | 1 | -276 |
| strategy | 75 | +4,429 |

## Kill switch (1 events)

- 2020-10-28: today's loss 3.7% reached the 3% limit (off until Taiwan midnight)

## Files

- `trades.csv`: every trade (entry, exit, prices, costs, profit, exit reason)
- `orders.csv`: every order (date, side, quantity, price, cost rate, reason)
- `trades_stress.csv`: every trade of the stress run
- `equity.csv`: daily equity, strategy vs buy-and-hold vs stress
- `orders_buy_and_hold.csv`: the benchmark's orders
- `result.json`: all numbers above
