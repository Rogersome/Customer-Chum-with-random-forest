# C2 Dual momentum  (SPY, QQQ, BTC, ETH)

**Verdict: FAILED, so not traded** (0/5)

## Rules (the strategy file, word for word)

```
C2 Dual momentum (SPY, QQQ, BTC, ETH).

WHEN     First US trading day of each month, at the close.
RANK     Each asset by its total return over the last M months (M tuned: 3/6/9/12).
HOLD     The top K assets (K tuned: 1/2) in equal weights, but only those whose return
         beat cash (T-bills) over the same months. The rest stays in cash.
STOP     Trailing: highest close since entry - 3 x ATR(20). After a stop, the asset can
         come back only at the next monthly decision.
```

Tuned on training data only: {'M': [3, 6, 9, 12], 'K': [1, 2]}. Fixed: {'stop_atr': 3.0}.

## Results on unseen test months (2018-07-01 .. 2025-06-30), after costs

| | This strategy | Buy and hold the same assets |
|---|---|---|
| Total return | +2.4% | +761.3% |
| Per year | +0.3% | +36.0% |
| Sharpe (above cash) | -0.50 | 0.92 |
| Max drawdown | 15.2% | 56.4% |
| NT$10,000 became (USD returns, currency moves ignored) | NT$10,240 | NT$86,126 |

## The five tests

| Test | Result |
|---|---|
| 1 Walk-forward: profitable on unseen months, no 15% brake | fail |
| 2 Beats buy-and-hold in most periods (Sharpe AND drawdown) | fail |
| 3 Double costs + one day late: still profitable, no brake | fail |
| 4 Every setting -20%/+20%: profitable, 70%+ of the Sharpe | fail |
| 5 Beats 95% of 1,000 random versions | fail |

Why it failed: hit the 15% brake; beat buy-and-hold on Sharpe in 4/14 periods, on drawdown in 14/14 (needs 8+ in both); stress run hit the 15% brake; 8 of 8 setting changes broke it (e.g. M tuned value x0.8); beat only 8% of random versions (needs 95%).

## Each 6-month test period

| Period | Settings picked | Trades opened | Return | Sharpe | Max DD | B&H return | B&H Sharpe | B&H max DD |
|---|---|---|---|---|---|---|---|---|
| 2018-07-01 .. 2018-12-31 | {'M': 9, 'K': 1} | 5 | -11.3% | -1.71 | 14.6% | -32.6% | -1.84 | 47.5% |
| 2019-01-01 .. 2019-06-30 | {'M': 6, 'K': 1} | 1 | -0.5% | -0.83 | 2.7% | +82.5% | 3.26 | 10.1% |
| 2019-07-01 .. 2019-12-31 | {'M': 6, 'K': 1} | 0 | +0.8% | 0.00 | 0.0% | -19.4% | -1.22 | 27.2% |
| 2020-01-01 .. 2020-06-30 | {'M': 6, 'K': 1} | 0 | +0.3% | 0.00 | 0.0% | +29.0% | 1.16 | 43.4% |
| 2020-07-01 .. 2020-12-31 | {'M': 3, 'K': 1} | 0 | +0.0% | 0.00 | 0.0% | +111.0% | 4.44 | 16.7% |
| 2021-01-01 .. 2021-06-30 | {'M': 6, 'K': 1} | 0 | +0.0% | 0.00 | 0.0% | +61.8% | 2.06 | 26.1% |
| 2021-07-01 .. 2021-12-31 | {'M': 3, 'K': 2} | 0 | +0.0% | 0.00 | 0.0% | +31.7% | 1.63 | 15.5% |
| 2022-01-01 .. 2022-06-30 | {'M': 9, 'K': 2} | 0 | +0.3% | 0.00 | 0.0% | -45.5% | -2.46 | 48.2% |
| 2022-07-01 .. 2022-12-31 | {'M': 9, 'K': 2} | 0 | +1.6% | 0.00 | 0.0% | -2.8% | -0.02 | 27.6% |
| 2023-01-01 .. 2023-06-30 | {'M': 9, 'K': 2} | 0 | +2.4% | 0.00 | 0.0% | +49.6% | 2.89 | 11.3% |
| 2023-07-01 .. 2023-12-31 | {'M': 9, 'K': 2} | 0 | +2.6% | 0.00 | 0.0% | +19.3% | 1.55 | 12.0% |
| 2024-01-01 .. 2024-06-30 | {'M': 3, 'K': 2} | 0 | +2.6% | 0.00 | 0.0% | +33.6% | 1.90 | 14.0% |
| 2024-07-01 .. 2024-12-31 | {'M': 6, 'K': 2} | 0 | +2.3% | 0.00 | 0.0% | +16.1% | 0.94 | 16.7% |
| 2025-01-01 .. 2025-06-30 | {'M': 6, 'K': 2} | 0 | +2.1% | 0.00 | 0.0% | +1.9% | 0.18 | 31.8% |

Higher Sharpe than buy-and-hold in 4/14 periods; smaller drawdown in 14/14.

## Stress (double costs, every decision one day late)

Return +3.8%, Sharpe -0.49, max drawdown 15.2%, 15% brake hit: yes.

## Every setting moved 20% (one at a time, same tuned picks otherwise)

| Setting | Change | Return | Sharpe | Max DD | 15% brake hit | OK |
|---|---|---|---|---|---|---|
| M | tuned value x0.8 | +24.6% | 0.12 | 16.4% | YES | fail |
| M | tuned value x1.2 | +3.7% | -0.54 | 15.5% | YES | fail |
| K | tuned value x0.8 (whole number: unchanged) | +2.4% | -0.50 | 15.2% | YES | fail |
| K | tuned value x1.2 (whole number: unchanged) | +2.4% | -0.50 | 15.2% | YES | fail |
| stop_atr | 3 -> 2.4 | -0.4% | -0.55 | 17.4% | YES | fail |
| stop_atr | 3 -> 3.6 | +2.2% | -0.51 | 16.1% | YES | fail |
| stops.atr_days | 20 -> 16 | +1.9% | -0.51 | 15.6% | YES | fail |
| stops.atr_days | 20 -> 24 | +2.3% | -0.50 | 15.3% | YES | fail |

## Random test

Score (sum of size x trade return) -0.139; random median 0.029, random 95th percentile 0.243. Beat 7.5% of 1,000 random versions.

## Crashes

| Window | Strategy return | Strategy max DD | B&H return | B&H max DD |
|---|---|---|---|---|
| Covid crash (2020-02-01 .. 2020-04-30) | +0.1% | 0.0% | +0.7% | 43.4% |
| 2022 bear market (2022-01-01 .. 2022-12-31) | +1.9% | 0.0% | -47.0% | 49.7% |

## Trades

6 trades, 17% winners, held 10.7 days on average, in the market 3% of position-days / calendar days. 12 orders; costs paid about 98 (NT$ equivalent, ESTIMATE).

| Asset | Trades | Profit |
|---|---|---|
| BTC | 1 | -453 |
| QQQ | 4 | -427 |
| SPY | 1 | -462 |

| Exit reason | Trades | Profit |
|---|---|---|
| kill switch | 2 | -708 |
| stop | 4 | -635 |

## Kill switch (3 events)

- 2018-07-10: today's loss 6.1% reached the 3% limit (off until Taiwan midnight)
- 2018-11-12: today's loss 3.0% reached the 3% limit (off until Taiwan midnight)
- 2019-05-07: drawdown from peak 15.2% reached the 15% brake (off until manual restart)

## Files

- `trades.csv`: every trade (entry, exit, prices, costs, profit, exit reason)
- `orders.csv`: every order (date, side, quantity, price, cost rate, reason)
- `trades_stress.csv`: every trade of the stress run
- `equity.csv`: daily equity, strategy vs buy-and-hold vs stress
- `orders_buy_and_hold.csv`: the benchmark's orders
- `result.json`: all numbers above
