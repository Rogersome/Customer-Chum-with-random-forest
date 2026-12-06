# C3 Trend + volatility target  (SPY, QQQ, BTC, ETH)

**Verdict: FAILED, so not traded** (2/5)

## Rules (the strategy file, word for word)

```
C3 Trend filter + volatility target (SPY, QQQ, BTC, ETH).

WHEN     First US trading day of each week, at the close.
HOLD     Exactly as C1 (assets above their L-day average, best 3, inverse-volatility weights).
SCALE    Then shrink the whole portfolio so its expected yearly volatility (from the last
         90 days) is at most T (tuned: 8%/10%/12%). Never more than 100% invested, never
         borrowed. The rest sits in cash (T-bills).
STOP     Trailing: highest close since entry - 3 x ATR(20).
```

Tuned on training data only: {'L': [100, 150, 200, 250], 'T': [0.08, 0.1, 0.12]}. Fixed: {'vol_days': 60, 'cov_days': 90, 'stop_atr': 3.0}.

## Results on unseen test months (2018-07-01 .. 2025-06-30), after costs

| | This strategy | Buy and hold the same assets |
|---|---|---|
| Total return | +68.7% | +761.3% |
| Per year | +7.8% | +36.0% |
| Sharpe (above cash) | 0.67 | 0.92 |
| Max drawdown | 10.8% | 56.4% |
| NT$10,000 became (USD returns, currency moves ignored) | NT$16,871 | NT$86,126 |

## The five tests

| Test | Result |
|---|---|
| 1 Walk-forward: profitable on unseen months, no 15% brake | PASS |
| 2 Beats buy-and-hold in most periods (Sharpe AND drawdown) | fail |
| 3 Double costs + one day late: still profitable, no brake | fail |
| 4 Every setting -20%/+20%: profitable, 70%+ of the Sharpe | PASS |
| 5 Beats 95% of 1,000 random versions | fail |

Why it failed: beat buy-and-hold on Sharpe in 2/14 periods, on drawdown in 14/14 (needs 8+ in both); stress run hit the 15% brake; beat only 24% of random versions (needs 95%).

## Each 6-month test period

| Period | Settings picked | Trades opened | Return | Sharpe | Max DD | B&H return | B&H Sharpe | B&H max DD |
|---|---|---|---|---|---|---|---|---|
| 2018-07-01 .. 2018-12-31 | {'L': 200, 'T': 0.08} | 11 | -3.8% | -1.32 | 8.1% | -32.6% | -1.84 | 47.5% |
| 2019-01-01 .. 2019-06-30 | {'L': 200, 'T': 0.08} | 14 | +8.4% | 1.98 | 3.1% | +82.5% | 3.26 | 10.1% |
| 2019-07-01 .. 2019-12-31 | {'L': 100, 'T': 0.08} | 15 | +1.3% | 0.18 | 6.0% | -19.4% | -1.22 | 27.2% |
| 2020-01-01 .. 2020-06-30 | {'L': 100, 'T': 0.08} | 17 | -1.2% | -0.33 | 10.8% | +29.0% | 1.16 | 43.4% |
| 2020-07-01 .. 2020-12-31 | {'L': 100, 'T': 0.08} | 15 | +14.1% | 3.43 | 3.5% | +111.0% | 4.44 | 16.7% |
| 2021-01-01 .. 2021-06-30 | {'L': 100, 'T': 0.1} | 19 | +7.7% | 1.45 | 5.1% | +61.8% | 2.06 | 26.1% |
| 2021-07-01 .. 2021-12-31 | {'L': 100, 'T': 0.1} | 20 | +5.4% | 1.11 | 6.5% | +31.7% | 1.63 | 15.5% |
| 2022-01-01 .. 2022-06-30 | {'L': 100, 'T': 0.08} | 5 | -4.8% | -2.89 | 5.4% | -45.5% | -2.46 | 48.2% |
| 2022-07-01 .. 2022-12-31 | {'L': 100, 'T': 0.08} | 8 | -1.1% | -1.30 | 3.0% | -2.8% | -0.02 | 27.6% |
| 2023-01-01 .. 2023-06-30 | {'L': 100, 'T': 0.08} | 17 | +10.5% | 2.37 | 2.5% | +49.6% | 2.89 | 11.3% |
| 2023-07-01 .. 2023-12-31 | {'L': 100, 'T': 0.08} | 11 | +6.8% | 1.07 | 3.7% | +19.3% | 1.55 | 12.0% |
| 2024-01-01 .. 2024-06-30 | {'L': 100, 'T': 0.08} | 20 | +6.3% | 0.86 | 5.8% | +33.6% | 1.90 | 14.0% |
| 2024-07-01 .. 2024-12-31 | {'L': 100, 'T': 0.12} | 20 | +5.4% | 0.54 | 8.5% | +16.1% | 0.94 | 16.7% |
| 2025-01-01 .. 2025-06-30 | {'L': 100, 'T': 0.12} | 11 | +0.3% | -0.46 | 3.9% | +1.9% | 0.18 | 31.8% |

Higher Sharpe than buy-and-hold in 2/14 periods; smaller drawdown in 14/14.

## Stress (double costs, every decision one day late)

Return +32.0%, Sharpe 0.28, max drawdown 15.5%, 15% brake hit: yes.

## Every setting moved 20% (one at a time, same tuned picks otherwise)

| Setting | Change | Return | Sharpe | Max DD | 15% brake hit | OK |
|---|---|---|---|---|---|---|
| L | tuned value x0.8 | +66.1% | 0.64 | 11.0% | no | PASS |
| L | tuned value x1.2 | +61.8% | 0.59 | 11.0% | no | PASS |
| T | tuned value x0.8 | +61.5% | 0.72 | 9.0% | no | PASS |
| T | tuned value x1.2 | +82.2% | 0.70 | 12.8% | no | PASS |
| vol_days | 60 -> 48 | +73.6% | 0.73 | 10.9% | no | PASS |
| vol_days | 60 -> 72 | +71.6% | 0.70 | 11.1% | no | PASS |
| cov_days | 90 -> 72 | +76.7% | 0.74 | 10.9% | no | PASS |
| cov_days | 90 -> 108 | +68.8% | 0.68 | 11.3% | no | PASS |
| stop_atr | 3 -> 2.4 | +81.2% | 0.82 | 12.0% | no | PASS |
| stop_atr | 3 -> 3.6 | +80.9% | 0.78 | 11.1% | no | PASS |
| stops.atr_days | 20 -> 16 | +63.7% | 0.61 | 11.5% | no | PASS |
| stops.atr_days | 20 -> 24 | +74.2% | 0.73 | 11.5% | no | PASS |

## Random test

Score (sum of size x trade return) 0.346; random median 0.506, random 95th percentile 0.830. Beat 23.7% of 1,000 random versions.

## Crashes

| Window | Strategy return | Strategy max DD | B&H return | B&H max DD |
|---|---|---|---|---|
| Covid crash (2020-02-01 .. 2020-04-30) | -3.9% | 10.8% | +0.7% | 43.4% |
| 2022 bear market (2022-01-01 .. 2022-12-31) | -5.8% | 6.5% | -47.0% | 49.7% |

## Trades

203 trades, 48% winners, held 23.4 days on average, in the market 186% of position-days / calendar days. 546 orders; costs paid about 896 (NT$ equivalent, ESTIMATE).

| Asset | Trades | Profit |
|---|---|---|
| BTC | 50 | +2,588 |
| ETH | 56 | +477 |
| QQQ | 51 | +481 |
| SPY | 46 | +1,808 |

| Exit reason | Trades | Profit |
|---|---|---|
| end of period | 3 | +199 |
| kill switch | 1 | +82 |
| stop | 152 | +4,020 |
| stop (gap) | 15 | +191 |
| strategy | 32 | +863 |

## Kill switch (2 events)

- 2021-01-11: today's loss 3.1% reached the 3% limit (off until Taiwan midnight)
- 2024-08-02: 3 losing trades in a row today (off until Taiwan midnight)

## Files

- `trades.csv`: every trade (entry, exit, prices, costs, profit, exit reason)
- `orders.csv`: every order (date, side, quantity, price, cost rate, reason)
- `trades_stress.csv`: every trade of the stress run
- `equity.csv`: daily equity, strategy vs buy-and-hold vs stress
- `orders_buy_and_hold.csv`: the benchmark's orders
- `result.json`: all numbers above
