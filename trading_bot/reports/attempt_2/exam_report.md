# Exam report: attempt 2 of at most 3

Run at 2026-12-05T19:26:35+00:00 UTC. Data: Binance public archive data.binance.vision, BTCUSDT 4h, SHA-256 verified; 20381 bars (2017-08-17 to 2026-12-05), 17 missing bars treated as stale data.
Costs: entries wait in the order book and pay the maker fee 0.08%, and only fill if price trades 0.05% through them; every exit pays the taker fee 0.16% + slippage 0.10% (ESTIMATE). Fees are MAX's starter level.
Only unseen test months count. Settings were tuned on the 18 months before each test period.

## Verdict: FAILED: the bot REFUSES TO TRADE this strategy. Nothing below is a reason to override that.

| # | Test | Result | |
|---|---|---|---|
| 1 | Walk-forward: profitable over 7.4 years of unseen months, no 15% brake | +51.2% total, Sharpe 0.60, brake hit: yes | FAIL |
| 2 | Beat buy-and-hold in most of 15 test periods | higher Sharpe in 5/15, smaller drawdown in 15/15 (both in 5/15) | FAIL |
| 3 | Double fees + every signal 1 bar late | +23.1% total, Sharpe 0.35, brake hit: yes | FAIL |
| 4 | Every setting moved 20% each way (36 versions) | 36/36 stayed profitable with 70%+ of the Sharpe | PASS |
| 5 | Beat 1,000 random strategies (same trades, holding times, sizes) | beat 97.4% of them (needs 95%) | PASS |

## Strategy next to buy-and-hold (all unseen test months, after costs)

| | Strategy | Buy-and-hold BTC |
|---|---|---|
| Total return | +51.2% | +317.0% |
| Per year | +5.7% | +21.2% |
| Sharpe | 0.60 | 0.62 |
| Worst drop from a peak | 15.2% | 77.0% |
| Trades | 159 (won 38%) | 1 |
| Time holding BTC | 28% | 100% |

Note: the strategy risks 1% per trade and holds at most 1/3 of capital per trade, so it is
out of the market most of the time. Its returns and drawdowns are therefore much smaller than
buy-and-hold's. Sharpe compares return per unit of risk, so it is the fairer comparison.

## The two crashes from your final check

| Window | Strategy return | Strategy worst drop | Buy-and-hold return | Buy-and-hold worst drop |
|---|---|---|---|---|
| March 2020 crash (Feb-Apr 2020) | +5.5% | 4.7% | -5.5% | 56.0% |
| 2022 bear market (all of 2022) | -1.0% | 6.8% | -64.1% | 67.2% |

## Every test period

| Period | Trades | Strategy | Sharpe | Worst drop | Buy-and-hold | Sharpe | Worst drop |
|---|---|---|---|---|---|---|---|
| 2019-07..2019-12 | 4 | -3.8% | -2.34 | 4.2% | -34.1% | -0.81 | 49.0% |
| 2020-01..2020-06 | 16 | +2.0% | 0.39 | 6.1% | +26.3% | 0.99 | 56.0% |
| 2020-07..2020-12 | 20 | +16.0% | 2.13 | 6.4% | +214.9% | 4.53 | 19.8% |
| 2021-01..2021-06 | 5 | -2.8% | -1.29 | 3.3% | +20.5% | 0.87 | 52.4% |
| 2021-07..2021-12 | 22 | +5.8% | 0.73 | 11.1% | +31.2% | 1.13 | 33.2% |
| 2022-01..2022-06 | 9 | +3.9% | 0.84 | 4.5% | -57.1% | -2.01 | 62.3% |
| 2022-07..2022-12 | 13 | -4.7% | -1.56 | 5.7% | -17.5% | -0.41 | 36.8% |
| 2023-01..2023-06 | 13 | +32.5% | 3.10 | 5.0% | +83.3% | 2.64 | 21.2% |
| 2023-07..2023-12 | 16 | +5.4% | 0.87 | 8.2% | +38.0% | 1.92 | 20.8% |
| 2024-01..2024-06 | 17 | +1.2% | 0.28 | 8.3% | +47.7% | 1.77 | 22.4% |
| 2024-07..2024-12 | 16 | -1.3% | -0.27 | 6.8% | +48.3% | 1.75 | 26.2% |
| 2025-01..2025-06 | 8 | -6.3% | -2.62 | 7.2% | +13.9% | 0.79 | 30.6% |
| 2025-07..2025-12 | 0 | +0.0% | 0.00 | 0.0% | -18.6% | -0.87 | 34.4% |
| 2026-01..2026-06 | 0 | +0.0% | 0.00 | 0.0% | -33.5% | -1.66 | 40.0% |
| 2026-07..2026-12 | 0 | +0.0% | 0.00 | 0.0% | -22.8% | -1.02 | 47.7% |

## Test 4 detail: each setting moved 20% down and up

| Setting | Value | Return | Sharpe | OK |
|---|---|---|---|---|
| strategies.calm.breakout_bars | x0.8 of tuned | +49.2% | 0.58 | yes |
| strategies.calm.breakout_bars | x1.2 of tuned | +53.4% | 0.62 | yes |
| strategies.calm.stop_atrs | x0.8 of tuned | +48.6% | 0.55 | yes |
| strategies.calm.stop_atrs | x1.2 of tuned | +71.6% | 0.74 | yes |
| strategies.nervous.size_multiplier | 0.4 | +50.2% | 0.59 | yes |
| strategies.nervous.size_multiplier | 0.6 | +51.2% | 0.59 | yes |
| strategies.nervous.stop_multiplier | 1.2 | +52.8% | 0.61 | yes |
| strategies.nervous.stop_multiplier | 1.8 | +49.9% | 0.59 | yes |
| strategies.nervous.breakout_multiplier | 1.6 | +51.2% | 0.60 | yes |
| strategies.nervous.breakout_multiplier | 2.4 | +51.2% | 0.60 | yes |
| regime.bars_that_must_agree_before_switching | 2 | +62.2% | 0.63 | yes |
| regime.bars_that_must_agree_before_switching | 4 | +42.7% | 0.52 | yes |
| regime.atr_bars | 11 | +74.5% | 0.75 | yes |
| regime.atr_bars | 17 | +61.4% | 0.62 | yes |
| regime.volatility_lookback_bars | 1752 | +60.5% | 0.64 | yes |
| regime.volatility_lookback_bars | 2628 | +55.6% | 0.62 | yes |
| regime.low_volatility_below_percentile | 0.4 | +49.4% | 0.60 | yes |
| regime.low_volatility_below_percentile | 0.6 | +87.9% | 0.80 | yes |
| regime.free_fall_volatility_percentile | 0.92 | +51.2% | 0.60 | yes |
| regime.free_fall_volatility_percentile | 0.88 | +51.2% | 0.60 | yes |
| regime.free_fall_drop_from_20_day_high | 0.08 | +51.2% | 0.60 | yes |
| regime.free_fall_drop_from_20_day_high | 0.12 | +51.2% | 0.60 | yes |
| regime.twenty_days_in_bars | 96 | +51.2% | 0.60 | yes |
| regime.twenty_days_in_bars | 144 | +51.2% | 0.60 | yes |
| regime.rising_fast_ratio | 1.2 | +50.3% | 0.60 | yes |
| regime.rising_fast_ratio | 1.3 | +49.4% | 0.58 | yes |
| regime.trend_bars | 40 | +71.4% | 0.65 | yes |
| regime.trend_bars | 60 | +36.0% | 0.44 | yes |
| regime.clear_trend_atrs | 1.6 | +62.2% | 0.67 | yes |
| regime.clear_trend_atrs | 2.4 | +50.5% | 0.60 | yes |
| regime.no_trend_atrs | 0.8 | +51.2% | 0.60 | yes |
| regime.no_trend_atrs | 1.2 | +51.2% | 0.60 | yes |
| regime.band_bars | 24 | +51.2% | 0.60 | yes |
| regime.band_bars | 36 | +51.2% | 0.60 | yes |
| regime.band_max_width_atrs | 4.8 | +51.2% | 0.60 | yes |
| regime.band_max_width_atrs | 7.2 | +51.2% | 0.60 | yes |

## Test 5 detail

Strategy score +0.4707; random median +0.0513; random 95th percentile +0.4162. (Score = sum of position size x trade return after costs.)

## Kill switch events during the test months

- 2019-09-09 08:00 UTC: 3 losing trades in a row today (off until Taiwan midnight)
- 2020-10-28 12:00 UTC: 3 losing trades in a row today (off until Taiwan midnight)
- 2021-08-02 04:00 UTC: today's loss 3.0% reached the 3% limit (off until Taiwan midnight)
- 2021-08-18 00:00 UTC: 3 losing trades in a row today (off until Taiwan midnight)
- 2021-09-07 12:00 UTC: 3 losing trades in a row today (off until Taiwan midnight)
- 2022-02-03 12:00 UTC: 3 losing trades in a row today (off until Taiwan midnight)
- 2023-01-30 20:00 UTC: 3 losing trades in a row today (off until Taiwan midnight)
- 2023-09-25 00:00 UTC: 3 losing trades in a row today (off until Taiwan midnight)
- 2023-10-04 00:00 UTC: 3 losing trades in a row today (off until Taiwan midnight)
- 2023-10-11 04:00 UTC: 3 losing trades in a row today (off until Taiwan midnight)
- 2023-12-11 04:00 UTC: today's loss 3.5% reached the 3% limit (off until Taiwan midnight)
- 2024-05-23 20:00 UTC: 3 losing trades in a row today (off until Taiwan midnight)
- 2024-09-30 04:00 UTC: 3 losing trades in a row today (off until Taiwan midnight)
- 2025-01-20 00:00 UTC: 3 losing trades in a row today (off until Taiwan midnight)
- 2025-03-25 04:00 UTC: drawdown from peak 15.1% reached the 15% brake (off until manual restart)

## Settings picked for each test period (tuned on the 18 months before it)

- 2019-07..2019-12: calm.breakout_bars=20, calm.stop_atrs=4.0
- 2020-01..2020-06: calm.breakout_bars=20, calm.stop_atrs=4.0
- 2020-07..2020-12: calm.breakout_bars=20, calm.stop_atrs=2.0
- 2021-01..2021-06: calm.breakout_bars=20, calm.stop_atrs=3.0
- 2021-07..2021-12: calm.breakout_bars=20, calm.stop_atrs=3.0
- 2022-01..2022-06: calm.breakout_bars=30, calm.stop_atrs=3.0
- 2022-07..2022-12: calm.breakout_bars=30, calm.stop_atrs=4.0
- 2023-01..2023-06: calm.breakout_bars=20, calm.stop_atrs=4.0
- 2023-07..2023-12: calm.breakout_bars=20, calm.stop_atrs=4.0
- 2024-01..2024-06: calm.breakout_bars=10, calm.stop_atrs=4.0
- 2024-07..2024-12: calm.breakout_bars=40, calm.stop_atrs=2.0
- 2025-01..2025-06: calm.breakout_bars=40, calm.stop_atrs=3.0
- 2025-07..2025-12: calm.breakout_bars=20, calm.stop_atrs=4.0
- 2026-01..2026-06: calm.breakout_bars=10, calm.stop_atrs=4.0
- 2026-07..2026-12: calm.breakout_bars=10, calm.stop_atrs=4.0
