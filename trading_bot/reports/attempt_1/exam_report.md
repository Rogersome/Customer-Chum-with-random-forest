# Exam report

Run at 2026-12-05T19:22:42+00:00 UTC. Data: Binance public archive data.binance.vision, BTCUSDT 4h, SHA-256 verified; 20381 bars (2017-08-17 to 2026-12-05), 17 missing bars treated as stale data.
Costs on every fill: fee 0.16% (MAX starter level) + slippage 0.10% (ESTIMATE).
Only unseen test months count. Settings were tuned on the 18 months before each test period.

## Verdict: FAILED: the bot REFUSES TO TRADE this strategy. Nothing below is a reason to override that.

| # | Test | Result | |
|---|---|---|---|
| 1 | Walk-forward: profitable over 7.4 years of unseen months, no 15% brake | +8.2% total, Sharpe 0.18, brake hit: yes | FAIL |
| 2 | Beat buy-and-hold in most of 15 test periods | higher Sharpe in 5/15, smaller drawdown in 15/15 (both in 5/15) | FAIL |
| 3 | Double fees + every signal 1 bar late | -2.5% total, Sharpe -0.02, brake hit: yes | FAIL |
| 4 | Every setting moved 20% each way (42 versions) | 40/42 stayed profitable with 70%+ of the Sharpe | FAIL |
| 5 | Beat 1,000 random strategies (same trades, holding times, sizes) | beat 90.0% of them (needs 95%) | FAIL |

## Strategy next to buy-and-hold (all unseen test months, after costs)

| | Strategy | Buy-and-hold BTC |
|---|---|---|
| Total return | +8.2% | +317.0% |
| Per year | +1.1% | +21.2% |
| Sharpe | 0.18 | 0.62 |
| Worst drop from a peak | 15.2% | 77.0% |
| Trades | 111 (won 38%) | 1 |
| Time holding BTC | 11% | 100% |

Note: the strategy risks 1% per trade and holds at most 1/3 of capital per trade, so it is
out of the market most of the time. Its returns and drawdowns are therefore much smaller than
buy-and-hold's. Sharpe compares return per unit of risk, so it is the fairer comparison.

## The two crashes from your final check

| Window | Strategy return | Strategy worst drop | Buy-and-hold return | Buy-and-hold worst drop |
|---|---|---|---|---|
| March 2020 crash (Feb-Apr 2020) | +5.8% | 4.7% | -5.5% | 56.0% |
| 2022 bear market (all of 2022) | -4.2% | 10.3% | -64.1% | 67.2% |

## Every test period

| Period | Trades | Strategy | Sharpe | Worst drop | Buy-and-hold | Sharpe | Worst drop |
|---|---|---|---|---|---|---|---|
| 2019-07..2019-12 | 7 | -4.8% | -2.57 | 5.0% | -34.1% | -0.81 | 49.0% |
| 2020-01..2020-06 | 16 | +5.3% | 1.00 | 6.1% | +26.3% | 0.99 | 56.0% |
| 2020-07..2020-12 | 21 | +15.0% | 2.05 | 6.1% | +214.9% | 4.53 | 19.8% |
| 2021-01..2021-06 | 5 | -1.0% | -0.26 | 3.4% | +20.5% | 0.87 | 52.4% |
| 2021-07..2021-12 | 33 | -1.1% | -0.03 | 14.3% | +31.2% | 1.13 | 33.2% |
| 2022-01..2022-06 | 19 | +1.5% | 0.39 | 4.9% | -57.1% | -2.01 | 62.3% |
| 2022-07..2022-12 | 10 | -5.7% | -2.17 | 5.8% | -17.5% | -0.41 | 36.8% |
| 2023-01..2023-06 | 0 | +0.0% | 0.00 | 0.0% | +83.3% | 2.64 | 21.2% |
| 2023-07..2023-12 | 0 | +0.0% | 0.00 | 0.0% | +38.0% | 1.92 | 20.8% |
| 2024-01..2024-06 | 0 | +0.0% | 0.00 | 0.0% | +47.7% | 1.77 | 22.4% |
| 2024-07..2024-12 | 0 | +0.0% | 0.00 | 0.0% | +48.3% | 1.75 | 26.2% |
| 2025-01..2025-06 | 0 | +0.0% | 0.00 | 0.0% | +13.9% | 0.79 | 30.6% |
| 2025-07..2025-12 | 0 | +0.0% | 0.00 | 0.0% | -18.6% | -0.87 | 34.4% |
| 2026-01..2026-06 | 0 | +0.0% | 0.00 | 0.0% | -33.5% | -1.66 | 40.0% |
| 2026-07..2026-12 | 0 | +0.0% | 0.00 | 0.0% | -22.8% | -1.02 | 47.7% |

## Test 4 detail: each setting moved 20% down and up

| Setting | Value | Return | Sharpe | OK |
|---|---|---|---|---|
| strategies.calm.breakout_bars | x0.8 of tuned | +7.2% | 0.16 | yes |
| strategies.calm.breakout_bars | x1.2 of tuned | +8.2% | 0.18 | yes |
| strategies.calm.stop_atrs | x0.8 of tuned | +5.6% | 0.13 | yes |
| strategies.calm.stop_atrs | x1.2 of tuned | +12.2% | 0.25 | yes |
| strategies.ranging.band_bars | 16 | +7.3% | 0.16 | yes |
| strategies.ranging.band_bars | 24 | +7.1% | 0.16 | yes |
| strategies.ranging.band_width_sd | x0.8 of tuned | +7.9% | 0.17 | yes |
| strategies.ranging.band_width_sd | x1.2 of tuned | +8.1% | 0.18 | yes |
| strategies.ranging.stop_atrs | x0.8 of tuned | +7.9% | 0.18 | yes |
| strategies.ranging.stop_atrs | x1.2 of tuned | +9.4% | 0.20 | yes |
| strategies.nervous.size_multiplier | 0.4 | +8.6% | 0.19 | yes |
| strategies.nervous.size_multiplier | 0.6 | +7.8% | 0.17 | yes |
| strategies.nervous.stop_multiplier | 1.2 | +8.3% | 0.18 | yes |
| strategies.nervous.stop_multiplier | 1.8 | +8.2% | 0.18 | yes |
| strategies.nervous.breakout_multiplier | 1.6 | +8.2% | 0.18 | yes |
| strategies.nervous.breakout_multiplier | 2.4 | +8.2% | 0.18 | yes |
| regime.bars_that_must_agree_before_switching | 2 | +15.3% | 0.27 | yes |
| regime.bars_that_must_agree_before_switching | 4 | +7.7% | 0.17 | yes |
| regime.atr_bars | 11 | +7.7% | 0.19 | yes |
| regime.atr_bars | 17 | +15.4% | 0.27 | yes |
| regime.volatility_lookback_bars | 1752 | +14.4% | 0.28 | yes |
| regime.volatility_lookback_bars | 2628 | +5.7% | 0.14 | yes |
| regime.low_volatility_below_percentile | 0.4 | +16.4% | 0.32 | yes |
| regime.low_volatility_below_percentile | 0.6 | +17.4% | 0.32 | yes |
| regime.free_fall_volatility_percentile | 0.92 | +8.2% | 0.18 | yes |
| regime.free_fall_volatility_percentile | 0.88 | +8.2% | 0.18 | yes |
| regime.free_fall_drop_from_20_day_high | 0.08 | +8.2% | 0.18 | yes |
| regime.free_fall_drop_from_20_day_high | 0.12 | +8.2% | 0.18 | yes |
| regime.twenty_days_in_bars | 96 | +8.2% | 0.18 | yes |
| regime.twenty_days_in_bars | 144 | +8.2% | 0.18 | yes |
| regime.rising_fast_ratio | 1.2 | +3.3% | 0.10 | NO |
| regime.rising_fast_ratio | 1.3 | +8.2% | 0.18 | yes |
| regime.trend_bars | 40 | +15.3% | 0.25 | yes |
| regime.trend_bars | 60 | -6.2% | -0.10 | NO |
| regime.clear_trend_atrs | 1.6 | +15.6% | 0.28 | yes |
| regime.clear_trend_atrs | 2.4 | +5.9% | 0.14 | yes |
| regime.no_trend_atrs | 0.8 | +8.1% | 0.18 | yes |
| regime.no_trend_atrs | 1.2 | +8.6% | 0.19 | yes |
| regime.band_bars | 24 | +7.3% | 0.16 | yes |
| regime.band_bars | 36 | +8.9% | 0.19 | yes |
| regime.band_max_width_atrs | 4.8 | +7.5% | 0.17 | yes |
| regime.band_max_width_atrs | 7.2 | +7.4% | 0.17 | yes |

## Test 5 detail

Strategy score +0.0967; random median -0.0515; random 95th percentile +0.1437. (Score = sum of position size x trade return after costs.)

## Kill switch events during the test months

- 2019-09-09 08:00 UTC: 3 losing trades in a row today (off until Taiwan midnight)
- 2020-10-28 12:00 UTC: 3 losing trades in a row today (off until Taiwan midnight)
- 2021-07-27 00:00 UTC: today's loss 3.1% reached the 3% limit (off until Taiwan midnight)
- 2021-10-12 20:00 UTC: 3 losing trades in a row today (off until Taiwan midnight)
- 2021-10-21 04:00 UTC: today's loss 3.2% reached the 3% limit (off until Taiwan midnight)
- 2022-10-28 00:00 UTC: drawdown from peak 15.1% reached the 15% brake (off until manual restart)

## Settings picked for each test period (tuned on the 18 months before it)

- 2019-07..2019-12: calm.breakout_bars=20, calm.stop_atrs=4.0, ranging.band_width_sd=2.0, ranging.stop_atrs=1.0
- 2020-01..2020-06: calm.breakout_bars=20, calm.stop_atrs=4.0, ranging.band_width_sd=2.5, ranging.stop_atrs=0.75
- 2020-07..2020-12: calm.breakout_bars=20, calm.stop_atrs=2.0, ranging.band_width_sd=2.5, ranging.stop_atrs=0.75
- 2021-01..2021-06: calm.breakout_bars=20, calm.stop_atrs=2.0, ranging.band_width_sd=2.5, ranging.stop_atrs=0.75
- 2021-07..2021-12: calm.breakout_bars=20, calm.stop_atrs=2.0, ranging.band_width_sd=2.5, ranging.stop_atrs=0.75
- 2022-01..2022-06: calm.breakout_bars=30, calm.stop_atrs=4.0, ranging.band_width_sd=1.5, ranging.stop_atrs=1.0
- 2022-07..2022-12: calm.breakout_bars=30, calm.stop_atrs=4.0, ranging.band_width_sd=2.0, ranging.stop_atrs=1.0
- 2023-01..2023-06: calm.breakout_bars=30, calm.stop_atrs=4.0, ranging.band_width_sd=2.0, ranging.stop_atrs=1.0
- 2023-07..2023-12: calm.breakout_bars=40, calm.stop_atrs=4.0, ranging.band_width_sd=2.5, ranging.stop_atrs=0.75
- 2024-01..2024-06: calm.breakout_bars=40, calm.stop_atrs=3.0, ranging.band_width_sd=2.5, ranging.stop_atrs=0.75
- 2024-07..2024-12: calm.breakout_bars=40, calm.stop_atrs=2.0, ranging.band_width_sd=2.5, ranging.stop_atrs=0.75
- 2025-01..2025-06: calm.breakout_bars=40, calm.stop_atrs=3.0, ranging.band_width_sd=2.5, ranging.stop_atrs=0.75
- 2025-07..2025-12: calm.breakout_bars=20, calm.stop_atrs=3.0, ranging.band_width_sd=2.5, ranging.stop_atrs=1.5
- 2026-01..2026-06: calm.breakout_bars=10, calm.stop_atrs=3.0, ranging.band_width_sd=2.5, ranging.stop_atrs=0.75
- 2026-07..2026-12: calm.breakout_bars=10, calm.stop_atrs=4.0, ranging.band_width_sd=2.5, ranging.stop_atrs=0.75
