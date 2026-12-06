# US stocks + crypto: exam results

Run 2026-12-06T03:15:15+00:00 UTC. Data 1993-01-29 .. 2026-12-04 (Yahoo Finance daily prices with dividends; FRED 3-month T-bill rate for cash).

## Verdict: NO TRADING

No strategy passed all five tests, so the hold-out was not used and nothing trades.

Test months: 2018-07-01 .. 2025-06-30 (14 periods of 6 months, each tuned only on the 36 months before it). Costs per fill: stocks 0.05%, crypto 0.26% (ESTIMATES). Cash earns the T-bill rate minus 0.10%/yr.

| Strategy | Assets | 1 | 2 | 3 | 4 | 5 | Return | Sharpe | Max DD | B&H same assets: return / Sharpe / max DD |
|---|---|---|---|---|---|---|---|---|---|---|
| [C1 Trend filter](c1_trend/report.md) | SPY, QQQ, BTC, ETH | ✘ | ✘ | ✘ | ✘ | ✘ | +22.4% | 0.10 | 17.5% | +761.3% / 0.92 / 56.4% |
| [C2 Dual momentum](c2_dual_momentum/report.md) | SPY, QQQ, BTC, ETH | ✘ | ✘ | ✘ | ✘ | ✘ | +2.4% | -0.50 | 15.2% | +761.3% / 0.92 / 56.4% |
| [C3 Trend + volatility target](c3_trend_vol_target/report.md) | SPY, QQQ, BTC, ETH | ✔ | ✘ | ✘ | ✔ | ✘ | +68.7% | 0.67 | 10.8% | +761.3% / 0.92 / 56.4% |
| [C4 Dip buying](c4_dip_buying/report.md) | SPY, QQQ | ✔ | ✘ | ✔ | ✘ | ✘ | +37.0% | 0.44 | 6.8% | +196.0% / 0.70 / 30.7% |
| [C5 Breakout](c5_breakout/report.md) | SPY, QQQ, BTC, ETH | ✔ | ✘ | ✔ | ✔ | ✔ | +234.3% | 1.19 | 14.7% | +761.3% / 0.92 / 56.4% |
| [C6 Crypto trend](c6_crypto_trend/report.md) | BTC, ETH | ✘ | ✘ | ✘ | ✔ | ✘ | +58.0% | 0.50 | 15.5% | +1143.4% / 0.84 / 76.3% |

Tests: 1 Walk-forward: profitable on unseen months, no 15% brake; 2 Beats buy-and-hold in most periods (Sharpe AND drawdown); 3 Double costs + one day late: still profitable, no brake; 4 Every setting -20%/+20%: profitable, 70%+ of the Sharpe; 5 Beats 95% of 1,000 random versions.

## Why each one failed

- **C1 Trend filter**: hit the 15% brake; beat buy-and-hold on Sharpe in 4/14 periods, on drawdown in 13/14 (needs 8+ in both); stress run hit the 15% brake; 1 of 8 setting changes broke it (e.g. L tuned value x1.2); beat only 24% of random versions (needs 95%).
- **C2 Dual momentum**: hit the 15% brake; beat buy-and-hold on Sharpe in 4/14 periods, on drawdown in 14/14 (needs 8+ in both); stress run hit the 15% brake; 8 of 8 setting changes broke it (e.g. M tuned value x0.8); beat only 8% of random versions (needs 95%).
- **C3 Trend + volatility target**: beat buy-and-hold on Sharpe in 2/14 periods, on drawdown in 14/14 (needs 8+ in both); stress run hit the 15% brake; beat only 24% of random versions (needs 95%).
- **C4 Dip buying**: beat buy-and-hold on Sharpe in 5/14 periods, on drawdown in 14/14 (needs 8+ in both); 2 of 14 setting changes broke it (e.g. exit_sma 5 -> 4); beat only 88% of random versions (needs 95%).
- **C5 Breakout**: beat buy-and-hold on Sharpe in 6/14 periods, on drawdown in 14/14 (needs 8+ in both).
- **C6 Crypto trend**: hit the 15% brake; beat buy-and-hold on Sharpe in 2/14 periods, on drawdown in 14/14 (needs 8+ in both); stress run hit the 15% brake; beat only 62% of random versions (needs 95%).

## Closest: C5 Breakout (4/5)

Over all 7 test years it had a better Sharpe than buy-and-hold (1.19 vs 0.92) and a much smaller worst drop (14.7% vs 56.4%), but it made far less money (+234.3% vs +761.3%) and won on Sharpe in only 6 of 14 periods. In strong rising markets it lags, which is what test 2 checks.
Risk flag: 5 of its 12 versions with a setting moved 20% hit the 15% brake (test 4 counts only profit and Sharpe, so it still passed). It sits close to your brake.
The rules are not loosened after seeing results, so it does not trade.

## Buy and hold, same test months, for reference

| Holding | Return | Per year | Sharpe | Max DD |
|---|---|---|---|---|
| Buy and hold SPY+QQQ+BTC+ETH | +761.3% | +36.0% | 0.92 | 56.4% |
| Buy and hold SPY only | +155.0% | +14.3% | 0.65 | 33.6% |
| Buy and hold QQQ only | +237.4% | +19.0% | 0.73 | 35.0% |
| Buy and hold BTC only | +1570.5% | +49.5% | 0.92 | 76.6% |
| Buy and hold ETH only | +445.1% | +27.4% | 0.68 | 83.2% |

## Read this before trusting any number

- Every trade and order of every strategy is in its folder (`trades.csv`, `orders.csv`).
- Costs and the T-bill fund fee are ESTIMATES. Returns are in US dollars; NT$/US$ moves are ignored.
- The kill switch is checked once a day at the close in this test; live it would check more often, so a drop can overshoot 15% before it is caught (it did in some runs).
- Sharpe is measured above cash: an account sitting fully in T-bills scores 0.
- Before the exam, the code was run once on the test months with middle settings to check it works. No rule, setting or strategy was changed after that run.
- I know the broad history of these markets from training, so the list of six strategies is not free of hindsight. The hold-out and the random test are the guards against that.
- Sending money from Taiwan to a US broker usually costs a bank wire fee (often several hundred NT$), large next to NT$10,000. That is not in these numbers.
