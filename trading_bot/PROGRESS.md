# PROGRESS

Read this first in every new session.

## Status (2026-12-07)

**FOCUS MOVED to `freqtrade_bot/` on 2026-12-07.** You said: "forget about those rules, focus on this one"
(freqtrade). The rules below (5-test exam, 15% kill switch, MAX only) no longer gate anything; they are kept
as history. Freqtrade work: `freqtrade_bot/README.md` and `freqtrade_bot/results/SUMMARY.md`. Paper trading only.

## Earlier status (2026-12-06)

**US stocks + crypto research (2026-12-06): NO TRADING.** None of the 6 pre-registered strategies passed all
5 tests (`reports/multi/SUMMARY.md`, gate `reports/multi/gate.json` says trade=false). Closest: C5 Breakout, 4/5.
The hold-out (2025-07-01 onward) was not used and is still clean.

**BTC bot: STOPPED by your decision on 2026-12-05. No trading, paper or live. Nothing is running.**
Attempt 1 failed all 5 tests (`reports/attempt_1/exam_report.md`); attempt 2 failed 3 of 5
(`reports/attempt_2/exam_report.md`). Attempt 3 was not used. `reports/exam_gate.json` says passed=false.

## Done

- [x] Intake: 5 answers + confirmation saved in `config.yaml`
- [x] Data: 20,381 real BTC/USDT 4h bars, 2017-08-17 to 2026-12-05, from Binance's public archive, SHA-256 verified (`bot/history.py`)
- [x] MAX facts read from MAX's public API: fees 0.08% maker / 0.16% taker (starter level), minimum order 8 USDT
- [x] Regime detector (`bot/regime.py`) with 3-bar confirmation
- [x] One playbook file per regime (`bot/strategies/`)
- [x] Kill switch (`bot/kill_switch.py`), plain code, 10 unit tests
- [x] Simulator (`bot/backtest.py`) with fees, slippage, limit entries and worst-case stop fills
- [x] Look-ahead tests: scrambling every future bar changes nothing before it (`tests/test_no_lookahead.py`)
- [x] Exam (`bot/exam.py`), attempt 1: FAILED

- [x] US stocks + crypto: plan and strategy list committed before any data (`multi/PLAN.md`)
- [x] Data: SPY, QQQ, BTC-USD, ETH-USD daily (Yahoo, dividend-adjusted) + 3-month T-bill (FRED DTB3), with SHA-256 manifest
      (`multi/data.py`); Yahoo BTC checked against Binance: median gap 0.09% over 3,397 days
- [x] Daily portfolio simulator with trailing stops, kill switch, per-asset costs, cash interest (`multi/sim.py`)
- [x] Six strategy files in plain English (`multi/strategies/c1..c6`)
- [x] Exam + reports with every trade and order (`multi/exam.py`, `reports/multi/`): NO strategy passed
- [x] Tests: 24 new (no look-ahead by truncation and scrambled future, whole-run truncation, 3-position limit); 44 in total pass

## US stocks + crypto exam (2026-12-06)

Test months 2018-07-01 .. 2025-06-30, 14 periods, each tuned on the 36 months before it. After costs.

| Strategy | Tests passed | Return | Sharpe | Max DD | Buy-and-hold same assets |
|---|---|---|---|---|---|
| C1 Trend filter (SPY, QQQ, BTC, ETH) | 0/5 | +22.4% | 0.10 | 17.5% (brake) | +761.3%, 0.92, 56.4% |
| C2 Dual momentum (SPY, QQQ, BTC, ETH) | 0/5 | +2.4% | -0.50 | 15.2% (brake) | +761.3%, 0.92, 56.4% |
| C3 Trend + volatility target (SPY, QQQ, BTC, ETH) | 2/5 | +68.7% | 0.67 | 10.8% | +761.3%, 0.92, 56.4% |
| C4 Dip buying (SPY, QQQ) | 2/5 | +37.0% | 0.44 | 6.8% | +196.0%, 0.70, 30.7% |
| C5 Breakout (SPY, QQQ, BTC, ETH) | 4/5 (failed test 2: 6/14 periods) | +234.3% | 1.19 | 14.7% | +761.3%, 0.92, 56.4% |
| C6 Crypto trend (BTC, ETH) | 1/5 | +58.0% | 0.50 | 15.5% (brake) | +1143.4%, 0.84, 76.3% |

C5 risk flag: 5 of its 12 versions with a setting moved 20% hit the 15% brake (test 4 only scores profit and Sharpe).

## Next

- US stocks + crypto: nothing, unless you decide otherwise. Any new strategy would be designed after seeing the
  2018-2025 results, so only the hold-out (2025-07-01 onward, about 17 months) would be a clean test for it.
- BTC bot: nothing. To restart later, read this file first, then decide whether to use attempt 3 (the last one).
  If you do, write the design down and save it before running the exam, as with attempts 1 and 2.
- Not started until a strategy passes: paper broker, failure simulations (stress tests), Telegram alerts, night shift, morning report, server deployment

## Dashboard (added 2026-12-06)

- `ui/dashboard.html`: phone-sized control panel styled after your screenshot. Open it in any browser.
- Read-only snapshot: the buttons show settings and status, but never place or cancel orders.
- Live price: the page tries MAX's public price every 15 seconds. If that fails, or the price is more than
  10 minutes old, it shows the last saved price with the red warning "行情尚未更新・顯示最後點位".
- The equity chart is the exam's simulated equity (attempt 2), clearly labeled as not real trading.
  Account numbers show the paper capital (NT$10,000, flat, no trades).
- Rebuild after any change: `python -m bot.dashboard` (needs the price history in data/).
- Colors follow Taiwan's convention: red = up, green = down.

## Exam attempts (every attempt is listed, passes and failures)

| # | Date | Design | Result |
|---|---|---|---|
| 1 | 2026-12-05 | 4 regimes as specified; CALM trend breakout, RANGING band mean reversion, NERVOUS half-size breakout | FAILED 5/5. Walk-forward +8.2% over 7.4 years vs buy-and-hold +317%; Sharpe 0.18 vs 0.62; 15% brake hit 2022-10-28 |
| 2 | 2026-12-05 | Same regimes. RANGING opens no trades. Trades held up to 10 days (was 5). Entries are post-only limit orders at the signal close (maker fee 0.08%, fill only if price trades 0.05% through). Exits unchanged (taker 0.16% + 0.10% slippage). Tuned: CALM breakout_bars, stop_atrs only | FAILED 3/5. Walk-forward +51.2% vs buy-and-hold +317%; Sharpe 0.60 vs 0.62; worst drop 15.2% vs 77%; 15% brake hit 2025-03-25. Test 2: higher Sharpe in 5/15 periods (3 of those only because the bot was off after the brake while BTC fell). Test 3: +23.1% but brake hit. Tests 4 (36/36) and 5 (97.4%) PASSED |

Diagnostic after attempt 1 (NOT a pass, and not used to change the verdict): if you had restarted
the bot by hand after each brake, it would have made +13.8% over 7.4 years (Sharpe 0.22). The brake
would have fired twice (2022-10-28, 2025-06-12), double fees would have turned it into a loss (-1.0%),
and it would still have beaten only 90.7% of random strategies. So the failure is the strategy, not the brake.

Transparency: before the exam I ran one untuned full-period simulation to check the code worked.
Its result (Sharpe 0.48, brake hit June 2025) was seen. No rule or setting was changed because of it.
Only a bug was fixed (below).

## Decisions and reasons

| Date | Decision | Reason |
|---|---|---|
| 2026-12-05 | Market BTC/USDT spot, 4h bars | Trades 24/7, deep history incl. March 2020 and 2022, 4h balances fees vs noise |
| 2026-12-05 | Exchange MAX | Taiwan-registered (FSC AML registration 2025), TWD deposits, has an API. BitoPro runner-up (hot-wallet hack May 2025, slow disclosure) |
| 2026-12-05 | NT$10,000, 1% risk per trade | Your answer. 1% lines up the 3-loss and 3%-day limits |
| 2026-12-05 | Hold 1-5 days, hard cap 30 bars | Your answer |
| 2026-12-05 | Never: leverage/short, add to a loser, non-BTC, >1/3 capital per trade, market entries | Your answer (A-D) |
| 2026-12-05 | Taiwan time; 10-minute no-price warning step; market orders allowed for emergency exits | Confirmed by you |
| 2026-12-05 | Exam history from Binance public archive, not MAX | MAX's own BTC/USDT history starts June 2018 and is thin early on; Binance archive is deep and checksum-verified. MAX costs used |
| 2026-12-05 | Fee 0.16% on every fill; slippage 0.10% per fill (ESTIMATE) | Taker fee from MAX API; slippage from one look at MAX's bid-ask gap. To be measured during paper trading |
| 2026-12-05 | Regime thresholds fixed in advance; only 4 strategy settings tuned | Fewer knobs means less chance of fitting noise |
| 2026-12-05 | While raw and confirmed regime disagree, no new entries | Your rule: conflicting signals -> nothing new opens |
| 2026-12-05 | Kill switch pause lengths: 15% brake and bug-type breaches until restart by hand; daily loss and 3-loss streak until Taiwan midnight; stale data until fresh | Your prompt fixes the 15% case; the rest is the mildest reading that still closes everything |
| 2026-12-05 | Test 2 read as: higher Sharpe in most periods AND smaller drawdown in most periods | The plain reading of your sentence; "both in the same period" is also shown |
| 2026-12-05 | Test 4 wiggles all 21 settings incl. regime thresholds | "Each parameter" |
| 2026-12-05 | Bug fix: a trade waiting to exit at the next bar was not counted toward the 3-position limit | The kill switch caught it (correctly halted); the order logic was wrong |
| 2026-12-05 | Option 1 chosen: redesign, at most 3 attempts in total, each design saved before it runs | Your choice. Each retry raises the chance of a lucky pass, so the count is capped and every attempt is shown |
| 2026-12-05 | Holding limit 5 days -> 10 days (60 bars) | Your OK. In attempt 1 the 26 trades cut at 5 days averaged +3.5% and 69% were winning |
| 2026-12-05 | RANGING: no new trades | Attempt 1: mean reversion won 23% of trades and lost money |
| 2026-12-05 | Entries: post-only limit orders (maker fee 0.08% instead of 0.16%) | Attempt 1: average trade +0.09% vs about 0.52% costs per trade. MAX supports post_only orders. Cost: some breakouts that never dip will be missed |
| 2026-12-05 | NERVOUS unchanged | Not part of the change you approved, even though it lost money in attempt 1 (10 trades) |
| 2026-12-06 | New target: SPY, QQQ, BTC, ETH + T-bill cash, daily bars | Your request (US stocks + crypto, my choice). Funds avoid survivorship bias; deep, liquid, cheap to trade |
| 2026-12-06 | Six strategies, grids, exam and selection rule fixed in `multi/PLAN.md` before data | Testing many ideas raises the chance of a lucky pass; the list cannot grow after results |
| 2026-12-06 | Kill switch kept as is; trailing stop 3 x ATR(20) on every position; no leverage, no shorting | Your rules. "BTC only", "1/3 per trade" and "never add to a loser" dropped: you said no limitation on strategy |
| 2026-12-06 | Costs: stocks 0.05% per fill, crypto 0.26% per fill, cash fund 0.10%/yr (all ESTIMATES) | Commission-free US broker + spread; MAX taker fee + slippage as before |
| 2026-12-06 | Walk-forward as one continuous account (positions carry across periods, settings switch at each period start) | A live bot would not sell everything every 6 months |
| 2026-12-06 | Sharpe measured above cash (T-bill fund) | Otherwise sitting in cash scores a huge Sharpe from tiny day-to-day noise |
| 2026-12-06 | Benchmark = buy and hold the strategy's own assets, equal weights, monthly rebalance, no stops | "The same assets bought and held" in the plan |
| 2026-12-06 | Random test keeps each trade's asset, holding time and size; only the entry day is random | Tests timing skill, the plain reading of "same trades" |
| 2026-12-06 | Readings of the plan: "each Monday" = first US trading day of the week (C1, C3); "10 days" = 10 trading days (C4); C5 inverse-volatility weight = 0.10 / volatility, max 1/3 | Written into each strategy file before the exam |
| 2026-12-06 | A new position waits while 3 are still open (e.g. a stock sale that can only fill on Monday) | The bot must never send an order for a 4th position; the kill switch would halt it |
| 2026-12-06 | Sanity run before the exam (middle settings, test months) | Seen, nothing changed because of it. Disclosed in the summary |
| 2026-12-06 | Verdict NO TRADING; rules not loosened for C5 | The exam decides, not the closeness of a result |
| 2026-12-05 | Stop the strategy search after attempt 2; attempt 3 not used | Your choice (recommended). Two attempts showed this style (short trend trades, small risk, spot only) does not beat buy-and-hold per period under your exam; a third tweak was more likely to give a lucky pass than a real edge |

## Open items

- Known simulator detail (BTC 4h bot, not fixed because it is stopped): the daily-loss limit measures today's loss
  from the close of the first 4h bar of the Taiwan day, not from the previous day's close, so the first bar's move
  is missed. The daily US stocks + crypto simulator measures from the previous close.
- US stocks + crypto: the kill switch is checked once a day at the close in the test, so a fall can overshoot 15%
  (seen: 15.2% to 17.5%). Returns are in US$; NT$/US$ moves and the bank wire fee from Taiwan (often several hundred NT$) are not included.
- Network: query1.finance.yahoo.com and fred.stlouisfed.org were added on 2026-12-06 for the stock + crypto data.

- Server cost (US$6/month is about 22-24% of NT$10,000 per year): look at cheaper options at the server step
- BTC/TWD has about 3x the BTC/USDT volume on MAX: measure real spreads during paper trading
- Network: max-api.maicoin.com and data.binance.vision were removed from the cloud environment's allowed hosts on 2026-12-05 (your request). Re-running the exam needs data.binance.vision allowed again; Telegram (api.telegram.org) would also be needed

## How to re-run (copy-paste)

```
cd trading_bot
pip install -r requirements.txt
python -m pytest -q tests      # look-ahead + kill switch tests
python -m bot.exam             # downloads data if needed, writes reports/exam_report.md
python -m multi.exam           # US stocks + crypto: all 6 strategies, writes reports/multi/ (about 10 s once data is cached)
```
