# Research plan: US stocks + crypto (written 2026-12-06, BEFORE any data was downloaded)

This file is committed before any price data is loaded, so the list of strategies,
their settings and the selection rule cannot be changed after seeing results.
Every strategy below is tested and reported, pass or fail, with every trade.

## Target (my choice, as you asked)

| Asset | What | Why |
|---|---|---|
| SPY | S&P 500 ETF (500 largest US companies) | The most traded stock fund in the world; data since 1993 |
| QQQ | Nasdaq-100 ETF (large US tech/growth) | Very liquid; behaves differently enough from SPY to matter |
| BTC | Bitcoin | Largest, most liquid crypto; data since 2014 |
| ETH | Ether | Second-largest crypto; data since late 2017 (only tradable after that) |
| Cash | US T-bills (e.g. an ETF such as SGOV or BIL) | The safe asset when strategies step aside; earns the T-bill rate minus 0.10%/yr (estimate) |

Why funds instead of individual stocks: picking today's famous stocks (NVDA, TSLA...) and testing
them on the past is "survivorship bias": it ignores the companies that collapsed and were dropped.
Funds avoid that, cost almost nothing to trade, allow fractional shares, and have decades of history.

Not included, on purpose: leverage, short selling, options, futures, small coins (short histories
and many dead coins), individual stocks.

## Rules that stay from your original prompt

- Kill switch unchanged: 15% drawdown brake (off until restarted by hand), 3% daily loss,
  3 losing trades in a row in one day, at most 3 open positions, a stop on every position, stale data.
  Every position carries a trailing stop: highest close since entry minus 3 x ATR(20 days).
- No leverage, no short selling. (Your BTC-only rules "only BTC", "max 1/3 per trade" and
  "never add to a loser" do not carry over: you said no limitation on strategy, and rebalancing
  a portfolio sometimes adds to a position that is down.)
- Only real data with a source; nothing invented; every estimate labelled.
- The 5-test exam, plus a final hold-out test (below).

## Data (all daily)

- SPY, QQQ, BTC-USD, ETH-USD: Yahoo Finance daily prices, adjusted for dividends and splits.
- T-bill rate: FRED series DTB3 (3-month T-bill, US Federal Reserve).
- Cross-check: Yahoo's BTC daily closes vs the Binance BTC/USDT history already downloaded.
- Calendar: every calendar day. Crypto trades every day. Stocks trade only on US market days;
  on other days their last price is carried and they cannot be traded.
- Signals are computed at a day's close and executed at the next tradable open.

## Costs (per trade, each way)

- SPY/QQQ: 0.05% (ESTIMATE: commission-free broker + spread and slippage).
- BTC/ETH: 0.26% (MAX starter taker fee 0.16% + 0.10% slippage ESTIMATE, as before).
- Rebalances smaller than 2% of equity are skipped (saves costs).

## The six candidate strategies (fixed list; tuning only within the grids shown)

| # | Name | Universe | Plain-English rule | Tuned on training data |
|---|---|---|---|---|
| C1 | Trend filter | SPY, QQQ, BTC, ETH | Each Monday: hold every asset whose close is above its L-day average; weight them by inverse volatility (calmer assets get more); if more than 3 qualify, keep the 3 furthest above their average | L in {100, 150, 200, 250} |
| C2 | Dual momentum | SPY, QQQ, BTC, ETH | First trading day of each month: rank assets by their return over the last M months; hold the top K equally, but only those that beat cash; otherwise cash | M in {3, 6, 9, 12}, K in {1, 2} |
| C3 | Trend + volatility target | SPY, QQQ, BTC, ETH | C1, then scale the whole portfolio so its expected yearly volatility is T (never above 100% invested) | L in {100, 150, 200, 250}, T in {8%, 10%, 12%} |
| C4 | Short-term dip buying | SPY, QQQ | Buy (half of equity per fund) when the 2-day RSI falls below X while the price is above its 200-day average; sell when the close is back above the 5-day average, or after 10 days | X in {5, 10, 15} |
| C5 | Breakout | SPY, QQQ, BTC, ETH | Buy an asset when it closes at an N-day high; sell when it closes at an N/2-day low; inverse-volatility weights, max 3 | N in {20, 55, 100} |
| C6 | Crypto trend, volatility-targeted | BTC, ETH | Each Monday: hold BTC/ETH when above their L-day average, scaled to 15% yearly volatility | L in {50, 100, 200} |

## The exam (same 5 tests as before, per strategy)

1. Walk-forward: tune on 36 months, test on the next 6 unseen months, roll forward.
   Test months start 2018-07-01 and end 2025-06-30 (7 years). Pass: profitable after costs, no 15% brake.
2. Beat buy-and-hold: benchmark = the same assets bought and held in equal weights, rebalanced
   monthly, after costs. Pass: higher Sharpe in most test periods AND smaller drawdown in most.
3. Stress: double costs and every signal one day late. Pass: still profitable, no brake.
4. Plateau: every setting moved 20% down and up. Pass: all stay profitable with 70%+ of the Sharpe.
5. Random: beat at least 95% of 1,000 random strategies with the same trades, holding times and sizes.

## Hold-out (the guard against testing six strategies)

Testing six strategies makes it likelier that one passes by luck. So 2025-07-01 to the latest data
is NOT used for anything above. Only the selected strategy is run on it, once.

Selection rule: among strategies that pass all 5 tests, pick the highest walk-forward Sharpe.
It must then, on the hold-out, make money after costs and not hit the 15% brake.
If no strategy passes, the answer is "no trading", and every result is still shown.

## Honest limits

- I (Claude) know the broad history of these markets from training, so the strategy list is not
  free of hindsight. The hold-out and the random test are the protection.
- Funding a US broker from Taiwan has a bank wire cost (often several hundred NT$ each way), which is
  large next to NT$10,000. That is outside the backtest and is flagged in the results.
