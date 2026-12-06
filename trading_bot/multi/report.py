"""Plain-English reports for the US stocks + crypto exam (reports/multi/)."""
from __future__ import annotations

TEST_NAMES = {
    "1_walk_forward": "1 Walk-forward: profitable on unseen months, no 15% brake",
    "2_beat_buy_and_hold": "2 Beats buy-and-hold in most periods (Sharpe AND drawdown)",
    "3_stress": "3 Double costs + one day late: still profitable, no brake",
    "4_plateau": "4 Every setting -20%/+20%: profitable, 70%+ of the Sharpe",
    "5_random": "5 Beats 95% of 1,000 random versions",
}


def pct(x, sign=True):
    return f"{x:+.1%}" if sign else f"{x:.1%}"


def mark(ok):
    return "PASS" if ok else "fail"


def _why(r) -> list[str]:
    t, out = r["tests"], []
    if not t["1_walk_forward"]:
        out.append("hit the 15% brake" if r["brake_hit"] else f"lost money ({pct(r['strategy']['total_return'])})")
    if not t["2_beat_buy_and_hold"]:
        out.append(f"beat buy-and-hold on Sharpe in {r['sharpe_wins']}/{r['periods']} periods, "
                   f"on drawdown in {r['dd_wins']}/{r['periods']} (needs {r['periods'] // 2 + 1}+ in both)")
    if not t["3_stress"]:
        s = r["stress"]
        out.append("stress run hit the 15% brake" if r["stress_brake_hit"] else f"stress run lost money ({pct(s['total_return'])})")
    if not t["4_plateau"]:
        bad = [p for p in r["plateau"] if not p["ok"]]
        out.append(f"{len(bad)} of {len(r['plateau'])} setting changes broke it (e.g. {bad[0]['setting']} {bad[0]['change']})")
    if not t["5_random"]:
        out.append(f"beat only {r['random']['percentile']:.0%} of random versions (needs 95%)")
    return out


def strategy_md(r: dict, cfg: dict) -> str:
    s, b = r["strategy"], r["buy_and_hold"]
    L = [f"# {r['name']}  ({', '.join(r['universe'])})", "",
         f"**Verdict: {'PASSED all 5 tests' if r['passed'] else 'FAILED, so not traded'}** "
         f"({sum(r['tests'].values())}/5)", "", "## Rules (the strategy file, word for word)", "", "```", r["rules"], "```", "",
         f"Tuned on training data only: {r['grid']}. Fixed: {r['fixed']}.", "",
         "## Results on unseen test months (2018-07-01 .. 2025-06-30), after costs", "",
         "| | This strategy | Buy and hold the same assets |", "|---|---|---|",
         f"| Total return | {pct(s['total_return'])} | {pct(b['total_return'])} |",
         f"| Per year | {pct(s['cagr'])} | {pct(b['cagr'])} |",
         f"| Sharpe (above cash) | {s['sharpe']:.2f} | {b['sharpe']:.2f} |",
         f"| Max drawdown | {pct(s['max_drawdown'], False)} | {pct(b['max_drawdown'], False)} |",
         f"| NT$10,000 became (USD returns, currency moves ignored) | NT${10000 * (1 + s['total_return']):,.0f} | NT${10000 * (1 + b['total_return']):,.0f} |",
         "", "## The five tests", "", "| Test | Result |", "|---|---|"]
    for k, v in r["tests"].items():
        L.append(f"| {TEST_NAMES[k]} | {mark(v)} |")
    if not r["passed"]:
        L += ["", "Why it failed: " + "; ".join(_why(r)) + "."]
    L += ["", "## Each 6-month test period", "",
          "| Period | Settings picked | Trades opened | Return | Sharpe | Max DD | B&H return | B&H Sharpe | B&H max DD |",
          "|---|---|---|---|---|---|---|---|---|"]
    for f in r["per_fold"]:
        L.append(f"| {f['period']} | {f['settings']} | {f['trades_opened']} | {pct(f['strategy_return'])} | {f['strategy_sharpe']:.2f} | "
                 f"{pct(f['strategy_max_dd'], False)} | {pct(f['bh_return'])} | {f['bh_sharpe']:.2f} | {pct(f['bh_max_dd'], False)} |")
    L += ["", f"Higher Sharpe than buy-and-hold in {r['sharpe_wins']}/{r['periods']} periods; "
              f"smaller drawdown in {r['dd_wins']}/{r['periods']}.", "",
          "## Stress (double costs, every decision one day late)", "",
          f"Return {pct(r['stress']['total_return'])}, Sharpe {r['stress']['sharpe']:.2f}, max drawdown "
          f"{pct(r['stress']['max_drawdown'], False)}, 15% brake hit: {'yes' if r['stress_brake_hit'] else 'no'}.", "",
          "## Every setting moved 20% (one at a time, same tuned picks otherwise)", "",
          "| Setting | Change | Return | Sharpe | Max DD | 15% brake hit | OK |", "|---|---|---|---|---|---|---|"]
    for p in r["plateau"]:
        note = " (whole number: unchanged)" if p["unchanged_whole_number"] else ""
        L.append(f"| {p['setting']} | {p['change']}{note} | {pct(p['return'])} | {p['sharpe']:.2f} | {pct(p['max_dd'], False)} | {'YES' if p['brake_hit'] else 'no'} | {mark(p['ok'])} |")
    rnd = r["random"]
    L += ["", "## Random test", "",
          f"Score (sum of size x trade return) {rnd['score']:.3f}; random median {rnd['random_median']:.3f}, "
          f"random 95th percentile {rnd['random_95th']:.3f}. Beat {rnd['percentile']:.1%} of 1,000 random versions.", "",
          "## Crashes", "", "| Window | Strategy return | Strategy max DD | B&H return | B&H max DD |", "|---|---|---|---|---|"]
    for k, c in r["crashes"].items():
        L.append(f"| {k} | {pct(c['strategy_return'])} | {pct(c['strategy_max_dd'], False)} | {pct(c['bh_return'])} | {pct(c['bh_max_dd'], False)} |")
    ts = r["trade_summary"]
    L += ["", "## Trades", "",
          f"{ts['count']} trades, {ts['win_rate']:.0%} winners, held {ts['avg_days_held']:.1f} days on average, "
          f"in the market {r['time_in_market_share']:.0%} of position-days / calendar days. {ts['orders']} orders; "
          f"costs paid about {ts['cost_paid_estimate']:,.0f} (NT$ equivalent, ESTIMATE).", "",
          "| Asset | Trades | Profit |", "|---|---|---|"]
    for a, v in ts["by_asset"].items():
        L.append(f"| {a} | {v['count']} | {v['sum']:+,.0f} |")
    L += ["", "| Exit reason | Trades | Profit |", "|---|---|---|"]
    for a, v in ts["by_exit"].items():
        L.append(f"| {a} | {v['count']} | {v['sum']:+,.0f} |")
    ev = r["kill_switch_events"]
    L += ["", f"## Kill switch ({len(ev)} events)", ""]
    L += [f"- {e['time']}: {'; '.join(e['reasons'])} (off until {', '.join(e['off_until'])})" for e in ev] or ["- none"]
    L += ["", "## Files", "", "- `trades.csv`: every trade (entry, exit, prices, costs, profit, exit reason)",
          "- `orders.csv`: every order (date, side, quantity, price, cost rate, reason)",
          "- `trades_stress.csv`: every trade of the stress run", "- `equity.csv`: daily equity, strategy vs buy-and-hold vs stress",
          "- `orders_buy_and_hold.csv`: the benchmark's orders", "- `result.json`: all numbers above", ""]
    return "\n".join(L)


def summary_md(summary: dict, results: list[dict], cfg: dict) -> str:
    c = cfg["costs"]
    trade = summary["trade"]
    L = ["# US stocks + crypto: exam results", "",
         f"Run {summary['run_at']} UTC. Data {summary['data']['first_day']} .. {summary['data']['last_day']} "
         f"(Yahoo Finance daily prices with dividends; FRED 3-month T-bill rate for cash).", "",
         f"## Verdict: {'one strategy passed; next is 30 days of paper trading' if trade else 'NO TRADING'}", ""]
    if not trade:
        if summary["selected"]:
            L.append(f"{summary['selected']} passed all five tests but failed the hold-out, so nothing trades.")
        else:
            L.append("No strategy passed all five tests, so the hold-out was not used and nothing trades.")
        L.append("")
    L += [f"Test months: {summary['test_span'][0]} .. {summary['test_span'][1]} (14 periods of 6 months, each tuned "
          f"only on the 36 months before it). Costs per fill: stocks {c['stock_per_fill']:.2%}, crypto "
          f"{c['crypto_per_fill']:.2%} (ESTIMATES). Cash earns the T-bill rate minus {c['cash_fund_fee_per_year']:.2%}/yr.", "",
          "| Strategy | Assets | 1 | 2 | 3 | 4 | 5 | Return | Sharpe | Max DD | B&H same assets: return / Sharpe / max DD |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        s, b, t = r["strategy"], r["buy_and_hold"], r["tests"]
        L.append(f"| [{r['name']}]({r['id']}/report.md) | {', '.join(r['universe'])} | " +
                 " | ".join("✔" if t[k] else "✘" for k in TEST_NAMES) +
                 f" | {pct(s['total_return'])} | {s['sharpe']:.2f} | {pct(s['max_drawdown'], False)} | "
                 f"{pct(b['total_return'])} / {b['sharpe']:.2f} / {pct(b['max_drawdown'], False)} |")
    L += ["", "Tests: " + "; ".join(v for v in TEST_NAMES.values()) + ".", "",
          "## Why each one failed", ""]
    for r in results:
        L.append(f"- **{r['name']}**: " + ("passed all five." if r["passed"] else "; ".join(_why(r)) + "."))
    best = max(results, key=lambda r: (sum(r["tests"].values()), r["strategy"]["sharpe"]))
    if not best["passed"]:
        brakes = sum(p["brake_hit"] for p in best["plateau"])
        s, b = best["strategy"], best["buy_and_hold"]
        L += ["", f"## Closest: {best['name']} ({sum(best['tests'].values())}/5)", "",
              f"Over all 7 test years it had a better Sharpe than buy-and-hold ({s['sharpe']:.2f} vs {b['sharpe']:.2f}) and a much "
              f"smaller worst drop ({pct(s['max_drawdown'], False)} vs {pct(b['max_drawdown'], False)}), but it made far less money "
              f"({pct(s['total_return'])} vs {pct(b['total_return'])}) and won on Sharpe in only {best['sharpe_wins']} of "
              f"{best['periods']} periods. In strong rising markets it lags, which is what test 2 checks.",
              f"Risk flag: {brakes} of its {len(best['plateau'])} versions with a setting moved 20% hit the 15% brake "
              f"(test 4 counts only profit and Sharpe, so it still passed). It sits close to your brake.",
              "The rules are not loosened after seeing results, so it does not trade."]
    L += ["", "## Buy and hold, same test months, for reference", "", "| Holding | Return | Per year | Sharpe | Max DD |",
          "|---|---|---|---|---|"]
    for k, m in summary["references"].items():
        L.append(f"| {k} | {pct(m['total_return'])} | {pct(m['cagr'])} | {m['sharpe']:.2f} | {pct(m['max_drawdown'], False)} |")
    h = summary["holdout"]
    if h:
        L += ["", f"## Hold-out ({h['periods'][0].split(' ..')[0]} .. {summary['data']['last_day']}), used once for {h['name']}", "",
              f"Result: **{'PASSED' if h['passed'] else 'FAILED'}**. Return {pct(h['strategy']['total_return'])}, Sharpe "
              f"{h['strategy']['sharpe']:.2f}, max DD {pct(h['strategy']['max_drawdown'], False)}; buy-and-hold same assets "
              f"{pct(h['buy_and_hold']['total_return'])}, Sharpe {h['buy_and_hold']['sharpe']:.2f}, max DD "
              f"{pct(h['buy_and_hold']['max_drawdown'], False)}. 15% brake hit: {'yes' if h['brake_hit'] else 'no'}. "
              f"Settings picked: {h['picks']}. Trades in `{h['id']}/holdout_trades.csv`."]
    L += ["", "## Read this before trusting any number", "",
          "- Every trade and order of every strategy is in its folder (`trades.csv`, `orders.csv`).",
          "- Costs and the T-bill fund fee are ESTIMATES. Returns are in US dollars; NT$/US$ moves are ignored.",
          "- The kill switch is checked once a day at the close in this test; live it would check more often, "
          "so a drop can overshoot 15% before it is caught (it did in some runs).",
          "- Sharpe is measured above cash: an account sitting fully in T-bills scores 0.",
          "- Before the exam, the code was run once on the test months with middle settings to check it works. "
          "No rule, setting or strategy was changed after that run.",
          "- I know the broad history of these markets from training, so the list of six strategies is not free of "
          "hindsight. The hold-out and the random test are the guards against that.",
          "- Sending money from Taiwan to a US broker usually costs a bank wire fee (often several hundred NT$), "
          "large next to NT$10,000. That is not in these numbers.", ""]
    return "\n".join(L)


def write_all(summary, results, out, cfg) -> None:
    for r in results:
        (out / r["id"] / "report.md").write_text(strategy_md(r, cfg))
    (out / "SUMMARY.md").write_text(summary_md(summary, results, cfg))
