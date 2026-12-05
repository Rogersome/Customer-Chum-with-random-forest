"""Plain-English report of the exam, with the strategy next to buy-and-hold."""
from __future__ import annotations


def _p(x):
    return f"{x:+.1%}" if isinstance(x, (int, float)) else str(x)


def _d(x):
    return f"{x:.1%}"


def _ok(b):
    return "PASS" if b else "FAIL"


def exam_markdown(r: dict, cfg: dict) -> str:
    t, s, b = r["tests"], r["strategy"], r["buy_and_hold"]
    rnd, st = r["random"], r["stress"]
    n = r["periods"]
    verdict = ("PASSED: all 5 tests. The bot may paper trade; real money still needs 30 paper days and your \"go live\"."
               if r["passed"] else
               "FAILED: the bot REFUSES TO TRADE this strategy. Nothing below is a reason to override that.")
    lines = [
        f"# Exam report: attempt {r['attempt']} of at most {r['max_attempts']}",
        "",
        f"Run at {r['run_at']} UTC. Data: {r['data']['source']}; {r['data']['bars']} bars "
        f"({r['data']['first'][:10]} to {r['data']['last_close'][:10]}), {r['data']['filled_bars']} missing bars treated as stale data.",
        f"Costs: entries wait in the order book and pay the maker fee {r['costs']['entry_fee']:.2%}, and only fill if price trades "
        f"{r['costs']['entry_must_trade_through']:.2%} through them; every exit pays the taker fee {r['costs']['fee_per_fill']:.2%} "
        f"+ slippage {r['costs']['slippage_per_fill_ESTIMATE']:.2%} (ESTIMATE). Fees are MAX's starter level.",
        "Only unseen test months count. Settings were tuned on the 18 months before each test period.",
        "",
        f"## Verdict: {verdict}",
        "",
        "| # | Test | Result | |",
        "|---|---|---|---|",
        f"| 1 | Walk-forward: profitable over {r['data']['test_years']:.1f} years of unseen months, no 15% brake | "
        f"{_p(s['total_return'])} total, Sharpe {s['sharpe']:.2f}, brake hit: {'yes' if r['brake_hit'] else 'no'} | {_ok(t['1_walk_forward'])} |",
        f"| 2 | Beat buy-and-hold in most of {n} test periods | higher Sharpe in {r['sharpe_wins']}/{n}, "
        f"smaller drawdown in {r['dd_wins']}/{n} (both in {r['both_wins']}/{n}) | {_ok(t['2_beat_buy_and_hold'])} |",
        f"| 3 | Double fees + every signal 1 bar late | {_p(st['total_return'])} total, Sharpe {st['sharpe']:.2f}, "
        f"brake hit: {'yes' if r['stress_brake_hit'] else 'no'} | {_ok(t['3_stress'])} |",
        f"| 4 | Every setting moved 20% each way ({len(r['plateau'])} versions) | "
        f"{sum(p['ok'] for p in r['plateau'])}/{len(r['plateau'])} stayed profitable with 70%+ of the Sharpe | {_ok(t['4_plateau'])} |",
        f"| 5 | Beat 1,000 random strategies (same trades, holding times, sizes) | "
        f"beat {rnd['percentile']:.1%} of them (needs 95%) | {_ok(t['5_random'])} |",
        "",
        "## Strategy next to buy-and-hold (all unseen test months, after costs)",
        "",
        "| | Strategy | Buy-and-hold BTC |",
        "|---|---|---|",
        f"| Total return | {_p(s['total_return'])} | {_p(b['total_return'])} |",
        f"| Per year | {_p(s['cagr'])} | {_p(b['cagr'])} |",
        f"| Sharpe | {s['sharpe']:.2f} | {b['sharpe']:.2f} |",
        f"| Worst drop from a peak | {_d(s['max_drawdown'])} | {_d(b['max_drawdown'])} |",
        f"| Trades | {r['trades']['count']} (won {r['trades']['win_rate']:.0%}) | 1 |",
        f"| Time holding BTC | {r['exposure']:.0%} | 100% |",
        "",
        "Note: the strategy risks 1% per trade and holds at most 1/3 of capital per trade, so it is",
        "out of the market most of the time. Its returns and drawdowns are therefore much smaller than",
        "buy-and-hold's. Sharpe compares return per unit of risk, so it is the fairer comparison.",
        "",
        "## The two crashes from your final check",
        "",
        "| Window | Strategy return | Strategy worst drop | Buy-and-hold return | Buy-and-hold worst drop |",
        "|---|---|---|---|---|",
    ]
    for name, w in r["crashes"].items():
        lines.append(f"| {name} | {_p(w['strategy_return'])} | {_d(w['strategy_max_dd'])} | {_p(w['bh_return'])} | {_d(w['bh_max_dd'])} |")
    lines += ["", "## Every test period", "",
              "| Period | Trades | Strategy | Sharpe | Worst drop | Buy-and-hold | Sharpe | Worst drop |",
              "|---|---|---|---|---|---|---|---|"]
    for f in r["per_fold"]:
        lines.append(f"| {f['period']} | {f['trades']} | {_p(f['strategy_return'])} | {f['strategy_sharpe']:.2f} | "
                     f"{_d(f['strategy_max_dd'])} | {_p(f['bh_return'])} | {f['bh_sharpe']:.2f} | {_d(f['bh_max_dd'])} |")
    lines += ["", "## Test 4 detail: each setting moved 20% down and up", "",
              "| Setting | Value | Return | Sharpe | OK |", "|---|---|---|---|---|"]
    for p in r["plateau"]:
        v = p["value"] if isinstance(p["value"], str) else f"{p['value']:.4g}"
        lines.append(f"| {p['setting']} | {v} | {_p(p['return'])} | {p['sharpe']:.2f} | {'yes' if p['ok'] else 'NO'} |")
    lines += ["", "## Test 5 detail", "",
              f"Strategy score {rnd['score']:+.4f}; random median {rnd['random_median']:+.4f}; "
              f"random 95th percentile {rnd['random_95th']:+.4f}. (Score = sum of position size x trade return after costs.)",
              "", "## Kill switch events during the test months", ""]
    if r["kill_switch_events"]:
        for e in r["kill_switch_events"]:
            lines.append(f"- {e['time'][:16]} UTC: {'; '.join(e['reasons'])} (off until {', '.join(e['off_until'])})")
    else:
        lines.append("- none")
    lines += ["", "## Settings picked for each test period (tuned on the 18 months before it)", ""]
    for f, p in zip(r["per_fold"], r["picks"]):
        short = ", ".join(f"{k.split('.', 1)[1]}={v}" for k, v in p.items())
        lines.append(f"- {f['period']}: {short}")
    return "\n".join(lines) + "\n"
