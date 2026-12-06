"""Exam for the US stocks + crypto strategies (rules fixed in multi/PLAN.md before any data was loaded).

Every candidate takes the same five tests. Only unseen test months count.

  1. WALK-FORWARD   Tune on the 36 months before each 6-month test period, then trade that period.
                    One continuous account from 2018-07-01 to 2025-06-30: equity, open positions and
                    the kill switch carry from one period to the next (as a live bot would).
                    Pass: profitable after costs and never hits the 15% brake.
  2. BEAT BUY-AND-HOLD  Benchmark = the same assets in equal weights, rebalanced monthly, after costs,
                    no stops, no kill switch. Pass: higher Sharpe in more than half of the test
                    periods AND (separately) smaller max drawdown in more than half.
  3. STRESS         Same tuned settings, double costs, every decision one day late.
                    Pass: still profitable and never hits the 15% brake.
  4. PLATEAU        Every setting moved 20% down and 20% up, one at a time.
                    Pass: every version profitable and keeps 70%+ of the Sharpe.
  5. RANDOM         1,000 random versions: the same trades (same asset, holding time and size)
                    entered on random days of the test months. Pass: beats 95% of them.

HOLD-OUT  2025-07-01 to the latest data is used once, only for the strategy selected by the rule:
          highest walk-forward Sharpe among strategies that pass all five tests.
          Pass: profitable after costs, no 15% brake.

Sharpe here = yearly return above cash (T-bill fund) / its volatility, from daily values.
Run:  python -m multi.exam
"""
from __future__ import annotations

import itertools
import json
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from bot import settings

from . import data
from .context import CRYPTO, Ctx
from .sim import Sim
from .strategies import ALL

CONFIG = settings.ROOT / "multi" / "config.yaml"
OUT = settings.REPORTS_DIR / "multi"
INT_KEYS = {"L", "M", "K", "N", "vol_days", "cov_days", "trend", "exit_sma", "max_days", "rsi_days", "atr_days"}


def load_cfg() -> dict:
    return settings.load(CONFIG)


# ---------------------------------------------------------------- numbers
def stats(eq: pd.Series, equity0: float, ctx: Ctx) -> dict:
    curve = np.concatenate([[equity0], eq.values])
    r = np.diff(curve) / curve[:-1]
    i0 = ctx.index_at(eq.index[0])
    ex = r - ctx.cash_daily[i0:i0 + len(eq)]
    sd = ex.std()
    sharpe = float(ex.mean() / sd * np.sqrt(365)) if sd > 1e-10 else 0.0
    dd = float(np.max(1 - curve / np.maximum.accumulate(curve)))
    years = len(eq) / 365.25
    total = float(curve[-1] / equity0 - 1)
    cagr = float((curve[-1] / equity0) ** (1 / years) - 1) if curve[-1] > 0 else -1.0
    return {"total_return": total, "cagr": cagr, "sharpe": sharpe, "max_drawdown": dd, "years": years}


def slice_stats(eq: pd.Series, a: int, b: int, equity0: float, ctx: Ctx) -> dict:
    """Stats of the part of a continuous equity curve between day indexes a (incl.) and b (excl.)."""
    pos0 = a - ctx.index_at(eq.index[0])
    start_equity = equity0 if pos0 == 0 else float(eq.iloc[pos0 - 1])
    return stats(eq.iloc[pos0:pos0 + (b - a)], start_equity, ctx)


def _round(key, v):
    return int(np.floor(v + 0.5)) if key in INT_KEYS else float(v)


# ---------------------------------------------------------------- pieces
class Scheduled:
    """Uses each test period's tuned settings from the first day of that period."""

    def __init__(self, strategy, starts: list[int], params: list[dict]):
        self.s, self.starts, self.params = strategy, np.asarray(starts), params
        self.NAME, self.UNIVERSE = strategy.NAME, strategy.UNIVERSE

    def targets(self, ctx, t, p, held, state):
        k = max(0, int(np.searchsorted(self.starts, t, side="right")) - 1)
        return self.s.targets(ctx, t, self.params[k], held, state)


class Benchmark:
    """Buy and hold the same assets in equal weights, rebalanced on the first US trading day of each month."""
    NAME = "Buy and hold"

    def __init__(self, universe):
        self.UNIVERSE = universe

    def targets(self, ctx, t, p, held, state):
        if state.get("started") and not ctx.month_start[t]:
            return None
        names = [a for a in self.UNIVERSE if ctx.available(a, t)]
        state["started"] = True
        return {a: 1.0 / len(names) for a in names}


def folds(ctx: Ctx, ec: dict, start, end) -> list[dict]:
    out, a, end = [], pd.Timestamp(start), pd.Timestamp(end)
    while a < end:
        b = min(a + pd.DateOffset(months=int(ec["test_months"])), end)
        tr = a - pd.DateOffset(months=int(ec["train_months"]))
        out.append({"label": f"{a:%Y-%m-%d} .. {b - pd.Timedelta(days=1):%Y-%m-%d}",
                    "train": (ctx.index_at(tr), ctx.index_at(a)), "test": (ctx.index_at(a), ctx.index_at(b))})
        a = b
    return out


def tune(ctx, S, cfg, train, equity0) -> tuple[dict, float]:
    best, best_sharpe, keys = None, -np.inf, list(S.GRID)
    for combo in itertools.product(*S.GRID.values()):
        p = {**S.FIXED, **dict(zip(keys, combo))}
        r = Sim(ctx, S, p, cfg).run(*train, equity0)
        sh = stats(r.equity, equity0, ctx)["sharpe"]
        if sh > best_sharpe:
            best, best_sharpe = p, sh
    return best, float(best_sharpe)


def walk_forward(ctx, S, cfg, fl, equity0, picks=None, cost_mult=1.0, delay=0, log=None) -> dict:
    train_sharpes = []
    if picks is None:
        picks = []
        for fd in fl:
            p, sh = tune(ctx, S, cfg, fd["train"], equity0)
            picks.append(p)
            train_sharpes.append(sh)
            if log:
                log(f"    {fd['label']}: picked {{{', '.join(f'{k}={p[k]}' for k in S.GRID)}}} (training Sharpe {sh:.2f})")
    sched = Scheduled(S, [fd["test"][0] for fd in fl], picks)
    span = (fl[0]["test"][0], fl[-1]["test"][1])
    r = Sim(ctx, sched, picks[0], cfg, cost_mult=cost_mult, delay=delay).run(*span, equity0)
    return {"equity": r.equity, "trades": r.trades, "orders": r.orders, "ks_events": r.ks_events,
            "picks": picks, "train_sharpes": train_sharpes, "metrics": stats(r.equity, equity0, ctx),
            "brake_hit": any("drawdown from peak" in x for e in r.ks_events for x in e["reasons"])}


def benchmark(ctx, universe, cfg, span, equity0) -> dict:
    r = Sim(ctx, Benchmark(universe), {}, cfg, use_stops=False, use_kill_switch=False).run(*span, equity0)
    return {"equity": r.equity, "trades": r.trades, "orders": r.orders, "metrics": stats(r.equity, equity0, ctx)}


def random_test(ctx, cfg, trades, span, n, seed) -> dict:
    """Score = sum over trades of (share of equity at entry x trade return after costs).
    Random versions keep each trade's asset, holding time and size, and pick a random entry day."""
    if not trades:
        return {"score": 0.0, "percentile": 0.0, "random_median": float("nan"), "random_95th": float("nan")}
    rng = np.random.default_rng(seed)
    O, C, T = ctx.arr("open"), ctx.arr("close"), ctx._trad
    s, e = span
    score = float(sum(t["weight_at_entry"] * t["return"] for t in trades))
    scores = np.zeros(n)
    c = cfg["costs"]
    for tr in trades:
        j, h, w = ctx.col(tr["asset"]), int(tr["days_held"]), tr["weight_at_entry"]
        cost = c["crypto_per_fill"] if tr["asset"] in CRYPTO else c["stock_per_fill"]
        valid = np.flatnonzero(T[s:e - h, j]) + s
        if len(valid) == 0:
            continue
        ent = valid[rng.integers(0, len(valid), n)]
        exit_px = O[ent + h, j] if h > 0 else C[ent, j]
        scores += w * (exit_px * (1 - cost) / (O[ent, j] * (1 + cost)) - 1)
    return {"score": score, "percentile": float(np.mean(scores < score)),
            "random_median": float(np.median(scores)), "random_95th": float(np.quantile(scores, 0.95))}


def plateau(ctx, S, cfg, fl, equity0, base, wiggle, keep) -> list[dict]:
    out = []
    keys = [(k, "tuned") for k in S.GRID] + [(k, "fixed") for k, v in S.FIXED.items() if isinstance(v, (int, float))]
    keys.append(("stops.atr_days", "config"))
    base_sharpe = base["metrics"]["sharpe"]
    for key, kind in keys:
        for factor in (1 - wiggle, 1 + wiggle):
            c2, picks, unchanged = cfg, base["picks"], False
            if kind == "config":
                v0 = cfg["stops"]["atr_days"]
                v = _round("atr_days", v0 * factor)
                c2 = settings.with_overrides(cfg, {key: v})
                unchanged, shown = v == v0, f"{v0} -> {v}"
            else:
                picks = [{**p, key: _round(key, p[key] * factor)} for p in base["picks"]]
                unchanged = all(p[key] == q[key] for p, q in zip(picks, base["picks"]))
                if kind == "tuned":
                    shown = f"tuned value x{factor:.1f}"
                else:
                    shown = f"{S.FIXED[key]:g} -> {picks[0][key]:g}"
            res = walk_forward(ctx, S, c2, fl, equity0, picks=picks)
            m = res["metrics"]
            ok = m["total_return"] > 0 and base_sharpe > 0 and m["sharpe"] >= keep * base_sharpe
            out.append({"setting": key, "change": shown, "unchanged_whole_number": unchanged,
                        "return": m["total_return"], "sharpe": m["sharpe"], "max_dd": m["max_drawdown"],
                        "brake_hit": res["brake_hit"], "ok": bool(ok)})
    return out


def window(eq, bench, a, b, ctx, equity0) -> dict:
    ia, ib = ctx.index_at(a), ctx.index_at(b)
    s, bm = slice_stats(eq, ia, ib, equity0, ctx), slice_stats(bench, ia, ib, equity0, ctx)
    return {"strategy_return": s["total_return"], "strategy_max_dd": s["max_drawdown"],
            "bh_return": bm["total_return"], "bh_max_dd": bm["max_drawdown"]}


# ---------------------------------------------------------------- one strategy
def examine(ctx, S, cfg, fl, equity0, log=print) -> dict:
    ec = cfg["exam"]
    span = (fl[0]["test"][0], fl[-1]["test"][1])
    log(f"\n== {S.NAME} ({', '.join(S.UNIVERSE)})")
    log("  Test 1: walk-forward (tuning on the 36 months before each period)")
    base = walk_forward(ctx, S, cfg, fl, equity0, log=log)
    bench = benchmark(ctx, S.UNIVERSE, cfg, span, equity0)
    sm, bm = base["metrics"], bench["metrics"]
    t1 = sm["total_return"] > 0 and not base["brake_hit"]

    per_fold = []
    for k, fd in enumerate(fl):
        a, b = fd["test"]
        fs, fb = slice_stats(base["equity"], a, b, equity0, ctx), slice_stats(bench["equity"], a, b, equity0, ctx)
        n_tr = sum(1 for t in base["trades"] if a <= t["entry_t"] < b)
        per_fold.append({"period": fd["label"], "settings": {k2: base["picks"][k][k2] for k2 in S.GRID},
                         "train_sharpe": base["train_sharpes"][k], "trades_opened": n_tr,
                         "strategy_return": fs["total_return"], "strategy_sharpe": fs["sharpe"], "strategy_max_dd": fs["max_drawdown"],
                         "bh_return": fb["total_return"], "bh_sharpe": fb["sharpe"], "bh_max_dd": fb["max_drawdown"]})
    sharpe_wins = sum(f["strategy_sharpe"] > f["bh_sharpe"] for f in per_fold)
    dd_wins = sum(f["strategy_max_dd"] < f["bh_max_dd"] for f in per_fold)
    t2 = sharpe_wins > len(per_fold) / 2 and dd_wins > len(per_fold) / 2

    log("  Test 3: double costs + one day late")
    stress = walk_forward(ctx, S, cfg, fl, equity0, picks=base["picks"],
                          cost_mult=float(ec["stress_cost_multiplier"]), delay=int(ec["stress_delay_days"]))
    t3 = stress["metrics"]["total_return"] > 0 and not stress["brake_hit"]

    log("  Test 4: every setting -20% / +20%")
    plat = plateau(ctx, S, cfg, fl, equity0, base, float(ec["parameter_wiggle"]), float(ec["plateau_min_sharpe_kept"]))
    t4 = all(p["ok"] for p in plat)

    log("  Test 5: 1,000 random versions")
    rnd = random_test(ctx, cfg, base["trades"], span, int(ec["random_strategies"]), int(ec["random_seed"]))
    t5 = len(base["trades"]) > 0 and rnd["percentile"] >= 1 - float(ec["must_rank_in_top"])

    tests = {"1_walk_forward": bool(t1), "2_beat_buy_and_hold": bool(t2), "3_stress": bool(t3),
             "4_plateau": bool(t4), "5_random": bool(t5)}
    trades = pd.DataFrame(base["trades"])
    days = span[1] - span[0]
    log(f"  -> {sum(tests.values())}/5 passed {tests}")
    log(f"     strategy {sm['total_return']:+.1%} Sharpe {sm['sharpe']:.2f} max DD {sm['max_drawdown']:.1%} | "
        f"buy-and-hold {bm['total_return']:+.1%} Sharpe {bm['sharpe']:.2f} max DD {bm['max_drawdown']:.1%}")
    return {
        "id": S.__name__.split(".")[-1], "name": S.NAME, "universe": S.UNIVERSE, "rules": (S.__doc__ or "").strip(),
        "grid": S.GRID, "fixed": S.FIXED, "tests": tests, "passed": all(tests.values()),
        "strategy": sm, "buy_and_hold": bm, "brake_hit": base["brake_hit"], "kill_switch_events": base["ks_events"],
        "stress": stress["metrics"], "stress_brake_hit": stress["brake_hit"], "stress_kill_switch_events": stress["ks_events"],
        "sharpe_wins": sharpe_wins, "dd_wins": dd_wins, "periods": len(per_fold), "per_fold": per_fold,
        "plateau": plat, "random": rnd,
        "crashes": {"Covid crash (2020-02-01 .. 2020-04-30)": window(base["equity"], bench["equity"], "2020-02-01", "2020-05-01", ctx, equity0),
                    "2022 bear market (2022-01-01 .. 2022-12-31)": window(base["equity"], bench["equity"], "2022-01-01", "2023-01-01", ctx, equity0)},
        "trade_summary": {
            "count": int(len(trades)),
            "win_rate": float((trades["pnl"] > 0).mean()) if len(trades) else 0.0,
            "avg_days_held": float(trades["days_held"].mean()) if len(trades) else 0.0,
            "by_asset": trades.groupby("asset")["pnl"].agg(["count", "sum"]).round(2).to_dict("index") if len(trades) else {},
            "by_exit": trades.groupby("exit_reason")["pnl"].agg(["count", "sum"]).round(2).to_dict("index") if len(trades) else {},
            "orders": len(base["orders"]),
            "cost_paid_estimate": float(sum(o["qty"] * o["price"] * o["cost_rate"] for o in base["orders"])),
        },
        "time_in_market_share": float(sum(t["days_held"] for t in base["trades"]) / days) if len(trades) else 0.0,
        "_base": base, "_bench": bench, "_stress": stress,
    }


def holdout(ctx, S, cfg, equity0, log=print) -> dict:
    ec = cfg["exam"]
    end = ctx.index[-1] + pd.Timedelta(days=1)
    hl = folds(ctx, ec, ec["holdout_start"], end)
    log(f"\n== HOLD-OUT for {S.NAME}: {hl[0]['label'].split(' ..')[0]} .. {ctx.index[-1].date()} (used once)")
    res = walk_forward(ctx, S, cfg, hl, equity0, log=log)
    span = (hl[0]["test"][0], hl[-1]["test"][1])
    bench = benchmark(ctx, S.UNIVERSE, cfg, span, equity0)
    passed = res["metrics"]["total_return"] > 0 and not res["brake_hit"]
    log(f"  -> {'PASSED' if passed else 'FAILED'}: {res['metrics']['total_return']:+.1%} (buy-and-hold {bench['metrics']['total_return']:+.1%})")
    return {"name": S.NAME, "id": S.__name__.split(".")[-1], "passed": bool(passed), "periods": [f["label"] for f in hl],
            "picks": [{k: p[k] for k in S.GRID} for p in res["picks"]], "strategy": res["metrics"],
            "buy_and_hold": bench["metrics"], "brake_hit": res["brake_hit"], "kill_switch_events": res["ks_events"],
            "trades": res["trades"], "orders": res["orders"], "_equity": res["equity"], "_bench": bench["equity"]}


# ---------------------------------------------------------------- all
def _save_strategy(r: dict, out) -> None:
    d = out / r["id"]
    d.mkdir(parents=True, exist_ok=True)
    base, bench, stress = r.pop("_base"), r.pop("_bench"), r.pop("_stress")
    pd.DataFrame({"strategy": base["equity"], "buy_and_hold": bench["equity"], "stress": stress["equity"]}).round(4) \
        .to_csv(d / "equity.csv", index_label="date")
    cols = ["asset", "entry_date", "exit_date", "days_held", "entry_price", "exit_price", "cost_paid", "received",
            "pnl", "return", "weight_at_entry", "exit_reason"]
    pd.DataFrame(base["trades"], columns=cols).to_csv(d / "trades.csv", index=False)
    pd.DataFrame(stress["trades"], columns=cols).to_csv(d / "trades_stress.csv", index=False)
    pd.DataFrame(base["orders"]).to_csv(d / "orders.csv", index=False)
    pd.DataFrame(bench["orders"]).to_csv(d / "orders_buy_and_hold.csv", index=False)
    (d / "result.json").write_text(json.dumps(r, indent=2, default=str))


def run(log=print) -> dict:
    t0 = time.time()
    cfg = load_cfg()
    ec = cfg["exam"]
    raw = data.load(log=log)
    ctx = Ctx(raw, cfg["costs"]["cash_fund_fee_per_year"])
    equity0 = float(cfg["money"]["start_equity"])
    fl = folds(ctx, ec, ec["first_test_day"], ec["test_end"])
    log(f"data: {ctx.index[0].date()} .. {ctx.index[-1].date()}; {len(fl)} test periods "
        f"{fl[0]['label'].split(' ..')[0]} .. {fl[-1]['label'].split('.. ')[1]}")
    OUT.mkdir(parents=True, exist_ok=True)
    results = [examine(ctx, S, cfg, fl, equity0, log) for S in ALL]

    passers = [r for r in results if r["passed"]]
    selected = max(passers, key=lambda r: r["strategy"]["sharpe"]) if passers else None
    hold = None
    if selected:
        S = next(S for S in ALL if S.NAME == selected["name"])
        hold = holdout(ctx, S, cfg, equity0, log)
        d = OUT / hold["id"]
        d.mkdir(parents=True, exist_ok=True)
        cols = ["asset", "entry_date", "exit_date", "days_held", "entry_price", "exit_price", "cost_paid", "received",
                "pnl", "return", "weight_at_entry", "exit_reason"]
        pd.DataFrame(hold.pop("trades"), columns=cols).to_csv(d / "holdout_trades.csv", index=False)
        pd.DataFrame(hold.pop("orders")).to_csv(d / "holdout_orders.csv", index=False)
        pd.DataFrame({"strategy": hold.pop("_equity"), "buy_and_hold": hold.pop("_bench")}).round(4) \
            .to_csv(d / "holdout_equity.csv", index_label="date")
    else:
        log("\nNo strategy passed all five tests -> no hold-out run, no trading.")

    for r in results:
        _save_strategy(r, OUT)
    # four-asset benchmark and single assets, for the summary table
    span = (fl[0]["test"][0], fl[-1]["test"][1])
    refs = {"Buy and hold SPY+QQQ+BTC+ETH": benchmark(ctx, ["SPY", "QQQ", "BTC", "ETH"], cfg, span, equity0)["metrics"]}
    for a in ("SPY", "QQQ", "BTC", "ETH"):
        refs[f"Buy and hold {a} only"] = benchmark(ctx, [a], cfg, span, equity0)["metrics"]
    trade_ok = bool(selected and hold and hold["passed"])
    summary = {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data": {"prices": "Yahoo Finance daily (dividend/split adjusted), see data/multi/manifest.json",
                 "cash": "FRED DTB3 3-month T-bill rate", "first_day": str(ctx.index[0].date()), "last_day": str(ctx.index[-1].date())},
        "test_span": [str(ctx.index[span[0]].date()), str(ctx.index[span[1] - 1].date())],
        "costs_ESTIMATES": cfg["costs"], "start_equity_ntd": equity0,
        "results": [{k: r[k] for k in ("id", "name", "universe", "tests", "passed", "strategy", "buy_and_hold",
                                       "sharpe_wins", "dd_wins", "periods", "brake_hit", "stress", "random")} for r in results],
        "references": refs,
        "selected": selected["name"] if selected else None,
        "holdout": hold,
        "trade": trade_ok,
        "seconds": round(time.time() - t0, 1),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    (OUT / "gate.json").write_text(json.dumps(
        {"trade": trade_ok, "strategy": selected["name"] if trade_ok else None, "run_at": summary["run_at"],
         "next_step": "30 days of paper trading, then you type 'go live'" if trade_ok else "no trading",
         "report": "reports/multi/SUMMARY.md"}, indent=2))
    from .report import write_all
    write_all(summary, results, OUT, cfg)
    log(f"\ndone in {summary['seconds']}s; trade={trade_ok}")
    return summary


if __name__ == "__main__":
    run()
