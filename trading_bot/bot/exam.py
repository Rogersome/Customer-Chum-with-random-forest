"""The exam. Five tests on real data with fees and slippage. Fail any -> no trading.

  1. WALK-FORWARD   Tune on 18 months, test on the next 6 unseen months, roll
                    forward, repeat. Only the unseen test months count.
                    Pass: profitable after costs over all test months combined,
                    on 5+ years of test months, without hitting the 15% brake.
  2. BEAT BUY-AND-HOLD  In most (more than half of) test periods, a higher
                    Sharpe than buying and holding BTC, AND (separately) in most
                    test periods a smaller max drawdown. Both after costs.
  3. STRESS         Same test months with double fees and every signal one bar late.
                    Pass: still profitable and never hits the 15% brake.
  4. PLATEAU        Every setting moved 20% down and 20% up, one at a time.
                    Pass: every version stays profitable and keeps 70%+ of the Sharpe.
  5. RANDOM         1,000 random strategies with the same number of trades, the same
                    holding times and the same position sizes, entering at random bars.
                    Pass: the strategy beats at least 95% of them (top 5%).

Run:  python -m bot.exam            (writes reports/exam_report.md and reports/exam_result.json)
"""
from __future__ import annotations

import itertools
import json
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import history, settings
from .backtest import Sim, buy_and_hold, metrics
from .kill_switch import KillSwitch
from .market import Market

GRID = {  # the only settings tuned on training data (attempt 2: RANGING no longer trades)
    "strategies.calm.breakout_bars": [10, 20, 30, 40],
    "strategies.calm.stop_atrs": [2.0, 3.0, 4.0],
}
MIN_TRAIN_TRADES = 10

# Test 4 wiggles every setting. For "top X%" and ratio thresholds the wiggled
# quantity is the X% / the excess over 1, so 20% stays meaningful.
WIGGLE = [
    ("strategies.calm.breakout_bars", "int"), ("strategies.calm.stop_atrs", "float"),
    ("strategies.nervous.size_multiplier", "float"),
    ("strategies.nervous.stop_multiplier", "float"), ("strategies.nervous.breakout_multiplier", "float"),
    ("regime.bars_that_must_agree_before_switching", "int"), ("regime.atr_bars", "int"),
    ("regime.volatility_lookback_bars", "int"), ("regime.low_volatility_below_percentile", "float"),
    ("regime.free_fall_volatility_percentile", "top"), ("regime.free_fall_drop_from_20_day_high", "float"),
    ("regime.twenty_days_in_bars", "int"), ("regime.rising_fast_ratio", "excess"),
    ("regime.trend_bars", "int"), ("regime.clear_trend_atrs", "float"), ("regime.no_trend_atrs", "float"),
    ("regime.band_bars", "int"), ("regime.band_max_width_atrs", "float"),
]


def _get(cfg, dotted):
    node = cfg
    for k in dotted.split("."):
        node = node[k]
    return node


def _wiggle(value, kind, factor):
    if kind == "int":
        return max(1, int(round(value * factor)))
    if kind == "top":
        return 1 - (1 - value) * factor
    if kind == "excess":
        return 1 + (value - 1) * factor
    return value * factor


def folds(m: Market, cfg: dict) -> list[dict]:
    ec = cfg["exam"]
    first_valid = int(np.argmax(m.f["vol_rank"].notna().values))
    start = pd.Timestamp(ec["first_test_start"], tz="UTC")
    out = []
    while True:
        test_s = m.index_at(start)
        end_ts = start + pd.DateOffset(months=int(ec["test_months"]))
        test_e = min(m.index_at(end_ts), len(m))
        if test_s >= len(m) - 6:
            break
        train_s = max(first_valid, m.index_at(start - pd.DateOffset(months=int(ec["train_months"]))))
        out.append({"label": f"{start:%Y-%m}..{(end_ts - pd.Timedelta(days=1)):%Y-%m}",
                    "train": (train_s, test_s), "test": (test_s, test_e)})
        if test_e >= len(m):
            break
        start = end_ts
    return out


def tune(m: Market, cfg: dict, train: tuple[int, int], equity0: float) -> tuple[dict, float]:
    best, best_sharpe = None, -np.inf
    keys = list(GRID)
    for combo in itertools.product(*GRID.values()):
        ov = dict(zip(keys, combo))
        c = settings.with_overrides(cfg, ov)
        r = Sim(m, c).run(*train, equity0)
        if len(r.trades) < MIN_TRAIN_TRADES:
            continue
        s = metrics(r.equity, equity0)["sharpe"]
        if s > best_sharpe:
            best, best_sharpe = ov, s
    if best is None:  # not enough trades anywhere: keep the config's settings
        best = {k: _get(cfg, k) for k in keys}
        best_sharpe = float("nan")
    return best, best_sharpe


def walk_forward(m: Market, cfg: dict, fold_list: list[dict], equity0: float, chosen: list[dict] | None = None,
                 fee_mult: float = 1.0, delay: int = 0, extra: dict | None = None, log=None) -> dict:
    """Run every test window in order; equity and the kill switch carry over between windows."""
    ks = KillSwitch(cfg["kill_switch"])
    equity, curves, trades, per_fold, picks = equity0, [], [], [], []
    for k, fd in enumerate(fold_list):
        if chosen is None:
            ov, train_sharpe = tune(m, cfg, fd["train"], equity0)
            if log:
                log(f"  fold {fd['label']}: picked {ov} (train Sharpe {train_sharpe:.2f})")
        else:
            ov, train_sharpe = dict(chosen[k]), float("nan")
        if extra:
            ov = {**ov, **{key: (fn(ov[key]) if callable(fn) else fn) for key, fn in extra.items()}}
        picks.append(ov)
        c = settings.with_overrides(cfg, ov)
        sim = Sim(m, c, fee_mult=fee_mult, delay=delay, ks=ks)
        r = sim.run(*fd["test"], equity)
        bh = buy_and_hold(m, cfg, *fd["test"], equity0, fee_mult)
        fm, bm = metrics(r.equity, equity), metrics(bh, equity0)
        per_fold.append({"period": fd["label"], "trades": len(r.trades), "strategy_return": fm["total_return"],
                         "strategy_sharpe": fm["sharpe"], "strategy_max_dd": fm["max_drawdown"],
                         "bh_return": bm["total_return"], "bh_sharpe": bm["sharpe"], "bh_max_dd": bm["max_drawdown"],
                         "train_sharpe": train_sharpe})
        trades += r.trades
        curves.append(r.equity)
        equity = r.end_equity
    curve = pd.concat(curves)
    return {"equity": curve, "trades": trades, "per_fold": per_fold, "picks": picks,
            "metrics": metrics(curve, equity0), "ks_events": ks.events,
            "brake_hit": any("drawdown from peak" in r for e in ks.events for r in e["reasons"])}


def random_test(m: Market, cfg: dict, trades: list[dict], span: tuple[int, int], n_random: int, seed: int) -> dict:
    """Score = sum over trades of (position size share x trade return after costs).
    Random trades pay the same costs: maker fee to enter, taker fee + slippage to exit."""
    entry_fee, fee, slip = cfg["costs"]["entry_fee"], cfg["costs"]["fee_per_fill"], cfg["costs"]["slippage_per_fill"]
    rets = np.array([t["return"] for t in trades])
    fracs = np.array([t["position_fraction"] for t in trades])
    holds = np.array([t["bars_held"] for t in trades])
    score = float(np.sum(fracs * rets))
    rng = np.random.default_rng(seed)
    s, e = span
    scores = np.empty(n_random)
    for k in range(n_random):
        h = rng.permutation(holds)
        f = rng.permutation(fracs)
        entry_i = rng.integers(s, e - h)  # entries anywhere in the test months
        entry = m.open[entry_i] * (1 + entry_fee)
        exit_ = m.close[entry_i + h - 1] * (1 - slip) * (1 - fee)
        scores[k] = np.sum(f * (exit_ / entry - 1))
    pct = float(np.mean(scores < score))
    return {"score": score, "percentile": pct, "random_median": float(np.median(scores)),
            "random_95th": float(np.quantile(scores, 0.95))}


def window(curve: pd.Series, equity_bh: pd.Series, a: str, b: str) -> dict:
    sl = curve[(curve.index >= pd.Timestamp(a, tz="UTC")) & (curve.index < pd.Timestamp(b, tz="UTC"))]
    bl = equity_bh[(equity_bh.index >= pd.Timestamp(a, tz="UTC")) & (equity_bh.index < pd.Timestamp(b, tz="UTC"))]
    def dd(x):
        v = x.values
        return float(np.max(1 - v / np.maximum.accumulate(v)))
    return {"strategy_return": float(sl.values[-1] / sl.values[0] - 1), "strategy_max_dd": dd(sl),
            "bh_return": float(bl.values[-1] / bl.values[0] - 1), "bh_max_dd": dd(bl)}


def run(log=print) -> dict:
    t0 = time.time()
    cfg = settings.load()
    ec = cfg["exam"]
    df = history.load(settings.DATA_DIR, log=log)
    m = Market(df, cfg)
    equity0 = cfg["money"]["capital_twd"] * cfg["money"]["usdt_per_twd_for_paper"]
    fl = folds(m, cfg)
    span = (fl[0]["test"][0], fl[-1]["test"][1])
    years = (m.close_time[span[1] - 1] - m.index[span[0]]).total_seconds() / (365.25 * 86400)
    log(f"data: {len(m)} bars {m.index[0]:%Y-%m-%d}..{m.close_time[-1]:%Y-%m-%d}; "
        f"{len(fl)} test periods covering {years:.1f} years")

    log("Test 1: walk-forward (tuning each period on the 18 months before it)")
    base = walk_forward(m, cfg, fl, equity0, log=log)
    bh_all = buy_and_hold(m, cfg, *span, equity0)
    bm = metrics(bh_all, equity0)
    sm = base["metrics"]
    t1 = sm["total_return"] > 0 and years >= ec["min_years_of_real_history"] and not base["brake_hit"]

    pf = base["per_fold"]
    sharpe_wins = sum(f["strategy_sharpe"] > f["bh_sharpe"] for f in pf)
    dd_wins = sum(f["strategy_max_dd"] < f["bh_max_dd"] for f in pf)
    both_wins = sum(f["strategy_sharpe"] > f["bh_sharpe"] and f["strategy_max_dd"] < f["bh_max_dd"] for f in pf)
    t2 = sharpe_wins > len(pf) / 2 and dd_wins > len(pf) / 2

    log("Test 3: double fees + one-bar delay")
    stress = walk_forward(m, cfg, fl, equity0, chosen=base["picks"],
                          fee_mult=ec["stress_fee_multiplier"], delay=int(ec["stress_delay_bars"]))
    t3 = stress["metrics"]["total_return"] > 0 and not stress["brake_hit"]

    log("Test 4: every setting +/-20%")
    w = ec["parameter_wiggle"]
    plateau = []
    for key, kind in WIGGLE:
        for factor in (1 - w, 1 + w):
            if key.startswith("regime."):
                rcfg = settings.with_overrides(cfg, {key: _wiggle(_get(cfg, key), kind, factor)})
                res = walk_forward(Market(df, rcfg), rcfg, fl, equity0, chosen=base["picks"])
                value = _get(rcfg, key)
            elif key in GRID:
                res = walk_forward(m, cfg, fl, equity0, chosen=base["picks"],
                                   extra={key: (lambda v, kind=kind, factor=factor: _wiggle(v, kind, factor))})
                value = f"x{factor:.1f} of tuned"
            else:
                c2 = settings.with_overrides(cfg, {key: _wiggle(_get(cfg, key), kind, factor)})
                res = walk_forward(m, c2, fl, equity0, chosen=base["picks"])
                value = _get(c2, key)
            rm = res["metrics"]
            ok = rm["total_return"] > 0 and sm["sharpe"] > 0 and rm["sharpe"] >= ec["plateau_min_sharpe_kept"] * sm["sharpe"]
            plateau.append({"setting": key, "value": value, "return": rm["total_return"],
                            "sharpe": rm["sharpe"], "max_dd": rm["max_drawdown"], "ok": ok})
    t4 = all(p["ok"] for p in plateau)

    log("Test 5: random strategies")
    rnd = random_test(m, cfg, base["trades"], span, int(ec["random_strategies"]), int(ec["random_seed"]))
    t5 = len(base["trades"]) > 0 and rnd["percentile"] >= 1 - ec["must_rank_in_top"]

    trades = pd.DataFrame(base["trades"])
    crashes = {"March 2020 crash (Feb-Apr 2020)": window(base["equity"], bh_all, "2020-02-01", "2020-05-01"),
               "2022 bear market (all of 2022)": window(base["equity"], bh_all, "2022-01-01", "2023-01-01")}
    result = {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data": {"source": "Binance public archive data.binance.vision, BTCUSDT 4h, SHA-256 verified",
                 "bars": len(m), "first": str(m.index[0]), "last_close": str(m.close_time[-1]),
                 "test_years": years, "filled_bars": int(df["filled"].sum())},
        "attempt": int(ec["attempt"]), "max_attempts": int(ec["max_attempts"]),
        "costs": {"entry_fee": cfg["costs"]["entry_fee"], "fee_per_fill": cfg["costs"]["fee_per_fill"],
                  "slippage_per_fill_ESTIMATE": cfg["costs"]["slippage_per_fill"],
                  "entry_must_trade_through": cfg["costs"]["entry_must_trade_through"]},
        "tests": {"1_walk_forward": t1, "2_beat_buy_and_hold": t2, "3_stress": t3, "4_plateau": t4, "5_random": t5},
        "passed": bool(t1 and t2 and t3 and t4 and t5),
        "strategy": sm, "buy_and_hold": bm, "stress": stress["metrics"], "stress_brake_hit": stress["brake_hit"],
        "brake_hit": base["brake_hit"], "kill_switch_events": base["ks_events"],
        "sharpe_wins": sharpe_wins, "dd_wins": dd_wins, "both_wins": both_wins, "periods": len(pf),
        "per_fold": pf, "picks": base["picks"], "plateau": plateau, "random": rnd, "crashes": crashes,
        "trades": {"count": len(trades),
                   "win_rate": float((trades["pnl"] > 0).mean()) if len(trades) else 0.0,
                   "by_strategy": trades.groupby("strategy")["pnl"].agg(["count", "sum"]).round(2).to_dict("index") if len(trades) else {},
                   "avg_bars_held": float(trades["bars_held"].mean()) if len(trades) else 0.0},
        "exposure": float(trades["bars_held"].sum() / (span[1] - span[0])) if len(trades) else 0.0,
        "seconds": round(time.time() - t0, 1),
    }
    out = settings.REPORTS_DIR / f"attempt_{int(ec['attempt'])}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "exam_result.json").write_text(json.dumps(result, indent=2, default=str))
    base["equity"].to_csv(out / "exam_equity.csv", header=["equity_usdt"])
    trades.to_csv(out / "exam_trades.csv", index=False)
    from .report import exam_markdown
    (out / "exam_report.md").write_text(exam_markdown(result, cfg))
    # The live/paper bot reads only this file: no "passed": true, no trading.
    (settings.REPORTS_DIR / "exam_gate.json").write_text(json.dumps(
        {"passed": result["passed"], "attempt": result["attempt"], "run_at": result["run_at"],
         "report": str(out.relative_to(settings.ROOT) / "exam_report.md")}, indent=2))
    log(f"done in {result['seconds']}s -> PASSED={result['passed']}  {result['tests']}")
    return result


if __name__ == "__main__":
    run()
