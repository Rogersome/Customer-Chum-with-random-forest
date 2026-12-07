"""Does a strategy only work with its exact settings? Move each setting 40% and 20% down and up,
one at a time, and backtest again (same pairs, period and costs as results/SUMMARY.md).

A strategy whose results collapse when a setting moves a little was probably fitted to the past.

Usage:  python tools/sensitivity.py      -> results/sensitivity.md and results/sensitivity.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from tools.offline import install  # noqa: E402
from tools.run_all import FEE, pick  # noqa: E402

SETTINGS = {
    "DailyTrend": {"sma_len": 50},
    "EmaCross": {"fast": 20, "slow": 50, "trend": 200},
    "DonchianBreakout": {"entry_window": 20, "exit_window": 10, "atr_mult": 3.0},
}
FACTORS = [0.6, 0.8, 1.2, 1.4]


def run(strategy: str, overrides: dict, timerange: str = "20180101-") -> dict:
    from freqtrade.configuration.configuration import Configuration
    from freqtrade.enums import RunMode
    from freqtrade.optimize.backtesting import Backtesting
    args = {"config": [str(HERE / "user_data" / "config.json")], "user_data_dir": str(HERE / "user_data"),
            "strategy": strategy, "timerange": timerange, "fee": FEE, "export": "none", "cache": "none",
            "strategy_path": str(HERE / "user_data" / "strategies")}
    config = Configuration(args, RunMode.BACKTEST).get_config()
    config["export"] = "none"
    bt = Backtesting(config)
    for k, v in overrides.items():
        setattr(bt.strategylist[0], k, v)
    bt.start()
    return pick(bt.results["strategy"][strategy])


def main():
    install()
    out = []
    for s, base in SETTINGS.items():
        b = run(s, {})
        out.append({"strategy": s, "setting": "(as written)", "value": "", **b})
        for k, v in base.items():
            for f in FACTORS:
                nv = round(v * f, 2) if isinstance(v, float) else max(2, int(round(v * f)))
                if s == "EmaCross" and k == "fast" and nv >= base["slow"]:
                    continue
                r = run(s, {k: nv})
                out.append({"strategy": s, "setting": k, "value": f"{v} -> {nv}", **r})
                print(s, k, nv, f"{r['profit_total']:+.1%}", f"drop {r['worst_drop']:.1%}", flush=True)
    (HERE / "results" / "sensitivity.json").write_text(json.dumps(out, indent=1, default=str))
    L = ["# Settings moved one at a time (5 pairs, 2018-01-01 .. latest, same costs)", "",
         "| Strategy | Setting | Change | Total profit | Worst drop | Sharpe | Trades |", "|---|---|---|---|---|---|---|"]
    for r in out:
        L.append(f"| {r['strategy']} | {r['setting']} | {r['value']} | {r['profit_total']:+.1%} | "
                 f"{r['worst_drop']:.1%} | {r['sharpe']:.2f} | {r['total_trades']} |")
    (HERE / "results" / "sensitivity.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
