"""US stocks + crypto: no look-ahead and kill-switch limits.

1. Truncation: every strategy decides the same thing on day t whether or not the data after t exists.
2. Scrambled future: replacing everything after day t with random prices changes nothing up to t.
3. A whole simulation run on data cut at day t matches the run on full data, day by day.
4. A strategy asking for a 4th position trips the kill switch (manual restart).
"""
import numpy as np
import pandas as pd
import pytest

from bot import settings
from multi import data
from multi.context import Ctx
from multi.sim import Sim
from multi.strategies import ALL

CFG = settings.load(settings.ROOT / "multi" / "config.yaml")
FEE = CFG["costs"]["cash_fund_fee_per_year"]
RAW = data.load(log=lambda *_: None)
FULL = Ctx(RAW, FEE)


def cut(raw, day, scramble=False, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for a, df in raw["prices"].items():
        if scramble:
            df = df.copy()
            later = df.index > day
            noise = np.exp(rng.normal(0, 0.2, later.sum()))
            for c in ("open", "high", "low", "close"):
                df.loc[later, c] = df.loc[later, c] * noise
            df["high"] = df[["open", "high", "low", "close"]].max(axis=1)
            df["low"] = df[["open", "high", "low", "close"]].min(axis=1)
            out[a] = df
        else:
            out[a] = df[df.index <= day]
    tb = raw["tbill"] if scramble else raw["tbill"][raw["tbill"].index <= day]
    return {"prices": out, "tbill": tb}


def decision_days():
    days = []
    for ym in ("2018-09", "2019-06", "2020-03", "2021-05", "2022-06", "2023-10", "2024-08", "2025-04"):
        i = FULL.index_at(f"{ym}-01")
        while not FULL.month_start[i]:
            i += 1
        days.append(i)
        j = i + 1
        while not FULL.week_start[j]:
            j += 1
        days.append(j)
        k = j
        while FULL.weekday[k] != 0:
            k += 1
        days.append(k)
    return sorted(set(days))


def mid(S):
    return {**S.FIXED, **{k: v[len(v) // 2] for k, v in S.GRID.items()}}


def same(x, y):
    if x is None or y is None:
        return x is None and y is None
    if set(x) != set(y):
        return False
    return all((x[a] == y[a]) if isinstance(x[a], str) else abs(x[a] - y[a]) < 1e-9 for a in x)


@pytest.mark.parametrize("t", decision_days())
def test_truncated_data_gives_same_decision(t):
    day = FULL.index[t]
    short = Ctx(cut(RAW, day), FEE)
    scrambled = Ctx(cut(RAW, day, scramble=True, seed=t), FEE)
    decided = 0
    for S in ALL:
        for held in (set(), {S.UNIVERSE[0]}):
            a = S.targets(FULL, t, mid(S), held=held, state={})
            b = S.targets(short, t, mid(S), held=held, state={})
            c = S.targets(scrambled, t, mid(S), held=held, state={})
            assert same(a, b), (S.NAME, day, a, b)
            assert same(a, c), (S.NAME, day, a, c)
            decided += a is not None
    assert decided > 0


@pytest.mark.parametrize("S", ALL, ids=lambda S: S.NAME)
def test_whole_simulation_ignores_the_future(S):
    s, t = FULL.index_at("2019-01-01"), FULL.index_at("2021-01-01")
    short = Ctx(cut(RAW, FULL.index[t]), FEE)
    a = Sim(FULL, S, mid(S), CFG).run(s, t + 1, 10000.0, close_at_end=False)
    b = Sim(short, S, mid(S), CFG).run(s, t + 1, 10000.0, close_at_end=False)
    assert np.allclose(a.equity.values, b.equity.values, rtol=0, atol=1e-9)
    assert len(a.orders) == len(b.orders) and len(a.orders) > 0


class FourAtOnce:
    NAME, UNIVERSE = "bug", ["SPY", "QQQ", "BTC", "ETH"]

    @staticmethod
    def targets(ctx, t, p, held, state):
        return {a: 0.25 for a in FourAtOnce.UNIVERSE}


def test_fourth_position_trips_kill_switch():
    s = FULL.index_at("2021-01-04")
    r = Sim(FULL, FourAtOnce, {}, CFG).run(s, s + 10, 10000.0)
    assert r.ks_events and "manual restart" in r.ks_events[0]["off_until"]
    assert len(r.orders) == 0


def test_no_more_than_three_positions_ever():
    s, e = FULL.index_at("2018-07-01"), FULL.index_at("2025-07-01")
    for S in ALL:
        r = Sim(FULL, S, mid(S), CFG).run(s, e, 10000.0)
        opened = sorted([(t["entry_t"], 1) for t in r.trades] + [(t["exit_t"], -1) for t in r.trades], key=lambda x: (x[0], x[1]))
        n = peak = 0
        for _, d in opened:
            n += d
            peak = max(peak, n)
        assert peak <= 3, S.NAME
