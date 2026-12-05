"""Does the regime detector or the simulator peek at future data?

Method: compute everything on the full history, then again on history cut off
at several points. Anything decided before the cut must be identical, because
it must not depend on bars after it. Then scramble every bar after the cut and
check again.
"""
import numpy as np
import pandas as pd
import pytest

from bot import history, regime, settings
from bot.backtest import Sim
from bot.market import Market

CFG = settings.load()
DF = history.load(settings.DATA_DIR)
CUTS = [3000, 8000, 12345, len(DF) - 500]


@pytest.mark.parametrize("cut", CUTS)
def test_regime_features_ignore_future(cut):
    full = regime.detect(DF, CFG["regime"])
    part = regime.detect(DF.iloc[:cut], CFG["regime"])
    cols = ["atr", "vol_rank", "vol_change", "trend_atrs", "drop", "band_atrs"]
    pd.testing.assert_frame_equal(full[cols].iloc[:cut], part[cols], check_exact=False, rtol=1e-9)
    assert (full["regime"].iloc[:cut].values == part["regime"].values).all()
    assert (full["raw"].iloc[:cut].values == part["raw"].values).all()


@pytest.mark.parametrize("cut", CUTS[:3])
def test_scrambled_future_changes_nothing_before_cut(cut):
    rng = np.random.default_rng(0)
    fake = DF.copy()
    n = len(fake) - cut
    scale = rng.uniform(0.3, 3.0, n)
    for col in ("open", "high", "low", "close"):
        fake.iloc[cut:, fake.columns.get_loc(col)] = DF[col].values[cut:] * scale
    a = regime.detect(DF, CFG["regime"])["regime"].values[:cut]
    b = regime.detect(fake, CFG["regime"])["regime"].values[:cut]
    assert (a == b).all()


def test_prior_high_excludes_current_bar():
    m = Market(DF, CFG)
    i = 5000
    assert m.prior_max_close(20)[i] == DF["close"].values[i - 20:i].max()


@pytest.mark.parametrize("cut", [9000, 14000])
def test_simulator_trades_ignore_future(cut):
    start = 4000
    full = Sim(Market(DF, CFG), CFG).run(start, len(DF), 298.0, close_at_end=False)
    part = Sim(Market(DF.iloc[:cut], CFG), CFG).run(start, cut, 298.0, close_at_end=False)
    done_full = [t for t in full.trades if t["exit_i"] < cut - 1]
    done_part = [t for t in part.trades if t["exit_i"] < cut - 1]
    assert len(done_full) == len(done_part) > 0
    for x, y in zip(done_full, done_part):
        assert x["entry_i"] == y["entry_i"] and x["exit_i"] == y["exit_i"]
        assert x["pnl"] == pytest.approx(y["pnl"])
