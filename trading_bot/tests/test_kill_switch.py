"""Every kill switch rule must fire, and the 15% brake must need a restart by hand."""
from bot import settings
from bot.kill_switch import MANUAL, NEXT_DAY, KillSwitch

KS = settings.load()["kill_switch"]
DAY = 739000


def fresh(equity=1000.0):
    ks = KillSwitch(KS)
    ks.update(DAY, equity)
    return ks


def codes(fails):
    return {f.code for f in fails}


def test_all_clear():
    ks = fresh()
    assert ks.order_failures(100.0, 95.0, 1000.0, 0, 0) == []
    assert ks.allows_trading(DAY, 0)


def test_drawdown_brake_needs_manual_restart():
    ks = fresh(1000.0)
    ks.update(DAY + 1, 1000.0)
    fails = ks.state_failures(850.0, 0, 0)
    assert "drawdown" in codes(fails)
    ks.trip(fails, "t", DAY + 1)
    for d in range(DAY + 1, DAY + 30):  # days pass: still off
        ks.update(d, 850.0)
        assert not ks.allows_trading(d, 0)
    ks.restart_by_hand(850.0)
    assert ks.allows_trading(DAY + 30, 0)


def test_drawdown_just_under_is_fine():
    ks = fresh(1000.0)
    ks.update(DAY + 1, 1000.0)
    assert "drawdown" not in codes(ks.state_failures(851.0, 0, 0))


def test_daily_loss_pauses_until_taiwan_midnight():
    ks = fresh(1000.0)
    fails = ks.state_failures(969.0, 0, 0)
    assert codes(fails) == {"daily_loss"}
    ks.trip(fails, "t", DAY)
    assert not ks.allows_trading(DAY, 0)
    ks.update(DAY + 1, 969.0)
    assert ks.allows_trading(DAY + 1, 0)


def test_three_losses_in_a_row():
    ks = fresh()
    for _ in range(2):
        ks.record_trade_close(-1.0)
    assert ks.state_failures(1000.0, 0, 0) == []
    ks.record_trade_close(-1.0)
    assert codes(ks.state_failures(1000.0, 0, 0)) == {"loss_streak"}


def test_a_win_resets_the_streak():
    ks = fresh()
    ks.record_trade_close(-1.0)
    ks.record_trade_close(-1.0)
    ks.record_trade_close(+1.0)
    ks.record_trade_close(-1.0)
    assert ks.state_failures(1000.0, 0, 0) == []


def test_no_fourth_position():
    ks = fresh()
    fails = ks.order_failures(100.0, 95.0, 1000.0, 3, 0)
    assert "too_many_positions" in codes(fails)
    assert all(f.until == MANUAL for f in fails if f.code == "too_many_positions")


def test_order_without_stop_is_refused():
    ks = fresh()
    assert "no_stop" in codes(ks.order_failures(100.0, None, 1000.0, 0, 0))
    assert "no_stop" in codes(ks.order_failures(100.0, 100.0, 1000.0, 0, 0))
    assert "no_stop" in codes(ks.order_failures(100.0, 105.0, 1000.0, 0, 0))


def test_stale_data():
    ks = fresh()
    assert ks.state_failures(1000.0, 0, 2) == []
    fails = ks.state_failures(1000.0, 0, 3)
    assert codes(fails) == {"stale_data"}
    ks.trip(fails, "t", DAY)
    assert not ks.allows_trading(DAY, 3)
    assert ks.allows_trading(DAY, 0)


def test_pause_reasons_are_recorded():
    ks = fresh()
    fails = ks.state_failures(969.0, 0, 0)
    ks.trip(fails, "2026-01-01", DAY)
    assert ks.events and "3%" in ks.events[-1]["reasons"][0]
    assert NEXT_DAY in ks.events[-1]["off_until"]
