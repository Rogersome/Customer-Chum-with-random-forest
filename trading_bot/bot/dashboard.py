"""Builds ui/dashboard.html: a phone-sized control panel showing the bot's real state.

Run:  python -m bot.dashboard

The page is a READ-ONLY snapshot. Its buttons explain settings and status but
never place, change or cancel orders. In the browser it also tries to fetch the
live BTC/USDT price from MAX every 15 seconds. If that fails, or the price is
more than 10 minutes old, it shows the last saved price with a warning.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd

from . import history, regime, settings
from .market import Market

UI_DIR = settings.ROOT / "ui"
TEMPLATE = UI_DIR / "template.html"
OUTPUT = UI_DIR / "dashboard.html"

REGIME_ZH = {
    regime.CALM: "平穩趨勢", regime.RANGING: "盤整", regime.NERVOUS: "緊張",
    regime.FREE_FALL: "自由落體", regime.UNKNOWN: "不明（訊號衝突）",
}
TEST_ZH = {
    "1_walk_forward": "測試 1 滾動驗證", "2_beat_buy_and_hold": "測試 2 勝過買進持有",
    "3_stress": "測試 3 雙倍手續費＋延遲", "4_plateau": "測試 4 參數±20%", "5_random": "測試 5 勝過隨機策略",
}


def _playbook_zh(cfg: dict) -> list[dict]:
    calm, nerv = cfg["strategies"]["calm"], cfg["strategies"]["nervous"]
    hold_days = cfg["holding"]["max_bars"] * cfg["market"]["bar_hours"] / 24
    risk = cfg["money"]["max_risk_per_trade"]
    return [
        {"regime": "平穩趨勢 CALM", "rules": [
            f"進場：只做上升趨勢。收盤價突破前 {calm['breakout_bars']} 根K棒最高收盤價時，以該收盤價掛只做 Maker 的限價買單（僅下一根K棒有效）",
            f"停損：成交價下方 {calm['stop_atrs']} 倍 ATR，之後只往上移動（移動停損）",
            f"出場：停損觸發、持有滿 {hold_days:.0f} 天，或風控觸發",
            f"部位：停損時最多虧損權益的 {risk:.0%}，單筆不超過資金 1/3"]},
        {"regime": "盤整 RANGING", "rules": ["不開新倉（第 2 次考試起移除均值回歸，因第 1 次虧損）"]},
        {"regime": "緊張 NERVOUS", "rules": [
            f"同平穩趨勢，但突破需 {calm['breakout_bars']}×{nerv['breakout_multiplier']} 根K棒（較少進場）",
            f"半倉（停損最多虧 {risk * nerv['size_multiplier']:.1%}），停損放寬 {nerv['stop_multiplier']} 倍"]},
        {"regime": "自由落體 FREE FALL", "rules": ["不開新倉，只管理既有部位出場"]},
        {"regime": "不明 UNKNOWN", "rules": ["訊號衝突：不開新倉"]},
    ]


def _equity_points(series: pd.Series) -> list[list]:
    return [[int(t.timestamp() * 1000), round(float(v), 1)] for t, v in series.items()]


def build() -> dict:
    cfg = settings.load()
    df = history.load(settings.DATA_DIR, log=lambda *_: None)
    m = Market(df, cfg)
    f = m.f.iloc[-1]
    last_close_time = m.close_time[-1]
    day_ago = m.close[-7] if len(m) > 7 else m.close[0]

    gate_path = settings.REPORTS_DIR / "exam_gate.json"
    gate = json.loads(gate_path.read_text()) if gate_path.exists() else {"passed": False, "attempt": 0, "report": None}
    attempt = gate.get("attempt") or 0
    result_path = settings.REPORTS_DIR / f"attempt_{attempt}" / "exam_result.json"
    result = json.loads(result_path.read_text()) if result_path.exists() else {}
    failed = [TEST_ZH[k] for k, ok in result.get("tests", {}).items() if not ok]

    twd_per_usdt = 1.0 / cfg["money"]["usdt_per_twd_for_paper"]
    capital = float(cfg["money"]["capital_twd"])
    equity_points = {"4h": [], "daily": []}
    eq_path = settings.REPORTS_DIR / f"attempt_{attempt}" / "exam_equity.csv"
    if eq_path.exists():
        eq = pd.read_csv(eq_path, index_col=0, parse_dates=True)["equity_usdt"] * twd_per_usdt
        eq.index = pd.to_datetime(eq.index, utc=True)
        recent = eq[eq.index >= eq.index[-1] - pd.Timedelta(days=31)]
        daily = eq.groupby((eq.index + pd.Timedelta(hours=8)).date).tail(1)  # last bar of each Taiwan day
        equity_points = {"4h": _equity_points(recent), "daily": _equity_points(daily)}

    ks = cfg["kill_switch"]
    status = cfg["broker"]["mode"]
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "symbol": cfg["market"]["symbol"], "max_market_id": cfg["market"]["max_market_id"],
        "exchange": cfg["broker"]["exchange"],
        "last_price": float(m.close[-1]), "last_price_time": last_close_time.isoformat(),
        "price_day_ago": float(day_ago), "twd_per_usdt": twd_per_usdt,
        "stale_after_minutes": ks["no_fresh_price_for_minutes"],
        "regime": {"code": f["regime"], "zh": REGIME_ZH[f["regime"]], "raw": f["raw"],
                   "as_of": last_close_time.isoformat(),
                   "why": [f"波動排名 {f['vol_rank']:.0%}（過去一年）", f"波動較一天前 ×{f['vol_change']:.2f}",
                           f"趨勢 {f['trend_atrs']:+.1f} ATR", f"距 20 日高點 −{f['drop']:.1%}"]},
        "strategy": {"enabled": bool(gate.get("passed")) and status == "live", "mode": status,
                     "exam_passed": bool(gate.get("passed")), "attempt": attempt,
                     "max_attempts": cfg["exam"].get("max_attempts", 3), "failed_tests": failed,
                     "report": gate.get("report"), "stopped": "STOPPED" in settings.CONFIG_PATH.read_text()[:400]},
        "position": {"label": "空手", "count": 0},
        "pnl": {"realized_today": 0.0, "unrealized": 0.0, "equity": capital, "peak": capital},
        "limits": {"max_drawdown": ks["max_drawdown_from_peak"], "max_loss_today": ks["max_loss_today"],
                   "max_losses_in_a_row": ks["max_losses_in_a_row_today"], "max_positions": ks["max_open_positions"],
                   "max_data_age_bars": ks["max_data_age_in_bars"], "bar_hours": cfg["market"]["bar_hours"],
                   "risk_per_trade": cfg["money"]["max_risk_per_trade"]},
        "equity_series": equity_points,
        "equity_label": f"考試模擬（第 {attempt} 次）· 非真實交易 · 以 NT${capital:,.0f} 起始",
        "playbook": _playbook_zh(cfg),
    }


def render(data: dict) -> str:
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    return TEMPLATE.read_text().replace("__DASHBOARD_DATA__", payload)


if __name__ == "__main__":
    OUTPUT.write_text(render(build()))
    print(f"wrote {OUTPUT}")
