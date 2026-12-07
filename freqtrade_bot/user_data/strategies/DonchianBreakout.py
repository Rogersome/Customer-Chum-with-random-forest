"""DonchianBreakout: buy a new 20-candle high, ride it with a trailing stop.

CANDLES  4 hours.
ENTER    The close is above the highest close of the previous 20 candles (about 3.3 days)
         and above the 200-candle average (only in an uptrend).
EXIT     The close falls below the lowest close of the previous 10 candles.
STOP     Trailing: the latest close minus 3 x ATR(14); it only moves up. Never more than 12% below entry.
SIZE     Equal share of the account, at most 3 coins at once.
"""
from datetime import datetime

from pandas import DataFrame
import talib.abstract as ta

from freqtrade.persistence import Trade
from freqtrade.strategy import IStrategy, stoploss_from_absolute


class DonchianBreakout(IStrategy):
    INTERFACE_VERSION = 3
    timeframe = "4h"
    can_short = False
    minimal_roi = {"0": 100}
    stoploss = -0.12
    use_custom_stoploss = True
    use_exit_signal = True
    startup_candle_count = 210
    process_only_new_candles = True
    order_types = {"entry": "market", "exit": "market", "stoploss": "market", "stoploss_on_exchange": False}

    entry_window = 20
    exit_window = 10
    atr_mult = 3.0

    def populate_indicators(self, df: DataFrame, metadata: dict) -> DataFrame:
        df["hi"] = df["close"].shift(1).rolling(self.entry_window).max()
        df["lo"] = df["close"].shift(1).rolling(self.exit_window).min()
        df["ema200"] = ta.EMA(df, timeperiod=200)
        df["atr"] = ta.ATR(df, timeperiod=14)
        return df

    def populate_entry_trend(self, df: DataFrame, metadata: dict) -> DataFrame:
        df.loc[(df["close"] > df["hi"]) & (df["close"] > df["ema200"]) & (df["volume"] > 0), "enter_long"] = 1
        return df

    def populate_exit_trend(self, df: DataFrame, metadata: dict) -> DataFrame:
        df.loc[(df["close"] < df["lo"]) & (df["volume"] > 0), "exit_long"] = 1
        return df

    def custom_stoploss(self, pair: str, trade: Trade, current_time: datetime, current_rate: float,
                        current_profit: float, after_fill: bool, **kwargs) -> float | None:
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df is None or df.empty:
            return None
        last = df.iloc[-1]
        stop_price = last["close"] - self.atr_mult * last["atr"]
        return stoploss_from_absolute(stop_price, current_rate, is_short=trade.is_short, leverage=trade.leverage)
