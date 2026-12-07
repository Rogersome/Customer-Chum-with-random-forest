"""EmaCross: classic moving-average crossover, only in an uptrend.

CANDLES  4 hours.
ENTER    The 20-candle EMA crosses above the 50-candle EMA while the close is above the
         200-candle EMA.
EXIT     The 20-candle EMA crosses back below the 50-candle EMA.
STOP     Fixed 10% below the entry price.
SIZE     Equal share of the account, at most 3 coins at once.
"""
from pandas import DataFrame
import talib.abstract as ta

from freqtrade.strategy import IStrategy


class EmaCross(IStrategy):
    INTERFACE_VERSION = 3
    timeframe = "4h"
    can_short = False
    minimal_roi = {"0": 100}
    stoploss = -0.10
    use_exit_signal = True
    startup_candle_count = 210
    process_only_new_candles = True
    order_types = {"entry": "market", "exit": "market", "stoploss": "market", "stoploss_on_exchange": False}

    fast = 20
    slow = 50
    trend = 200

    def populate_indicators(self, df: DataFrame, metadata: dict) -> DataFrame:
        df["ema_fast"] = ta.EMA(df, timeperiod=self.fast)
        df["ema_slow"] = ta.EMA(df, timeperiod=self.slow)
        df["ema_trend"] = ta.EMA(df, timeperiod=self.trend)
        return df

    def populate_entry_trend(self, df: DataFrame, metadata: dict) -> DataFrame:
        up = (df["ema_fast"] > df["ema_slow"]) & (df["ema_fast"].shift(1) <= df["ema_slow"].shift(1))
        df.loc[up & (df["close"] > df["ema_trend"]) & (df["volume"] > 0), "enter_long"] = 1
        return df

    def populate_exit_trend(self, df: DataFrame, metadata: dict) -> DataFrame:
        down = (df["ema_fast"] < df["ema_slow"]) & (df["ema_fast"].shift(1) >= df["ema_slow"].shift(1))
        df.loc[down & (df["volume"] > 0), "exit_long"] = 1
        return df
