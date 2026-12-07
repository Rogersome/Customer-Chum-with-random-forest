"""DailyTrend: hold a coin while its daily price is above its 50-day average.

ENTER  At the close of a day when the close is above the 50-day simple average
       (only on the day it crosses above, so the bot does not chase a trend it missed).
EXIT   At the close of a day when the close falls back below the 50-day average.
STOP   Fixed 15% below the entry price (a crash stop; the average usually exits first).
SIZE   Equal share of the account, at most 3 coins at once.
"""
from pandas import DataFrame
import talib.abstract as ta

from freqtrade.strategy import IStrategy


class DailyTrend(IStrategy):
    INTERFACE_VERSION = 3
    timeframe = "1d"
    can_short = False
    minimal_roi = {"0": 100}          # no profit target: the trend decides
    stoploss = -0.15
    use_exit_signal = True
    exit_profit_only = False
    startup_candle_count = 60
    process_only_new_candles = True
    order_types = {"entry": "market", "exit": "market", "stoploss": "market", "stoploss_on_exchange": False}

    sma_len = 50

    def populate_indicators(self, df: DataFrame, metadata: dict) -> DataFrame:
        df["sma"] = ta.SMA(df, timeperiod=self.sma_len)
        return df

    def populate_entry_trend(self, df: DataFrame, metadata: dict) -> DataFrame:
        cross_up = (df["close"] > df["sma"]) & (df["close"].shift(1) <= df["sma"].shift(1))
        df.loc[cross_up & (df["volume"] > 0), "enter_long"] = 1
        return df

    def populate_exit_trend(self, df: DataFrame, metadata: dict) -> DataFrame:
        df.loc[(df["close"] < df["sma"]) & (df["volume"] > 0), "exit_long"] = 1
        return df
