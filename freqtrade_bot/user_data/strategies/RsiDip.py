"""RsiDip: buy a sharp dip inside an uptrend, sell the bounce.

CANDLES  1 hour.
ENTER    RSI(14) below 30 (oversold) while the close is above the 200-hour EMA (uptrend).
EXIT     RSI(14) back above 60, or +4% profit, or after 48 hours at any profit.
STOP     Fixed 6% below the entry price.
SIZE     Equal share of the account, at most 3 coins at once.
"""
from pandas import DataFrame
import talib.abstract as ta

from freqtrade.strategy import IStrategy


class RsiDip(IStrategy):
    INTERFACE_VERSION = 3
    timeframe = "1h"
    can_short = False
    minimal_roi = {"0": 0.04, "2880": 0.0}   # minutes: +4% any time; break-even or better after 48h
    stoploss = -0.06
    use_exit_signal = True
    startup_candle_count = 210
    process_only_new_candles = True
    order_types = {"entry": "market", "exit": "market", "stoploss": "market", "stoploss_on_exchange": False}

    def populate_indicators(self, df: DataFrame, metadata: dict) -> DataFrame:
        df["rsi"] = ta.RSI(df, timeperiod=14)
        df["ema200"] = ta.EMA(df, timeperiod=200)
        return df

    def populate_entry_trend(self, df: DataFrame, metadata: dict) -> DataFrame:
        df.loc[(df["rsi"] < 30) & (df["close"] > df["ema200"]) & (df["volume"] > 0), "enter_long"] = 1
        return df

    def populate_exit_trend(self, df: DataFrame, metadata: dict) -> DataFrame:
        df.loc[(df["rsi"] > 60) & (df["volume"] > 0), "exit_long"] = 1
        return df
