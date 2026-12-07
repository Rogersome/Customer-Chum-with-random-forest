"""BollingerReversion: buy a stretch below the lower Bollinger band, sell at the middle.

CANDLES  1 hour.
ENTER    The close is below the lower band (20-hour average minus 2 standard deviations)
         and RSI(14) is below 35. No trend filter: pure mean reversion.
EXIT     The close gets back above the middle band (the 20-hour average).
STOP     Fixed 6% below the entry price.
SIZE     Equal share of the account, at most 3 coins at once.
"""
from pandas import DataFrame
import talib.abstract as ta

from freqtrade.strategy import IStrategy


class BollingerReversion(IStrategy):
    INTERFACE_VERSION = 3
    timeframe = "1h"
    can_short = False
    minimal_roi = {"0": 100}
    stoploss = -0.06
    use_exit_signal = True
    startup_candle_count = 40
    process_only_new_candles = True
    order_types = {"entry": "market", "exit": "market", "stoploss": "market", "stoploss_on_exchange": False}

    def populate_indicators(self, df: DataFrame, metadata: dict) -> DataFrame:
        bb = ta.BBANDS(df, timeperiod=20, nbdevup=2.0, nbdevdn=2.0)
        df["bb_lower"], df["bb_middle"] = bb["lowerband"], bb["middleband"]
        df["rsi"] = ta.RSI(df, timeperiod=14)
        return df

    def populate_entry_trend(self, df: DataFrame, metadata: dict) -> DataFrame:
        df.loc[(df["close"] < df["bb_lower"]) & (df["rsi"] < 35) & (df["volume"] > 0), "enter_long"] = 1
        return df

    def populate_exit_trend(self, df: DataFrame, metadata: dict) -> DataFrame:
        df.loc[(df["close"] > df["bb_middle"]) & (df["volume"] > 0), "exit_long"] = 1
        return df
