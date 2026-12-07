"""Run any freqtrade command on this cloud server, where Binance's live API answers
"restricted location" (HTTP 451).

Backtests need no live API: prices come from files (tools/get_data.py downloads them from
Binance's public archive). But freqtrade still loads Binance's market list at start, so this
wrapper gives it an offline list for the pairs in the config:
  - price and amount rounding: NOT modelled (8 decimals), an ASSUMPTION
  - minimum order: 5 USDT, an ESTIMATE of Binance's current minimum
  - fee: set on the command line (--fee), not taken from here
On your own computer you do not need this file: run `freqtrade ...` directly and it loads the
real market list from Binance.

Usage:  python tools/offline.py backtesting --config user_data/config.json --strategy X ...
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import ccxt
import ccxt.async_support as ccxt_async

HERE = Path(__file__).resolve().parent.parent


def _pairs() -> list[str]:
    cfg = json.loads((HERE / "user_data" / "config.json").read_text())
    return cfg["exchange"]["pair_whitelist"]


def build_markets(pairs: list[str]) -> list[dict]:
    b = ccxt.binance()
    b.options["crossMarginPairsData"] = []
    b.options["isolatedMarginPairsData"] = []
    out = []
    for p in pairs:
        base, quote = p.split("/")
        raw = {"symbol": base + quote, "status": "TRADING", "baseAsset": base, "baseAssetPrecision": 8,
               "quoteAsset": quote, "quotePrecision": 8, "quoteAssetPrecision": 8,
               "orderTypes": ["LIMIT", "LIMIT_MAKER", "MARKET", "STOP_LOSS_LIMIT", "TAKE_PROFIT_LIMIT"],
               "quoteOrderQtyMarketAllowed": True, "isSpotTradingAllowed": True, "isMarginTradingAllowed": False,
               "filters": [
                   {"filterType": "PRICE_FILTER", "minPrice": "0.00000001", "maxPrice": "10000000", "tickSize": "0.00000001"},
                   {"filterType": "LOT_SIZE", "minQty": "0.00000001", "maxQty": "100000000", "stepSize": "0.00000001"},
                   {"filterType": "NOTIONAL", "minNotional": "5", "applyMinToMarket": True,
                    "maxNotional": "9000000", "applyMaxToMarket": False, "avgPriceMins": 5}],
               "permissions": [], "permissionSets": [["SPOT"]]}
        out.append(b.parse_market(raw))
    return out


def install() -> None:
    markets = build_markets(_pairs())

    def fetch_markets(self, params={}):
        return copy.deepcopy(markets)

    async def afetch_markets(self, params={}):
        return copy.deepcopy(markets)

    def fetch_currencies(self, params={}):
        return {}

    async def afetch_currencies(self, params={}):
        return {}

    ccxt.binance.fetch_markets = fetch_markets
    ccxt.binance.fetch_currencies = fetch_currencies
    ccxt_async.binance.fetch_markets = afetch_markets
    ccxt_async.binance.fetch_currencies = afetch_currencies


if __name__ == "__main__":
    install()
    from freqtrade.main import main
    main(sys.argv[1:])
