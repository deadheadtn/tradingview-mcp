"""
TradingView Historical Data Fetcher.

Uses TradingView's WebSocket API to fetch historical OHLCV data without API keys.
"""

from __future__ import annotations

import json
import logging
import secrets
import string
import time
from datetime import datetime, timezone
from typing import List, Optional, Tuple

import pandas as pd
from websocket import create_connection

logger = logging.getLogger(__name__)


class TradingViewHistoricalFetcher:
    """Fetch historical OHLCV price data from TradingView using its WebSocket API."""

    WEBSOCKET = True
    CHART = False

    headers = json.dumps({
        "Origin": "https://data.tradingview.com",
        "user-agent": "Mozilla/5.0 (compatible; TradingBot/1.0)",
    })

    skip_messages = ["series_loading", "series_completed", "quote_completed", "du"]

    def __init__(self) -> None:
        self.request_version = 1
        self.websocket_session = self.generate_session(self.WEBSOCKET)
        self.chart_session = self.generate_session(self.CHART)
        self.ws = None

    def generate_session(self, session: bool) -> str:
        """Generate a random session ID for TradingView WebSocket or chart sessions."""
        letters = string.ascii_lowercase
        random_string = "".join(secrets.choice(letters) for _ in range(12))
        prefix = "qs" if session else "cs"
        return f"{prefix}_{random_string}"

    def prepend_header(self, sentences: str) -> str:
        """Wrap payload in TradingView WebSocket frame header."""
        return f"~m~{len(sentences)}~m~{sentences}"

    def construct_message(self, function_name: str, parameters: List[str]) -> str:
        """Serialize a TradingView RPC message as compact JSON."""
        return json.dumps(
            {"m": function_name, "p": parameters}, separators=(",", ":")
        )

    def create_message(self, function_name: str, parameters: List[str]) -> str:
        """Build a complete framed TradingView WebSocket message."""
        return self.prepend_header(
            self.construct_message(function_name, parameters)
        )

    def send_message(self, func: str, args: List[str]) -> int:
        """Send a framed message over the active WebSocket connection."""
        if not self.ws:
            raise RuntimeError("WebSocket not connected")
        return self.ws.send(self.create_message(func, args))

    def receive_response(
        self,
    ) -> Tuple[Optional[dict], Optional[dict], Optional[pd.DataFrame]]:
        """Receive and parse TradingView WebSocket frames until OHLCV data arrives."""
        qsd_dicts = []
        loading = True
        session_info = None
        series_description = None
        data = None

        while loading:
            try:
                res = self.ws.recv()
                if not res:
                    break

                for raw_frame in res.split("~m~"):
                    try:
                        msg = json.loads(raw_frame)
                    except json.JSONDecodeError:
                        continue

                    if not isinstance(msg, dict):
                        continue

                    if "session_id" in msg:
                        session_info = msg
                        continue

                    if "m" not in msg:
                        continue

                    message = msg.get("m")
                    if message == "qsd":
                        if msg in qsd_dicts:
                            loading = False
                            break
                        qsd_dicts.append(msg)
                    elif message in self.skip_messages:
                        continue
                    elif message == "symbol_resolved":
                        params = msg.get("p", [])
                        if len(params) > 2:
                            series_description = params[2]
                    elif message == "timescale_update":
                        series_rows = (
                            msg.get("p", [None, {}])[1]
                            .get("sds_1", {})
                            .get("s", [])
                        )
                        if series_rows:
                            df = pd.DataFrame(series_rows)["v"].apply(pd.Series)
                            if df.shape[1] >= 6:
                                df = df.iloc[:, :6]
                                df.columns = [
                                    "date",
                                    "open",
                                    "high",
                                    "low",
                                    "close",
                                    "volume",
                                ]
                                data = df
                        loading = False
                        break
                    elif message in ("symbol_error", "series_error"):
                        logger.warning("Symbol error or series error received")
                        loading = False
                        break
                    else:
                        logger.debug("Unhandled message: %s", message)

            except Exception as exc:
                logger.error("Error receiving response: %s", exc)
                break

        return session_info, series_description, data

    def get_historical_data(
        self,
        symbol: str,
        exchange: str = "NASDAQ",
        freq: str = "1D",
        number_of_values: int = 365,
    ) -> Optional[pd.DataFrame]:
        """Fetch historical OHLCV bars for a single symbol."""
        bars = max(1, min(int(number_of_values), 5000))
        try:
            self.ws = create_connection(
                "wss://data.tradingview.com/socket.io/websocket",
                headers=self.headers,
                timeout=30,
            )

            self.send_message("set_auth_token", ["unauthorized_user_token"])
            self.send_message("set_locale", ["en", "US"])
            self.send_message("chart_create_session", [self.chart_session, ""])
            self.send_message("quote_create_session", [self.websocket_session])

            full_symbol = f"{exchange}:{symbol}"
            resolve_symbol = json.dumps(
                {"symbol": full_symbol, "adjustment": "splits"}
            )

            self.send_message(
                "quote_add_symbols",
                [self.websocket_session, f"={resolve_symbol}"],
            )
            self.send_message(
                "resolve_symbol",
                [self.chart_session, "sds_sym_1", f"={resolve_symbol}"],
            )
            self.send_message(
                "create_series",
                [
                    self.chart_session,
                    "sds_1",
                    f"s{self.request_version}",
                    "sds_sym_1",
                    freq,
                    bars,
                    "",
                ],
            )
            self.request_version += 1

            _, series_description, data = self.receive_response()

            if data is not None and not data.empty:
                data["date"] = data["date"].apply(
                    lambda ts: datetime.fromtimestamp(ts, tz=timezone.utc)
                )
                data["symbol"] = symbol

                if isinstance(series_description, dict):
                    if "country" in series_description:
                        data["country"] = series_description["country"]
                    if "type" in series_description:
                        data["type"] = series_description["type"]

                logger.info(
                    "Successfully fetched %d records for %s", len(data), symbol
                )
                return data

            logger.warning("No data received for %s", symbol)
            return None

        except Exception as exc:
            logger.error("Error fetching historical data for %s: %s", symbol, exc)
            return None
        finally:
            if self.ws is not None:
                try:
                    self.ws.close()
                except Exception:
                    pass
                self.ws = None

    def get_historical_data_batch(
        self,
        symbols: List[str],
        exchange: str = "NASDAQ",
        freq: str = "1D",
        number_of_values: int = 365,
        sleep_time: float = 2.0,
    ) -> pd.DataFrame:
        """Fetch historical OHLCV bars sequentially for multiple symbols."""
        dataset = []
        delay = max(0.0, float(sleep_time))

        for index, symbol in enumerate(symbols):
            logger.info("Fetching historical data for %s...", symbol)
            data = self.get_historical_data(
                symbol=symbol,
                exchange=exchange,
                freq=freq,
                number_of_values=number_of_values,
            )
            if data is not None:
                dataset.append(data)
            if delay > 0 and index < len(symbols) - 1:
                time.sleep(delay)

        if dataset:
            combined_data = pd.concat(dataset, ignore_index=True)
            logger.info(
                "Successfully fetched data for %d/%d symbols",
                len(dataset),
                len(symbols),
            )
            return combined_data

        logger.warning("No data fetched for any symbols")
        return pd.DataFrame()

    def infer_exchange(self, symbol: str) -> str:
        """Infer a default exchange from common ticker suffixes."""
        suffix_map = {
            ".L": "LSE",
            ".DE": "XETRA",
            ".PA": "EURONEXT",
            ".HK": "HKEX",
            ".T": "TSE",
        }
        for suffix, exchange in suffix_map.items():
            if symbol.endswith(suffix):
                return exchange
        return "NASDAQ"
