"""Unit tests for tradingview-mcp server and historical OHLCV fetcher."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

import mcp_server
from tradingview_historical_fetcher import TradingViewHistoricalFetcher


def _sample_ohlcv(n: int = 80, zero_volume: bool = False) -> pd.DataFrame:
    """Create deterministic OHLCV DataFrame for tests."""
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    dates = [start + timedelta(days=i) for i in range(n)]
    base = np.array([100.0 + 5.0 * np.sin(i / 4.0) + i * 0.2 for i in range(n)])
    opens = base - 0.5
    highs = base + 1.5
    lows = base - 1.5
    closes = base
    volumes = np.zeros(n) if zero_volume else np.full(n, 1_000_000.0)
    return pd.DataFrame({
        "date": dates,
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": volumes,
    })


def test_historical_fetcher_import_enabled():
    assert mcp_server.HISTORICAL_OK is True


def test_mcp_tool_count():
    tools = mcp_server.mcp._tool_manager.list_tools()
    assert len(tools) == 41


def test_clean_and_rating_label():
    assert mcp_server._clean(float("nan")) is None
    assert mcp_server._clean(float("inf")) is None
    assert mcp_server._clean(np.float64(12.5)) == 12.5
    assert mcp_server._rating_label(0.6) == "Strong Buy"
    assert mcp_server._rating_label(0.2) == "Buy"
    assert mcp_server._rating_label(0.0) == "Neutral"
    assert mcp_server._rating_label(-0.2) == "Sell"
    assert mcp_server._rating_label(-0.8) == "Strong Sell"
    assert mcp_server._rating_label(float("nan")) is None


def test_split_ticker_handles_with_and_without_colon():
    assert mcp_server._split_ticker("NASDAQ:AAPL") == ("NASDAQ", "AAPL")
    assert mcp_server._split_ticker("BTCUSD") == ("", "BTCUSD")

    df = pd.DataFrame({"ticker": ["NASDAQ:AAPL", "NYSE:MSFT"]})
    out = mcp_server._split_ticker_df(df)
    assert list(out["exch"]) == ["NASDAQ", "NYSE"]
    assert list(out["sym"]) == ["AAPL", "MSFT"]

    df_no_colon = pd.DataFrame({"ticker": ["AAPL"]})
    out2 = mcp_server._split_ticker_df(df_no_colon)
    assert list(out2["exch"]) == [""]
    assert list(out2["sym"]) == ["AAPL"]


def test_ta_tools_and_ichimoku_mapping():
    fake_analysis = SimpleNamespace(
        indicators={
            "close": 150.0,
            "open": 148.0,
            "high": 152.0,
            "low": 147.0,
            "volume": 5_000_000,
            "change": 1.35,
            "RSI": 58.2,
            "MACD.macd": 1.2,
            "MACD.signal": 0.8,
            "BB.upper": 155.0,
            "BB.lower": 145.0,
            "Stoch.K": 75.0,
            "Stoch.D": 70.0,
            "ADX": 28.5,
            "ADX+DI": 25.0,
            "ADX-DI": 15.0,
            "Ichimoku.CLine": 149.0,  # Tenkan-sen
            "Ichimoku.BLine": 146.0,  # Kijun-sen
            "Ichimoku.Lead1": 144.0,
            "Ichimoku.Lead2": 142.0,
            "SMA20": 147.0,
            "EMA20": 148.0,
        },
        summary={"RECOMMENDATION": "BUY", "BUY": 12, "SELL": 4, "NEUTRAL": 10},
        oscillators={"BUY": 4, "SELL": 2, "NEUTRAL": 5},
        moving_averages={"BUY": 8, "SELL": 2, "NEUTRAL": 5, "RECOMMENDATION": "BUY"},
    )

    with patch("mcp_server._get_ta_analysis", return_value=fake_analysis):
        bb = mcp_server.get_bollinger_bands("AAPL")
        assert bb["bb_middle"] == 150.0
        assert bb["bb_percent_b"] == 50.0

        macd = mcp_server.get_macd("AAPL")
        assert macd["crossover"] == "bullish"
        assert round(macd["histogram"], 4) == 0.4

        ich = mcp_server.get_ichimoku_cloud("AAPL")
        assert ich["tenkan_sen"] == 149.0
        assert ich["kijun_sen"] == 146.0
        assert ich["price_vs_cloud"] == "above"
        assert ich["signal"] == "bullish"

        ma = mcp_server.get_moving_averages("AAPL")
        assert ma["price_above_sma_20"] is True


def test_historical_analytics_tools_and_zero_volume_guards():
    df = _sample_ohlcv(80)
    with patch("mcp_server._get_ohlcv_df", return_value=df):
        fib = mcp_server.get_fibonacci_retracement("AAPL", bars=80)
        assert fib["swing_high"] > fib["swing_low"]
        assert "fib_0618" in fib["retracement_levels"]

        sr = mcp_server.get_support_resistance("AAPL", bars=80, window=5)
        assert sr["symbol"] == "AAPL"
        assert isinstance(sr["support_levels"], list)

        piv = mcp_server.get_pivot_points("AAPL")
        assert "classic" in piv and "fibonacci" in piv and "camarilla" in piv

        atr = mcp_server.get_atr("AAPL", bars=80)
        assert atr["atr"] > 0
        assert atr["volatility"] is not None

        vwap = mcp_server.get_vwap("AAPL", bars=80)
        assert vwap["vwap"] > 0

        vp = mcp_server.get_volume_profile("AAPL", bars=80, bins=10)
        assert len(vp["profile"]) == 10
        assert vp["total_volume"] > 0

    df_zero = _sample_ohlcv(20, zero_volume=True)
    with patch("mcp_server._get_ohlcv_df", return_value=df_zero):
        vwap_z = mcp_server.get_vwap("AAPL", bars=20)
        assert vwap_z["vwap"] is None
        vp_z = mcp_server.get_volume_profile("AAPL", bars=20, bins=5)
        assert vp_z["total_volume"] == 0.0
        assert vp_z["value_area_low"] <= vp_z["value_area_high"]


def test_detect_unfilled_gaps_and_correlation():
    df = _sample_ohlcv(50)
    # Inject a clear bullish gap between bar 10 and 11
    df.loc[10, "high"] = 100.0
    df.loc[11, "low"] = 105.0
    df.loc[49, "close"] = 110.0

    with patch("mcp_server._get_ohlcv_df", return_value=df):
        gaps = mcp_server.detect_unfilled_gaps("AAPL", bars=50, min_gap_pct=1.0)
        assert len(gaps["bullish_gaps"]) >= 1

    df2 = _sample_ohlcv(50)
    with patch("mcp_server._get_ohlcv_df", side_effect=[df, df2]):
        corr = mcp_server.calculate_correlation("AAPL", "MSFT", bars=50)
        assert corr["pearson_correlation"] is not None
        assert corr["spearman_correlation"] is not None


def test_backtesting_engine_and_validation():
    df = _sample_ohlcv(120)
    with patch("mcp_server._get_ohlcv_df", return_value=df):
        res = mcp_server.backtest_indicator(
            "AAPL", indicator="rsi", params='{"period": 14, "oversold": 35, "overbought": 65}'
        )
        assert res["symbol"] == "AAPL"
        assert "strategy_return_pct" in res
        assert "max_drawdown_pct" in res

        opt = mcp_server.backtest_optimize(
            "AAPL",
            indicator="ema_cross",
            param_grid='{"fast": [5, 9], "slow": [21, 30]}',
            top_n=2,
        )
        assert len(opt) == 2
        assert opt[0]["rank"] == 1

        cmp_res = mcp_server.backtest_compare("AAPL,MSFT", indicator="macd")
        assert len(cmp_res) == 2

    with pytest.raises(ValueError):
        mcp_server.backtest_indicator("AAPL", params="{invalid json")


def test_portfolio_stocks_with_temp_sqlite(tmp_path, monkeypatch):
    db_file = tmp_path / "portfolio.db"
    conn = sqlite3.connect(db_file)
    conn.execute(
        """
        CREATE TABLE stocks (
            symbol TEXT, name TEXT, exchange TEXT, country TEXT, sector TEXT, industry TEXT,
            market_cap REAL, current_price REAL, day_change REAL, day_change_percent REAL,
            pe_ratio REAL, pb_ratio REAL, peg_ratio REAL,
            debt_to_equity REAL, current_ratio REAL, quick_ratio REAL,
            gross_margin REAL, operating_margin REAL, net_margin REAL,
            roe REAL, roa REAL, revenue_growth REAL, earnings_growth REAL,
            dividend_yield REAL, payout_ratio REAL,
            beta REAL, volatility REAL, volume REAL, avg_volume REAL,
            total_score REAL, valuation_score REAL, financial_health_score REAL,
            profitability_score REAL, growth_score REAL, technical_score REAL, risk_score REAL,
            recommendation TEXT, data_fetched TEXT, last_updated TEXT, is_active INTEGER
        )
        """
    )
    conn.execute(
        "INSERT INTO stocks (symbol, name, exchange, sector, current_price, total_score, is_active) "
        "VALUES ('AAPL', 'Apple Inc.', 'NASDAQ', 'Technology', 200.0, 88.5, 1)"
    )
    conn.execute(
        "INSERT INTO stocks (symbol, name, exchange, sector, current_price, total_score, is_active) "
        "VALUES ('OLD', 'Inactive Co.', 'NYSE', 'Energy', 10.0, 10.0, 0)"
    )
    conn.commit()
    conn.close()

    monkeypatch.setenv("TV_PORTFOLIO_DB", str(db_file))
    rows = mcp_server.get_portfolio_stocks(search="apple")
    assert len(rows) == 1
    assert rows[0]["symbol"] == "AAPL"


def test_iv_smile_term_structure_and_news():
    with patch(
        "mcp_server._scanner_get",
        return_value={"x-axis": {"x": [100, 110]}, "plots": [{"plot": {"y": [0.25, float("nan")]}}]},
    ):
        smile = mcp_server.get_iv_smile("AAPL", expiry="2026-07-17")
        assert smile["points"] == [{"x": 100, "iv": 0.25}, {"x": 110, "iv": None}]

    with pytest.raises(ValueError):
        mcp_server.get_iv_smile("AAPL", expiry="bad-date")

    with patch(
        "mcp_server._scanner_get",
        return_value={
            "standard-ivs": [{"span": {"value": 1, "unit": "m"}, "value": 0.3}],
            "real-ivs": [{"span": {"value": 20260717, "unit": ""}, "value": 0.31}],
        },
    ):
        term = mcp_server.get_iv_term_structure("AAPL")
        assert term["standard_ivs"] == [{"tenor": "1m", "iv": 0.3}]

    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "items": [
            {
                "id": "1",
                "title": "Apple announces earnings",
                "published": 1767225600,
                "provider": {"name": "Reuters"},
                "storyPath": "/news/1",
                "relatedSymbols": [{"symbol": "NASDAQ:AAPL"}],
            }
        ],
        "pagination": {"cursor": "abc"},
    }
    with patch.object(mcp_server._HTTP_SESSION, "get", return_value=mock_resp):
        news = mcp_server.get_symbol_news("AAPL")
        assert news["next_cursor"] == "abc"
        assert news["articles"][0]["published_date"] == "2026-01-01 00:00 UTC"


def test_watchlist_validation_and_parsing(monkeypatch):
    with pytest.raises(ValueError):
        mcp_server.get_watchlist_tickers("../evil")

    monkeypatch.setenv("TV_SESSION_ID", "dummy-sid")
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "name": "Tech",
        "symbols": {"content": [{"symbol": "NASDAQ:AAPL"}, {"symbol": "NASDAQ:NVDA"}]},
    }
    with patch.object(mcp_server._HTTP_SESSION, "get", return_value=mock_resp):
        wl = mcp_server.get_watchlist_tickers("12345", with_data=False)
        assert wl["ticker_count"] == 2
        assert wl["tickers"] == ["NASDAQ:AAPL", "NASDAQ:NVDA"]


def test_historical_fetcher_parses_websocket_frames_and_closes():
    fetcher = TradingViewHistoricalFetcher()
    payload = json.dumps({
        "m": "timescale_update",
        "p": [
            "cs_1",
            {
                "sds_1": {
                    "s": [
                        {"v": [1767225600, 100.0, 105.0, 99.0, 104.0, 12345]},
                        {"v": [1767312000, 104.0, 106.0, 103.0, 105.5, 23456]},
                    ]
                }
            },
        ],
    })
    frame = f"~m~{len(payload)}~m~{payload}"

    mock_ws = MagicMock()
    mock_ws.recv.side_effect = [frame]

    with patch("tradingview_historical_fetcher.create_connection", return_value=mock_ws):
        df = fetcher.get_historical_data("AAPL", exchange="NASDAQ", number_of_values=2)

    assert df is not None
    assert len(df) == 2
    assert list(df["close"]) == [104.0, 105.5]
    assert df["date"].iloc[0].tzinfo == timezone.utc
    mock_ws.close.assert_called_once()
    assert fetcher.ws is None


def test_screener_compat_query_and_column():
    from tradingview_screener_compat import Column, Query

    q = (
        Query()
        .set_markets("crypto")
        .select("name", "close")
        .where(Column("exchange").isin(["BINANCE"]), Column("close") >= 100)
        .order_by("close", ascending=False)
        .limit(5)
    )
    assert q.url == "https://scanner.tradingview.com/crypto/scan"
    assert q.query["columns"] == ["name", "close"]
    assert q.query["range"] == [0, 5]
    assert q.query["sort"]["sortBy"] == "close"
    assert q.query["sort"]["sortOrder"] == "desc"
    assert len(q.query["filter"]) == 2

    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "totalCount": 1,
        "data": [{"s": "BINANCE:BTCUSDT", "d": ["BTCUSDT", 95000.0]}],
    }
    with patch("tradingview_screener_compat.requests.post", return_value=mock_resp):
        total, df = q.get_scanner_data()

    assert total == 1
    assert list(df.columns) == ["ticker", "name", "close"]
    assert df.iloc[0]["ticker"] == "BINANCE:BTCUSDT"
    assert df.iloc[0]["close"] == 95000.0
