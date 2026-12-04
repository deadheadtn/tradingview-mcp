<p align="center">
  <img src="docs/banner.jpg" alt="TradingView MCP Server" width="100%" />
</p>

# TradingView MCP Server

[![CI](https://github.com/deadheadtn/tradingview-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/deadheadtn/tradingview-mcp/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![MCP Tools 41](https://img.shields.io/badge/MCP%20Tools-41-purple.svg)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A [Model Context Protocol](https://modelcontextprotocol.io) server that exposes **41 TradingView market-data tools** and **1 MCP resource** (`exchanges://list`) to Claude and other AI agents — no API key required.

## Architecture

```mermaid
flowchart LR
    Client["MCP Client (Claude · Cursor · VS Code)"] -->|stdio / FastMCP| Server["mcp_server.py (41 Tools + Exchanges Resource)"]
    Server --> Screener["TradingView Scanner & TA APIs"]
    Server --> WS["tradingview_historical_fetcher.py (WebSocket OHLCV)"]
    Server --> Options["Options IV & News Endpoints"]
    Server --> Engine["Pandas / NumPy / SciPy Backtester"]
    Server -. optional .-> Local["TV Cookies (Watchlists) · SQLite Portfolio DB"]
```

## Project structure

```
tradingview-mcp/
├── mcp_server.py                      # MCP server — 41 tools + 1 resource
├── tradingview_historical_fetcher.py  # Historical OHLCV WebSocket fetcher
├── tradingview_screener_compat.py     # Built-in TradingView scanner fallback client
├── tests/
│   └── test_mcp_server.py             # Unit tests (mocked network/WebSocket)
├── .github/workflows/ci.yml           # GitHub Actions test workflow
├── .env.example                       # Optional environment variables template
├── pyproject.toml                     # Packaging & pytest configuration
├── requirements.txt
├── LICENSE
└── README.md
```

## Quick start

```bash
pip install -r requirements.txt
python mcp_server.py
```

Or install directly via `pip` / `uvx` without cloning first:

```bash
# Instant launch with uvx
uvx --from git+https://github.com/deadheadtn/tradingview-mcp tradingview-mcp

# Or install in editable mode locally
pip install -e .
tradingview-mcp
```

Add it to your MCP client config:

**Claude Code (`.mcp.json`)**:

```json
{
  "tradingview": {
    "type": "stdio",
    "command": "python",
    "args": ["/path/to/tradingview-mcp/mcp_server.py"]
  }
}
```

**Claude Desktop (`claude_desktop_config.json`) / Cursor**:

```json
{
  "mcpServers": {
    "tradingview": {
      "command": "tradingview-mcp"
    }
  }
}
```

## Environment variables

Copy `.env.example` to `.env` for optional features:

```bash
cp .env.example .env
```

```bash
# Required only for get_watchlist_tickers
# Copy from browser cookies while logged into tradingview.com
TV_SESSION_ID=your_sessionid_cookie
TV_SESSION_SIGN=your_sessionid_sign_cookie

# Optional: path to a local SQLite portfolio database for get_portfolio_stocks
TV_PORTFOLIO_DB=/path/to/trading_bot.db
```

## Running tests

```bash
pip install -e ".[dev]"
pytest -v
```

## Available tools (41)

#### Screening & prices
| Tool | Description |
|------|-------------|
| `screen_stocks` | Bulk screener — filter by exchange, sector, price, market cap |
| `get_price` | Current price for a single ticker |
| `get_multiple_prices` | Prices for up to 100 tickers in one call |
| `top_gainers` / `top_losers` | Biggest movers for the day |
| `rating_filter` | Screen by TV recommendation (Buy/Sell/Neutral) |
| `search_symbol` | Search for a ticker by name or keyword |
| `get_symbol_info` | Company description, sector, country, exchange |

#### Technical indicators
| Tool | Description |
|------|-------------|
| `get_technical_analysis` | Full TA summary (RSI, MACD, MAs, oscillators, signal) |
| `coin_analysis` | Same as above, optimised for crypto |
| `get_bollinger_bands` | BB upper/middle/lower, width, %B, squeeze flag |
| `get_macd` | MACD line, signal, histogram |
| `get_moving_averages` | SMA/EMA across 5, 10, 20, 50, 100, 200 periods |
| `get_stochastic` | %K, %D, crossover signal |
| `get_adx` | ADX, +DI, -DI, trend strength |
| `get_ichimoku_cloud` | Tenkan, Kijun, Senkou A/B, Chikou |
| `get_atr` | Average True Range |
| `get_vwap` | Volume-Weighted Average Price |

#### Chart patterns & structure
| Tool | Description |
|------|-------------|
| `get_fibonacci_retracement` | Fib levels from swing high/low |
| `get_support_resistance` | Key S/R levels via pivot clustering |
| `get_pivot_points` | Classic, Camarilla, Woodie pivots |
| `get_volume_profile` | Volume by price bucket (POC, VAH, VAL) |
| `detect_unfilled_gaps` | Open price gaps on the chart |
| `consecutive_candles_scan` | Scan for N consecutive bullish/bearish candles |
| `advanced_candle_pattern` | Multi-timeframe TA alignment |
| `bollinger_scan` | Screen stocks near BB extremes |

#### Historical data & correlation
| Tool | Description |
|------|-------------|
| `get_historical_ohlcv` | OHLCV candles (1m -> 1M) via WebSocket |
| `calculate_correlation` | Pearson & Spearman correlation between two symbols |
| `list_available_pairs` | Browse forex pairs by base/quote currency |

#### Options & volatility
| Tool | Description |
|------|-------------|
| `get_iv_smile` | Implied-volatility smile by strike or delta for a specific expiry |
| `get_iv_term_structure` | IV at standard tenors (1w/2w/1m/2m/3m/6m/9m/1y) and real expiries |

#### Watchlists
| Tool | Description |
|------|-------------|
| `get_watchlist_data` | Performance, volatility, RSI, rating for an explicit ticker list |
| `get_watchlist_tickers` | Fetch tickers from a TradingView watchlist by its numeric ID |

#### Calendars & bonds
| Tool | Description |
|------|-------------|
| `get_earnings_calendar` | Upcoming earnings dates and EPS estimates |
| `get_ipo_calendar` | Scheduled IPOs |
| `get_bond_info` | Corporate bonds related to a stock (yield, maturity) |

#### News
| Tool | Description |
|------|-------------|
| `get_symbol_news` | Latest news articles for a ticker with cursor pagination |

#### Backtesting
| Tool | Description |
|------|-------------|
| `backtest_indicator` | Run a single strategy on a symbol and get P&L metrics |
| `backtest_optimize` | Grid-search indicator parameters for best return |
| `backtest_compare` | Compare strategies across multiple symbols |

#### Portfolio
| Tool | Description |
|------|-------------|
| `get_portfolio_stocks` | Read a local SQLite portfolio database |

#### MCP Resources
- `exchanges://list` (`list_exchanges`) — Supported exchanges grouped by region and asset class.

## Tech stack

- Python 3.10+, [FastMCP](https://github.com/modelcontextprotocol/python-sdk)
- TradingView public APIs (scanner, WebSocket OHLCV, options-charting, news-mediator)
- Pandas, NumPy, SciPy (backtesting & analytics engine)

## License

[MIT](LICENSE)

## Disclaimer

For educational and informational purposes only. Not financial advice.
