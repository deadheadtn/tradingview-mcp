# Contributing to TradingView MCP Server

Thanks for contributing!

## Development Setup

```bash
git clone https://github.com/deadheadtn/tradingview-mcp.git
cd tradingview-mcp
pip install -e ".[dev]"
pytest -v -W error
```

## Guidelines

1. Keep network/WebSocket calls mocked in unit tests (`tests/test_mcp_server.py`) so CI runs deterministically offline.
2. Preserve strict error handling and cleanup around SQLite and WebSocket connections.
3. Document any new MCP tool or parameter in `README.md`.
4. Ensure `pytest -v -W error` passes before opening a pull request.
