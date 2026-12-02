"""Lightweight built-in TradingView scanner client fallback.

Used automatically when the third-party `tradingview-screener` package is not
installed (for example, when installing from PyPI where the upstream package is
no longer published).
"""

from __future__ import annotations

from typing import Any, Iterable

import pandas as pd
import requests

_SCANNER_URL = "https://scanner.tradingview.com/{market}/scan"
_DEFAULT_HEADERS = {
    "accept": "application/json, text/plain, */*",
    "content-type": "application/json",
    "origin": "https://www.tradingview.com",
    "referer": "https://www.tradingview.com/",
    "user-agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
}


class Column:
    """Represents a TradingView scanner field in `Query.where()` filters."""

    def __init__(self, name: str) -> None:
        self.name = name

    @staticmethod
    def _val(other: Any) -> Any:
        return other.name if isinstance(other, Column) else other

    def __gt__(self, other: Any) -> dict[str, Any]:
        return {"left": self.name, "operation": "greater", "right": self._val(other)}

    def __ge__(self, other: Any) -> dict[str, Any]:
        return {"left": self.name, "operation": "egreater", "right": self._val(other)}

    def __lt__(self, other: Any) -> dict[str, Any]:
        return {"left": self.name, "operation": "less", "right": self._val(other)}

    def __le__(self, other: Any) -> dict[str, Any]:
        return {"left": self.name, "operation": "eless", "right": self._val(other)}

    def __eq__(self, other: Any) -> dict[str, Any]:  # type: ignore[override]
        return {"left": self.name, "operation": "equal", "right": self._val(other)}

    def __ne__(self, other: Any) -> dict[str, Any]:  # type: ignore[override]
        return {"left": self.name, "operation": "nequal", "right": self._val(other)}

    def isin(self, values: Iterable[Any]) -> dict[str, Any]:
        return {"left": self.name, "operation": "in_range", "right": list(values)}


class Query:
    """Minimal builder for TradingView scanner POST queries."""

    def __init__(self, market: str = "america") -> None:
        self.url = _SCANNER_URL.format(market=market)
        self.query: dict[str, Any] = {
            "markets": [market],
            "options": {"lang": "en"},
            "columns": ["name", "close", "volume", "market_cap_basic"],
            "filter": [],
            "sort": {"sortBy": "market_cap_basic", "sortOrder": "desc"},
            "range": [0, 50],
        }

    def set_markets(self, *markets: str) -> Query:
        if len(markets) == 1:
            market = markets[0]
            self.url = _SCANNER_URL.format(market=market)
            self.query["markets"] = [market]
        else:
            self.url = _SCANNER_URL.format(market="global")
            self.query["markets"] = list(markets)
        return self

    def select(self, *columns: Column | str) -> Query:
        self.query["columns"] = [
            c.name if isinstance(c, Column) else str(c) for c in columns
        ]
        return self

    def where(self, *expressions: dict[str, Any]) -> Query:
        self.query["filter"].extend(expressions)
        return self

    def order_by(
        self, column: Column | str, ascending: bool = True, nulls_first: bool = False
    ) -> Query:
        self.query["sort"] = {
            "sortBy": column.name if isinstance(column, Column) else str(column),
            "sortOrder": "asc" if ascending else "desc",
            "nullsFirst": nulls_first,
        }
        return self

    def limit(self, limit: int) -> Query:
        self.query["range"][1] = int(limit)
        return self

    def get_scanner_data(self, **kwargs: Any) -> tuple[int, pd.DataFrame]:
        kwargs.setdefault("headers", _DEFAULT_HEADERS)
        kwargs.setdefault("timeout", 20)
        resp = requests.post(self.url, json=self.query, **kwargs)
        resp.raise_for_status()
        payload = resp.json()
        rows = payload.get("data") or []
        cols = ["ticker", *self.query.get("columns", ())]
        df = pd.DataFrame(([row["s"], *row["d"]] for row in rows), columns=cols)
        return int(payload.get("totalCount", len(rows))), df
