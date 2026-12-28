import logging
import re
from contextlib import contextmanager
from typing import Annotated, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Query

from backend.analyzer import analyze_stock
from backend.comparison import compare_stocks
from backend.market_data import get_historical_data

logger = logging.getLogger(__name__)

app = FastAPI(
    title="QuantEdge API",
    description="Stock market analysis and comparison platform.",
    version="0.1.0",
)

Period = Literal["1mo", "3mo", "6mo", "1y", "2y", "5y", "max"]

# Covers tickers such as AAPL, BRK-B, SHOP.TO, ^GSPC and ES=F
SYMBOL_PATTERN = re.compile(r"[A-Z0-9^][A-Z0-9.=\-]{0,14}")


def normalize_symbol(symbol: str) -> str:
    cleaned = symbol.strip().upper()
    if not SYMBOL_PATTERN.fullmatch(cleaned):
        raise HTTPException(status_code=400, detail=f"Invalid stock symbol: {symbol!r}")
    return cleaned


def round_floats(values: dict) -> dict:
    return {
        key: round(value, 2) if isinstance(value, float) else value
        for key, value in values.items()
    }


@contextmanager
def api_errors():
    """Turn errors from the data and analysis layers into HTTP responses."""
    try:
        yield
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except RuntimeError as error:
        logger.exception("Market data request failed")
        raise HTTPException(status_code=502, detail=str(error)) from error


@app.get("/")
def home():
    return {"message": "Welcome to QuantEdge API", "status": "running"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.get("/analyze/{symbol}")
def analyze(symbol: str, period: Period = "1y"):
    symbol = normalize_symbol(symbol)

    with api_errors():
        analysis = analyze_stock(get_historical_data(symbol, period))

    return {"ticker": symbol, "period": period, "analysis": round_floats(analysis)}


@app.get("/compare")
def compare(symbols: Annotated[list[str], Query()], period: Period = "1y"):
    # dict.fromkeys removes duplicates and keeps the order
    unique = list(dict.fromkeys(normalize_symbol(s) for s in symbols))

    if not 2 <= len(unique) <= 10:
        raise HTTPException(
            status_code=400,
            detail="Provide between 2 and 10 different stock symbols.",
        )

    with api_errors():
        results = compare_stocks(unique, period)

    # NaN is not valid JSON, so send missing values as null
    records = results.astype(object).where(pd.notna(results), None).to_dict(orient="records")

    return {"period": period, "comparisons": [round_floats(r) for r in records]}