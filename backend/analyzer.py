"""Basic price statistics for a single stock."""

import numpy as np
import pandas as pd

RSI_PERIOD = 14


def analyze_stock(prices: pd.DataFrame) -> dict:
    """Summarize closing prices, ordered oldest to newest.

    Values that need more history than is available are None.
    Raises ValueError for missing, empty or invalid data.
    """
    close = _validated_close(prices)
    latest = float(close.iloc[-1])
    previous = float(close.iloc[-2]) if len(close) > 1 else None

    return {
        "latest_price": latest,
        "previous_close": previous,
        "daily_change_pct": None if previous is None else _pct_change(previous, latest),
        "total_return_pct": _pct_change(float(close.iloc[0]), latest),
        "annualized_volatility_pct": _volatility(close),
        "sma_20": _sma(close, 20),
        "sma_50": _sma(close, 50),
        "rsi_14": _rsi(close, RSI_PERIOD),
    }


def _validated_close(prices: pd.DataFrame) -> pd.Series:
    if "Close" not in prices.columns:
        raise ValueError("prices must have a 'Close' column")
    if prices.empty:
        raise ValueError("prices is empty")

    close = pd.to_numeric(prices["Close"], errors="coerce").astype(float)
    if not np.isfinite(close).all():
        raise ValueError("'Close' has missing or non-numeric values")
    if (close <= 0).any():
        raise ValueError("'Close' prices must be positive")
    return close


def _pct_change(old: float, new: float) -> float:
    return (new - old) / old * 100


def _volatility(close: pd.Series):
    """Sample std of daily returns, annualized over 252 trading days."""
    returns = close.pct_change().dropna()
    if len(returns) < 2:
        return None
    return float(returns.std() * np.sqrt(252) * 100)


def _sma(close: pd.Series, window: int):
    if len(close) < window:
        return None
    return float(close.tail(window).mean())


def _rsi(close: pd.Series, period: int):
    """Wilder's RSI: seed with a simple average, then smooth."""
    changes = close.diff().dropna().to_numpy()
    if len(changes) < period:
        return None

    gains = np.clip(changes, 0, None)
    losses = np.clip(-changes, 0, None)
    avg_gain = gains[:period].mean()
    avg_loss = losses[:period].mean()

    for gain, loss in zip(gains[period:], losses[period:]):
        avg_gain = (avg_gain * (period - 1) + gain) / period
        avg_loss = (avg_loss * (period - 1) + loss) / period

    total = avg_gain + avg_loss
    if total == 0:
        return 50.0  # flat prices
    return float(100 * avg_gain / total)