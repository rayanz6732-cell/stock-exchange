import yfinance as yf
import pandas as pd


def get_historical_data(
    symbol: str,
    period: str = "1y"
) -> pd.DataFrame:
    """
    Retrieve historical stock prices.

    Args:
        symbol: Stock ticker (e.g. AAPL, TSLA, NVDA).
        period: Historical period to retrieve.

    Returns:
        DataFrame containing historical stock prices.
    """

    if not isinstance(symbol, str) or not symbol.strip():
        raise ValueError("Please provide a valid stock ticker.")

    symbol = symbol.strip().upper()

    try:
        stock = yf.Ticker(symbol)

        history = stock.history(
            period=period,
            interval="1d",
            auto_adjust=True,
            raise_errors=True
        )

    except Exception as error:
        raise RuntimeError(
            f"Unable to retrieve data for {symbol}: {error}"
        ) from error

    if history.empty:
        raise ValueError(
            f"No historical data found for {symbol}."
        )

    if "Close" not in history.columns:
        raise ValueError("Historical data is missing closing prices.")

    return history