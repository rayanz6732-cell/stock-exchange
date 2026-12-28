import pandas as pd

from backend.analyzer import analyze_stock
from backend.market_data import get_historical_data


def compare_stocks(
    symbols: list[str],
    period: str = "1y"
) -> pd.DataFrame:
    """
    Compare multiple stocks using historical
    performance and technical indicators.
    """

    if not symbols:
        raise ValueError("Please provide stock symbols.")

    if not all(
        isinstance(symbol, str) and symbol.strip()
        for symbol in symbols
    ):
        raise ValueError("All stock symbols must be valid strings.")

    # Standardize symbols and remove duplicates.
    normalized_symbols = list(
        dict.fromkeys(
            symbol.strip().upper() for symbol in symbols
        )
    )

    if len(normalized_symbols) < 2:
        raise ValueError("Please provide at least two different stocks.")

    results = []

    for symbol in normalized_symbols:

        print(f"Analyzing {symbol}...")

        # Retrieve historical prices.
        prices = get_historical_data(symbol, period)

        # Calculate financial metrics.
        metrics = analyze_stock(prices)

        # Store the results.
        results.append({
            "ticker": symbol,
            **metrics
        })

    # Convert results into a DataFrame.
    comparison = pd.DataFrame(results)

    # Rank stocks by total return.
    comparison = comparison.sort_values(
        by="total_return_pct",
        ascending=False,
        na_position="last"
    )

    return comparison.reset_index(drop=True)