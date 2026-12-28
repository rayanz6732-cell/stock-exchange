import unittest

import pandas as pd

from backend.analyzer import analyze_stock


def make_prices(closes):
    return pd.DataFrame({"Close": closes})


# 14 changes: seven gains of 2 and seven losses of 1
MIXED = [100, 102, 101, 103, 102, 104, 103, 105, 104, 106, 105, 107, 106, 108, 107]


class TestAnalyzeStock(unittest.TestCase):

    def test_returns(self):
        cases = [([100, 110, 121], 10.0, 21.0), ([100, 90, 81], -10.0, -19.0)]
        for closes, daily, total in cases:
            with self.subTest(closes=closes):
                result = analyze_stock(make_prices(closes))
                self.assertAlmostEqual(result["latest_price"], closes[-1])
                self.assertAlmostEqual(result["previous_close"], closes[-2])
                self.assertAlmostEqual(result["daily_change_pct"], daily)
                self.assertAlmostEqual(result["total_return_pct"], total)

    def test_volatility(self):
        result = analyze_stock(make_prices([100, 110, 99]))
        # daily returns are +10% and -10%
        self.assertAlmostEqual(result["annualized_volatility_pct"], 224.4994432)
        self.assertIsNone(analyze_stock(make_prices([100, 110]))["annualized_volatility_pct"])

    def test_moving_averages(self):
        result = analyze_stock(make_prices(range(1, 61)))
        self.assertAlmostEqual(result["sma_20"], 50.5)
        self.assertAlmostEqual(result["sma_50"], 35.5)

    def test_rsi(self):
        cases = {
            "all gains": (range(1, 61), 100.0),
            "all losses": (range(60, 0, -1), 0.0),
            "flat": ([100] * 20, 50.0),
            "seed average": (MIXED, 100 * 14 / 21),
            "one smoothing step": (MIXED + [109], 100 * 15 / 21.5),
        }
        for name, (closes, expected) in cases.items():
            with self.subTest(name):
                result = analyze_stock(make_prices(closes))
                self.assertAlmostEqual(result["rsi_14"], expected)

    def test_history_thresholds(self):
        for key, needed in [("rsi_14", 15), ("sma_20", 20), ("sma_50", 50)]:
            with self.subTest(key):
                short = analyze_stock(make_prices([100] * (needed - 1)))
                enough = analyze_stock(make_prices([100] * needed))
                self.assertIsNone(short[key])
                self.assertIsNotNone(enough[key])

    def test_single_row(self):
        result = analyze_stock(make_prices([100]))
        self.assertIsNone(result["previous_close"])
        self.assertIsNone(result["daily_change_pct"])
        self.assertEqual(result["total_return_pct"], 0.0)

    def test_does_not_modify_input(self):
        prices = make_prices(range(1, 61))
        original = prices.copy()
        analyze_stock(prices)
        pd.testing.assert_frame_equal(prices, original)

    def test_rejects_invalid_input(self):
        cases = {
            "missing Close": pd.DataFrame({"Open": [100, 110]}),
            "empty": make_prices([]),
            "zero": make_prices([100, 0, 120]),
            "negative": make_prices([100, -5, 120]),
            "missing value": make_prices([100, None, 120]),
            "text": make_prices([100, "abc", 120]),
            "infinite": make_prices([100, float("inf"), 120]),
        }
        for name, prices in cases.items():
            with self.subTest(name):
                with self.assertRaises(ValueError):
                    analyze_stock(prices)


if __name__ == "__main__":
    unittest.main()