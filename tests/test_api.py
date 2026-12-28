import unittest
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


class TestApi(unittest.TestCase):

    @patch("backend.main.get_historical_data")
    def test_analyze_cleans_symbol_and_rounds(self, get_data):
        get_data.return_value = pd.DataFrame({"Close": [3, 7]})

        response = client.get("/analyze/aapl")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["ticker"], "AAPL")
        self.assertEqual(response.json()["analysis"]["daily_change_pct"], 133.33)
        self.assertIsNone(response.json()["analysis"]["sma_20"])
        get_data.assert_called_once_with("AAPL", "1y")

    @patch("backend.main.get_historical_data")
    def test_rejects_bad_input_before_fetching(self, get_data):
        self.assertEqual(client.get("/analyze/AAPL?period=7d").status_code, 422)
        self.assertEqual(client.get("/analyze/AA%20PL").status_code, 400)
        get_data.assert_not_called()

    @patch("backend.main.get_historical_data")
    def test_maps_errors_to_status_codes(self, get_data):
        get_data.side_effect = ValueError("no data")
        self.assertEqual(client.get("/analyze/AAPL").status_code, 400)

        get_data.side_effect = RuntimeError("provider down")
        with self.assertLogs("backend.main", level="ERROR"):
            self.assertEqual(client.get("/analyze/AAPL").status_code, 502)

    @patch("backend.main.compare_stocks")
    def test_compare_removes_duplicates_and_returns_null(self, compare):
        compare.return_value = pd.DataFrame(
            {"ticker": ["AAPL", "MSFT"], "sma_50": [345.583867, float("nan")]}
        )

        response = client.get("/compare?symbols=aapl&symbols=AAPL&symbols=msft")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["comparisons"],
            [{"ticker": "AAPL", "sma_50": 345.58}, {"ticker": "MSFT", "sma_50": None}],
        )
        compare.assert_called_once_with(["AAPL", "MSFT"], "1y")

    def test_compare_needs_two_different_symbols(self):
        response = client.get("/compare?symbols=AAPL&symbols=aapl")
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()