import unittest
from unittest.mock import patch

from predict import main, read_number


class PredictionTests(unittest.TestCase):
    def test_inclusive_limits(self):
        for value in (0, 24):
            with patch("builtins.input", return_value=str(value)):
                self.assertEqual(read_number("", 24), value)

    @patch("builtins.print")
    def test_retries_until_valid(self, output):
        with patch("builtins.input", side_effect=["abc", "nan", "-1", "101", "75.5"]):
            self.assertEqual(read_number("", 100), 75.5)
        self.assertEqual(output.call_count, 4)

    def test_missing_model(self):
        with patch("predict.joblib.load", side_effect=FileNotFoundError):
            with self.assertRaisesRegex(SystemExit, "python train"):
                main()
