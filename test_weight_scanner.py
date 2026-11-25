import unittest
from frontend import RaiderTrainerApp


class TestWeightScanner(unittest.TestCase):

    def extract(self, text, unit="lb"):
        return RaiderTrainerApp.extract_weight(
            None, text, unit
        )

    def test_pounds(self):
        self.assertEqual(self.extract("5 LB"), "5 lb")

    def test_kilograms(self):
        self.assertEqual(self.extract("10 KG"), "10 kg")

    def test_decimal_weight(self):
        self.assertEqual(self.extract("12.5 LB"), "12.5 lb")

    def test_comma_decimal(self):
        self.assertEqual(self.extract("7,5 KG"), "7.5 kg")

    def test_default_unit(self):
        self.assertEqual(self.extract("15"), "15 lb")

    def test_default_kg(self):
        self.assertEqual(self.extract("15", "kg"), "15 kg")

    def test_negative_weight(self):
        self.assertIsNone(self.extract("-10 LB"))

    def test_zero_weight(self):
        self.assertIsNone(self.extract("0"))

    def test_empty_input(self):
        self.assertIsNone(self.extract(""))

    def test_none_input(self):
        self.assertIsNone(self.extract(None))

    def test_invalid_text(self):
        self.assertIsNone(self.extract("Hello"))

    def test_excessive_weight(self):
        self.assertIsNone(self.extract("2000 LB"))

    def test_invalid_unit(self):
        self.assertIsNone(self.extract("10", "abc"))


if __name__ == "__main__":
    unittest.main()