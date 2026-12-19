import unittest

from qcotrust.config import ExperimentConfig
from qcotrust.network import PairStock


class PairStockTests(unittest.TestCase):
    def test_generation_decay_and_consumption(self):
        config = ExperimentConfig(pair_generation_probability=1.0)
        stock = PairStock(config, visibility_center=0.9)
        stock.advance(0.0, 0.5)
        quote = stock.quote()
        self.assertTrue(quote.available)
        self.assertAlmostEqual(quote.visibility, 0.9)
        stock.consume(quote)
        self.assertEqual(stock.size, 0)

    def test_disabled_by_no_generation(self):
        config = ExperimentConfig(pair_generation_probability=0.0)
        stock = PairStock(config, visibility_center=0.9)
        stock.advance(0.0, 0.5)
        self.assertFalse(stock.quote().available)


if __name__ == "__main__":
    unittest.main()
