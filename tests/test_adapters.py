import unittest

from qcotrust.adapters import ADAPTERS, aggregate_target, best_local_strategy


class AdapterTests(unittest.TestCase):
    def test_truth_tables(self):
        self.assertEqual(aggregate_target(ADAPTERS["global_team"], 1, 1), 1)
        self.assertEqual(aggregate_target(ADAPTERS["global_team"], 1, 0), 0)
        self.assertEqual(aggregate_target(ADAPTERS["claim_verify"], 1, 0), 1)

    def test_local_strategy_is_well_formed(self):
        for spec in ADAPTERS.values():
            a, b = best_local_strategy(spec)
            self.assertEqual(len(a), 2)
            self.assertEqual(len(b), 2)
            self.assertTrue(set(a + b).issubset({0, 1}))


if __name__ == "__main__":
    unittest.main()
