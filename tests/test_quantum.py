import math
import unittest

from qcotrust.quantum import (
    best_classical_local_win_probability,
    fidelity_to_visibility,
    joint_probabilities,
    quantum_win_probability,
    visibility_to_fidelity,
)


class QuantumTests(unittest.TestCase):
    def test_classical_chsh_bound(self):
        self.assertAlmostEqual(best_classical_local_win_probability(), 0.75, places=12)

    def test_ideal_bell_probability(self):
        expected = math.cos(math.pi / 8.0) ** 2
        self.assertAlmostEqual(quantum_win_probability(1.0), expected, places=12)

    def test_mixed_state_is_random(self):
        self.assertAlmostEqual(quantum_win_probability(0.0), 0.5, places=12)

    def test_probabilities_sum_to_one(self):
        for x in (0, 1):
            for y in (0, 1):
                probabilities = joint_probabilities(x, y, 0.81)
                self.assertAlmostEqual(sum(probabilities), 1.0, places=12)
                self.assertGreaterEqual(min(probabilities), 0.0)

    def test_fidelity_visibility_roundtrip(self):
        for fidelity in (0.25, 0.5, 0.8, 1.0):
            self.assertAlmostEqual(
                visibility_to_fidelity(fidelity_to_visibility(fidelity)),
                fidelity,
                places=12,
            )


if __name__ == "__main__":
    unittest.main()
