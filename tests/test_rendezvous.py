import math
import unittest

import pandas as pd

from qcotrust.config import ExperimentConfig
from qcotrust.rendezvous import (
    RobotPilotConfig,
    best_classical_no_communication,
    best_classical_one_way_bit,
    best_classical_two_way_bits,
    break_even_visibility,
    full_location_sharing_success,
    k3_joint_probabilities,
    k3_quantum_success,
    simulate_robot_pilot,
)


class RendezvousTests(unittest.TestCase):
    def test_published_k3_bounds(self):
        self.assertAlmostEqual(best_classical_no_communication()[0], 5.0 / 9.0)
        self.assertAlmostEqual(k3_quantum_success(1.0), 7.0 / 12.0)
        self.assertAlmostEqual(
            k3_quantum_success(1.0) - best_classical_no_communication()[0],
            1.0 / 36.0,
        )

    def test_visibility_interpolation_and_probability_normalization(self):
        self.assertAlmostEqual(k3_quantum_success(0.0), 1.0 / 3.0)
        self.assertAlmostEqual(k3_quantum_success(8.0 / 9.0), 5.0 / 9.0)
        for visibility in (0.0, 0.72, 0.96, 1.0):
            for x in range(3):
                for y in range(3):
                    probabilities = k3_joint_probabilities(x, y, visibility)
                    self.assertAlmostEqual(sum(probabilities), 1.0)
                    self.assertGreaterEqual(min(probabilities), 0.0)

    def test_exact_communication_controls(self):
        self.assertAlmostEqual(best_classical_one_way_bit()[0], 2.0 / 3.0)
        self.assertAlmostEqual(best_classical_two_way_bits()[0], 7.0 / 9.0)
        self.assertEqual(full_location_sharing_success(), 1.0)

    def test_resource_gate_is_deterministic_and_value_bounded(self):
        experiment = ExperimentConfig()
        pilot = RobotPilotConfig(
            seeds=(3, 7),
            missions_per_seed=200,
            visibility_centers=(0.90, 0.96, 1.0),
        )
        first = simulate_robot_pilot(experiment, pilot)
        second = simulate_robot_pilot(experiment, pilot)
        pd.testing.assert_frame_equal(first, second, check_exact=True)
        threshold = break_even_visibility(experiment, pilot)
        self.assertGreater(threshold, 0.96)
        self.assertLess(threshold, 1.0)
        self.assertTrue((first.net_utility_delta >= -1e-12).all())
        self.assertTrue(
            first.loc[first.visibility_center == 0.90, "pair_use_rate"].eq(0.0).all()
        )
        used = first[first.pair_use_rate > 0.0]
        self.assertFalse(used.empty)
        self.assertTrue((used.mean_used_visibility > threshold).all())


if __name__ == "__main__":
    unittest.main()
