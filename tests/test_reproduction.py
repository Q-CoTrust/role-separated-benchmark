import unittest

import pandas as pd

from qcotrust.config import ExperimentConfig, ROLE_METHODS
from qcotrust.experiment import run_experiment


class ReproductionTests(unittest.TestCase):
    def tiny_config(self):
        return ExperimentConfig(
            seeds=(7,),
            train_episodes=3,
            eval_episodes=2,
            horizon=4,
            adapters=("global_team",),
            primary_methods=("mappo", "qcot_ait"),
            role_methods=ROLE_METHODS,
            stress_methods=("mappo", "qcot_ait"),
            unreliable_fractions=(0.2,),
            visibility_centers=(0.9,),
        )

    def test_tiny_run_is_deterministic(self):
        config = self.tiny_config()
        first, first_learning = run_experiment(
            config, suites=("primary", "roles")
        )
        second, second_learning = run_experiment(
            config, suites=("primary", "roles")
        )
        pd.testing.assert_frame_equal(first, second, check_exact=True)
        pd.testing.assert_frame_equal(first_learning, second_learning, check_exact=True)

    def test_role_suite_has_full_factorial_configurations(self):
        config = self.tiny_config()
        frame, _ = run_experiment(config, suites=("roles",))
        self.assertEqual(set(frame.method.unique()), set(ROLE_METHODS))
        self.assertEqual(len(frame), 8)


if __name__ == "__main__":
    unittest.main()
