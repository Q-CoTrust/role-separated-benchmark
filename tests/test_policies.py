import unittest
import numpy as np

from qcotrust.config import ExperimentConfig
from qcotrust.policies import ActorStep, QuantumCorrelationPolicy, TabularMAPPO


class PolicyTests(unittest.TestCase):
    def test_quantum_probabilities_bounded(self):
        for entangled in (False, True):
            policy = QuantumCorrelationPolicy(entangled, 0.05)
            for x in (0, 1):
                for y in (0, 1):
                    value = policy.expected_win(x, y, x & y, 0.9)
                    self.assertGreaterEqual(value, 0.0)
                    self.assertLessEqual(value, 1.0)

    def test_mappo_update_is_finite(self):
        config = ExperimentConfig(train_episodes=2, eval_episodes=1, horizon=2)
        policy = TabularMAPPO(config)
        rng = np.random.default_rng(3)
        states = ((0, -1, 0, 0, "high_order", 1), (0, -1, 0, 0, "high_order", 1))
        actions, probs = policy.act(states, rng, training=True)
        policy.update([ActorStep(states, (0, 0), actions, probs, 1.0)])
        for table in policy.actor_logits:
            for logits in table.values():
                self.assertTrue(np.isfinite(logits).all())


if __name__ == "__main__":
    unittest.main()
