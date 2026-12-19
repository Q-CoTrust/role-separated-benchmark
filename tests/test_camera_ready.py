"""Independent bounds and adversarial checks for substantive reviewer issues."""
from dataclasses import replace
import itertools
import math
import unittest
import numpy as np

from qcotrust.adapters import ADAPTERS, aggregate_target, best_local_strategy, generate_episode, signal_joint_probabilities
from qcotrust.benchmark import build_bundle, run_episode
from qcotrust.boundaries import classical_xor_ceiling, quantum_xor_ceiling, robot_net_gain, robot_visibility_threshold
from qcotrust.config import ExperimentConfig
from qcotrust.quantum import joint_probabilities


class ForcedGate:
    def __init__(self, action):
        self.action = action
    def choose(self, state, epsilon, rng):
        return self.action


class CameraReadyTests(unittest.TestCase):
    def test_weighted_classical_bound_matches_independent_enumeration(self):
        for spec in ADAPTERS.values():
            dist = signal_joint_probabilities(spec)
            p = np.array([[dist[x,y] for y in (0,1)] for x in (0,1)])
            g = np.array([[aggregate_target(spec,x,y) for y in (0,1)] for x in (0,1)])
            a,b = best_local_strategy(spec)
            score = sum(dist[x,y]*((a[x]^b[y]) == g[x,y]) for x,y in dist)
            self.assertAlmostEqual(score, classical_xor_ceiling(p,g), places=12)
            self.assertGreaterEqual(quantum_xor_ceiling(p,g), score-1e-12)

    def test_uniform_quantum_bound_and_or_relabeling(self):
        p = np.full((2,2), .25)
        g_and = np.array([[0,0],[0,1]])
        g_or = np.array([[0,1],[1,1]])
        self.assertAlmostEqual(classical_xor_ceiling(p,g_and), .75)
        self.assertAlmostEqual(quantum_xor_ceiling(p,g_and), (2+math.sqrt(2))/4)
        for v in (0,.5,.9,1):
            self.assertAlmostEqual(quantum_xor_ceiling(p,g_and,v), quantum_xor_ceiling(p,g_or,v))

    def test_no_signaling_and_noise_convexity(self):
        for x,y in itertools.product((0,1),repeat=2):
            ideal = np.array(joint_probabilities(x,y,1))
            for v in (0,.33,.76,1):
                joint = np.array(joint_probabilities(x,y,v)).reshape(2,2)
                np.testing.assert_allclose(joint.sum(axis=0), [.5,.5], atol=1e-14)
                np.testing.assert_allclose(joint.sum(axis=1), [.5,.5], atol=1e-14)
                np.testing.assert_allclose(joint.ravel(), v*ideal+(1-v)*.25, atol=1e-14)

    def _run(self, cfg, scenario, method, action):
        bundle = build_bundle(method,cfg)
        bundle.gate = ForcedGate(action)
        return run_episode(scenario,method,'local','high_order','restricted',bundle,cfg,
                           np.random.default_rng(42),False,120,.90)

    def test_review_eligibility_and_quality_are_separate(self):
        cfg = ExperimentConfig(horizon=4)
        s = generate_episode(1,120,'public_response',cfg)
        s = replace(s,value=np.array([2.,1.,2.,1.5]),risk=np.array([1,1,0,1]),
                    escalation_uniform=np.full(4,.8))
        good = self._run(cfg,s,'qcot_t',2)
        poor = self._run(replace(cfg,escalation_success_high_risk=.5),s,'qcot_t',2)
        self.assertEqual(good['escalation_rate'], .5)
        self.assertEqual(poor['escalation_rate'], .5)
        self.assertAlmostEqual(good['success_rate']-poor['success_rate'], .5)
        self.assertEqual(good['entanglement_rate'], 0)
        # No shared queue/quota exists: every eligible request receives review.
        all_eligible = replace(s,value=np.full(4,2.),risk=np.ones(4,dtype=int))
        self.assertEqual(self._run(cfg,all_eligible,'qcot_t',2)['escalation_rate'],1)

    def test_classical_controls_cannot_create_a_quantum_resource(self):
        cfg = ExperimentConfig(horizon=4)
        s = generate_episode(1,120,'public_response',cfg)
        classical = self._run(cfg,s,'qcot_t',1)
        analytical = self._run(cfg,s,'qcot_at',1)
        self.assertEqual(classical['entanglement_rate'],0)
        self.assertEqual(classical['quantum_model_rate'],0)
        self.assertEqual(analytical['entanglement_rate'],0)
        self.assertEqual(analytical['quantum_model_rate'],1)

    def test_robot_cost_boundary_changes_with_mission_value(self):
        for value in (1,1.5,2):
            for risk in (0,1):
                for price in (0,.055,.10):
                    threshold = robot_visibility_threshold(value,risk,price)
                    if threshold <= 1:
                        self.assertAlmostEqual(robot_net_gain(value,risk,threshold,price),0,places=12)
                        self.assertGreater(robot_net_gain(value,risk,min(1,threshold+.01),price),-1e-12)
                    else:
                        self.assertLess(robot_net_gain(value,risk,1,price),0)
        self.assertAlmostEqual(robot_visibility_threshold(2,1,.055),.9718157181571816)
        self.assertLess(robot_net_gain(2,1,1,.055,alternative_success=2/3,message_cost=.14),0)


if __name__ == '__main__':
    unittest.main()
