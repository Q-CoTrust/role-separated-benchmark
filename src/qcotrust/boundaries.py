"""Independent analytical decision boundaries for the camera-ready audit.

These functions do not change the original benchmark engine or training paths.
The weighted XOR result optimizes the two-input equatorial correlation class;
it is an ideal capability ceiling, before worker errors, routing, or costs.
"""
from __future__ import annotations

import itertools
import math
import numpy as np


def classical_xor_ceiling(probabilities, targets):
    p = np.asarray(probabilities, dtype=float)
    g = np.asarray(targets, dtype=int)
    if p.shape != (2, 2) or g.shape != (2, 2):
        raise ValueError("two-input games require 2 by 2 arrays")
    if np.any(p < 0) or not np.isclose(p.sum(), 1):
        raise ValueError("probabilities must be nonnegative and sum to one")
    return max(sum(p[x, y] * ((a[x] ^ b[y]) == g[x, y])
                   for x in (0, 1) for y in (0, 1))
               for a in itertools.product((0, 1), repeat=2)
               for b in itertools.product((0, 1), repeat=2))


def quantum_xor_bias(probabilities, targets):
    p = np.asarray(probabilities, dtype=float)
    g = np.asarray(targets, dtype=int)
    classical_xor_ceiling(p, g)  # validate independently of optimization
    q = p * np.power(-1.0, g)

    def objective(z):
        return float(np.sqrt(np.maximum(0, q[:, 0]**2 + q[:, 1]**2
                                          + 2*z*q[:, 0]*q[:, 1])).sum())

    # The sum of square roots is concave on [-1,1]. Golden section
    # maximization plus both endpoints covers boundary and interior optima.
    lo, hi = -1.0, 1.0
    phi = (math.sqrt(5)-1)/2
    c, d = hi-phi*(hi-lo), lo+phi*(hi-lo)
    for _ in range(100):
        if objective(c) > objective(d):
            hi, d = d, c
            c = hi-phi*(hi-lo)
        else:
            lo, c = c, d
            d = lo+phi*(hi-lo)
    return max(objective(-1), objective(1), objective((lo+hi)/2))


def quantum_xor_ceiling(probabilities, targets, visibility=1.0):
    if not 0 <= visibility <= 1:
        raise ValueError("visibility must be in [0,1]")
    return (1 + visibility*quantum_xor_bias(probabilities, targets))/2


def robot_utility_span(value, risk, failure_penalty=.7):
    return value * (1 + failure_penalty*(1+.5*risk))


def robot_net_gain(value, risk, visibility, pair_cost,
                   model_cost=.018, certification_cost=.012,
                   alternative_success=5/9, message_cost=0):
    span = robot_utility_span(value, risk)
    return span * (1/3+visibility/4-alternative_success) - (
        pair_cost+model_cost+certification_cost) + message_cost


def robot_visibility_threshold(value, risk, pair_cost,
                               model_cost=.018, certification_cost=.012):
    return 8/9 + 4*(pair_cost+model_cost+certification_cost)/robot_utility_span(value, risk)
