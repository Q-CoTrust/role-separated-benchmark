"""Exact two-qubit probability utilities used by the benchmark.

No quantum hardware is emulated.  The benchmark samples the closed-form joint
measurement distribution of a Werner-state Bell pair.  This is sufficient to
test the coordination mechanism while keeping the implementation inspectable.
"""

from __future__ import annotations

import math
from typing import Iterable


ALPHA = (0.0, math.pi / 2.0)
BETA = (math.pi / 4.0, -math.pi / 4.0)


def fidelity_to_visibility(fidelity: float) -> float:
    """Convert Bell-state fidelity of a Werner state to visibility."""
    return max(0.0, min(1.0, (4.0 * float(fidelity) - 1.0) / 3.0))


def visibility_to_fidelity(visibility: float) -> float:
    """Convert Werner visibility to Bell-state fidelity."""
    return (1.0 + 3.0 * max(0.0, min(1.0, float(visibility)))) / 4.0


def joint_probabilities(
    x: int,
    y: int,
    visibility: float,
    alpha: tuple[float, float] = ALPHA,
    beta: tuple[float, float] = BETA,
) -> tuple[float, float, float, float]:
    """Return P(00), P(01), P(10), P(11) for Bell measurements.

    Outcomes are unbiased and have correlation
    ``E = visibility * cos(alpha[x] - beta[y])``.
    """
    if x not in (0, 1) or y not in (0, 1):
        raise ValueError("x and y must be bits")
    v = max(0.0, min(1.0, float(visibility)))
    correlation = v * math.cos(alpha[x] - beta[y])
    p_same_each = (1.0 + correlation) / 4.0
    p_diff_each = (1.0 - correlation) / 4.0
    probabilities = (p_same_each, p_diff_each, p_diff_each, p_same_each)
    if abs(sum(probabilities) - 1.0) > 1e-12 or min(probabilities) < -1e-12:
        raise ArithmeticError("invalid Bell measurement distribution")
    return probabilities


def sample_joint_bits(
    x: int,
    y: int,
    visibility: float,
    uniform: float,
) -> tuple[int, int]:
    """Sample a joint outcome using an externally supplied uniform draw."""
    u = min(max(float(uniform), 0.0), math.nextafter(1.0, 0.0))
    cumulative = 0.0
    outcomes = ((0, 0), (0, 1), (1, 0), (1, 1))
    for outcome, probability in zip(outcomes, joint_probabilities(x, y, visibility)):
        cumulative += probability
        if u < cumulative:
            return outcome
    return outcomes[-1]


def chsh_win(x: int, y: int, a: int, b: int) -> bool:
    return (int(a) ^ int(b)) == (int(x) & int(y))


def quantum_win_probability(visibility: float = 1.0) -> float:
    """Average CHSH win probability for the fixed optimal measurements."""
    total = 0.0
    for x in (0, 1):
        for y in (0, 1):
            probs = joint_probabilities(x, y, visibility)
            outcomes = ((0, 0), (0, 1), (1, 0), (1, 1))
            total += sum(p for p, (a, b) in zip(probs, outcomes) if chsh_win(x, y, a, b))
    return total / 4.0


def best_classical_local_win_probability() -> float:
    """Enumerate deterministic local policies; shared randomness cannot exceed it."""
    best = 0.0
    for a0 in (0, 1):
        for a1 in (0, 1):
            for b0 in (0, 1):
                for b1 in (0, 1):
                    wins = 0
                    for x in (0, 1):
                        for y in (0, 1):
                            wins += int(chsh_win(x, y, (a0, a1)[x], (b0, b1)[y]))
                    best = max(best, wins / 4.0)
    return best
